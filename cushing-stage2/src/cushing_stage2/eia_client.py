"""Fetch, validate and publish weekly EIA Cushing crude stocks."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import dotenv_values

from .progress import ROOT, finish_run, progress, project_lock, write_bytes, write_json

ENDPOINT = "https://api.eia.gov/v2/petroleum/stoc/wstk/data/"
SERIES = "W_EPC0_SAX_YCUOK_MBBL"
START_DATE = date(2016, 1, 1)
PAGE_LENGTH = 5000
MIN_MMBBL, MAX_MMBBL = 10, 95
WEEK = "week_ending_friday"


def load_api_key(env_path: Path) -> str:
    key = os.environ.get("EIA_API_KEY", "").strip()
    if not key:
        key = (dotenv_values(env_path, interpolate=False).get("EIA_API_KEY") or "").strip()
    if not key or key == "your_eia_api_key_here":
        raise ValueError(f"EIA_API_KEY is missing. Set EIA_API_KEY in {env_path.resolve()}.")
    return key


def fetch_weekly(
    session: requests.Session, api_key: str, start_date: date = START_DATE, end_date: date | None = None,
) -> tuple[list[dict], int]:
    if end_date is not None and end_date < start_date:
        raise ValueError("End date must be on or after start date.")
    params = {
        "api_key": api_key,
        "frequency": "weekly",
        "data[0]": "value",
        "facets[series][]": SERIES,
        "start": start_date.isoformat(),
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": PAGE_LENGTH,
    }
    if end_date is not None:
        params["end"] = end_date.isoformat()

    rows: list[dict] = []
    pages = 0
    with progress("Fetching EIA pages", unit="row") as bar:
        while bar.total is None or len(rows) < bar.total:
            offset = len(rows)
            bar.set_postfix_str(f"requesting offset {offset}")
            try:
                response = session.get(ENDPOINT, params={**params, "offset": offset}, timeout=30)
                response.raise_for_status()
            except requests.HTTPError as error:
                status = error.response.status_code if error.response is not None else "unknown"
                raise ValueError(f"EIA request failed at offset {offset} (HTTP {status}).") from None
            except requests.RequestException:
                raise ValueError(f"EIA connection failed at offset {offset}.") from None
            try:
                payload = response.json()["response"]
                total = int(payload["total"])
                batch = payload["data"]
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Invalid EIA response at offset {offset}.") from None

            if not isinstance(batch, list) or any(not isinstance(row, dict) for row in batch):
                raise ValueError(f"Invalid EIA rows at offset {offset}.")
            if total < offset + len(batch) or len(batch) > PAGE_LENGTH:
                raise ValueError(f"Inconsistent EIA pagination at offset {offset}.")
            if bar.total is not None and total != bar.total:
                raise ValueError("EIA row count changed during pagination. Retry the pull.")
            if not batch and offset < total:
                raise ValueError(f"EIA returned an empty page at offset {offset} of {total}.")

            rows.extend(batch)
            pages += 1
            bar.total = total
            bar.set_postfix_str(f"{pages} page(s)", refresh=False)
            bar.update(len(batch))

    return rows, pages


def normalize_weekly(rows: list[dict]) -> tuple[pd.DataFrame, int]:
    with progress("Validating EIA weekly series", total=6) as bar:
        raw = pd.DataFrame(rows)
        if raw.empty:
            raise ValueError("EIA returned no weekly observations for the requested dates.")
        if not {"period", "value"}.issubset(raw.columns):
            raise ValueError("EIA observations must contain period and value.")
        periods = raw["period"].astype("string")
        if not periods.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", na=False).all():
            raise ValueError("EIA observations contain missing or invalid period dates.")
        dates = pd.to_datetime(periods, format="%Y-%m-%d", errors="coerce")
        if dates.isna().any():
            raise ValueError("EIA observations contain missing or invalid period dates.")
        frame = pd.DataFrame({
            WEEK: dates.astype("datetime64[ns]"),
            "inventory_kbbl": pd.to_numeric(raw["value"], errors="coerce"),
        })
        bar.update()

        weekdays = frame[WEEK].dt.day_of_week
        if weekdays.ne(4).any():
            period = frame.loc[weekdays.ne(4), WEEK].iloc[0].date()
            raise ValueError(f"EIA week ending {period} is not a Friday.")
        bar.update()

        frame["inventory_mmbbl"] = frame["inventory_kbbl"] / 1000.0
        inventory = frame["inventory_mmbbl"]
        if inventory.isna().any():
            raise ValueError("EIA inventory contains missing or nonnumeric values.")
        outside = ~inventory.between(MIN_MMBBL, MAX_MMBBL)
        if outside.any():
            row = frame.loc[outside].iloc[0]
            raise ValueError(
                f"EIA inventory for {row[WEEK].date()} is outside "
                f"{MIN_MMBBL}–{MAX_MMBBL} million barrels ({row['inventory_mmbbl']:g})."
            )
        bar.update()

        frame = frame.drop_duplicates().sort_values(WEEK, ignore_index=True)
        duplicates = len(rows) - len(frame)
        conflicting = frame[WEEK].duplicated()
        if conflicting.any():
            period = frame.loc[conflicting, WEEK].iloc[0].date()
            raise ValueError(f"EIA observations contain conflicting duplicate values for {period}.")
        bar.update()

        gaps = frame[WEEK].diff().iloc[1:]
        unexpected = gaps[gaps.ne(pd.Timedelta(days=7))]
        if not unexpected.empty:
            index = unexpected.index[0]
            before, after = frame.loc[index - 1:index, WEEK].dt.date
            raise ValueError(f"EIA weekly gap from {before} to {after} ({unexpected.iloc[0].days} days).")
        bar.update()

        change = frame["inventory_kbbl"].diff() / 1000.0
        frame["wow_change_mmbbl"] = change
        frame["wow_direction"] = (change.gt(0).astype("Int8") - change.lt(0).astype("Int8")).mask(change.isna())
        bar.update()

    return frame, duplicates


def publish_weekly(root: Path, frame: pd.DataFrame, receipt: dict) -> None:
    output = root / "data/processed/eia_cushing_weekly.parquet"
    receipt_path = root / "reports/s2_m0_eia_receipt.json"
    with progress("Publishing EIA outputs", total=2, unit="file") as bar, project_lock(root):
        parquet = frame.to_parquet(index=False, engine="pyarrow")
        receipt["parquet"] = output.relative_to(root).as_posix()
        receipt["parquet_sha256"] = hashlib.sha256(parquet).hexdigest()
        previous = output.read_bytes() if output.is_file() else None
        write_bytes(output, parquet)
        bar.update()
        try:
            write_json(receipt_path, receipt)
        except OSError:
            if previous is None:
                output.unlink()
            else:
                write_bytes(output, previous)
            raise
        bar.update()


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=date.fromisoformat, default=START_DATE, metavar="YYYY-MM-DD")
    parser.add_argument("--end-date", type=date.fromisoformat, metavar="YYYY-MM-DD")
    args = parser.parse_args(argv)

    completed = ()
    try:
        api_key = load_api_key(root / ".env")
        with requests.Session() as session:
            rows, pages = fetch_weekly(session, api_key, args.start_date, args.end_date)
        frame, duplicates = normalize_weekly(rows)
        receipt = {
            "source": ENDPOINT,
            "series": SERIES,
            "frequency": "weekly",
            "start_date": args.start_date.isoformat(),
            "end_date": args.end_date.isoformat() if args.end_date else None,
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "pages": pages,
            "raw_rows": len(rows),
            "rows": len(frame),
            "first_week": frame[WEEK].iloc[0].date().isoformat(),
            "last_week": frame[WEEK].iloc[-1].date().isoformat(),
            "duplicate_rows_dropped": duplicates,
            "inventory_mmbbl_min": float(frame["inventory_mmbbl"].min()),
            "inventory_mmbbl_max": float(frame["inventory_mmbbl"].max()),
            "qa": "passed",
        }
        publish_weekly(root, frame, receipt)
        completed = ("eia_validated", "eia_published")
        print(f"Published {len(frame)} weeks through {receipt['last_week']}. Duplicates dropped: {duplicates}.")
    except (OSError, ValueError) as error:
        print(f"EIA pull failed: {error}", file=sys.stderr)
        return 1
    finally:
        finish_run(root, "S2-M0", completed=completed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
