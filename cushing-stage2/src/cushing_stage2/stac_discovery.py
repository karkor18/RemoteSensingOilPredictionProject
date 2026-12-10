"""Discover unsigned Sentinel item metadata for the buffered Cushing AOI."""

from __future__ import annotations

import argparse
import io
import re
import sys
from collections import Counter
from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pystac_client import Client
from pystac_client.exceptions import APIError
from pystac_client.stac_api_io import StacApiIO
from rasterio.crs import CRS
from requests import RequestException

from .progress import ROOT, finish_run, progress, project_lock, write_bytes, write_json
from .registry import DEFAULT_REGISTRY
from .sentinel_grid import BUFFER_M, EPSG, load_cushing

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTIONS = {"s2": "sentinel-2-l2a", "s1": "sentinel-1-rtc"}
START_DATE, END_DATE = date(2018, 1, 1), date(2026, 11, 13)
UTC_TIMESTAMP = pa.timestamp("us", tz="UTC")
COMMON_FIELDS = [
    ("item_id", pa.string()), ("datetime_utc", UTC_TIMESTAMP), ("date_utc", pa.date32()),
    ("collection", pa.string()), ("epsg", pa.int32()), ("stac_created_utc", UTC_TIMESTAMP),
    ("stac_updated_utc", UTC_TIMESTAMP), ("product_generated_utc", UTC_TIMESTAMP),
]
CATALOG_SCHEMAS = {
    "s2": pa.schema([*COMMON_FIELDS, ("cloud_cover", pa.float32()), ("mgrs_tile", pa.string())]),
    "s1": pa.schema([*COMMON_FIELDS, ("orbit_state", pa.string()), ("relative_orbit", pa.int16())]),
}


def catalog_path(root: Path, sensor: str) -> Path:
    return root / "data/interim" / f"{sensor}_stac_catalog.parquet"


def open_stac() -> Client:
    return Client.open(STAC_URL, stac_io=StacApiIO(timeout=(10, 45), max_retries=2))


def as_utc(value) -> datetime | None:
    if value is None:
        return None
    return pd.to_datetime(value, utc=True).to_pydatetime()


def projection_epsg(properties: dict) -> int | None:
    code = properties.get("proj:code")
    if isinstance(code, str) and re.fullmatch(r"EPSG:\d+", code, re.IGNORECASE):
        return int(code.split(":")[1])
    if properties.get("proj:epsg") is not None:
        return int(properties["proj:epsg"])
    wkt = properties.get("proj:wkt2")
    return CRS.from_wkt(wkt).to_epsg() if wkt else None


def scene_record(item, sensor: str) -> dict:
    properties = item.properties
    acquired = as_utc(item.datetime or properties.get("start_datetime"))
    if acquired is None:
        raise ValueError(f"STAC item {item.id} has no acquisition timestamp.")

    reference_band = "B02" if sensor == "s2" else "vv"
    asset = item.assets.get(reference_band)
    epsg = projection_epsg(asset.extra_fields) if asset else None
    if epsg is None:
        epsg = projection_epsg(properties)
    record = {
        "item_id": item.id, "datetime_utc": acquired, "date_utc": acquired.date(),
        "collection": COLLECTIONS[sensor], "epsg": epsg,
        "stac_created_utc": as_utc(properties.get("created")),
        "stac_updated_utc": as_utc(properties.get("updated")),
        "product_generated_utc": as_utc(properties.get("s2:generation_time") or properties.get("processing:datetime")),
    }
    if sensor == "s2":
        tile = properties.get("s2:mgrs_tile")
        if not tile:
            match = re.search(r"_T(\d{2}[A-Z]{3})(?:_|$)", item.id)
            tile = match[1] if match else None
        record.update(cloud_cover=properties.get("eo:cloud_cover"), mgrs_tile=tile)
        if epsg is None and tile and re.fullmatch(r"\d{2}[C-X][A-Z]{2}", tile):
            record["epsg"] = (32600 if tile[2] >= "N" else 32700) + int(tile[:2])
    else:
        orbit = str(properties.get("sat:orbit_state", "")).lower()
        relative = properties.get("sat:relative_orbit")
        record.update(
            orbit_state=orbit if orbit in {"ascending", "descending"} else None,
            relative_orbit=int(relative) if relative is not None else None,
        )
    return record


def discover(client: Client, sensor: str, bbox, start: date, end: date, max_cloud: float | None) -> list[dict]:
    years = range(start.year, end.year + 1)
    query = {"eo:cloud_cover": {"lte": max_cloud}} if sensor == "s2" and max_cloud is not None else None
    scenes = {}
    with progress(f"Discovering {COLLECTIONS[sensor]}", total=len(years), unit="year") as years_bar:
        for year in years:
            first = max(start, date(year, 1, 1))
            last = min(end, date(year, 12, 31))
            interval = f"{first}T00:00:00Z/{last}T23:59:59.999999Z"
            search = client.search(collections=[COLLECTIONS[sensor]], bbox=bbox, datetime=interval,
                                   query=query, limit=100)
            with progress(f"{sensor.upper()} {year} STAC pages", unit="item") as page_bar:
                for page in search.pages():
                    for item in page:
                        row = scene_record(item, sensor)
                        if first <= row["date_utc"] <= last:
                            scenes[row["item_id"]] = row
                    page_bar.update(len(page))
            years_bar.set_postfix_str(f"{year}, {len(scenes)} unique items", refresh=False)
            years_bar.update()
    return sorted(scenes.values(), key=lambda row: (row["datetime_utc"], row["item_id"]))


def summarize_catalog(rows: list[dict], sensor: str, years: range) -> dict:
    years_and_orbits = {str(year): Counter() for year in years}
    for row in rows:
        orbit = row.get("orbit_state") or "unknown"
        years_and_orbits[str(row["date_utc"].year)][orbit] += 1
    summary = {
        "items": len(rows),
        "by_year": {year: counts.total() for year, counts in years_and_orbits.items()},
        "missing_source_epsg": sum(row["epsg"] is None for row in rows),
    }
    if sensor == "s1":
        total_orbits = sum(years_and_orbits.values(), Counter())
        summary["by_orbit_state"] = {state: total_orbits[state] for state in ("ascending", "descending", "unknown")}
        summary["by_year_orbit_state"] = {
            year: {state: counts[state] for state in summary["by_orbit_state"]}
            for year, counts in years_and_orbits.items()
        }
        summary["missing_relative_orbit"] = sum(row["relative_orbit"] is None for row in rows)
    return summary


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=date.fromisoformat, default=START_DATE)
    parser.add_argument("--end-date", type=date.fromisoformat, default=END_DATE)
    parser.add_argument("--max-cloud-cover", type=float, metavar="PERCENT")
    parser.add_argument("--registry-path", type=Path, default=DEFAULT_REGISTRY)
    args = parser.parse_args(argv)
    completed = ()
    try:
        if args.end_date < args.start_date:
            raise ValueError("End date must be on or after start date.")
        if args.max_cloud_cover is not None and not 0 <= args.max_cloud_cover <= 100:
            raise ValueError("Max cloud cover must be between 0 and 100 percent.")
        _, _, grid = load_cushing(args.registry_path)
        bbox = grid.bbox_wgs84
        client = open_stac()
        receipt = {
            "stac_url": STAC_URL, "cataloged_at_utc": datetime.now(timezone.utc).isoformat(),
            "start_date": str(args.start_date), "end_date": str(args.end_date),
            "max_s2_cloud_cover": args.max_cloud_cover, "bbox_wgs84": list(bbox),
            "grid_epsg": EPSG, "bounds_utm_m": list(grid.bounds), "buffer_m": BUFFER_M, "collections": {},
        }
        catalogs = {}
        for sensor in COLLECTIONS:
            rows = discover(client, sensor, bbox, args.start_date, args.end_date, args.max_cloud_cover)
            summary = summarize_catalog(rows, sensor, range(args.start_date.year, args.end_date.year + 1))
            buffer = io.BytesIO()
            pq.write_table(pa.Table.from_pylist(rows, schema=CATALOG_SCHEMAS[sensor]), buffer)
            catalogs[sensor] = buffer.getvalue()
            receipt["collections"][COLLECTIONS[sensor]] = {
                **summary, "catalog_sha256": sha256(catalogs[sensor]).hexdigest(),
            }

        with project_lock(root), progress("Publishing STAC catalogs and receipt", total=3, unit="file") as bar:
            for sensor, content in catalogs.items():
                write_bytes(catalog_path(root, sensor), content)
                bar.update()
            write_json(root / "reports/s2_m1_catalog_receipt.json", receipt)
            bar.update()
        completed = ("sentinel1", "sentinel2")
        for collection, summary in receipt["collections"].items():
            print(f"{collection}: {summary['items']} cataloged items")
    except (APIError, OSError, RequestException, ValueError) as error:
        print(f"STAC discovery failed: {error}", file=sys.stderr)
        return 1
    finally:
        finish_run(root, "S2-M1", completed=completed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
