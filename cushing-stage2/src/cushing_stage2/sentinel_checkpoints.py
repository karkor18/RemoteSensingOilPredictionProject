"""Resume yearly scene processing and merge compact observation tables."""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from pystac_client.exceptions import APIError
from tqdm import tqdm

from .progress import ROOT, finish_run, progress, project_lock, write_bytes, write_json
from .registry import DEFAULT_REGISTRY
from .sentinel_grid import load_cushing, tank_zones
from .sentinel_io import SceneDataError, read_with_retry, safe_error
from .stac_discovery import CATALOG_SCHEMAS, COLLECTIONS, catalog_path, open_stac

EXTRACTION_VERSION = 1
CHECKPOINT_EVERY = 50
CATALOG_RECEIPT = "reports/s2_m1_catalog_receipt.json"


def extraction_receipt_path(root: Path, sensor: str) -> Path:
    return root / "reports" / f"s2_m1_{sensor}_extraction_receipt.json"


def checkpoint_signature(scenes: list[dict], registry_sha: str, sensor: str) -> str:
    return sha256(json.dumps(
        [EXTRACTION_VERSION, sensor, registry_sha, scenes], default=str, sort_keys=True,
    ).encode()).hexdigest()


def _load_checkpoint(path: Path, signature: str, schema: pa.Schema) -> tuple[pa.Table, dict]:
    if path.is_file():
        try:
            stored_schema = pq.read_schema(path)
            metadata = stored_schema.metadata or {}
            if metadata.get(b"signature") == signature.encode() and stored_schema.equals(schema):
                failures = json.loads(metadata.get(b"failures", b"{}"))
                return pq.read_table(path).replace_schema_metadata(schema.metadata), failures
        except (OSError, pa.ArrowInvalid, ValueError):
            tqdm.write(f"Rebuilding unreadable checkpoint {path.name}.")
    return schema.empty_table(), {}


def _save_checkpoint(path: Path, table: pa.Table, signature: str, failures: dict) -> None:
    metadata = {**(table.schema.metadata or {}),
                b"signature": signature.encode(), b"failures": json.dumps(failures).encode()}
    out = io.BytesIO()
    pq.write_table(table.replace_schema_metadata(metadata), out, compression="zstd")
    write_bytes(path, out.getvalue())


def process_year(path: Path, scenes: list[dict], schema: pa.Schema, signature: str, process_scene,
                 *, time_column: str = "datetime_utc") -> dict:
    table, failures = _load_checkpoint(path, signature, schema)
    succeeded = set(table["item_id"].unique().to_pylist())
    pending_rows = []
    attempts = 0
    year = scenes[0]["date_utc"].year

    def save() -> None:
        nonlocal table, attempts
        if pending_rows:
            new_rows = pa.Table.from_pylist(pending_rows, schema=schema)
            table = pa.concat_tables([table, new_rows])
            pending_rows.clear()
        table = table.sort_by([(time_column, "ascending"), ("item_id", "ascending"), ("tank_id", "ascending")])
        _save_checkpoint(path, table, signature, failures)
        attempts = 0

    with progress(f"{path.stem.split('_')[0].upper()} {year} scenes", total=len(scenes), unit="scene") as bar:
        bar.update(len(succeeded))
        try:
            for scene in scenes:
                item_id = scene["item_id"]
                if item_id in succeeded:
                    continue
                try:
                    observations = process_scene(scene)
                except SceneDataError as error:
                    failures[item_id] = {
                        "datetime_utc": scene["datetime_utc"].isoformat(), "error": safe_error(error),
                    }
                    tqdm.write(f"Skipping {item_id}: {failures[item_id]['error']}")
                else:
                    pending_rows.extend({**scene, **obs} for obs in observations)
                    succeeded.add(item_id)
                    failures.pop(item_id, None)
                attempts += 1
                bar.update()
                if attempts == CHECKPOINT_EVERY:
                    save()
        finally:
            if attempts:
                save()

    return {
        "year": year, "items": len(scenes), "succeeded": len(succeeded), "rows": table.num_rows,
        "failed_items": failures,
    }


def _coverage(batch: pa.RecordBatch, weekly: dict, tank_ids: set) -> None:
    frame = batch.select(["datetime_utc", "tank_id", "valid_pixel_count"]).to_pandas()
    valid = frame.loc[frame["valid_pixel_count"].gt(0)].copy()
    local_day = valid["datetime_utc"].dt.tz_convert("America/Chicago").dt.tz_localize(None).dt.normalize()
    friday = local_day + pd.to_timedelta((4 - local_day.dt.day_of_week) % 7, unit="D")
    for week, group in valid.groupby(friday):
        week_tanks = set(group["tank_id"])
        tank_ids.update(week_tanks)
        weekly[week.date().isoformat()].update(week_tanks)


def _merge_years(paths: list[Path], output: Path, schema: pa.Schema) -> dict:
    weekly = defaultdict(set)
    tank_ids = set()
    with pq.ParquetWriter(output, schema, compression="zstd") as writer:
        with progress("Merging yearly observation tables", total=len(paths), unit="year") as bar:
            for path in paths:
                for batch in pq.ParquetFile(path).iter_batches():
                    writer.write_batch(batch.replace_schema_metadata(None))
                    _coverage(batch, weekly, tank_ids)
                bar.update()
    return {
        "tanks_with_valid_pixels": len(tank_ids),
        "weekly_valid_tank_counts": {week: len(ids) for week, ids in sorted(weekly.items())},
    }


def _sha_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _valid_coverage_receipts(root: Path, catalogs: dict, registry_sha: str) -> bool:
    for sensor, collection in COLLECTIONS.items():
        path = extraction_receipt_path(root, sensor)
        if not path.is_file():
            return False
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if (receipt["catalog_sha256"] != catalogs[collection]["catalog_sha256"]
                or receipt["registry_sha256"] != registry_sha
                or receipt["tanks_with_valid_pixels"] == 0):
            return False
    return True


def run_extraction(root: Path, sensor: str, registry_path: Path, metric_fields: list, read_scene,
                   *, variant: str | None = None, variant_settings: dict | None = None,
                   bind_reader=None) -> tuple[dict, bool]:
    tanks, neighbors, grid = load_cushing(registry_path)
    source = catalog_path(root, sensor)
    collection_id = COLLECTIONS[sensor]
    with project_lock(root):
        content = source.read_bytes()
        discovery = json.loads((root / CATALOG_RECEIPT).read_text(encoding="utf-8"))
    catalog_sha = sha256(content).hexdigest()
    if (catalog_sha != discovery["collections"][collection_id]["catalog_sha256"]
            or list(grid.bounds) != discovery["bounds_utm_m"]):
        raise ValueError("Catalog receipt or AOI bounds changed. Run STAC discovery again.")
    rows = pq.read_table(io.BytesIO(content)).to_pylist()
    if not rows:
        raise ValueError(f"No {collection_id} items in this catalog. Check the discovery receipt.")
    if len({row["item_id"] for row in rows}) != len(rows):
        raise ValueError("STAC catalog contains duplicate item IDs. Run discovery again.")

    registry_sha = _sha_file(registry_path)
    zones = tank_zones(tanks, neighbors, grid)
    output_sensor = variant or sensor
    if bind_reader is not None:
        read_scene = bind_reader(tanks)
    schema = pa.schema([*CATALOG_SCHEMAS[sensor], ("tank_id", pa.string()), *metric_fields])
    years = defaultdict(list)
    for row in rows:
        years[row["date_utc"].year].append(row)

    collection = None

    def process_scene(row: dict) -> list[dict]:
        def load():
            nonlocal collection
            if collection is None:
                collection = open_stac().get_collection(collection_id)
            return read_scene(collection, row, grid, zones)

        observations = read_with_retry(load, row["item_id"])
        if len(observations) != len(zones):
            raise ValueError(f"Item {row['item_id']} did not produce one row per canonical tank.")
        return observations

    paths = []
    by_year = {}
    failures = {}
    signature_sensor = (output_sensor + json.dumps(variant_settings, sort_keys=True)) if variant else sensor
    with progress(f"{sensor.upper()} extraction years", total=len(years), unit="year") as bar:
        for year, scenes in sorted(years.items()):
            checkpoint = root / "data/interim" / f"{output_sensor}_yearly" / f"{output_sensor}_obs_{year}.parquet"
            signature = checkpoint_signature(scenes, registry_sha, signature_sensor)
            summary = process_year(checkpoint, scenes, schema, signature, process_scene)
            failures.update(summary.pop("failed_items"))
            by_year[str(year)] = summary
            paths.append(checkpoint)
            bar.set_postfix_str(f"{year}, {summary['succeeded']}/{summary['items']} successful", refresh=False)
            bar.update()

    output = root / "data/processed" / f"{output_sensor}_tank_observations.parquet"
    receipt = {
        "sensor": sensor, "collection": collection_id, "catalog_sha256": catalog_sha,
        "registry_sha256": registry_sha, "generated_utc": datetime.now(timezone.utc).isoformat(),
        "extraction_version": EXTRACTION_VERSION, "canonical_tanks": len(tanks), "catalog_items": len(rows),
        "succeeded": sum(year["succeeded"] for year in by_year.values()),
        "rows": sum(year["rows"] for year in by_year.values()), "by_year": by_year,
        "failed_items": failures, "parquet": output.relative_to(root).as_posix(),
    }
    if variant:
        receipt.update(variant=variant, variant_settings=variant_settings)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=".stage2-", suffix=".parquet", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        receipt.update(_merge_years(paths, temporary, schema))
        receipt["parquet_sha256"] = _sha_file(temporary)
        with project_lock(root):
            current = json.loads((root / CATALOG_RECEIPT).read_text(encoding="utf-8"))["collections"]
            if catalog_sha != current[collection_id]["catalog_sha256"] or catalog_sha != _sha_file(source):
                raise ValueError("Catalog changed during extraction. Rerun to use the current catalog.")
            temporary.replace(output)
            write_json(extraction_receipt_path(root, output_sensor), receipt)
            covered = variant is None and _valid_coverage_receipts(root, current, registry_sha)
    finally:
        temporary.unlink(missing_ok=True)
    return receipt, covered


def extraction_main(argv, *, root: Path = ROOT, sensor: str, description: str, metric_fields, read_scene,
                    parser=None, configure=None) -> int:
    if parser is None:
        parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--registry-path", type=Path, default=DEFAULT_REGISTRY)
    args = parser.parse_args(argv)
    options = configure(args) if configure is not None else {}
    metric_fields = options.pop("metric_fields", metric_fields)
    output_sensor = options.get("variant") or sensor
    completed = ()
    try:
        with project_lock(root, name=f"{output_sensor}-extraction", blocking=False):
            receipt, covered = run_extraction(root, sensor, args.registry_path, metric_fields, read_scene, **options)
        print(f"{output_sensor.upper()}: {receipt['succeeded']}/{receipt['catalog_items']} scenes, "
              f"{receipt['rows']} tank rows, {len(receipt['failed_items'])} failures logged.")
        if not receipt["succeeded"]:
            print("No scenes succeeded. Check the extraction receipt and retry.", file=sys.stderr)
            return 1
        completed = (f"extract_{sensor}", "coverage") if covered else (f"extract_{sensor}",)
    except KeyboardInterrupt:
        print("Extraction interrupted. Rerun the command to resume.", file=sys.stderr)
        return 130
    except (APIError, OSError, requests.RequestException, ValueError) as error:
        print(f"{sensor.upper()} extraction stopped: {safe_error(error)}", file=sys.stderr)
        return 1
    finally:
        if not options.get("variant"):
            finish_run(root, "S2-M1", completed=completed)
    return 0
