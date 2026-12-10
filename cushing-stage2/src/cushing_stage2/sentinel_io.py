"""Late signing, bounded COG reads and recoverable scene I/O failures."""

from __future__ import annotations

import re
import time

import numpy as np
import planetary_computer
import rasterio
import requests
from pystac_client.exceptions import APIError
from rasterio.enums import Resampling
from rasterio.errors import RasterioError, RasterioIOError
from rasterio.vrt import WarpedVRT
from tqdm import tqdm

from .sentinel_grid import EPSG, Grid
from .stac_discovery import projection_epsg

RETRYABLE_IO = (APIError, requests.RequestException, RasterioError, RasterioIOError)


class SceneDataError(ValueError):
    """A scene could not supply the required data or metadata."""


def safe_error(error: Exception) -> str:
    message = re.sub(r"(https?://[^\s?'\"]+)\?[^\s'\"]+", r"\1", str(error))
    return " ".join(message.split())[:500]


def read_with_retry(load, item_id: str, *, attempts: int = 3):
    for attempt in range(1, attempts + 1):
        try:
            return load()
        except RETRYABLE_IO as error:
            status = getattr(error, "status_code", None)
            if isinstance(error, requests.HTTPError) and error.response is not None:
                status = error.response.status_code
            if attempt == attempts or status in {400, 404, 410}:
                raise SceneDataError(safe_error(error)) from None
            delay = 2 ** (attempt - 1)
            tqdm.write(f"Retrying {item_id} in {delay}s ({attempt}/{attempts}): {safe_error(error)}")
            time.sleep(delay)


def signed_scene(collection, item_id: str, required_assets: tuple[str, ...]):
    item = collection.get_item(item_id)
    if item is None:
        raise SceneDataError("Item is no longer available in the STAC collection.")
    missing = set(required_assets).difference(item.assets)
    if missing:
        raise SceneDataError(f"Missing required assets: {', '.join(sorted(missing))}.")
    item.assets = {key: item.assets[key] for key in required_assets}
    planetary_computer.sign_inplace(item)
    return item


def read_aoi_band(asset, grid: Grid, *, item_epsg: int | None = None) -> np.ndarray:
    """Read the AOI target VRT only, letting GDAL fetch intersecting COG blocks."""
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_CONNECTTIMEOUT="10",
                      GDAL_HTTP_TIMEOUT="45", GDAL_CACHEMAX=64_000_000):
        with rasterio.open(asset.href) as source:
            options = {}
            if source.crs is None:
                epsg = projection_epsg(asset.extra_fields) or item_epsg
                if epsg is None or source.transform.is_identity:
                    raise SceneDataError("COG has no usable source georeferencing.")
                options["src_crs"] = f"EPSG:{epsg}"
            with WarpedVRT(
                source, crs=f"EPSG:{EPSG}", transform=grid.transform,
                width=grid.shape[1], height=grid.shape[0], dtype="float32",
                src_nodata=source.nodata if source.nodata is not None else 0, nodata=np.nan,
                resampling=Resampling.nearest, warp_mem_limit=32, **options,
            ) as vrt:
                return vrt.read(1)
