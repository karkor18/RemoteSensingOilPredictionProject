"""Bounded NAIP COG reads, metric mosaics, and georeferenced overlapping chips."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import planetary_computer
import rasterio
from osgeo import gdal
from pyproj import Transformer
from shapely.geometry import box, shape, mapping

from .common import ROOT, config, now, save_json, sha256
from .download import download_asset

gdal.UseExceptions()
gdal.SetConfigOption('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR')
gdal.SetConfigOption('CPL_VSIL_CURL_ALLOWED_EXTENSIONS', '.tif,.tiff')
gdal.SetConfigOption('GDAL_HTTP_MAX_RETRY', '3')
gdal.SetConfigOption('GDAL_HTTP_RETRY_DELAY', '2')
gdal.SetConfigOption('GDAL_HTTP_TIMEOUT', '120')
gdal.SetConfigOption('GDAL_TIFF_INTERNAL_MASK', 'YES')
gdal.SetCacheMax(256 * 1024 * 1024)


def aligned_bounds(bounds, resolution):
    west, south, east, north = bounds
    return (math.floor(west/resolution)*resolution, math.floor(south/resolution)*resolution,
            math.ceil(east/resolution)*resolution, math.ceil(north/resolution)*resolution)


def items_for_year(year, bounds):
    items = json.loads((ROOT/'manifests/naip-items.geojson').read_text())['features']
    return sorted([i for i in items if int(i['properties']['datetime'][:4]) == year
                   and shape(i['geometry']).intersects(box(*bounds))], key=lambda i:i['id'])


def mosaic(year, preview=False):
    cfg = config()
    bounds = cfg['discovery_bbox'] if preview else cfg['aoi_bbox']
    if not bounds:
        raise ValueError('Set the reviewed processing AOI before building full mosaics')
    items = items_for_year(year, bounds)
    if not items:
        raise ValueError(f'No selected items for {year}')
    native = sorted({float(i['properties']['gsd']) for i in items})
    resolution = 8.0 if preview else max(native)
    # Use the coarsest native GSD if a campaign is mixed, never invent resolution.
    utm = Transformer.from_crs(4326, cfg['metric_crs'], always_xy=True)
    metric_bounds = aligned_bounds(utm.transform_bounds(*bounds, densify_pts=21), resolution)
    folder = ROOT/'data/interim/naip'/str(year)/('preview' if preview else 'native')
    folder.mkdir(parents=True, exist_ok=True)
    crops, provenance = [], []
    for index, item in enumerate(items):
        clipped = box(*bounds).intersection(shape(item['geometry']))
        crop_bounds = aligned_bounds(utm.transform_bounds(*clipped.bounds, densify_pts=21), resolution)
        # Limit rounded/reprojected tile bounds to the common destination extent.
        crop_bounds = (max(crop_bounds[0], metric_bounds[0]), max(crop_bounds[1], metric_bounds[1]),
                       min(crop_bounds[2], metric_bounds[2]), min(crop_bounds[3], metric_bounds[3]))
        output = folder/(item['id'] + '.tif')
        stamp = output.with_suffix('.json')
        signature = {'pipeline_version': 2, 'item_id': item['id'], 'bounds': list(crop_bounds), 'resolution': resolution,
                     'crs': cfg['metric_crs'], 'href': item['assets']['image']['href']}
        if not (output.exists() and stamp.exists() and json.loads(stamp.read_text()).get('request') == signature):
            print(f'{year}: {index+1}/{len(items)} {item["id"]}', flush=True)
            href = item['assets']['image']['href']
            if preview:
                source = gdal.Open('/vsicurl/' + planetary_computer.sign(href))
            else:
                cached = download_asset(href, ROOT/'data/raw/naip'/str(year)/(item['id']+'.tif'))
                source = gdal.Open(str(cached))
            if source is None or source.RasterCount != 4:
                raise RuntimeError(f'{item["id"]}: expected four NAIP bands')
            source_metadata = {'crs': source.GetProjection(), 'transform': source.GetGeoTransform(),
                               'width': source.RasterXSize, 'height': source.RasterYSize,
                               'band_count': source.RasterCount,
                               'nodata': [source.GetRasterBand(b).GetNoDataValue() for b in range(1,5)]}
            # Alpha tracks validity independently of byte values, preserving
            # legitimate black/zero pixels in all four spectral bands.
            partial = output.with_suffix('.partial.tif')
            warped = gdal.Warp(str(partial), source, format='GTiff', dstSRS=cfg['metric_crs'],
                              outputBounds=crop_bounds, xRes=resolution, yRes=resolution,
                              resampleAlg='bilinear' if not preview else 'average',
                              dstAlpha=True, multithread=True, warpMemoryLimit=256,warpOptions=['NUM_THREADS=2'],
                              creationOptions=['TILED=YES','COMPRESS=DEFLATE','PREDICTOR=2','BIGTIFF=IF_SAFER'])
            if warped is None:
                raise RuntimeError(f'Warp failed for {item["id"]}')
            masked_path = output.with_suffix('.masked.tif')
            masked = gdal.Translate(str(masked_path), warped, bandList=[1,2,3,4], maskBand=5,
                                    creationOptions=['TILED=YES','COMPRESS=DEFLATE','PREDICTOR=2','BIGTIFF=IF_SAFER'])
            masked = None
            warped = None
            source = None
            masked_path.replace(output)
            partial.unlink()
            save_json(stamp, {'request': signature, 'source': source_metadata, 'sha256': sha256(output)})
        crops.append(str(output))
        provenance.append({'item_id': item['id'], 'datetime': item['properties']['datetime'],
                           'native_gsd_m': item['properties']['gsd'],
                           'source_href': item['assets']['image']['href'],
                           'crop': output.relative_to(ROOT).as_posix(), 'sha256': sha256(output)})
    vrt = folder/'mosaic.vrt'
    ds = gdal.BuildVRT(str(vrt), crops, outputBounds=metric_bounds, xRes=resolution, yRes=resolution,
                       resolution='user', addAlpha=True)
    if ds is None:
        raise RuntimeError('Cannot create mosaic VRT')
    out = ROOT/'data/processed'/f'naip_{year}_{"overview" if preview else "utm14n"}.tif'
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix('.partial.tif')
    result = gdal.Translate(str(partial), ds, format='COG', bandList=[1,2,3,4], maskBand=5,
                            creationOptions=['COMPRESS=DEFLATE','PREDICTOR=2','BLOCKSIZE=512','BIGTIFF=IF_SAFER','NUM_THREADS=1'])
    result = None
    ds = None
    partial.replace(out)
    with rasterio.open(out) as raster:
        summary = {'year': year, 'created_at': now(), 'preview': preview,
                   'path': out.relative_to(ROOT).as_posix(), 'bbox_wgs84': bounds,
                   'metric_bounds': list(raster.bounds), 'crs': str(raster.crs),
                   'resolution_m': resolution, 'native_gsd_m': native,
                   'width': raster.width, 'height': raster.height, 'count': raster.count,
                   'sha256': sha256(out), 'sources': provenance}
    save_json(ROOT/'manifests'/f'naip-{year}-{"overview" if preview else "mosaic"}.json', summary)
    print(f'Finished {out.name}: {summary["width"]} x {summary["height"]}', flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['preview','mosaic'])
    parser.add_argument('--year', type=int, required=True)
    args = parser.parse_args()
    mosaic(args.year, preview=args.action=='preview')


if __name__ == '__main__':
    main()
