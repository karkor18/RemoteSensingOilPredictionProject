"""Materialize complete overlapping RGB+NIR chips and audit footprint containment."""
from __future__ import annotations

import argparse
import json
import math

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.windows import Window
from shapely.geometry import box, mapping
from shapely.strtree import STRtree

from .common import ROOT, config, now, save_json, sha256


def starts(length, size, stride):
    if min(length,size,stride)<=0 or stride>size:
        raise ValueError('Positive sizes and stride <= chip size required')
    last=max(0,length-size)
    values=list(range(0,last+1,stride))
    if values[-1]!=last:
        values.append(last)
    return values


def required_overlap(resolution, largest_span, margin, minimum=256):
    return max(minimum, math.ceil((largest_span+2*margin)/resolution/16)*16)


def candidate_pixel_stats(source,geometry):
    from rasterio.features import geometry_mask
    raw=rasterio.windows.from_bounds(*geometry.bounds,source.transform)
    col,row=math.floor(raw.col_off),math.floor(raw.row_off)
    width=math.ceil(raw.col_off+raw.width)-col
    height=math.ceil(raw.row_off+raw.height)-row
    window=Window(col,row,width,height)
    inside=geometry_mask([mapping(geometry)],out_shape=(height,width),
        transform=source.window_transform(window),invert=True,all_touched=True)
    valid=source.read_masks(window=window,boundless=True).min(axis=0)>0
    return {'footprint_pixels':int(inside.sum()),'valid_footprint_pixels':int((inside&valid).sum()),
            'valid_fraction':float(valid[inside].mean()) if inside.any() else None}


def generate(year):
    cfg=config();size=cfg['chip_size'];margin=cfg['chip_margin_m']
    candidates=gpd.GeoDataFrame.from_features(json.loads((ROOT/'manifests/osm-tanks.geojson').read_text()),crs=4326)
    candidates=candidates[candidates.geometry.intersects(box(*cfg['aoi_bbox']))].to_crs(cfg['metric_crs'])
    bounds=candidates.geometry.bounds
    largest=float(np.max(np.maximum(bounds.maxx-bounds.minx,bounds.maxy-bounds.miny)))
    folder=ROOT/'data/processed/chips'/str(year);folder.mkdir(parents=True,exist_ok=True)
    mosaic=ROOT/'data/processed'/f'naip_{year}_utm14n.tif'
    sources=json.loads((ROOT/'manifests/naip-items.geojson').read_text())['features']
    sources=[s for s in sources if int(s['properties']['datetime'][:4])==year]
    source_frame=gpd.GeoDataFrame.from_features(sources,crs=4326).to_crs(cfg['metric_crs'])
    source_shapes=list(source_frame.geometry)
    source_tree=STRtree(source_shapes)
    features=[];valid_pixels=0;pixel_count=0;worst_roundtrip=0.0
    with rasterio.open(mosaic) as source:
        resolution=source.res[0]
        overlap=required_overlap(resolution,largest,margin,cfg['chip_overlap'])
        if overlap>=size:
            raise ValueError('Largest tank cannot fit this chip size; increase chip_size')
        stride=size-overlap
        rows=starts(source.height,size,stride);cols=starts(source.width,size,stride)
        needs_padding=source.width<size or source.height<size
        for index,(row,col) in enumerate((r,c) for r in rows for c in cols):
            window=Window(col,row,size,size)
            affine=source.window_transform(window)
            left,bottom,right,top=rasterio.windows.bounds(window,source.transform)
            chip_geometry=box(left,bottom,right,top)
            source_ids=[sources[int(i)]['id'] for i in source_tree.query(chip_geometry,predicate='intersects')]
            path=folder/f'{year}_r{row:06d}_c{col:06d}.tif'
            data=source.read(window=window,boundless=needs_padding,fill_value=0)
            mask=np.min(source.read_masks(window=window,boundless=needs_padding),axis=0)
            profile=source.profile.copy()
            profile.update(driver='GTiff',width=size,height=size,transform=affine,count=4,
                           tiled=True,blockxsize=256,blockysize=256,compress='deflate',predictor=2,
                           num_threads=1,photometric='RGB',alpha='UNSPECIFIED',nodata=None)
            # Fingerprint makes reruns safe after changes to mosaic, grid or masking.
            identity=f'RGBNIR-v2:{mosaic.stat().st_size}:{mosaic.stat().st_mtime_ns}:{row}:{col}:{size}'
            existing=False
            if path.exists():
                with rasterio.open(path) as old:
                    existing=(old.tags().get('source_fingerprint')==identity)
            if not existing:
                temporary=path.with_suffix('.partial.tif')
                with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
                    with rasterio.open(temporary,'w',**profile) as dest:
                        dest.write(data);dest.write_mask(mask)
                        dest.colorinterp=(ColorInterp.red,ColorInterp.green,ColorInterp.blue,ColorInterp.undefined)
                        dest.descriptions=('Red','Green','Blue','NIR')
                        dest.update_tags(source_fingerprint=identity,naip_year=year,
                                         source_mosaic=mosaic.name,crs=cfg['metric_crs'],source_item_ids=json.dumps(source_ids))
                temporary.replace(path)
            valid=float(np.mean(mask>0));valid_pixels+=int((mask>0).sum());pixel_count+=mask.size
            roundtrip=np.max(np.abs(np.array((~affine)*(affine*(512.5,512.5)))-np.array([512.5,512.5])))
            worst_roundtrip=max(worst_roundtrip,float(roundtrip))
            features.append({'type':'Feature','geometry':mapping(box(left,bottom,right,top)),
                             'properties':{'chip_id':path.stem,'year':year,'path':path.relative_to(ROOT).as_posix(),
                                           'row_off':row,'col_off':col,'width':size,'height':size,
                                           'affine':list(affine)[:6],'crs':cfg['metric_crs'],
                                           'source_item_ids':json.dumps(source_ids),
                                           'valid_fraction':valid,'sha256':sha256(path)}})
            if index%100==0: print(f'{year}: chips {index+1}/{len(rows)*len(cols)}',flush=True)
        # Site pixel validity uses exact polygon masks in the source, independent of chip overlap.
        site_checks=[]
        chip_boxes=[box(*rasterio.windows.bounds(Window(f['properties']['col_off'],f['properties']['row_off'],size,size),source.transform)) for f in features]
        tree=STRtree(chip_boxes)
        for _,tank in candidates.iterrows():
            buffered=tank.geometry.buffer(margin)
            matches=[int(i) for i in tree.query(buffered) if chip_boxes[int(i)].covers(buffered)]
            site_checks.append({'osm_id':tank.osm_id,'complete_chip_count':len(matches),
                                **candidate_pixel_stats(source,tank.geometry)})
    # GeoPackage preserves the metric CRS; GeoJSON index is RFC 7946 WGS84.
    frame=gpd.GeoDataFrame.from_features(features,crs=cfg['metric_crs'])
    frame['affine']=frame['affine'].apply(json.dumps)
    frame.to_file(ROOT/'manifests'/f'chips-{year}.gpkg',driver='GPKG',layer='chips')
    save_json(ROOT/'manifests'/f'chips-{year}.geojson',json.loads(frame.to_crs(4326).to_json()))
    save_json(ROOT/'manifests'/f'chips-{year}-qa.json',{
        'created_at':now(),'year':year,'chip_count':len(features),'chip_size':size,
        'resolution_m':resolution,'overlap_px':overlap,'stride_px':stride,
        'largest_candidate_span_m':largest,'context_margin_m':margin,
        'max_affine_roundtrip_error_px':worst_roundtrip,
        'chip_pixel_valid_fraction_with_overlap':valid_pixels/pixel_count,
        'candidate_checks':site_checks,
        'all_candidates_have_complete_chip':all(c['complete_chip_count']>0 for c in site_checks),
        'all_candidate_pixels_valid':all(c['valid_fraction']==1 for c in site_checks),
        'note':'Candidate checks use OSM polygons; not proof of all-tank completeness or construction dates.'})
    print(f'Finished {year}: {len(features)} four-band chips, overlap {overlap}px',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--year',type=int,required=True)
    generate(parser.parse_args().year)
