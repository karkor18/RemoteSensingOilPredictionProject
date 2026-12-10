"""Local RGBNIR validation; no downloads, mosaics, chipping, or image rendering."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import logging
from pathlib import Path
import shutil
import struct
import tempfile
import time

import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from .common import ROOT, now, save_json, sha256

RGBNIR=(ColorInterp.red,ColorInterp.green,ColorInterp.blue,ColorInterp.undefined)


def safe_nodata(values):
    return [str(v) if v is not None and not np.isfinite(v) else v for v in values]


def tiff_directories(path):
    """Read structural SHORT tags in classic TIFF/BigTIFF IFDs, including masks/overviews."""
    with Path(path).open('rb') as stream:
        endian={'II':'<','MM':'>'}[stream.read(2).decode('ascii')]
        def unpack(fmt):
            return struct.unpack(endian+fmt,stream.read(struct.calcsize(fmt)))
        version=unpack('H')[0]
        if version==42:
            off_fmt,count_fmt,entry_size,inline='I','H',12,4
        elif version==43:
            if unpack('HH')!=(8,0):raise ValueError('Unsupported BigTIFF header')
            off_fmt,count_fmt,entry_size,inline='Q','Q',20,8
        else:raise ValueError('Not a TIFF')
        pending=[unpack(off_fmt)[0]];seen=set();rows=[]
        while pending:
            offset=pending.pop()
            if not offset:continue
            if offset in seen:raise ValueError('Cyclic TIFF directories')
            seen.add(offset);stream.seek(offset);count=unpack(count_fmt)[0]
            if count>4096 or len(seen)>128:raise ValueError('Unreasonable TIFF directory')
            row={'offset':offset}
            for _ in range(count):
                entry=stream.read(entry_size)
                tag,kind=struct.unpack(endian+'HH',entry[:4])
                n=struct.unpack(endian+off_fmt,entry[4:4+inline])[0]
                value=entry[4+inline:]
                if tag not in {254,258,262,277,338,330}:continue
                fmts={3:'H',4:'I',13:'I',16:'Q',18:'Q'}
                if kind not in fmts or n>128:raise ValueError('Unexpected TIFF structural tag')
                fmt=fmts[kind];size=struct.calcsize(fmt)*n
                if size>inline:
                    pos=stream.tell();stream.seek(struct.unpack(endian+off_fmt,value)[0])
                    value=stream.read(size);stream.seek(pos)
                values=list(struct.unpack(endian+str(n)+fmt,value[:size]))
                row[str(tag)]=values
                if tag==330:pending.extend(values)
            pending.append(unpack(off_fmt)[0]);rows.append(row)
        return rows


def metadata(path):
    with rasterio.open(path,NUM_THREADS='1') as ds:
        return {'path':str(path),'shape':[ds.count,ds.height,ds.width],
                'colorinterp':[c.name for c in ds.colorinterp],'nodata':safe_nodata(ds.nodatavals),
                'mask_flags':[[c.name for c in flags] for flags in ds.mask_flag_enums],
                'directories':tiff_directories(path)}


class Diagnostics(logging.Handler):
    def __init__(self):super().__init__(logging.WARNING);self.messages=[]
    def emit(self,record):self.messages.append(record.getMessage())


def check_chip(path,repair=False,expected=None):
    row={'path':str(path),'errors':[],'repaired':False}
    capture=Diagnostics();logger=logging.getLogger('rasterio');logger.addHandler(capture)
    try:
        with rasterio.open(path,NUM_THREADS='1') as ds:
            data=ds.read();mask=ds.dataset_mask()
            row.update(shape=list(data.shape),colorinterp_before=[c.name for c in ds.colorinterp],
                       nodata=safe_nodata(ds.nodatavals),valid_pixels=int((mask>0).sum()))
            if data.shape!=(4,1024,1024):row['errors'].append('shape')
            if ds.dtypes!=('uint8',)*4:row['errors'].append('dtype')
            if ds.crs!=rasterio.crs.CRS.from_epsg(32614):row['errors'].append('crs')
            if any(v is not None for v in ds.nodatavals):row['errors'].append('unexpected_nodata')
            if not np.isfinite(data).all():row['errors'].append('nonfinite_pixels')
            if not np.isin(mask,[0,255]).all():row['errors'].append('mask_values')
            # NIR must never provide transparency; an independent mask is required.
            independent=all(any(f.name=='per_dataset' for f in flags) for flags in ds.mask_flag_enums)
            if not independent:row['errors'].append('missing_independent_mask')
            if expected:
                affine=expected['affine']
                if isinstance(affine,str):affine=json.loads(affine)
                if not ds.transform.almost_equals(rasterio.Affine(*affine),precision=1e-8):
                    row['errors'].append('affine')
                if abs((mask>0).mean()-expected['valid_fraction'])>1e-9:
                    row['errors'].append('mask_fraction_changed')
            interp=ds.colorinterp
        if repair and interp!=RGBNIR and not row['errors']:
            if interp[:3]!=RGBNIR[:3] or interp[3]!=ColorInterp.alpha:
                row['errors'].append('unexpected_color_layout_refuse_repair')
            else:
                before=hashlib.sha256(data.tobytes()+mask.tobytes()).hexdigest()
                # Header-only update: never call write() or re-encode raster pixels.
                with rasterio.open(path,'r+',NUM_THREADS='1') as ds:ds.colorinterp=RGBNIR
                with rasterio.open(path,NUM_THREADS='1') as ds:
                    after=hashlib.sha256(ds.read().tobytes()+ds.dataset_mask().tobytes()).hexdigest()
                row['pixel_mask_sha256_before']=before;row['pixel_mask_sha256_after']=after
                if before!=after:row['errors'].append('repair_changed_pixels_or_mask')
                row['repaired']=True
        info=metadata(path);row['colorinterp']=info['colorinterp'];row['directories']=info['directories']
        if info['colorinterp'][:3]!=['red','green','blue'] or info['colorinterp'][3] not in ['undefined','gray']:
            row['errors'].append('nir_colorinterp')
        for directory in info['directories']:
            samples=directory.get('277',[1])[0];photo=directory.get('262',[1])[0]
            extra=directory.get('338',[])
            if samples==4 and (photo!=2 or extra!=[0]):row['errors'].append('invalid_extrasamples')
            if any(v in [1,2] for v in extra):row['errors'].append('alpha_extrasample')
        row['sha256']=sha256(path)
    except Exception as exc:row['errors'].append(f'{type(exc).__name__}: {exc}')
    finally:logger.removeHandler(capture)
    row['diagnostics']=capture.messages
    if capture.messages:row['errors'].append('gdal_diagnostic')
    row['passed']=not row['errors']
    return row


def indexed_chips():
    docs={year:json.loads((ROOT/'manifests'/f'chips-{year}.geojson').read_text()) for year in [2023,2025]}
    entries=[f['properties'] for doc in docs.values() for f in doc['features']]
    return docs,entries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--repair-nir-tags',action='store_true')
    parser.add_argument('--smoke',action='store_true',help='Check/repair temporary copies of 3 chips; originals untouched')
    parser.add_argument('--metadata-only',action='store_true',help='Headers only: cached sources, both mosaics, three chips')
    args=parser.parse_args();started=time.perf_counter()
    if args.limit is not None and args.limit<1:parser.error('--limit must be positive')
    docs,entries=indexed_chips();expected=len(entries)
    if args.metadata_only:
        paths=list((ROOT/'data/raw/naip').glob('*/*.tif'))
        paths += [ROOT/'data/processed'/f'naip_{y}_utm14n.tif' for y in docs]
        paths += [ROOT/docs[2023]['features'][i]['properties']['path'] for i in [0,len(docs[2023]['features'])//2]]
        paths += [ROOT/docs[2025]['features'][0]['properties']['path']]
        report={'checked_at':now(),'scope':'headers_only','files':[metadata(p) for p in paths]}
        save_json(ROOT/'manifests/tiff-metadata-audit.json',report)
        print(json.dumps({'files':[{'path':r['path'],'colorinterp':r['colorinterp'],
            'main_extrasamples':r['directories'][0].get('338',[])} for r in report['files']]},indent=2))
        return
    if args.smoke:
        # Include both years and an interior chip, rather than only AOI corners.
        chosen=[docs[2023]['features'][0]['properties'],docs[2023]['features'][len(docs[2023]['features'])//2]['properties'],docs[2025]['features'][0]['properties']]
    else:chosen=entries[:args.limit] if args.limit else entries
    rows=[]
    with tempfile.TemporaryDirectory(prefix='cushing-integrity-') as temporary:
        for props in chosen:
            path=ROOT/props['path']
            if args.smoke:
                copy=Path(temporary)/path.name;shutil.copy2(path,copy);path=copy
            row=check_chip(path,args.repair_nir_tags,props)
            row['path']=props['path'];rows.append(row)
    full=not args.smoke and args.limit is None
    listed={p['path'] for p in entries}
    actual={p.relative_to(ROOT).as_posix() for p in (ROOT/'data/processed/chips').glob('*/*.tif')}
    inventory_ok=expected==3048 and len(listed)==expected and actual==listed
    # Repairs change file hashes. Refresh both indexes even if another chip fails,
    # so repaired artifacts never retain stale provenance. Reruns are idempotent.
    if args.repair_nir_tags and not args.smoke:
        hashes={r['path']:r['sha256'] for r in rows if r.get('sha256')}
        import geopandas as gpd
        for year,doc in docs.items():
            for feature in doc['features']:
                props=feature['properties']
                if props['path'] in hashes:props['sha256']=hashes[props['path']]
            save_json(ROOT/'manifests'/f'chips-{year}.geojson',doc)
            gpkg=ROOT/'manifests'/f'chips-{year}.gpkg'
            frame=gpd.read_file(gpkg,layer='chips')
            frame['sha256']=[hashes.get(p,h) for p,h in zip(frame['path'],frame['sha256'])]
            frame.to_file(gpkg,layer='chips',driver='GPKG')
    summary={'checked_at':now(),'scope':'all_chips' if full else 'smoke_or_subset',
        'expected_chip_count':expected,'checked_count':len(rows),'inventory_matches':inventory_ok,
        'passed':all(r['passed'] for r in rows) and inventory_ok,
        'full_integrity_passed':full and all(r['passed'] for r in rows) and inventory_ok,
        'repaired_count':sum(r['repaired'] for r in rows),'failed_count':sum(not r['passed'] for r in rows),
        'elapsed_seconds':round(time.perf_counter()-started,3),
        'colorinterp_counts':dict(Counter(','.join(r.get('colorinterp',[])) for r in rows)),
        'note':'Zero is valid data. Empty AOI-edge chips are counted, not treated as corruption. Every pixel and internal mask is decoded; this does not establish scene completeness.',
        'empty_chip_count':sum(r.get('valid_pixels')==0 for r in rows),
        'index_sha256':{str(y):sha256(ROOT/'manifests'/f'chips-{y}.geojson') for y in docs},'chips':rows}
    output=ROOT/'manifests'/('raster-integrity-review.json' if full else 'raster-integrity-smoke.json')
    save_json(output,summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='chips'},indent=2))
    if not summary['passed']:raise SystemExit(1)


if __name__=='__main__':main()
