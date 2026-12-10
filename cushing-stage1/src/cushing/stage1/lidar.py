"""M1 feasibility pilot only. Preserve source Z; do not publish shell heights."""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pdal
from pyproj import Transformer
from shapely.geometry import box, shape, mapping

from .common import ROOT, config, now, save_json, sha256


def select_pilot(gdf, count=10):
    """Deterministic spatially spread sample, with large and small tanks."""
    candidates = gdf[(gdf.geometry.area > 300) & (gdf.geom_type == 'Polygon')].copy()
    candidates = candidates.sort_values('osm_id').reset_index(drop=True)
    centers = np.array([[p.x,p.y] for p in candidates.geometry.centroid])
    chosen = [int(np.argmax(candidates.area.to_numpy())), int(np.argmin(candidates.area.to_numpy()))]
    while len(chosen) < min(count,len(candidates)):
        d = np.min(np.linalg.norm(centers[:,None,:]-centers[chosen][None,:,:],axis=2),axis=1)
        d[chosen] = -1
        chosen.append(int(np.argmax(d)))
    return candidates.iloc[chosen].copy()


def pilot():
    cfg=config()
    osm=json.loads((ROOT/'manifests/osm-tanks.geojson').read_text())
    gdf=gpd.GeoDataFrame.from_features(osm,crs=4326)
    gdf=gdf[gdf.geometry.intersects(box(*cfg['aoi_bbox']))].to_crs(cfg['metric_crs'])
    projects=json.loads((ROOT/'manifests/ept-projects.geojson').read_text())['features']
    coverage=[]
    for project in projects:
        covered=gdf.to_crs(4326).geometry.map(lambda g:shape(project['geometry']).covers(g))
        coverage.append({'project':project['properties']['name'],
                         'candidate_footprints_covered':int(covered.sum()),'candidate_count':len(gdf)})
    save_json(ROOT/'manifests/ept-coverage.json',coverage)
    # Preferred project has complete recent coverage; verify instead of silently fallback.
    preferred=next(p for p in projects if p['properties']['name']==cfg['lidar_project'])
    chosen=select_pilot(gdf,cfg['lidar_pilot_count'])
    save_json(ROOT/'manifests/lidar-pilot-tanks.geojson',json.loads(chosen.to_crs(4326).to_json()))
    ept=json.loads((ROOT/'manifests/ept'/f'{cfg["lidar_project"]}.json').read_text())
    transform=Transformer.from_crs(cfg['metric_crs'],ept['srs']['wkt'],always_xy=True)
    folder=ROOT/'data/interim/lidar/pilot';folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for _,tank in chosen.iterrows():
        name=tank.osm_id.replace('/','_')
        bounds=transform.transform_bounds(*tank.geometry.buffer(15).bounds,densify_pts=21)
        query=f'([{bounds[0]},{bounds[2]}],[{bounds[1]},{bounds[3]}])'
        spec=[{'type':'readers.ept','filename':preferred['properties']['url'],'bounds':query,'threads':2},
              {'type':'filters.reprojection','out_srs':cfg['metric_crs']}]
        output=folder/(name+'.npz')
        if not output.exists():
            print(f'Bounded EPT read: {tank.osm_id}',flush=True)
            pipeline=pdal.Pipeline(json.dumps(spec));pipeline.execute()
            if not pipeline.arrays:
                raise RuntimeError(f'No EPT array for {name}')
            points=pipeline.arrays[0]
            np.savez_compressed(output,points=points)
            save_json(folder/(name+'.pdal.json'),spec)
            save_json(folder/(name+'.metadata.json'),pipeline.metadata)
        else:
            points=np.load(output)['points']
        c=tank.geometry.centroid;r=np.sqrt(tank.geometry.area/np.pi)
        dist=np.hypot(points['X']-c.x,points['Y']-c.y)
        angle=(np.arctan2(points['Y']-c.y,points['X']-c.x)+np.pi)%(2*np.pi)
        sectors=(angle/(2*np.pi)*12).astype(int)
        keep=~np.isin(points['Classification'],[7,18])
        if 'Withheld' in points.dtype.names:
            keep &= points['Withheld']==0
        if 'ClassFlags' in points.dtype.names:
            keep &= (points['ClassFlags'] & 4)==0
        ground=keep & (points['Classification']==2)&(dist>=r+3)&(dist<=r+10)
        rim=keep & (abs(dist-r)<=1)
        z=points['Z']
        row={'osm_id':tank.osm_id,'project':preferred['properties']['name'],
             'point_count':len(points),'radius_from_osm_m':float(r),
             'ground_count':int(ground.sum()),'rim_ring_count':int(rim.sum()),
             'ground_sectors':len(np.unique(sectors[ground])),'rim_sectors':len(np.unique(sectors[rim])),
             'ground_z_raw_p50':float(np.median(z[ground])) if ground.any() else None,
             'rim_z_raw_p95':float(np.percentile(z[rim],95)) if rim.any() else None,
             'z_raw_range':[float(z.min()),float(z.max())] if len(z) else None,
             'class_counts':{str(int(v)):int(n) for v,n in zip(*np.unique(points['Classification'],return_counts=True))},
             'gps_time_range':[float(points['GpsTime'].min()),float(points['GpsTime'].max())] if len(points) else None,
             'path':output.relative_to(ROOT).as_posix(),'sha256':sha256(output),
             'measurement_status':'feasibility_only_vertical_units_and_roof_review_pending'}
        rows.append(row)
        save_json(ROOT/'manifests/lidar-pilot.json',{'checked_at':now(),'tanks':rows,'complete':len(rows)==len(chosen)})
        print(json.dumps(row),flush=True)


if __name__=='__main__':
    pilot()
