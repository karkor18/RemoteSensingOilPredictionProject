"""Compute the M1 gate from actual artifacts; never turn missing checks into passes."""
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from .common import ROOT,config,now,save_json,sha256


def main():
    def read(name):return json.loads((ROOT/'manifests'/name).read_text())
    cfg=config();checks={};notes=[]
    smoke=read('environment-smoke.json')
    checks['windows_environment']=smoke.get('passed') is True and all(smoke['readers'].values())
    checks['large_artifacts_ignored']=read('gitignore-check.json')['passed'] is True
    discovery=read('naip-discovery.json');years=discovery['selected_years']
    checks['two_acquisition_years']=len(set(years))>=2
    summaries=[];mosaic_hashes={}
    for year in years:
        mosaic=read(f'naip-{year}-mosaic.json');chips=read(f'chips-{year}-qa.json')
        mosaic_hashes[str(year)]=mosaic['sha256']
        checks[f'{year}_four_band_metric_mosaic']=mosaic['count']==4 and mosaic['crs']=='EPSG:32614'
        checks[f'{year}_candidate_pixels_valid']=chips['all_candidate_pixels_valid']
        checks[f'{year}_complete_tank_chips']=chips['all_candidates_have_complete_chip']
        checks[f'{year}_roundtrip']=chips['max_affine_roundtrip_error_px']<=.5
        index=read(f'chips-{year}.geojson')['features']
        pixels_equal=[];masks_equal=[]
        with rasterio.open(ROOT/mosaic['path']) as source:
            for i in np.linspace(0,len(index)-1,5,dtype=int):
                props=index[int(i)]['properties']
                window=Window(props['col_off'],props['row_off'],props['width'],props['height'])
                with rasterio.open(ROOT/props['path']) as chip:
                    pixels_equal.append(np.array_equal(chip.read(),source.read(window=window,boundless=True,fill_value=0)))
                    masks_equal.append(np.array_equal(chip.dataset_mask(),source.read_masks(window=window,boundless=True).min(axis=0)))
                    assert chip.transform.almost_equals(source.window_transform(window))
        checks[f'{year}_sample_chip_pixels_and_masks']=all(pixels_equal+masks_equal)
        summaries.append({k:chips[k] for k in ['year','chip_count','resolution_m','overlap_px','stride_px','max_affine_roundtrip_error_px']})
    pilot=read('lidar-pilot.json')
    checks['ten_anonymous_ept_reads']=pilot['complete'] and len(pilot['tanks'])==cfg['lidar_pilot_count']
    checks['pilot_ground_and_rim_support']=all(p['ground_count']>=30 and p['rim_ring_count']>=24
            and p['ground_sectors']>=6 and p['rim_sectors']>=8 for p in pilot['tanks'])
    vertical=read('ept/vertical-reference.json')
    checks['vertical_units_traced']=len(vertical['source_checks'])==3 and max(c['ftUS_to_m_max_error'] for c in vertical['source_checks'])<1e-6
    checks['ept_covers_mapped_candidates']=any(x['project']==cfg['lidar_project']
        and x['candidate_footprints_covered']==x['candidate_count'] for x in read('ept-coverage.json'))
    checks['source_dates_recorded']=all('acquisition_utc_from_gps' in p for p in pilot['tanks'])
    eia=read('eia-benchmark.json')
    checks['eia_source_verified']=eia['net_available_shell_capacity_bbl']==97742000 and eia['working_capacity_bbl']==78410000
    review_path=ROOT/'manifests/pilot-visual-review.json'
    review=json.loads(review_path.read_text()) if review_path.exists() else {}
    reviewed=review.get('reviewed_tanks',[])
    checks['pilot_visual_review_recorded']=(len(reviewed)==cfg['lidar_pilot_count'] and
        {row.get('osm_id') for row in reviewed}=={row['osm_id'] for row in pilot['tanks']})
    checks['visual_review_matches_sources']=(review.get('source_mosaic_sha256')==mosaic_hashes and
        review.get('pilot_extract_sha256')=={row['osm_id']:row['sha256'] for row in pilot['tanks']})
    reviewed_types={row.get('observed_roof_type') for row in review.get('reviewed_tanks',[])}
    checks['pilot_spans_roof_structures']={'external_floating_roof','fixed_or_domed_roof'}.issubset(reviewed_types)
    integrity_path=ROOT/'manifests/raster-integrity-review.json'
    integrity=json.loads(integrity_path.read_text()) if integrity_path.exists() else {}
    checks['raster_diagnostics_resolved']=(integrity.get('full_integrity_passed') is True and
        integrity.get('checked_count')==integrity.get('expected_chip_count')==3048 and
        integrity.get('index_sha256')=={str(y):sha256(ROOT/'manifests'/f'chips-{y}.geojson') for y in years})
    notes.extend([
        'OSM footprint tests cover mapped candidates, not a guarantee that every crude tank is mapped.',
        'Pilot heights are feasibility diagnostics. Ring contamination, pad offsets, circle fitting and uncertainty remain M4 work.',
        'The AOI and imagery/pilot review are submitted to the user at this gate; M2 has not started.',
        '2022 LiDAR cannot establish heights for structures constructed later; future per-tank acquisition matching remains mandatory.'
    ])
    if not checks['raster_diagnostics_resolved']:
        notes.append('Writer diagnosis and three-chip repair smoke test are complete. The user must run the full chip tag repair and integrity scan before M1 approval.')
    result={'checked_at':now(),'automated_checks_pass':all(checks.values()),
            'status':'READY_FOR_USER_REVIEW' if all(checks.values()) else 'NO_GO',
            'checks':checks,'failed_checks':[k for k,v in checks.items() if not v],
            'aoi_bbox_wgs84':cfg['aoi_bbox'],'imagery':summaries,'limitations':notes}
    save_json(ROOT/'manifests/milestone1-gate.json',result)
    print(json.dumps(result,indent=2))
    if not result['automated_checks_pass']:
        raise SystemExit(1)


if __name__=='__main__':main()
