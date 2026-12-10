"""Anonymous, paginated metadata discovery. No imagery or point-cloud bulk reads."""
from __future__ import annotations

import argparse
import json
from collections import Counter

import geopandas as gpd
from pyproj import Transformer
from shapely.geometry import box, shape, mapping, Polygon, LineString, Point
from shapely.ops import transform, unary_union, polygonize

from .common import ROOT, config, fetch_json, now, save_json, session


def stac_items(collection, bounds, interval=None):
    cfg = config()
    url = cfg['stac_url'] + '/search'
    params = {'collections': collection, 'bbox': ','.join(map(str, bounds)), 'limit': 100}
    if interval:
        params['datetime'] = interval
    seen = set()
    items = {}
    while url:
        key = (url, json.dumps(params, sort_keys=True))
        if key in seen:
            raise RuntimeError('Repeated STAC pagination link')
        seen.add(key)
        page = fetch_json(url, params=params)
        for item in page['features']:
            items[item['id']] = item
        links = [link for link in page.get('links', []) if link['rel'] == 'next']
        url = links[0]['href'] if links else None
        params = None
        if links and links[0].get('method', 'GET') != 'GET':
            raise RuntimeError('Unexpected POST pagination; refusing incomplete discovery')
    return list(items.values())


def year_coverage(items, bounds, crs='EPSG:32614'):
    project = Transformer.from_crs(4326, crs, always_xy=True).transform
    aoi = transform(project, box(*bounds))
    results = []
    years = sorted({int(i['properties']['datetime'][:4]) for i in items}, reverse=True)
    for year in years:
        group = [i for i in items if int(i['properties']['datetime'][:4]) == year]
        union = unary_union([transform(project, shape(i['geometry'])) for i in group])
        gap = aoi.difference(union)
        results.append({'year': year, 'item_count': len(group),
                        'footprint_coverage_fraction': 1 - gap.area / aoi.area,
                        'uncovered_area_m2': gap.area,
                        'complete_footprint_coverage': gap.area < 1.0,
                        'dates': sorted({i['properties']['datetime'] for i in group}),
                        'gsd_m': sorted({i['properties'].get('gsd') for i in group
                                         if i['properties'].get('gsd') is not None})})
    return results


def naip():
    cfg = config()
    bounds = cfg['aoi_bbox'] or cfg['discovery_bbox']
    collection = fetch_json(cfg['stac_url'] + '/collections/naip')
    # Partition by calendar year to avoid slow whole-collection pagination.
    start, end = collection['extent']['temporal']['interval'][0]
    last_year = min(int((end or now())[:4]), int(now()[:4]))
    items, attempted, complete = [], [], 0
    for year in range(last_year, int(start[:4]) - 1, -1):
        print(f'Querying NAIP {year}', flush=True)
        group = stac_items('naip', bounds, f'{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z')
        attempted.append(year)
        items.extend(group)
        save_json(ROOT / f'manifests/naip-search-{year}.geojson',
                  {'type': 'FeatureCollection', 'features': group})
        if group and year_coverage(group, bounds, cfg['metric_crs'])[0]['complete_footprint_coverage']:
            complete += 1
        if complete >= cfg['years_to_process']:
            break
    if not items:
        raise RuntimeError('No NAIP items returned')
    save_json(ROOT / 'manifests/naip-items.geojson', {'type': 'FeatureCollection', 'features': items})
    save_json(ROOT / 'manifests/naip-collection.json', collection)
    coverage = year_coverage(items, bounds, cfg['metric_crs'])
    selected = [row['year'] for row in coverage if row['complete_footprint_coverage']][:cfg['years_to_process']]
    report = {'queried_at': now(), 'bbox': bounds, 'collection_extent': collection['extent'],
              'years_queried': attempted,
              'years': coverage, 'selected_years': selected,
              'selection_basis': 'Newest two years with complete STAC footprints; pixel validity still requires raster checks.'}
    save_json(ROOT / 'manifests/naip-discovery.json', report)
    print(json.dumps(report, indent=2), flush=True)


def osm():
    cfg = config()
    west, south, east, north = cfg['discovery_bbox']
    query = f'[out:json][timeout:90];nwr["man_made"="storage_tank"]({south},{west},{north},{east});out meta geom;'
    errors = []
    for url in cfg['overpass_urls']:
        try:
            with session() as client:
                response = client.post(url, data={'data': query}, timeout=120)
                response.raise_for_status()
                raw = response.json()
            if 'remark' in raw:
                raise RuntimeError(raw['remark'])
            break
        except Exception as exc:
            errors.append(f'{url}: {type(exc).__name__}: {exc}')
    else:
        raise RuntimeError('\n'.join(errors))
    save_json(ROOT / 'data/raw/osm/storage-tanks.json', raw)
    features, unresolved = [], []
    for element in raw['elements']:
        geom = None
        if element['type'] == 'way' and element.get('geometry'):
            coords = [(p['lon'], p['lat']) for p in element['geometry']]
            if len(coords) >= 4 and coords[0] == coords[-1]:
                geom = Polygon(coords)
        elif element['type'] == 'relation':
            rings = {}
            for role in ('outer', 'inner'):
                lines = [LineString([(p['lon'], p['lat']) for p in m['geometry']])
                         for m in element.get('members', []) if m.get('role', 'outer') == role
                         and len(m.get('geometry', [])) >= 2]
                rings[role] = unary_union(list(polygonize(lines)))
            geom = rings['outer'].difference(rings['inner'])
        elif element['type'] == 'node':
            geom = Point(element['lon'], element['lat'])
        if geom is None or geom.is_empty or not geom.is_valid:
            unresolved.append({'type': element['type'], 'id': element['id']})
            continue
        features.append({'type': 'Feature', 'geometry': mapping(geom),
                         'properties': {'osm_id': f"{element['type']}/{element['id']}",
                                        'osm_timestamp': element.get('timestamp'),
                                        'tags': element.get('tags', {})}})
    save_json(ROOT / 'manifests/osm-tanks.geojson', {'type': 'FeatureCollection', 'features': features})
    report = {'queried_at': now(), 'endpoint': url, 'query': query, 'bbox': cfg['discovery_bbox'],
              'element_count': len(raw['elements']), 'geometry_count': len(features),
              'unresolved': unresolved, 'osm_base_timestamp': raw.get('osm3s', {}).get('timestamp_osm_base'),
              'attribution': '© OpenStreetMap contributors; ODbL 1.0',
              'warning': 'Independent mapped candidates, not complete truth or product/roof labels.'}
    save_json(ROOT / 'manifests/osm-discovery.json', report)
    print(json.dumps(report, indent=2), flush=True)


def ept():
    cfg = config()
    bounds = cfg['aoi_bbox'] or cfg['discovery_bbox']
    raw = fetch_json(cfg['ept_boundaries_url'])
    save_json(ROOT / 'data/raw/lidar/ept-resources.geojson', raw)
    features = [f for f in raw['features'] if f.get('geometry') and shape(f['geometry']).intersects(box(*bounds))]
    save_json(ROOT / 'manifests/ept-projects.geojson', {'type': 'FeatureCollection', 'features': features})
    report = {'queried_at': now(), 'source': cfg['ept_boundaries_url'], 'bbox': bounds,
              'total_projects': len(raw['features']), 'intersecting_projects': len(features),
              'properties': [f['properties'] for f in features]}
    save_json(ROOT / 'manifests/ept-discovery.json', report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', choices=['naip', 'osm', 'ept', 'all'])
    args = parser.parse_args()
    for name, function in [('osm', osm), ('naip', naip), ('ept', ept)]:
        if args.source in (name, 'all'):
            function()


if __name__ == '__main__':
    main()
