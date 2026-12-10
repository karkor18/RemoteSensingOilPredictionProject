import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box, mapping

from cushing.stage1.chips import starts, required_overlap, candidate_pixel_stats
from cushing.stage1.discover import year_coverage
from cushing.stage1.imagery import aligned_bounds
from cushing.stage1.download import validate_range


def test_download_rejects_ignored_or_incomplete_ranges():
    validate_range(206,'bytes 8-15/32',8,15,32,8)
    with pytest.raises(ValueError):validate_range(200,None,8,15,32,32)
    with pytest.raises(ValueError):validate_range(206,'bytes 8-15/32',8,15,32,7)
    with pytest.raises(ValueError):validate_range(206,'bytes 0-7/32',8,15,32,8)


def test_download_resumes_committed_prefix_and_discards_uncommitted_tail(tmp_path,monkeypatch):
    import json
    from cushing.stage1 import download
    payload=b'0123456789abcdefghijklmn'
    target=tmp_path/'asset.tif';url='https://example.test/asset.tif'
    target.with_suffix('.download.part').write_bytes(payload[:8]+b'interrupted-tail')
    target.with_suffix('.download.json').write_text(json.dumps({'source_href':url,'etag':'v1',
        'total_bytes':len(payload),'committed_bytes':8,'complete':False}))
    class Response:
        def __init__(self,headers,content=b'',status=200):self.headers=headers;self.content=content;self.status_code=status
        def raise_for_status(self):pass
    class Client:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def head(self,*args,**kwargs):return Response({'Content-Length':str(len(payload)),'ETag':'v1'})
    calls=[]
    def get(url,headers,timeout):
        start,end=map(int,headers['Range'][6:].split('-'));calls.append((start,end))
        assert headers['If-Match']=='v1'
        return Response({'Content-Range':f'bytes {start}-{end}/{len(payload)}'},payload[start:end+1],206)
    monkeypatch.setattr(download,'session',Client)
    monkeypatch.setattr(download.planetary_computer,'sign',lambda url:url)
    monkeypatch.setattr(download.requests,'get',get)
    monkeypatch.setattr(download,'CHUNK_BYTES',4)
    assert download.download_asset(url,target)==target
    assert target.read_bytes()==payload and min(start for start,end in calls)==8
    assert json.loads(target.with_suffix('.download.json').read_text())['complete']


def feature(year,bounds):
    return {'properties':{'datetime':f'{year}-05-01T00:00:00Z','gsd':.6},'geometry':mapping(box(*bounds))}


def test_years_are_not_combined_to_fill_coverage_gaps():
    bounds=[-96.8,35.9,-96.7,36.0]
    items=[feature(2025,[-96.8,35.9,-96.75,36]),feature(2023,bounds)]
    result=year_coverage(items,bounds)
    assert result[0]['year']==2025 and not result[0]['complete_footprint_coverage']
    assert result[1]['year']==2023 and result[1]['complete_footprint_coverage']


@pytest.mark.parametrize('length',[10,1024,1025,2048,22219])
def test_tile_grid_covers_edges_and_has_no_gaps(length):
    offsets=starts(length,1024,656)
    assert offsets[0]==0 and offsets[-1]+1024>=length
    assert all(b-a<=656 for a,b in zip(offsets,offsets[1:]))


def test_native_resolution_changes_required_overlap():
    assert required_overlap(.6,85,10)==256
    assert required_overlap(.3,85,10)==352
    # Every 105 m bounding interval fits in a chip for arbitrary grid positions.
    for res in [.3,.6]:
        overlap=required_overlap(res,85,10)
        offsets=starts(5000,1024,1024-overlap)
        width=105/res
        for left in np.linspace(0,5000-width,1000):
            assert any(start<=left and left+width<=start+1024 for start in offsets)


def test_alignment_does_not_shrink_aoi():
    source=(701000.11,3977000.21,707000.07,3989000.1)
    result=aligned_bounds(source,.3)
    assert result[0]<=source[0] and result[1]<=source[1]
    assert result[2]>=source[2]-1e-8 and result[3]>=source[3]-1e-8
    assert np.allclose(np.array(result)/.3,np.round(np.array(result)/.3))


def test_metric_affine_roundtrip_preserves_pixel_centers():
    transform=from_origin(701000.1,3989000.1,.3,.3)
    for pixel in [(0.5,0.5),(1023.5,1023.5),(20000.5,40000.5)]:
        assert np.allclose((~transform)*(transform*pixel),pixel,atol=1e-6,rtol=0)


def test_coverage_audit_detects_invalid_pixels_at_fractional_polygon_edge():
    from rasterio.io import MemoryFile
    with MemoryFile() as mem:
        with mem.open(driver='GTiff',width=20,height=20,count=4,dtype='uint8',
                      transform=from_origin(0,20,1,1),crs=32614) as ds:
            ds.write(np.ones((4,20,20),dtype='uint8'))
            mask=np.full((20,20),255,dtype='uint8');mask[:,14]=0;ds.write_mask(mask)
        with mem.open() as ds:
            stats=candidate_pixel_stats(ds,box(10.8,5,15,10))
    assert stats['valid_fraction']<1
    assert stats['valid_footprint_pixels']<stats['footprint_pixels']


def test_gdal_alpha_masks_preserve_valid_zero_pixels(tmp_path):
    from osgeo import gdal,osr
    crs=osr.SpatialReference();crs.ImportFromEPSG(32614)
    source=gdal.GetDriverByName('MEM').Create('',8,8,4,gdal.GDT_Byte)
    source.SetGeoTransform((700000,1,0,3980000,0,-1));source.SetProjection(crs.ExportToWkt())
    for band in range(1,5):
        values=np.zeros((8,8),dtype='uint8');values[3,3]=20+band
        source.GetRasterBand(band).WriteArray(values)
    warped=gdal.Warp('',source,format='MEM',dstSRS='EPSG:32614',
                     outputBounds=(699999,3979991,700009,3980001),xRes=1,yRes=1,dstAlpha=True)
    crop=tmp_path/'crop.tif'
    gdal.Translate(str(crop),warped,bandList=[1,2,3,4],maskBand=5)
    vrt=gdal.BuildVRT('',[str(crop)],addAlpha=True)
    output=gdal.Translate('',vrt,format='MEM',bandList=[1,2,3,4],maskBand=5)
    assert output.RasterCount==4
    assert output.GetRasterBand(1).ReadAsArray()[2,2]==0
    assert output.GetRasterBand(1).GetMaskBand().ReadAsArray()[2,2]==255
    assert output.GetRasterBand(1).GetMaskBand().ReadAsArray()[0,0]==0
