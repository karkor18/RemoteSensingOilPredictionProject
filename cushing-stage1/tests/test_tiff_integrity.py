import numpy as np
import rasterio
from rasterio.transform import from_origin
from cushing.stage1.tiff_integrity import check_chip


def test_detects_alpha_and_repairs_only_metadata(tmp_path):
    path=tmp_path/'chip.tif'
    data=np.broadcast_to(np.arange(1024,dtype='uint16')%256,(4,1024,1024)).astype('uint8').copy()
    data[3]=73
    mask=np.full((1024,1024),255,dtype='uint8');mask[:8]=0
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(path,'w',driver='GTiff',width=1024,height=1024,count=4,
                           dtype='uint8',crs=32614,transform=from_origin(700000,3980000,.3,.3),
                           photometric='RGB',alpha='YES',compress='deflate',NUM_THREADS='1') as ds:
            ds.write(data);ds.write_mask(mask)
    invalid=check_chip(path)
    assert not invalid['passed'] and 'alpha_extrasample' in invalid['errors']
    fixed=check_chip(path,repair=True)
    assert fixed['passed'] and fixed['repaired']
    assert fixed['pixel_mask_sha256_before']==fixed['pixel_mask_sha256_after']
    with rasterio.open(path) as ds:
        assert np.array_equal(ds.read(),data)
        assert np.array_equal(ds.dataset_mask(),mask)
    assert check_chip(path,repair=True)['repaired'] is False


def test_unreadable_tiff_fails_without_mutation(tmp_path):
    path=tmp_path/'broken.tif';path.write_bytes(b'broken TIFF')
    result=check_chip(path,repair=True)
    assert not result['passed'] and not result['repaired']
    assert path.read_bytes()==b'broken TIFF'
