"""Reproduce JUST v1 initial-angle radial cuts. No independent 12 arcsec isolation test."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CAT = ROOT.parent / 'selection of star'
sys.path.insert(0,str(ROOT / 'code'))
from rotation import camera_xyz,sky_basis,POSITION_ANGLES_DEG

def chord(arcsec):
    return 2*np.sin(np.deg2rad(arcsec/3600)/2)

def build_tree():
    with fits.open(CAT/'gaia3_gstar_14gmag19_skycut.fits',memmap=True) as h:
        rec=h[1].data
        assert len(rec)==43973844
        xyz=np.empty((len(rec),3))
        for start in range(0,len(rec),250000):
            a=rec[start:start+250000]
            mag=a['phot_g_mean_mag']
            assert np.all((mag>=14)&(mag<=19)), (np.min(mag),np.max(mag))
            xyz[start:start+len(a)]=sky_basis(a['ra'],a['dec'])[0]
    return cKDTree(xyz,leafsize=32,balanced_tree=False,compact_nodes=False)

def main():
    tree=build_tree()
    print('Guide index ready',flush=True)
    parts=sorted((ROOT/'results/full_spherical_v2/parts').glob('centers_*.csv'))
    cols=['center_index','source_id','ra_deg','dec_deg']+['initial_count_'+x for x in 'ABCD']
    f=pd.concat((pd.read_csv(p,usecols=cols) for p in parts),ignore_index=True)
    assert np.array_equal(f.center_index.to_numpy(),np.arange(1227509))
    f['min_old']=f[cols[4:]].min(axis=1)
    f=f.loc[f.min_old>0].reset_index(drop=True)
    assert len(f)==1168883
    # Only the closest three neighbours are needed for 1+1 or 1+2.
    counts=np.zeros((len(f),4,2),dtype='uint8')
    for j,pa in enumerate(POSITION_ANGLES_DEG):
        for start in range(0,len(f),50000):
            a=f.iloc[start:start+50000]
            q=camera_xyz(*sky_basis(a.ra_deg.to_numpy(),a.dec_deg.to_numpy()),pa)
            d,_=tree.query(q,k=3,distance_upper_bound=chord(120),workers=3)
            for k,lim in enumerate((100,120)):
                counts[start:start+len(a),j,k]=(d<chord(lim)).sum(axis=1)
        print('Camera',j,flush=True)
    n100=counts[:,:,0].min(axis=1)
    n120=counts[:,:,1].min(axis=1)
    assert (n100<=n120).all()
    missing=n100==0
    result=[]
    for backups in (1,2):
        fail_backup=(~missing)&(n120<1+backups)
        fail=missing|fail_backup
        assert np.all(fail[f.min_old<=backups])
        result.append(dict(backups=backups,initially_nonempty=len(f),old_count_too_low=int((f.min_old<=backups).sum()),no_primary=int(missing.sum()),not_enough_backups_with_primary=int(fail_backup.sum()),fail=int(fail.sum()),fail_percent=100*fail.mean(),pass_radial=int((~fail).sum())))
        f['fail_1plus'+str(backups)]=fail.astype('uint8')
    for j,name in enumerate('ABCD'):
        for k,lim in enumerate((100,120)):
            f[name+str(lim)+'_capped3']=counts[:,j,k]
    pd.DataFrame(result).to_csv(OUT/'summary.csv',index=False)
    print(result,flush=True)
    f.loc[f.fail_1plus2==1].to_csv(OUT/'failed_at_zero_deg.csv',index=False)
if __name__=='__main__':
    main()

