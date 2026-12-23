"""Single-field demonstration, not a complete selection or a continuous optimum."""
from pathlib import Path
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy import units as u
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
cat=out.parents[2]/'selection of star'
f=pd.read_csv(out/'failed_at_zero_deg.csv',nrows=10)
row=f.loc[f.fail_1plus1==1].iloc[0]
center=SkyCoord(row.ra_deg*u.deg,row.dec_deg*u.deg)
offset=317.5/.128*u.arcsec
with fits.open(cat/'gaia3_gstar_14gmag19_skycut.fits',memmap=True) as h:
    # A 1 degree box includes the entire camera track for this equatorial example.
    assert abs(row.dec_deg)<1
    rec=h[1].data
    stars=[]
    for i in range(0,len(rec),500000):
        s=rec[i:i+500000]
        take=(abs(s['ra']-row.ra_deg)<1)&(abs(s['dec']-row.dec_deg)<1)
        stars.extend(zip(s['ra'][take],s['dec'][take],s['phot_g_mean_mag'][take],s['source_id'][take]))
stars.sort(key=lambda s:(s[2],s[3]))
ra,dec,mag,sid=map(np.array,zip(*stars))
g=SkyCoord(ra*u.deg,dec*u.deg)
r=center.separation(g).arcsec
choose=abs(r-offset.value)<141
g,mag,sid=g[choose],mag[choose],sid[choose]
theta=np.arange(-4489,4490)*.01
angles=theta[:,None]+np.arange(4)*90
c=center.directional_offset_by(angles*u.deg,offset)
d=c[:,:,None].separation(g).arcsec
z=len(theta)//2
for rad,suffix in [(140.625,None),(100,100),(120,120)]:
    v=(d[z]<rad).sum(1)
    fields=['initial_count_'+k if suffix is None else k+str(suffix)+'_capped3' for k in 'ABCD']
    assert np.array_equal(v if suffix is None else np.minimum(v,3),row[fields].values)
    print(rad,v)
ok=((d<100).any(2)&((d<120).sum(2)>=2)).all(1)
ix=np.flatnonzero(ok)
a=d[ix]
main=(a<100).argmax(2)
back=((a<120)&(np.arange(len(g))!=main[:,:,None])).argmax(2)
mp=np.take_along_axis(a,main[:,:,None],2)[:,:,0]
bp=np.take_along_axis(a,back[:,:,None],2)[:,:,0]
margin=np.minimum(100-mp,120-bp).min(1)
t=theta[ix]
records=[]
for target in [0,.5,1,2,3,5,8,10]:
    if not np.any(margin>=target):continue
    k=np.argmin(np.where(margin>=target,abs(t),np.inf))
    print('minimum required margin',target,'angle',round(t[k],3),'actual margin',round(margin[k],4),'faintest primary G',mag[main[k]].max())
    for j,name in enumerate('ABCD'):
        records.append([int(row.source_id),target,t[k],margin[k],name,sid[main[k,j]],mp[k,j],mag[main[k,j]],sid[back[k,j]],bp[k,j],mag[back[k,j]]])
pd.DataFrame(records,columns=['center_id','required_margin_arcsec','theta_deg','worst_margin_arcsec','camera','main_id','main_r_arcsec','main_G','backup_id','backup_r_arcsec','backup_G']).to_csv(out/'example.csv',index=False)

