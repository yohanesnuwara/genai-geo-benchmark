# Core original illustrative generation function. See README for limitations.
import numpy as np
from scipy.ndimage import gaussian_filter, convolve1d
from scipy.spatial import cKDTree
Z,Y,X=112,48,96
z,y,x=np.ogrid[:Z,:Y,:X]; zf=z.astype(float); yf=y.astype(float); xf=x.astype(float)
shape=(Z,Y,X)
def create(c,seed):
 rng=np.random.default_rng(seed); center=rng.uniform(43,52); wav=2.0*np.sin(yf/8+rng.uniform(0,6)); throw=rng.uniform(9,16); sl=rng.uniform(.36,.65)
 flat=np.zeros(shape,float); shift=flat.copy(); fault=np.zeros(shape,np.uint8)
 base=1.8*np.sin(xf/21+yf/17)+1.1*np.cos(yf/9)
 def mark(g,active=True,id=1):
  nonlocal fault
  fault[np.broadcast_to((np.abs(g)<0.85)&active,shape)]=id
 if c in (0,1,2,3,7):
  if c==3: f=center+wav+0.15*(zf-55)+0.009*(zf-20)**2 # dx/dz increasing with depth (listric)
  elif c==2: f=center+wav+1.65*(zf-55) # low-angle apparent dip
  else: f=center+wav+sl*(zf-55)
  g=xf-f; mark(g); side=g>0
  if c==7:
   # older beds retain extension; younger syn-inversion beds show opposite offset and fold. schematic, not restoration.
   offset=np.interp(np.arange(Z),[0,23,43,70,111],[0,-0.35*throw,-0.65*throw,0.65*throw,throw])[:,None,None]
   shift=side*offset - 0.55*throw*np.exp(-(g/14)**2)*np.exp(-((zf-40)/26)**2)
  else: shift=side*throw*(1 if c in (0,3) else -1)
 elif c in (4,5):
  # Flower-like cross-section: branches converge at depth; uplift/subsidence of central blocks.
  trunk=center+wav+0.05*(zf-78); width=np.maximum(0,(84-zf))*rng.uniform(.23,.34); a=xf-(trunk-width);b=xf-(trunk+width)
  mark(a,zf<84,1);mark(b,zf<84,2);mark(xf-trunk,zf>=84,3)
  inside=(a>0)&(b<0)&(zf<84); shift=inside*throw*(1 if c==5 else -1)*np.clip((84-zf)/28,0,1)
  # along-strike phase shift as proxy for lateral shear, not actual displacement-vector solution
  shift=shift+1.7*np.sin((yf+5*(xf>trunk))/7)*np.exp(-((xf-trunk)/21)**2)
 elif c==6:
  # Opposite dips; both bounding faults downthrow the middle block.
  a=xf-(center-22+wav+0.22*(zf-55)); b=xf-(center+22+wav-0.22*(zf-55));mark(a,True,1);mark(b,True,2);shift=((a>0)&(b<0))*throw
 else:
  # Voronoi cells, bounded stratigraphic interval; simple polygon network, not a mechanical compaction simulation.
  points=rng.uniform([0,0],[Y-1,X-1],(19,2)); yy,xx=np.mgrid[:Y,:X]; coords=np.c_[yy.ravel(),xx.ravel()]; dist,ix=cKDTree(points).query(coords,k=2); ids=ix[:,0].reshape(Y,X); edge=(dist[:,1]-dist[:,0]).reshape(Y,X)<1.15
  active=(zf>=34)&(zf<=79); mark(np.broadcast_to(np.where(edge,0,3),(Z,Y,X)),active,1)
  disp=rng.uniform(-5,5,19)[ids][None,:,:]; taper=np.clip(np.minimum(zf-34,79-zf)/9,0,1);shift=disp*taper
 # depth positive down; relative stratigraphic coordinate displaced by shift
 rgt=np.broadcast_to(zf-base-shift,shape).astype(np.float32).copy()
 edges=np.array([-50,3,12,20,28,37,47,57,67,78,90,101,113,140],float)+rng.uniform(-1.5,1.5,14)
 lith=np.searchsorted(edges,rgt).astype(np.uint8)
 imped=rng.uniform(2.5,6.5,15).astype(np.float32)[lith]
 refl=np.zeros(shape,np.float32);refl[1:]=(imped[1:]-imped[:-1])/(imped[1:]+imped[:-1]); t=np.arange(-8,9)*rng.uniform(.32,.43); wave=(1-2*t*t)*np.exp(-t*t); amp=convolve1d(refl,wave.astype(np.float32),axis=0,mode='nearest');amp=gaussian_filter(amp,(.25,.45,.55));amp+=rng.normal(0,.013,shape).astype(np.float32);amp=(amp/(amp.std()+1e-9)).astype(np.float32)
 return amp,rgt,fault,lith
