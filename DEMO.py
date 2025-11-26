"""
Tiny 10s wildfire GIF: finds a square field in the satellite image, seeds one ignition, spreads with wind, and saves wildfire.gif.
"""
import numpy as np
from PIL import Image, ImageDraw

img_path=r'C:\CODING\wildfire_website\satellite.png'
rgb=np.asarray(Image.open(img_path).convert("RGB")).astype(np.float32)/255.0
g,r=rgb[...,1],rgb[...,0]; ndvi=(g-r)/np.maximum(g+r,1e-6)
h,w=ndvi.shape; s=140
nd_small=np.array(Image.fromarray((ndvi*255).astype(np.uint8)).resize((s,s),Image.NEAREST))/255.0
m=(nd_small>0.0).astype(np.float32); k=36
I=m.cumsum(0).cumsum(1); S=lambda y,x:(I[y+k-1,x+k-1]-I[y-1,x+k-1]-I[y+k-1,x-1]+I[y-1,x-1])
yy,xx=np.mgrid[1:s-k,1:s-k]; i=np.argmax(S(yy,xx)); y0,x0=yy.flat[i]-1,xx.flat[i]-1
ys,ye=int(y0/s*h),int((y0+k)/s*h); xs,xe=int(x0/s*w),int((x0+k)/s*w)

H,W=ye-ys,xe-xs
fuel=(1-((ndvi[ys:ye,xs:xe]+1)/2)).clip(0,1)
state=np.zeros((H,W),np.int8); burn=np.zeros((H,W),np.int8)
py,px=np.random.randint(H),np.random.randint(W); state[py,px]=1; burn[py,px]=4
wind=np.array([0.8,0.3]); wind=wind/(np.linalg.norm(wind)+1e-9)
kern=np.array([[0.7,1.0,0.7],[1.0,1.4,1.0],[0.7,1.0,0.7]],dtype=np.float32)
dy,dx=int(round(wind[1])),int(round(wind[0])); kern=np.roll(np.roll(kern,dy,0),dx,1)

frames=[]
for _ in range(200):
    burning=(state==1).astype(np.float32)
    nb=np.zeros_like(burning)
    for (uy,ux),wgt in zip([(-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1)],kern.flatten()):
        nb+=wgt*np.pad(burning,max(1,1)) [1+uy:H+1+uy,1+ux:W+1+ux]
    p=0.18*fuel*(nb>0)*np.clip(nb/nb.max() if nb.max()>0 else nb,0,1)
    new=(state==0)&(np.random.rand(H,W)<p); state[new]=1; burn[new]=4
    burn[state==1]-=1; state[(state==1)&(burn==0)]=2
    frame=(rgb*255).astype(np.uint8).copy()
    Y,X=np.where(state==2); frame[ys+Y,xs+X]=(frame[ys+Y,xs+X]*0.3).astype(np.uint8)
    Y,X=np.where(state==1); frame[ys+Y,xs+X]=[255,120,0]
    pil=Image.fromarray(frame); ImageDraw.Draw(pil).rectangle([xs,ys,xe,ye],outline=(0,255,255),width=3)
    frames.append(pil)

frames[0].save("wildfire.gif",save_all=True,append_images=frames[1:],duration=50,loop=0)
print("wildfire.gif")
