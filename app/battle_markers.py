"""Battle geometry from small decoration templates, independent of localized titles."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from read_image import gray, highpass, locate_anchor, warp

@lru_cache(maxsize=1)
def assets():
    with np.load(Path(__file__).with_name('battle-markers.npz')) as z:
        return {k:z[k] for k in z.files}

def similarity(a,b):
    x,y=highpass(a,2),highpass(b,2)
    return float((x*y).sum()/max(1,np.linalg.norm(x)*np.linalg.norm(y)))

def find(image):
    if image.shape[1]<320:return []
    z=assets()
    lum=gray(image)
    found=[]
    for key in ('compact','wide'):
        width,source_scale,source_x,source_y=z[key+'_cal']
        boxes=z[key+'_boxes']
        try:
            scale,x,y,vs=locate_anchor(image,z[key+'_0'],width,tuple(boxes[0][:2]),'VS')
        except ValueError:
            continue
        if vs<.60 or abs(x+float(boxes[0][[0,2]].mean())*scale-image.shape[1]/2)>image.shape[1]*.13:
            continue
        peaks=[]
        near=round(10*scale)
        step=max(1,round(scale))
        for j, (l,t,r,b) in enumerate(boxes[1:],1):
            expected=np.array((l,t,r,b))*scale+np.array((x,y,x,y))
            template=z[f'{key}_{j}']
            best=(-1.,0,0)
            for dy in range(-near,near+1,step):
                for dx in range(-near,near+1,step):
                    rect=expected+(dx,dy,dx,dy)
                    v=similarity(warp(lum,rect,template.shape[::-1]),template)
                    if v>best[0]:best=(v,(rect[0]+rect[2])/2,(rect[1]+rect[3])/2)
            peaks.append(best)
        (q1,x1,y1),(q2,x2,y2)=peaks
        if min(q1,q2)<.57 or abs(y1-y2)>4*scale:
            continue
        ax,ay=(boxes[1][:2]+boxes[1][2:])/2
        bx,by=(boxes[2][:2]+boxes[2][2:])/2
        fit=(x2-x1)/(bx-ax)
        if abs(fit/scale-1)>.08:
            continue
        ox=(x1+x2-fit*(ax+bx))/2
        oy=(y1+y2-fit*(ay+by))/2
        found.append((key,(fit*source_scale,ox+fit*source_x,oy+fit*source_y,min(vs,q1,q2))))
    return found
