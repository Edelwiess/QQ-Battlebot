"""Score real card-frame alignment independently of decorative markers and text."""
import numpy as np
from read_image import CARD_X, CARD_Y, EN_CARD_X, EN_CARD_Y, warp

def frame_score(lum,x,y,s,tx,ty,compact):
    w,h=(49,63) if compact else (56,71)
    k=4
    box=(tx+(x-k)*s,ty+(y-k)*s,tx+(x+w+k)*s,ty+(y+h+k)*s)
    if min(box[:2])<0 or box[2]>=lum.shape[1] or box[3]>=lum.shape[0]:
        return 0.
    a=warp(lum,box,(w+2*k,h+2*k)).astype(np.float32)
    col=np.median(np.abs(a[10:h-2,2:]-a[10:h-2,:-2]),axis=0)
    row=np.median(np.abs(a[2:,10:w-2]-a[:-2,10:w-2]),axis=1)
    # Demand repeated vertical edges and a horizontal edge, not just high contrast art.
    sides=sorted((float(np.max(col[:8])),float(np.max(col[-9:])),
                  float(np.max(row[:8])),float(np.max(row[-9:]))))
    return float((sides[0]+sides[1]+sides[2])/3)

def grid_score(lum,s,tx,ty,compact):
    xx,yy=(EN_CARD_X,EN_CARD_Y) if compact else (CARD_X,CARD_Y)
    left=[frame_score(lum,x,y,s,tx,ty,compact) for x in xx[:4] for y in yy[:2]]
    right=[frame_score(lum,x,y,s,tx,ty,compact) for x in xx[4:] for y in yy[:2]]
    return min(float(np.median(left)),float(np.median(right)))

def local_offset(lum,x,y,s,tx,ty,compact):
    base=frame_score(lum,x,y,s,tx,ty,compact)
    best=(base,0,0)
    for dx in (-3,0,3):
        for dy in (-3,0,3):
            if dx or dy:
                q=frame_score(lum,x+dx,y+dy,s,tx,ty,compact)
                if q>best[0]:best=(q,dx,dy)
    # Treat a weak or essentially flat response as no independent localization.
    return best[1:] if best[0]>=16 and best[0]-base>=4 else (0,0)
