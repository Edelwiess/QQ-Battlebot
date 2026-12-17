"""Simplified Chinese deck-page labels; not battle-report number crops."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from read_image import ASSETS,score_ocr,warp
from level_review import review

@lru_cache(maxsize=1)
def references():
    with np.load(ASSETS/'ocr.npz') as z:
        labels={k[5:]:z[k] for k in z.files if k.startswith('deck_')}
    with np.load(Path(__file__).with_name('deck-level-zh.npz')) as z:
        for k in z.files:
            labels[k]=np.concatenate([labels[k],z[k]]) if k in labels else z[k]
    digits={k:v[:,:,44:73] for k,v in labels.items() if k!='max'}
    return labels,digits

def read(lum,x,y,scale, *, detail=False):
    labels,digits=references()
    peaks={k:-1. for k in labels}
    evidence={}
    for dx,dy in ((0,0),(-3,0),(3,0),(0,-3),(0,3),(0,-6),(0,6)):
        patch=warp(lum,(x+(12+dx)*scale,y+(162+dy)*scale,
                        x+(151+dx)*scale,y+(196+dy)*scale),(80,32))
        full=dict(score_ocr(patch,labels,4))
        evidence[dx,dy]=score_ocr(patch[:,44:73],digits,3)
        num=dict(evidence[dx,dy])
        for k,raw in full.items():
            score=raw if k=='max' else .37*raw+.63*num[k]
            peaks[k]=max(peaks[k],score)
    (key,best),(_,second)=sorted(peaks.items(),key=lambda k:k[1],reverse=True)[:2]
    value=(15 if key=='max' else int(key)) if best>=(.80 if key=='max' else .71) and best-second>=.055 else None
    audit=None
    if not (key=='max' and value==15):
        crops=((0,0),(-3,0),(3,0),(0,-3),(0,3))
        numeric=lambda dx,dy:[(int(k),v) for k,v in evidence[dx,dy]]
        value,best,audit=review(numeric,numeric(0,0),value,best,
                                offsets=crops,high=.91,trigger=.85,minimum=.86,margin=.17,peak=.915)
    return (value,audit) if detail else value
