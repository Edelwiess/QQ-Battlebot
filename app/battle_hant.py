"""Locate Traditional Chinese battle reports using the compact battle grid."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from level_review import review
from read_image import EN_CARD_X, EN_CARD_Y, gray, locate_anchor, rgb, score_ocr, warp

APP = Path(__file__).parent

@lru_cache(maxsize=1)
def references():
    with np.load(APP / 'battle-level-zh-hant.npz') as bank:
        return {k:bank[k] for k in bank.files}

@lru_cache(maxsize=1)
def digit_references():
    return {k: v[:,:,50:78] for k,v in references().items()}

def read(image, rows, anchor=None):
    if anchor is None:
        title=gray(rgb(APP / 'battle-title-zh-hant.png'))
        s,tx,ty,score=locate_anchor(image,title,709,(298,418),'部隊資訊')
        if score<.66 or abs(tx)>image.shape[1]*.12:
            raise ValueError('沒有辨識到繁體部隊資訊')
    else:
        s,tx,ty,score=anchor
    lum=gray(image)
    # Card art and HQ badge use compact-grid geometry; card text is different.
    p=[]
    for i in range(rows*2):
        cards=[]
        for k in range(8):
            x,y=EN_CARD_X[i%2*4+k%4],EN_CARD_Y[i//2*2+k//4]
            rect=(tx+(x+2)*s,ty+(y+44)*s,tx+(x+48)*s,ty+(y+62)*s)
            r=score_ocr(warp(lum,rect,(80,32)),references(),4)
            (v,score1),(_,score2)=r[:2]
            accepted=score1>=.78 and score1-score2>=.055
            if not accepted:
                # Recover small alignment errors only when shifted crops agree on the same number.
                for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                    q=tuple(a+d*s for a,d in zip(rect,(dx,dy,dx,dy)))
                    (top,v1),(_,v2)=score_ocr(warp(lum,q,(80,32)),references(),4)[:2]
                    if top==v and v1>=.78 and v1-v2>=.10 and score1-score2>=.10:
                        accepted=True
                        score1=max(score1,v1)
                        break
            def numeric(dx,dy):
                q=tuple(a+d*s for a,d in zip(rect,(dx,dy,dx,dy)))
                patch=warp(lum,q,(80,32))
                return [(int(k), v) for k, v in score_ocr(patch[:,50:78], digit_references(),3)]
            center=numeric(0,0)
            level,strength,audit=review(numeric,center,int(v) if accepted else None,score1,
                                        high=.91,trigger=.85,minimum=.85,margin=.15,peak=.90)
            cards.append(dict(level=level,level_score=strength,level_audit=audit))
        p.append(dict(hq=None,cards=cards))
    return dict(language='zh-hant',scale=s,origin=(tx,ty),players=p)
