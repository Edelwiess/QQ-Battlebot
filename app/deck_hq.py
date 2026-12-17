"""Read the large top-left deck HUD badge independently of battle report OCR."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from read_image import warp, score_ocr

def word_mask(roi):
    # The digits are white. Gold leaves and status UI are outside this crop.
    a=np.asarray(roi,dtype=np.float32)
    mask=np.clip((a-144)/82,0,1)
    m=mask>.26
    if m.shape[0]<15:return None
    m[:3,:]=False
    m[-3:,:]=False
    m[:,:2]=False
    m[:,-2:]=False
    cols=m.sum(0)>=4
    hits=np.flatnonzero(cols)
    if not len(hits):return None
    runs=np.split(hits,np.where(np.diff(hits)>1)[0]+1)
    valid=[]
    for run in runs:
        if len(run)<4: continue
        xa,xb=run[0],run[-1]+1
        rows=np.flatnonzero(m[:,xa:xb].sum(1)>=2)
        if not len(rows):continue
        ya,yb=rows[0],rows[-1]+1
        if yb-ya<16 or yb-ya>26 or xb-xa>16:continue
        patch=mask[ya:yb,xa:xb]
        if np.count_nonzero(patch>.26)<20:continue
        valid.append(np.asarray(Image.fromarray(np.uint8(patch*255)).resize((14,22),Image.Resampling.BILINEAR),dtype=np.float32)/255)
    return valid if 1<=len(valid)<=2 else None

@lru_cache(maxsize=1)
def bank():
    with np.load(Path(__file__).with_name('deck-hq-font.npz')) as z:
        return ({k:z[k] for k in z.files if len(k)==1}, {k[5:]:z[k] for k in z.files if k.startswith('word_')})

def compare(p, references):
    def sim(a,b):
        a=a-a.mean(); b=b-b.mean()
        den=np.linalg.norm(a)*np.linalg.norm(b)
        return float(np.sum(a*b)/den) if den else 0.
    return sorted(((k,max(sim(p,b) for b in shapes)) for k,shapes in references.items()),
                  key=lambda kv:kv[1],reverse=True)

def read_deck_hq(lum, *, allow_suffix_override=False):
    if lum.shape[0]<130: return None
    ratio=lum.shape[1]/709
    if not .35<=ratio<=4:return None
    refs,words=bank()
    vals={}; whole={}; strong_whole={}
    for dx,dy in ((0,0),(-2,0),(2,0),(0,-2),(0,2)):
        roi=warp(lum,tuple(v*ratio for v in (27+dx,89+dy,61+dx,116+dy)),(34,27))
        if words:
            full=warp(lum,tuple(v*ratio for v in (25+dx,87+dy,63+dx,118+dy)),(42,32))
            ranks=score_ocr(full,words,4)
            mark,similarity=ranks[0]
            if similarity>=.88:whole[mark]=whole.get(mark,0)+1
            if similarity>=.92 and len(ranks)>1 and similarity-ranks[1][1]>=.13:
                strong_whole[mark]=strong_whole.get(mark,0)+1
        masks=word_mask(roi)
        if not masks:continue
        best=[compare(k,refs) for k in masks]
        val=''.join(r[0][0] for r in best)
        if val not in {str(x) for x in range(1,16)}:continue
        if not all(r[0][1]>=.79 and r[0][1]-r[1][1]>=.09 for r in best):continue
        vals[val]=vals.get(val,0)+1
    if not vals:
        if len(whole)==1:
            k,n=next(iter(whole.items()))
            if n>=3:return int(k)
        return None
    if allow_suffix_override and len(whole)==len(strong_whole)==len(vals)==1:
        word,count=next(iter(strong_whole.items()))
        # Do not override a confirmed two-digit HQ or ambiguous whole-badge evidence.
        if word in whole and len(word)==2 and count>=3 and vals=={word[-1]:1}:
            return int(word)
    value,agreement=max(vals.items(),key=lambda kv:kv[1])
    return int(value) if agreement>=2 and len(vals)==1 else None
