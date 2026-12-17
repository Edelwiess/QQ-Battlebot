
from functools import lru_cache
from pathlib import Path

import numpy as np
from read_image import ASSETS, Catalog, make_digit_words, score_ocr, warp

@lru_cache(maxsize=2)
def reference_bank(en):
    path=ASSETS/('ocr-en.npz' if en else 'ocr.npz')
    with np.load(path) as f:
        observed={k[3:]:f[k] for k in f.files if k.startswith('hq_')}
    extra=Path(__file__).with_name('hq-en-extras.npz' if en else 'hq-zh-extras.npz')
    if extra.is_file():
        with np.load(extra) as f:
            for k in f.files:
                v=k[3:]
                observed[v]=np.concatenate([observed[v],f[k]]) if v in observed else f[k]
    with np.load(ASSETS/'ocr.npz') as f:
        levels={k[6:]:f[k] for k in f.files if k.startswith('level_')}
    digits=make_digit_words(Catalog(ASSETS).badges,levels,"hq")
    return observed,digits

def read_hq(lum, rect, en, near_hint=None):
    x0,y0,x1,y1=rect
    w,h=(x1-x0)/2,(y1-y0)/2
    cx,cy=(x0+x1)/2,(y0+y1)/2
    observed,digits=reference_bank(en)
    peaks={}
    table=[]
    for sx,sy,dx,dy in (
        (1,1,0,0),(.94,.94,0,0),(1.08,1.08,0,0),
        (1,1,0,-.19),(1,1,0,.19),(1,1,-.16,0),(1,1,.16,0),
        (1.08,.95,0,0),(.94,1.07,0,0),
        (1,1,-.30,-.30),(1,1,.30,-.30),(1,1,-.30,.30),(1,1,.30,.30),
        (1,1,0,-.33),(1,1,0,.33),(1,1,-.32,0),(1,1,.32,0),
    ):
        x=cx+dx*w;y=cy+dy*h
        roi=warp(lum,(x-w*sx,y-h*sy,x+w*sx,y+h*sy),(42,32))
        ranked=score_ocr(roi,observed,4)
        table.append((roi,ranked))
        for k,v in ranked: peaks[k]=max(v,peaks.get(k,-1))
    overall=sorted(peaks.items(),key=lambda p:p[1],reverse=True)
    winner,value=overall[0]
    margin=value-overall[1][1]
    votes=sum(r[0][0]==winner and r[0][1]>.65 for _,r in table)
    # Strong badge matches need a lead and agreement across several plausible crops.
    if value>=(.79 if en else .76) and margin>=.105 and votes>=3:
        return int(winner),value,margin
    # A nearby miss is safe only when the independent default crop agrees.
    if not en and str(near_hint)==winner and value>=.88 and margin>=.095 and votes>=3:
        return int(winner),value,margin
    # The digit bank also covers levels not present in the captured badge samples.
    # Check only the three best geometries to avoid overfitting an arbitrary crop.
    votes={}
    for roi,_ in sorted(table,key=lambda t:t[1][0][1],reverse=True)[:3]:
        first,second=score_ocr(roi,digits,2)[:2]
        k,v=first
        if v>=.64 and v-second[1]>=.075:
            votes[k]=votes.get(k,[])+[v]
    if votes:
        k,vs=max(votes.items(),key=lambda p:(len(p[1]),sum(p[1])))
        if len(vs)>=2 and (k==winner or value<.70 or k not in observed and value<.74):
            return int(k),max(vs),margin
    return None,value,margin


def _review_hq_existing(lum, rect, en, scale, score, gap):
    """Recheck unaccepted battle badges with a clear original candidate.

    Keep the existing fast path. A re-crop must have evidence on both sides
    and credible results for another number veto acceptance.
    """
    from level_review import consensus
    if not (.80 <= score and .035 <= gap < .105):
        return None
    observed, _ = reference_bank(en)
    (winner, first), (_, second) = score_ocr(warp(lum, rect, (42,32)), observed,4)[:2]
    if first < .78 or first-second < .060:
        return None
    wanted = int(winner)
    trials = []
    for ox,oy in ((-2,-4),(0,-4),(2,-4),(-2,4),(0,4),(2,4),
                  (-4,0),(4,0)):
        shifted = tuple(v+scale*(ox if i%2==0 else oy) for i,v in enumerate(rect))
        val, peak, lead = read_hq(lum, shifted, en)
        if val is not None:
            trials.append((ox,oy,val,peak,lead))
    confirmed = consensus(trials, minimum=.86, margin=.125, votes=3, peak=.90,
                          wanted=wanted, veto=(.86,.105))
    if confirmed is None:
        return None
    supports = [r for r in trials if r[2]==wanted and r[3]>=.86 and r[4]>=.125]
    if not (any(r[0]<0 for r in supports) and any(r[0]>0 for r in supports)):
        return None
    _,_,value,peak,margin = max(supports,key=lambda r:(r[3],r[4]))
    return value,peak,margin


def _components(mask):
    """Yield four-connected components of a small binary glyph crop."""
    cells = {tuple(p) for p in np.argwhere(mask)}
    while cells:
        stack = [cells.pop()]
        group = []
        while stack:
            y, x = stack.pop()
            group.append((y, x))
            for q in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if q in cells:
                    cells.remove(q)
                    stack.append(q)
        yield np.array(group, dtype=int)


def _has_ten_strokes(patch, threshold):
    # Leave the badge's decorative border out, then look for a stem and a right loop.
    bits = patch[3:29, 6:37] >= threshold
    group = []
    for pixels in _components(bits):
        y0,x0 = pixels.min(axis=0)
        y1,x1 = pixels.max(axis=0)
        if len(pixels)>=40 and y1-y0>=13:
            group.append((x0,x1,y0,y1,pixels))
    if len(group)!=2:
        return False
    (xl,xr,yt,yb,left),(rl,rr,rt,rb,right)=sorted(group,key=lambda a:a[0])
    if not (6<=xr-xl+1<=13 and 8<=rr-rl+1<=15 and 2<=rl-xr-1<=10 and
            15<=yb-yt+1<=24 and 15<=rb-rt+1<=24 and abs(yt-rt)<=3 and abs(yb-rb)<=3):
        return False
    # The lower half of 1 is a single narrow stem, not another oval.
    stem=left[left[:,0]>=(yt+yb)//2,1]
    if len(stem)==0 or np.ptp(stem)+1>7 or np.min(stem)<xl+2:
        return False
    # Flood the background. A real 0 encloses a tall central hole, not a speck.
    ink=np.zeros((rb-rt+3,rr-rl+3),dtype=bool)
    ink[right[:,0]-rt+1,right[:,1]-rl+1]=True
    inside=[]
    for bg in _components(~ink):
        low,high=bg.min(axis=0),bg.max(axis=0)
        if (low>0).all() and (high<np.array(ink.shape)-1).all() and len(bg)>=5:
            inside.append((bg,low,high))
    if len(inside)!=1:
        return False
    bg,low,high=inside[0]
    height,width=high-low+1
    return (height>=.43*(rb-rt+1) and width>=3 and len(bg)>=.13*(rb-rt+1)*(rr-rl+1)
            and abs(float(bg[:,0].mean())-(ink.shape[0]-1)/2)<=2.0)


def review_closed_zero(lum, rect, scale, score, gap):
    """English battle badge fallback for an undecided 10, never an override."""
    if not (.62<=score<.79 and .025<=gap<.105):
        return None
    _, words=reference_bank(True)
    votes=[]
    for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
        bounds=tuple(v+scale*(dx if j%2==0 else dy) for j,v in enumerate(rect))
        roi=warp(lum,bounds,(42,32))
        if sum(_has_ten_strokes(roi,t) for t in (150,175,200))<2:
            continue
        (k,peak),(_,second)=score_ocr(roi,words,2)[:2]
        if k=="10" and peak>=.55 and peak-second>=.075:
            votes.append((dx,dy,peak,peak-second))
    if len(votes)<3 or not any(v[:2]==(0,0) for v in votes):
        return None
    _,_,peak,lead=max(votes,key=lambda v:(v[2],v[3]))
    return 10,peak,lead

def review_hq(lum, rect, en, scale, score, gap):
    accepted = _review_hq_existing(lum, rect, en, scale, score, gap)
    if accepted is not None or not en:
        return accepted
    return review_closed_zero(lum, rect, scale, score, gap)
