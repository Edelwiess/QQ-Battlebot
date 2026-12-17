"""Conservative candidate filtering and localized checks for battle card crops."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
from PIL import Image, ImageFilter

BANK=Path(__file__).with_name("battle-cue-refs.npz")
# Explicit native IDs saved alongside the references; unknown and Alliance cards
# are not rejected just because their ID starts with a country name.
@lru_cache(maxsize=1)
def refs():
    if not BANK.is_file():return {}
    with np.load(BANK,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def portrait_crop(crop,x,y,right,compact):
    k=.88 if compact else 1.
    a,b=sorted((x+(-1 if not right else 1)*97*k,x+(-1 if not right else 1)*40*k))
    return crop((a,y+6*k,b,y+79*k))

def _portrait_feature(im):
    a=np.asarray(im.resize((24,30),Image.Resampling.BILINEAR),dtype=np.float32)
    a-=a.mean((0,1)); a=a.ravel()
    return a/max(1,np.linalg.norm(a))

def commander_faction(patch):
    bank=refs()
    if 'portrait_vectors' not in bank:return None
    regions=((0.,0.,1.,1.),(.04,.04,.96,.96),(.0,.04,.94,.98),(.06,.01,1.,.96))
    def comp(rel):
        w,h=patch.size
        a=_portrait_feature(patch.crop(tuple(round(v*n) for v,n in zip(rel,(w,h,w,h)))))
        scores=bank['portrait_vectors']@a
        labs=bank['portrait_factions']
        return sorted(((float(max(scores[labs==k])),k) for k in set(labs)),reverse=True)
    ranks=list(map(comp,regions))
    top=ranks[0][0][1]
    hits=[t[0][0] for t in ranks if t[0][1]==top and t[0][0]-t[1][0]>=.085 and t[0][0]>=.78]
    return str(top) if len(hits)>=3 and max(hits)>=.86 else None

def frame_rarity(crop,x,y,compact):
    """Consensus on the two narrow card edges; avoid crown, corners, level strip."""
    w=49 if compact else 55
    h=44 if compact else 49
    def edge(lo,hi):
        p=np.asarray(crop((x+lo,y+.22*h,x+hi,y+.76*h)).convert('HSV')).reshape(-1,3)
        if len(p)<25:return None
        H,S,V=p.T
        visible=(V>=48)&(V<=245)
        votes=[((S<48)&visible),((H>=132)&(H<=162)&(S>=80)&visible),
               ((H>=9)&(H<=31)&(S>=94)&visible),((H>=176)&(H<=222)&(S>=86)&visible)]
        rank=sorted(((float(v.mean()),i+1) for i,v in enumerate(votes)),reverse=True)
        return rank[0][1] if rank[0][0]>=.62 and rank[0][0]-rank[1][0]>=.35 else None
    a=edge(1.5,4.5)
    b=edge(w-4,w-1) if compact else edge(w-1,w+2)
    return a if a is not None and a==b else None

def eligible(ids,faction,rarity,slot,catalog):
    bank=refs()
    native=dict(zip(bank.get('native_ids',()),bank.get('native_factions',())))
    allowed=[]
    for j,k in enumerate(ids):
        # Slots are zero-based; down-4 is the rental slot. Alliance and unknown
        # ownership are retained. Colour never overrides known layout roles.
        f=native.get(k)
        if slot!=7 and faction and f and f!=faction:continue
        r=catalog.get(k,{}).get('rarity')
        if rarity is not None and r is not None and rarity!=r:continue
        allowed.append(j)
    return allowed if len(allowed)>=2 else list(range(len(ids)))

LOCAL_BOXES=((.13,.18,.57,.67),(.53,.10,.90,.57),(.30,.53,.86,.91))
LOCAL_VARIANTS=((0,0,1,1),(.035,.045,.965,.955),(.02,.04,.98,.97))
def local_features(im):
    """Position-aware features: each zone retains layout and RGB colour."""
    result=[]
    for outer in LOCAL_VARIANTS:
        a=relative(im,outer)
        zones=[]
        for box in LOCAL_BOXES:
            p=relative(a,box).resize((12,12),Image.Resampling.BILINEAR)
            rgb=np.asarray(p,dtype=np.float32)/255
            g=np.asarray(p.convert('L'),dtype=np.float32)/255
            smooth=np.asarray(p.convert('L').filter(ImageFilter.GaussianBlur(1.1)),dtype=np.float32)/255
            zones.append(np.concatenate((rgb.ravel(),(2*(g-smooth)).ravel())))
        result.append(zones)
    return np.asarray(result,dtype=np.float32)

def relative(im,b):
    return im.crop(tuple(round(v*n) for v,n in zip(b,im.size*2)))

def local_pair(candidate,other,patch):
    """Compare the same three interior areas against both real exemplar sets."""
    bank=refs()
    if ('local_'+candidate not in bank or 'local_'+other not in bank):return None
    q=local_features(patch)
    def distances(k):
        v=bank['local_'+k]
        return np.min(np.sqrt(np.mean((q[:,None]-v[None])**2,axis=-1)),axis=(0,1))
    a,b=distances(candidate),distances(other)
    return a,b

def constrained_review(crop,rect,bank,ids,n,center,raw,legacy,rank,faction,rarity,slot,catalog):
    from art_review import REVIEW_OFFSETS
    allowed=eligible(ids,faction,rarity,slot,catalog)
    def shifted(dx,dy):
        return crop(tuple(z+(dy if j%2 else dx) for j,z in enumerate(rect)))
    if len(allowed)!=len(ids):
        reduced=bank.reshape(len(ids),n,-1)[allowed].reshape(-1,bank.shape[-1])
        names=[ids[j] for j in allowed]
        center_rank=rank(shifted(0,0),reduced,names,n)
    else:
        reduced,names,center_rank=bank,ids,center
    cid,score,gap,feat=center_rank
    if cid!=center[0]:
        # Losing all plausible alternatives is not evidence for a new card.
        # Preserve an unresolved result instead of silently replacing its ID.
        return False
    scores=(reduced@feat.T).reshape(len(names),n,-1).max(axis=(1,2))
    competitor=names[int(np.argsort(scores)[-2])]
    eligible_local=('local_'+cid in refs() and 'local_'+competitor in refs())
    accepted=legacy(crop,rect,reduced,names,n,center_rank,raw)
    # Keep pre-existing robust recognitions; use localized evidence to resolve
    # known close pairs when the former checks would leave a cell unconfirmed.
    if accepted:
        return True
    if not eligible_local or score<.54 or gap<.065:return False
    good=set()
    for dx,dy in REVIEW_OFFSETS:
        patch=shifted(dx,dy)
        key,v,sep,_=rank(patch,reduced,names,n)
        if key!=cid and v>=.64 and sep>=.12:return False
        if key!=cid or v<.54 or sep<.075:continue
        near,other=local_pair(cid,competitor,patch)
        diff=other-near
        # Same regions must favour the winner, not just the global colour.
        if np.sum((diff>=.045)&(near<=.19))>=2 and np.mean(diff)>=.035:
            good.add((dx,dy))
    return len(good)>=3 and len({x for x,y in good})>=2
