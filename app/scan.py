"""Conservative battle report reader: flag uncertain cards rather than guessing."""
from functools import lru_cache
from level_review import consensus
from pathlib import Path
import numpy as np
from PIL import Image,ImageFilter
from analyze import ROOT
from read_image import (ASSETS,Catalog,battle_cards,EN_CARD_X,EN_CARD_Y,CARD_X,CARD_Y)
import json
from hq_ocr import read_hq, review_hq
from player_labels import nickname_strip
from battle_frames import grid_score, local_offset
from read_image import EN_HQ_CENTERS,HQ_CENTERS
from read_image import gray, warp, english_number_rect, score_ocr

POS=['左上','右上','左下','右下']
def feature(p):
    f=np.asarray(p.resize((20,20),Image.Resampling.BILINEAR),dtype=np.float32)
    g=np.asarray(p.convert('L').resize((20,20),Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(1.2)),dtype=np.float32)
    gray=.299*f[:,:,0]+.587*f[:,:,1]+.114*f[:,:,2]
    z=np.concatenate([(f-f.mean((0,1))).ravel(),(2*(gray-g)).ravel()])
    return z/max(float(np.linalg.norm(z)),1)

def relative(img,box):
    return img.crop(tuple(round(a*b) for a,b in zip(box,img.size*2)))

@lru_cache(maxsize=1)
def art_bank():
    path=ASSETS/'card-art'
    items=json.loads((path/'index.json').read_text(encoding='utf-8'))
    vv=[]; ids=[]
    for k,r in items.items():
        with Image.open(path/r['file']) as a:
            im=a.convert('RGB')
        cuts=[(x,y,w,h) for x in (0,.08,.15) for y in (0,.08,.15,.22) for w in (.85,.93,1) for h in (.78,.87,1)]
        vv.extend(feature(relative(im,b)) for b in cuts)
        ids.append(k)
    return np.stack(vv),ids,len(cuts)

@lru_cache(maxsize=1)
def battle_art_extra():
    path=Path(__file__).with_name("battle-art-extra.npz")
    if not path.is_file():return {}
    with np.load(path) as bank:return {k:bank[k] for k in bank.files}

def gold(patch):
    a=np.asarray(patch,dtype=np.int16)
    if not a.size:return 0
    return int(np.count_nonzero((a[:,:,0]>110)&(a[:,:,1]>82)&(a[:,:,0]-a[:,:,2]>65)&(a[:,:,1]-a[:,:,2]>40)))

def crown_mark(patch):
    """A tiny yellow cluster is not enough: the crown is centered and spans several rows."""
    a=np.asarray(patch.resize((18,14),Image.Resampling.BILINEAR),dtype=np.int16)
    r,g,b=np.moveaxis(a,-1,0)
    strong=(r>110)&(g>82)&(r-b>65)&(g-b>40)
    mask=(r>107)&(g>80)&(r-b>48)&(g-b>28)
    mask[:4,:]=False
    mask[12:,:]=False
    seen=set()
    best=0; confidence=0
    for y,x in zip(*np.where(mask)):
        if (y,x) in seen:continue
        comp=[(y,x)]
        seen.add((y,x))
        for cy,cx in comp:
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    ny,nx=cy+dy,cx+dx
                    if 0<=ny<14 and 0<=nx<18 and (ny,nx) not in seen and mask[ny,nx]:
                        comp.append((ny,nx));seen.add((ny,nx))
        ys,xs=zip(*comp)
        w,h=max(xs)-min(xs)+1,max(ys)-min(ys)+1
        if (w>=4 and h>=3 and 5<=sum(xs)/len(xs)<=12
            and max(ys)>=8 and min(ys)<=10 and len(comp)>=.43*w*h):
            best=max(best,len(comp))
            solid=int(strong[ys,xs].sum())
            if solid>=5 and len(comp)>=16:confidence=max(confidence,len(comp))
    # Recheck washed-out gold in the center, never a lone border highlight.
    if not confidence and best>=16:
        pale=((r>=135)&(g>=113)&(r-b>=44)&(g-b>=32)&(r-g<=55))[5:12,5:13]
        if pale.sum()>=18 and np.count_nonzero(pale.sum(axis=1)>=3)>=4:
            confidence=best
    # Positive marks show at least three populated rows, not just a gold line.
    return confidence>0, confidence==0 and best>=8, best

@lru_cache(maxsize=1)
def max_bank():
    p=Path(__file__).with_name('max-level-en.npz')
    if p.is_file():
        with np.load(p) as z:
            return {'max':z['text']}
    return {}

def english_battle_max_score(lum, bounds, scale, bank):
    def score(dx=0, dy=0):
        rect=tuple(v+scale*(dy if i%2 else dx) for i,v in enumerate(bounds))
        return score_ocr(warp(lum,rect,(80,32)),bank,5)[0][1]
    centered=score()
    if centered>=.80 or centered<.78:
        return centered
    # Only rescue a near miss: the existing threshold must pass on the
    # recentered strip and remain stable under small vertical perturbations.
    for dx in (2,-2):
        middle=score(dx,0)
        if middle>=.80:
            above,below=score(dx,-2),score(dx,2)
            if min(above,below)>=.80:
                return max(middle,above,below)
    return centered

@lru_cache(maxsize=1)
def level_zh_bank():
    p=Path(__file__).with_name('zh-level-extras.npz')
    if not p.is_file():return {}
    with np.load(ASSETS/'ocr.npz') as z:
        out={k[6:]:z[k] for k in z.files if k.startswith('level_')}
    with np.load(p) as z:
        for k in z.files:
            key=k[6:]
            out[key]=np.concatenate([out[key],z[k]]) if key in out else z[k]
    return out

def recovered_zh_level(lum,x,y,s,tx,ty):
    bank=level_zh_bank()
    if not bank:return None
    ranks=[]
    for dx,dy in ((0,0),(0,-1.5),(0,1.5),(0,3),(0,-3),
                  (-3,0),(3,0),(-3,-1.5),(3,-1.5),(-3,1.5),(3,1.5),
                  (-3,-3),(3,-3),(-3,3),(3,3)):
        rect=((x+3+dx)*s+tx,(y+50+dy)*s+ty,
              (x+53+dx)*s+tx,(y+69+dy)*s+ty)
        ranks.append(score_ocr(warp(lum,rect,(80,32)),bank,4)[:2])
        if len(ranks)==3:
            a,b=max(ranks,key=lambda r:r[0][1])
            if a[1]>=.87 and a[1]-b[1]>=.12 and sum(r[0][0]==a[0] and r[0][1]>=.76 for r in ranks)>=2:
                return int(a[0]),float(a[1])
    # For compressed text, demand agreement across x/y shifts as well as a clear peak.
    a,b=max(ranks,key=lambda r:r[0][1])
    if a[1]<.81 or a[1]-b[1]<.085:return None
    votes=sum(r[0][0]==a[0] and r[0][1]>=.76 and r[0][1]-r[1][1]>=.06 for r in ranks)
    if votes<4:return None
    return int(a[0]),float(a[1])

@lru_cache(maxsize=1)
def battle_digit_bank():
    return {k:v[:,:,51:78] for k,v in level_zh_bank().items()}


@lru_cache(maxsize=1)
def small_battle_digit_bank():
    # A small screenshot has fewer genuine pixels than the canonical labels.
    # Compare with templates downsampled and re-expanded by the same resampler.
    def soften(a):
        im=Image.fromarray(a)
        return np.asarray(im.resize((22,15),Image.Resampling.BILINEAR)
                           .resize(im.size,Image.Resampling.BILINEAR))
    return {k:np.stack([soften(t) for t in v]) for k,v in battle_digit_bank().items()}


@lru_cache(maxsize=1)
def rare_battle_digit_bank():
    """Build isolated digits from existing 13/15 labels, without a new screenshot template."""
    bank=dict(small_battle_digit_bank())
    levels=level_zh_bank()
    for k in ("3","5"):
        suffix=levels.get("1"+k)
        if k in bank or suffix is None:
            continue
        source=suffix[:,:,64:78]
        samples=np.empty((len(source),32,27),dtype=np.uint8)
        samples[:]=np.median(source[:,:,-2:],axis=2)[:,:,None]
        samples[:,:,5:19]=source
        bank[k]=np.stack([np.asarray(Image.fromarray(t).resize((22,15),Image.Resampling.BILINEAR)
                                       .resize((27,32),Image.Resampling.BILINEAR)) for t in samples])
    return bank


def recover_wide_digits(lum,x,y,s,tx,ty,level,small=False,rare=False):
    """Match only the numeric suffix; level prefixes are identical across values."""
    bank=rare_battle_digit_bank() if rare else (small_battle_digit_bank() if small else battle_digit_bank())
    if not bank:
        return None
    best=None
    for dx,dy in ((0,0),(-2,0),(2,0),(0,-2),(0,2)):
        rect=((x+3+dx)*s+tx,(y+50+dy)*s+ty,
              (x+53+dx)*s+tx,(y+69+dy)*s+ty)
        patch=warp(lum,rect,(80,32))
        (winner,score),(_,runner)=score_ocr(patch[:,51:78],bank,3)[:2]
        if best is None or score>best[1]:
            best=(int(winner),float(score),float(score-runner))
    value,score,gap=best
    # Correct low-confidence 6/8/9 reads only when actual digit shapes are decisive.
    if rare:
        # 5 is a competing shape only, not a new accepted level.
        return (value,score) if value==3 and score>=.85 and gap>=.16 else None
    minimum=.85 if level is None or value==level else .875
    if (score < minimum or gap < .105) and not (
        (value in (6,8,9) and level in (None,6,8,9) and score>=.815 and gap>=.16)
        or (value==7 and level in (None,2,7) and score>=.83 and gap>=(.16 if small else .24))
    ):
        return None
    return value,score


@lru_cache(maxsize=1)
def audit_level_banks():
    """Real battle labels, not the separately cropped deck-page font."""
    real = {}
    path = Path(__file__).with_name("battle-level-35.npz")
    if path.is_file():
        with np.load(path, allow_pickle=False) as z:
            real = {k: z[k] for k in z.files}
    whole = level_zh_bank().copy()
    if "3" in real:
        whole["3"] = real["3"]
    # No independently labeled Simplified Chinese battle level 5 in the corpus.
    # Use the existing Chinese 15 suffix in a single-digit label; English 5
    # samples are only used by the independent digit pass.
    if "15" in whole:
        composite = []
        for a in whole["15"]:
            clone = a.copy()
            clone[:, 50:63] = clone[:, 77:79].mean(axis=1)[:,None]
            clone[:, 56:70] = a[:, 64:78]
            clone[:, 70:78] = clone[:, 77:79].mean(axis=1)[:,None]
            composite.append(clone)
        whole["5"] = np.stack(composite)
    by_digit = dict(rare_battle_digit_bank())
    for k, v in real.items():
        by_digit[k] = np.concatenate([by_digit[k], v[:, :, 51:78]])
    return whole, by_digit



def _level56_strokes(patch):
    """Positive opening-and-stem evidence; absence of a hole alone isn't a 5."""
    votes=[]
    for threshold in (110,125,140,155):
        mask=patch[3:26, 5:24]>=threshold
        rows,cols=np.nonzero(mask)
        if len(rows)<25:
            continue
        y0,y1=np.quantile(rows,[.025,.975]).round().astype(int)
        x0,x1=np.quantile(cols,[.025,.975]).round().astype(int)
        h,w=y1-y0+1,x1-x0+1
        if not (11<=h<=19 and 7<=w<=14):
            continue
        ink=mask[y0:y1+1,x0:x1+1]
        left=max(2,round(.34*w))
        lo,hi=round(.56*h),round(.83*h)+1
        upper=ink[round(.12*h):round(.38*h)+1,:left]
        lower=ink[lo:hi]
        left_rows=int(lower[:,:left].any(1).sum())
        right_rows=int(lower[:,-left:].any(1).sum())
        if (upper.any(1).sum()>=2 and ink[0:round(.22*h)+1].sum(1).max()>=w*.47
                and ink[round(.32*h):round(.60*h)+1].sum(1).max()>=w*.55
                and right_rows>=len(lower)-1 and left_rows==0
                and ink[-max(2,round(.18*h)):].sum(1).max()>=w*.42):
            votes.append(5)
        elif left_rows>=len(lower)-1 and right_rows>=len(lower)-1:
            # Dark interior surrounded by a complete bright loop: veto a 5.
            bg=np.pad(~ink,1,constant_values=True)
            used={(0,0)}
            todo=[(0,0)]
            while todo:
                y,x=todo.pop()
                for j,k in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                    if 0<=j<bg.shape[0] and 0<=k<bg.shape[1] and bg[j,k] and (j,k) not in used:
                        used.add((j,k))
                        todo.append((j,k))
            count=sum(bg[y+1,x+1] and (y+1,x+1) not in used
                      for y in range(lo,hi) for x in range(left,w-left))
            if count>=5:
                votes.append(6)
    if 6 in votes:
        return 6
    return 5 if votes.count(5)>=2 else None


def audit_zh_level(lum, x, y, s, tx, ty, raw, level, strength):
    """Audit plausible OCR results too. A lone shifted peak can never change a level."""
    whole, digits = audit_level_banks()
    def patch(ox, oy):
        return warp(lum, ((x+3+ox)*s+tx,(y+50+oy)*s+ty,
                          (x+53+ox)*s+tx,(y+69+oy)*s+ty), (80,32))
    def evidence(p):
        (value, score), (_, second) = score_ocr(p[:,51:78], digits, 3)[:2]
        return int(value), score, score-second
    center = patch(0, 0)
    value, peak, gap = evidence(center)
    rank = raw.get("level_suggestions", [])
    close = len(rank)>=2 and rank[0][1]-rank[1][1]<.075
    easy = ({6,8,9},{13,15},{2,3,5,8})
    risky = any(level in grp and value in grp for grp in easy)
    # Weak suffixes are common after compression; only a visible competing shape starts a challenge.
    if level is not None and (value == level or peak < (.76 if risky or close else .84) or gap < .10):
        return level, strength, None
    votes = [(0, 0, value, peak, gap)]
    for ox, oy in ((-2,0),(2,0),(0,-2),(0,2)):
        votes.append((ox,oy,*evidence(patch(ox,oy))))
    (label, ls), (_, second) = score_ocr(center, whole, 4)[:2]
    label = int(label)
    strong = [v for v in votes if v[3]>=.79 and v[4]>=.13]
    stable = [v for v in strong if v[2]==value]
    agreed = consensus(votes, minimum=.79, margin=.13, votes=3, require_xy=True,
                       wanted=value, veto=(.85,.16)) is not None
    best = max((v[3] for v in stable), default=0.)
    prior_strong = level is not None and strength>=.82
    label_veto = label!=value and ls>=.84 and ls-second>=.09
    label_backed = label==value and ls>=.68 and ls-second>=.04
    fixed = False
    if agreed and best>=.85 and not label_veto and (label_backed or not prior_strong):
        # An opposing weak label may simply be missing from the previous bank.
        # If it has any clear lead, require the stronger suffix consensus.
        if label_backed or sum(v[4]>=.18 for v in stable)>=3:
            fixed = True
    credible_conflict = level is not None and value!=level and len(stable)>=2 and best>=.83
    shape_used = False
    if (not fixed and credible_conflict and agreed and {level,value}=={13,15}
            and len(stable)>=4 and best>=.89 and ls-second<=.055):
        # A high absolute whole-label score can come from the shared prefix.
        # Require actual upper-stroke polarity from the isolated final digit.
        from level_135 import stroke_vote
        offsets=((0,0),(-2,0),(2,0),(0,-2),(0,2),(-1,-1),(1,-1),(-1,1),(1,1))
        shapes=[(ox,oy,stroke_vote(center if (ox,oy)==(0,0) else patch(ox,oy)))
                for ox,oy in offsets]
        supporting=[(ox,oy) for ox,oy,v in shapes if v and v[0]==value]
        if ((0,0) in supporting and len(supporting)>=4
                and any(ox for ox,oy in supporting) and any(oy for ox,oy in supporting)
                and not any(v and v[0]!=value for _,_,v in shapes)):
            fixed = shape_used = True

    if (not fixed and credible_conflict and agreed and level==label==6 and value==5
            and best>=.85):
        offsets=((0,0),(-2,0),(2,0),(0,-2),(0,2),(-1,-1),(1,-1),(-1,1),(1,1))
        shapes=[(ox,oy,_level56_strokes((center if (ox,oy)==(0,0) else patch(ox,oy))[:,51:78]))
                for ox,oy in offsets]
        supporting=[(ox,oy) for ox,oy,v in shapes if v==5]
        if ((0,0) in supporting and len(supporting)>=3
                and any(ox for ox,oy in supporting) and any(oy for ox,oy in supporting)
                and not any(v==6 for _,_,v in shapes)):
            fixed = shape_used = True
    if fixed:
        ruling = "corrected"
    elif credible_conflict and agreed:
        ruling = "unresolved"
    elif credible_conflict or level is None and len(stable)>=2:
        ruling = "review"
    else:
        return level, strength, None
    detail = dict(previous=level, label=label, digit=value, votes=len(stable),
                  score=round(best,3), ruling=ruling)
    if fixed:
        if shape_used:detail["final_glyph"] = value % 10
        return value, best, detail
    if ruling=="unresolved":
        return None, strength, detail
    return level, strength, detail


@lru_cache(maxsize=1)
def catalog_art_aliases():
    """Map uniquely named in-game thumbnails to canonical illustration IDs."""
    info = json.loads((ASSETS / "card-art" / "index.json").read_text(encoding="utf-8"))
    names = {}
    for key, row in info.items():
        for name in {row.get("name_zh"), row.get("name_en")} - {None, ""}:
            names.setdefault(name.casefold(), set()).add(key)
    legacy_rows = json.loads((ASSETS / "cards.json").read_text(encoding="utf-8"))
    out = {}
    for row in legacy_rows:
        keys = names.get(str(row.get("label", "")).casefold(), set())
        if len(keys) == 1:
            out[row["id"]] = next(iter(keys))
    return out


def catalog_art_confirms(raw, cid, score, margin):
    return (catalog_art_aliases().get(raw.get("card_id")) == cid
            and score >= .55 and margin >= .09
            and raw.get("match_score",0) >= .75 and raw.get("match_margin",0) >= .12)


# Backwards compatibility for the original archived test harness.
mirror_confirmed = catalog_art_confirms


def battle_art_rank(patch, bank, ids, refs_per_card):
    vec = np.stack([feature(relative(patch,b)) for b in
                    ((0,0,1,1),(.03,.06,.97,.94),(.05,.15,.96,1))])
    sims = (bank @ vec.T).reshape(len(ids),refs_per_card,-1).max(axis=(1,2))
    top,second = np.argsort(sims)[-2:][::-1]
    return ids[top], float(sims[top]), float(sims[top]-sims[second]), vec


def review_battle_art(crop, rect, bank, ids, n, center, raw):
    from art_review import REVIEW_OFFSETS, confirm_art
    cid, score, lead, _ = center
    if score < .53 or (lead < .06 and score < .66):
        return False
    result = {(0,0):center}
    for dx,dy in REVIEW_OFFSETS[1:]:
        shifted = tuple(z+(dy if k%2 else dx) for k,z in enumerate(rect))
        result[(dx,dy)] = battle_art_rank(crop(shifted),bank,ids,n)
    canonical = [(xy,key,v,sep) for xy,(key,v,sep,_) in result.items()]
    if confirm_art(canonical,peak=.80,margin=.16,votes=3,
                   support=.72,support_margin=.11):
        return True
    # Cross-check against independently captured thumbnails. A single strong
    # template score cannot override a different canonical candidate.
    if catalog_art_confirms(raw,cid,score,lead) and confirm_art(
            canonical,peak=.56,margin=.09,votes=3,support=.53,support_margin=.08):
        return True
    # Real screenshot exemplars are keyed by card ID in data, not an allowlist
    # in code. Corroborate in several different crops with canonical agreement.
    templates = battle_art_extra().get(cid)
    if templates is not None and lead >= .10:
        sampled = []
        for xy,(key,value,gap,vec) in result.items():
            if key==cid and value>=.53 and gap>=.10:
                sampled.append((xy,key,float(np.max(templates @ vec.T)),gap))
        if confirm_art(sampled,peak=.895,margin=.10,votes=3,
                       support=.86,support_margin=.10):
            return True
    return False


def borderline_zh_level(lum,x,y,s,tx,ty,raw,shift=(0,0)):
    """For an accepted near-miss, take the best localized read, not a vote."""
    level=raw.get("level")
    rank=raw.get("level_suggestions",[])
    if (type(level) is not int or not .625<=raw.get("level_score",0)<.66
        or len(rank)<2 or str(rank[0][0])!=str(level) or rank[0][1]-rank[1][1]<.055):
        return None
    bank=level_zh_bank()
    if not bank:return None
    best=(-1.,None)
    offsets=[(0,0),(-2,0),(2,0),(0,2),(0,-2),(-2,2),(2,2),(-2,-2),(2,-2),(0,4),(-2,4),(2,4),(0,-4)]
    ax,ay=shift
    if ax or ay:
        offsets += [(ax+i,ay+j) for i,j in ((0,0),(-2,0),(2,0),(0,-2),(0,2))]
    for dx,dy in dict.fromkeys(offsets):
        rect=((x+3+dx)*s+tx,(y+50+dy)*s+ty,(x+53+dx)*s+tx,(y+69+dy)*s+ty)
        winner,score=score_ocr(warp(lum,rect,(80,32)),bank,4)[0]
        if score>best[0]:
            best=(score,int(winner))
    return (best[1],best[0]) if best[0]>=.66 else None



def read_by_title(pixels, catalog, rows):
    try:
        return battle_cards(pixels,catalog,rows)
    except ValueError as initial:
        from battle_hant import read as read_hant
        try:
            return read_hant(pixels,rows)
        except (FileNotFoundError,ValueError):
            raise initial from None


def _has_leading_one(p):
    # The pale vertical stroke persists into both halves and is narrower
    # than the final digit. Don't use a suffix vote to infer the first digit.
    a=np.asarray(p,dtype=float)
    for x in range(57,65):
        col=a[5:25,x]
        low,high=np.percentile(col,(20,80))
        if high<110 or high-low<33:continue
        idx=np.flatnonzero(col>=max(97,low+.47*(high-low)))
        if len(idx)>=10 and idx[0]<=8 and idx[-1]>=13:
            if any(np.count_nonzero((idx>=y)&(idx<y+11))>=10 for y in range(1,9)):
                return True
    return False


def _two_enclosed_bowls(p):
    a=np.asarray(p[5:24,61:74],dtype=float)
    a-=np.percentile(a,20)
    contrast=np.percentile(a,94)
    if contrast<27:return False
    dark=a<max(13.,contrast*.35)
    seen=set(); centers=[]
    for y,x in zip(*np.where(dark)):
        if (y,x) in seen:continue
        seen.add((y,x)); stack=[(y,x)]; pts=[]; edge=False
        while stack:
            r,c=stack.pop();pts.append((r,c))
            edge |= r in (0,18) or c in (0,12)
            for rr,cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
                if 0<=rr<19 and 0<=cc<13 and dark[rr,cc] and (rr,cc) not in seen:
                    seen.add((rr,cc));stack.append((rr,cc))
        if not edge and len(pts)>=3:
            centers.append((sum(r for r,c in pts)/len(pts),sum(c for r,c in pts)/len(pts)))
    return any(3<=u<=10 and 10<=l<=17 and 5<=l-u<=10 and abs(ux-lx)<=3
               for u,ux in centers for l,lx in centers)


def _shape_agrees(patches, classify, wanted, minimum):
    shapes=[classify(p) for p in patches]
    return (shapes[0]==wanted and shapes.count(wanted)>=minimum
            and all(q is None or q==wanted for q in shapes))


def recover_unread_zh_level(lum,x,y,s,tx,ty,raw):
    """Recover missing values only, from stable independent numeric evidence."""
    whole,digits=audit_level_banks()
    if not whole or not digits:return None
    offsets=((0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,-1),(-1,1),(1,1))
    patches=[warp(lum,((x+3+dx)*s+tx,(y+50+dy)*s+ty,
                        (x+53+dx)*s+tx,(y+69+dy)*s+ty),(80,32)) for dx,dy in offsets]
    votes=[]
    for p in patches:
        (w,v),(_,second)=score_ocr(p[:,51:78],digits,3)[:2]
        votes.append((int(w),v,v-second))
    wanted=votes[0][0]
    if wanted not in (5,6,7,8,13,14,15):return None
    (label,ls),(runner,rs)=score_ocr(patches[0],whole,4)[:2]
    same=[(v,g) for w,v,g in votes if w==wanted]
    peak=max(v for v,g in same)
    raw_rank=raw.get('level_suggestions',[])
    if wanted in (5,6):
        pair=[(str(k),v) for k,v in raw_rank[:3]]
        if (pair and pair[0][1]>=.65 and {k for k,v in pair}&{'5','6'}
                and label in ('5','6') and ls>=.65
                and len(same)>=5 and peak>=.84
                and sum(v>=.80 and g>=.12 for v,g in same)>=4
                and not any(w!=wanted and v>=.80 and g>=.13 for w,v,g in votes)
                and _shape_agrees(patches,lambda p:_level56_strokes(p[:,51:78]),wanted,5)):
            return wanted,peak,'unread_56_stroke'
    if wanted==7:
        if (len(same)==9 and label=='7' and ls>=.67 and ls-rs>=.10 and peak>=.79
                and sum(v>=.77 and g>=.20 for v,g in same)>=5):
            return wanted,peak,'consistent_single_digit'
    if wanted==8 and s<=.80:
        if (len(same)==9 and label=='8' and {runner,str(raw_rank[0][0]) if raw_rank else ''}&{'6','9'}
                and ls>=.64 and peak>=.78 and sum(v>=.75 and g>=.145 for v,g in same)>=6
                and _two_enclosed_bowls(patches[0]) and sum(_two_enclosed_bowls(p) for p in patches[:5])>=3):
            return wanted,peak,'two_bowls'
    if wanted==14 and s<=.80:
        if (len(same)==9 and label=='14' and ls>=.70 and ls-rs>=.07
                and peak>=.86 and sum(v>=.84 and g>=.14 for v,g in same)>=3
                and sum(_has_leading_one(p) for p in patches)>=5):
            return wanted,peak,'confirmed_two_digits'
    if wanted in (13,15) and s<=.80:
        pair=[(str(k),v) for k,v in raw_rank[:2]]
        if ({k for k,v in pair}!={'13','15'} or pair[0][1]<.65 or pair[0][1]-pair[1][1]>.06
                or {label,runner}!={'13','15'} or len(same)<7 or peak<.82
                or any(w not in (wanted,1) and v>=.77 for w,v,g in votes)):
            return None
        from level_135 import stroke_vote
        def polarity(p):
            q=stroke_vote(p)
            return q[0] if q else None
        if _shape_agrees(patches,polarity,wanted,5):
            return wanted,peak,'unread_final_glyph'
    return None


def _recover_missing_hq(winner,candidates):
    """Borrow only agreeing HQ evidence, not the alternate card results."""
    _,_,_,result,form=winner
    if form['language']!='zh' or form['scale']>.80 or len(candidates)<2:return result
    data,issues,debug=result
    for i,p in enumerate(data['players']):
        if p['hq'] is not None:continue
        hint=form['players'][i]
        if not isinstance(hint.get('hq'),int) or hint.get('hq_score',0)<.80:continue
        evidence=[]
        for _,_,_,alternate,alt_form in candidates:
            if alternate is result or alt_form['language']=='zh':continue
            other=alternate[0]['players'][i]
            # Match the same participant using confidently recognized card art.
            if sum(debug[8*i+j][1]==alternate[2][8*i+j][1] and
                   min(debug[8*i+j][2],alternate[2][8*i+j][2])>=.74 for j in range(8))<6:
                continue
            if other['hq'] is not None:evidence.append(other['hq'])
        if evidence and set(evidence)=={hint['hq']}:
            p['hq']=hint['hq']
            data.setdefault('hq_audit',{})[POS[i]]={'level':hint['hq'],'source':'alternate_geometry'}
            msg=POS[i]+chr(22823)+chr(26412)
            if msg in issues:issues.remove(msg)
    return result



def report(path,rows):
    from battle_markers import find
    from battle_hant import read as read_hant
    from read_image import english_battle_cards
    if isinstance(path,Image.Image):
        im=path.convert('RGB')
    else:
        with Image.open(path) as source:
            im=source.convert('RGB')
    pixels=np.asarray(im);lum=gray(pixels);catalog=Catalog(ASSETS)
    candidates=[]
    def consider(form):
        result=read_slots(im,lum,form)
        _,issues,debug=result
        strong=min(sum(t[2]>=.74 for t in debug[a:a+8]) for a in (0,8))
        geometry=grid_score(lum,form["scale"],*form["origin"],form["language"]!="zh")
        missing=sum(i.endswith(("等级","卡面")) for i in issues)
        missing += sum(v.get('ruling') in ('consistent_single_digit','two_bowls','confirmed_two_digits','unread_final_glyph','unread_56_stroke') for v in result[0].get('level_audit',{}).values())
        if strong>=5:
            candidates.append((missing,geometry,strong,result,form))

    def candidate_frame(item):
        kind,(sc,ox,oy,confidence)=item
        if kind=='wide':
            from read_image import refine_panel
            sc,ox,oy=refine_panel(pixels,sc,ox,oy,rows)
        return grid_score(lum,sc,ox,oy,kind=='compact'),confidence

    for profile,anchor in sorted(find(pixels),key=candidate_frame,reverse=True):
        if profile=='wide':
            forms=[battle_cards(pixels,catalog,rows,anchor=anchor)]
        else:
            forms=[english_battle_cards(pixels,catalog,rows,*anchor),read_hant(pixels,rows,anchor)]
        def label_quality(form):
            labels=[c for player in form['players'][:2] for c in player['cards']]
            return (sum(c['level'] is not None for c in labels),sum(c['level_score'] for c in labels))
        consider(max(forms,key=label_quality))
    # A title fit is another candidate, especially on a small/cropped screenshot.
    # Retain the fast marker path for a full-size, fully recognized frame grid.
    if pixels.shape[1]>=640 and len(candidates)==1 and candidates[0][0]==0 and candidates[0][1]>=40:
        return candidates[0][3]
    try:
        title=read_by_title(pixels,catalog,rows)
    except ValueError:
        if not candidates:raise
    else:
        consider(title)
        if not candidates:return read_slots(im,lum,title)
    return _recover_missing_hq(max(candidates,key=lambda c:(-c[0],c[2],c[1])),candidates)


def read_slots(im,lum,d):
    en=d['language'] in ('en','zh-hant'); s=d['scale'];tx,ty=d['origin']
    xx,yy=(EN_CARD_X,EN_CARD_Y) if en else (CARD_X,CARD_Y)
    def crop(rect):
        return im.crop(tuple(round(v*s+(tx if i%2==0 else ty)) for i,v in enumerate(rect)))
    bank,ids,n=art_bank()
    from card_constraints import commander_faction, portrait_crop, frame_rarity, constrained_review
    from analyze import apk_data
    card_catalog=apk_data()['CardData']
    players=[];issues=[];debug=[];audit={}
    for i,p in enumerate(d['players']):
        cards=[]; phq=p['hq']; side=i%2; rank=i//2
        hx,hy=(EN_HQ_CENTERS if en else HQ_CENTERS)[i]
        dx,dy=(12,9) if en else (14,11)
        bounds=((hx-dx)*s+tx,(hy-dy)*s+ty,(hx+dx)*s+tx,(hy+dy)*s+ty)
        hint=p["hq"] if p.get("hq_score",0)>=.80 else None
        verified,score,gap=read_hq(lum,bounds,en,near_hint=hint)
        if verified is None and .76 <= score and gap >= .065:
            trials=[]
            for ox,oy in ((2,0),(-2,0),(0,2),(0,-2),(2,2),(-2,2),(2,-2),(-2,-2)):
                shifted=tuple(v+s*(ox if j%2==0 else oy) for j,v in enumerate(bounds))
                val,strength,lead=read_hq(lum,shifted,en)
                if val is not None and strength>=.85 and lead>=.105:
                    trials.append((val,strength,lead))
            if len(trials)>=2 and len({q[0] for q in trials})==1:
                best=max(trials,key=lambda q:q[1])
                if best[1]>=.89 and best[2]>=.115:
                    verified,score,gap=best
        if verified is None and d["language"] == "en" and .60 <= score < .76 and gap >= .09:
            close=[]
            for ox,oy in ((2,0),(-2,0),(0,2),(0,-2),(2,2),(-2,2),(2,-2),(-2,-2)):
                shifted=tuple(v+s*(ox if j%2==0 else oy) for j,v in enumerate(bounds))
                val,strength,lead=read_hq(lum,shifted,True)
                if val is not None and strength>=.78:
                    close.append((val,strength,lead))
            if len(close)>=4 and len({q[0] for q in close})==1:
                reliable=[q for q in close if q[1]>=.81 and q[2]>=.12]
                if len(reliable)>=3:
                    verified,score,gap=max(reliable,key=lambda q:q[1])
        if (verified is None and d["language"]=="zh" and s>=1.25
                and .84 <= score and .045 <= gap < .105):
            # Narrow fallback for a high-scoring Chinese 13/15 badge near miss.
            # Competing results disqualify it; the main pass keeps its thresholds.
            from hq_ocr import reference_bank
            observed,_=reference_bank(False)
            ranking=score_ocr(warp(lum,bounds,(42,32)),observed,4)
            if ranking[0][0]=="13" and "15" in {k for k,_ in ranking[1:3]}:
                certain=[]
                for ox,oy in ((x,y) for x in (-2.5,2.5) for y in (-1,0,1)):
                    shifted=tuple(v+s*(ox if j%2==0 else oy) for j,v in enumerate(bounds))
                    value,peak,lead=read_hq(lum,shifted,False)
                    if value is not None and peak>=.85 and lead>=.10:
                        certain.append((value,peak,lead,ox))
                votes=[x for x in certain if x[0]==13 and x[1]>=.90 and x[2]>=.125]
                if len(votes)>=3 and len({x[3] for x in votes})==2 and all(x[0]==13 for x in certain):
                    verified,score,gap=max(votes,key=lambda x:x[1])[:3]
        if verified is None:
            retry=review_hq(lum,bounds,en,s,score,gap)
            if retry is not None:
                verified,score,gap=retry
        if verified is not None:
            phq=verified
        elif en or not isinstance(phq,int) or p.get('hq_score',0)<.68 or score>=.76:
            issues.append(POS[i]+chr(22823)+chr(26412))
            phq=None
        faction=None
        checked_faction=False
        for k,raw in enumerate(p['cards']):
            x=xx[side*4+k%4];y=yy[rank*2+k//4]
            art_rect = ((x+3,y+3,x+46,y+46) if en else
                        (x+4.5,y+4.5,x+53.5,y+53.5))
            art = battle_art_rank(crop(art_rect),bank,ids,n)
            cid, art_score, lead, _ = art
            lev=raw['level']
            level_score=raw.get('level_score',0)
            if d['language']=='en' and lev is None and max_bank():
                bounds=tuple(v*s+(tx if i%2==0 else ty) for i,v in enumerate(english_number_rect(x,y)))
                value=english_battle_max_score(lum,bounds,s,max_bank())
                if value>=.80:lev=15; level_score=value
            if not en and (lev is None or lev<=9 or level_score<.76):
                recovered=recovered_zh_level(lum,x,y,s,tx,ty)
                if recovered:lev,level_score=recovered
            art_ok=art_score>=.74 and lead>=.12
            if not art_ok:
                from card_constraints import refs
                if refs():
                    if not checked_faction:
                        faction=commander_faction(portrait_crop(crop,hx,hy,bool(side),en))
                        checked_faction=True
                    rarity=frame_rarity(crop,x,y,en)
                    art_ok=constrained_review(crop,art_rect,bank,ids,n,art,raw,
                        review_battle_art,battle_art_rank,faction,rarity,k,card_catalog)
                else:
                    art_ok=review_battle_art(crop,art_rect,bank,ids,n,art,raw)
            if art_ok and not en and level_score<.66:
                shift=local_offset(lum,x,y,s,tx,ty,False)
                backed=borderline_zh_level(lum,x,y,s,tx,ty,raw,shift)
                if backed:lev,level_score=backed
            if art_ok and not en and (lev is None or level_score<.78):
                digits=recover_wide_digits(lum,x,y,s,tx,ty,lev)
                if digits:lev,level_score=digits
                elif s<=.80:
                    digits=recover_wide_digits(lum,x,y,s,tx,ty,lev,small=True)
                    if digits:lev,level_score=digits
                    elif lev is None:
                        digits=recover_wide_digits(lum,x,y,s,tx,ty,lev,rare=True)
                        if digits:lev,level_score=digits
            elif art_ok and not en and lev in (6,9):
                # The repeated Chinese prefix can hide high-confidence 6/8 confusions.
                digits=recover_wide_digits(lum,x,y,s,tx,ty,lev)
                if digits and digits[0]==8 and digits[1]>=.85:
                    lev,level_score=digits
            center=x+(24 if en else 28)
            # Battle reports place the only possible Ace in the first slot.
            ace,ambiguous,points=(crown_mark(crop((center-9,y-11,center+9,y+3)))
                                  if k==0 else (False,False,0))
            slot=POS[i]+('上' if k<4 else '下')+str(k%4+1)
            if en and raw.get('level_audit') is not None:
                audit[slot+'等级'] = raw['level_audit']
            if art_ok and not en:
                lev, level_score, check = audit_zh_level(lum,x,y,s,tx,ty,raw,lev,level_score)
                if check is not None:
                    audit[slot+'等级'] = check
            if art_ok and not en and lev is None and raw.get('level') is None:
                repaired=recover_unread_zh_level(lum,x,y,s,tx,ty,raw)
                if repaired:
                    lev,level_score,reason=repaired
                    audit[slot+chr(31561)+chr(32423)]={'level':lev,'score':round(level_score,3),'ruling':reason}
            debug.append((slot,cid,round(art_score,2),lev,round(points),level_score))
            if not art_ok:
                issues.append(slot+'卡面')
            if lev is None or level_score<.66:
                issues.append(slot+'等级')
            if ambiguous:
                issues.append(slot+'王牌')
            cards.append(dict(card_id=cid,level=lev,ace=ace))
        player=dict(hq=phq,cards=cards)
        strip=nickname_strip(im,s,tx,ty,hx,hy,bool(side))
        if strip is not None:player["nickname_strip"]=strip
        players.append(player)
    return {'players':players,'level_audit':audit},issues,debug

if __name__=='__main__':
    import sys
    result,issues,debug=report(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 2)
    print(result)
    print('issues',issues)
    print(debug)
