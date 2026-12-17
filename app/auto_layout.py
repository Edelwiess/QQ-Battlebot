
from pathlib import Path
from level_review import review as review_level
from PIL import Image, ImageOps
import numpy as np
from read_image import gray, rgb, locate_anchor, Catalog, ASSETS, deck_cards, warp, score_ocr, read_number, make_digit_words
from scan import report, feature, relative, art_bank

DECK_EN = Path(__file__).with_name("deck-footer-en.png")

def choose_battle(debug):
    def strong(start,stop):
        return sum(x[2]>=.74 for x in debug[start:stop])
    if len(debug)!=32 or min(strong(0,8),strong(8,16))<5:
        return None
    left,right=strong(16,24),strong(24,32)
    if min(left,right)>=3: return 2
    if max(left,right)<=1: return 1
    return None

def auto_report(path, hq=None):
    # Use camera metadata first; QQ can strip it or leave an actual upside-down raster.
    with Image.open(path) as source:
        im=ImageOps.exif_transpose(source).convert('RGB')
    if min(im.size)<260:
        raise ValueError("截图太小，请发完整截图。")
    try:
        return read_orientation(im,hq)
    except ValueError as first:
        try:
            kind,data,issues=read_orientation(im.transpose(Image.Transpose.ROTATE_180),hq)
        except ValueError:
            raise first from None
        data["image_rotation"]=180
        return kind,data,issues

def read_orientation(im,hq):
    kind,data,issues=classify(im,hq)
    if kind=="deck" and sum(i.endswith("卡面") for i in issues)>=4:
        raise ValueError("没有在卡组页识别到足够多的卡面。")
    return kind,data,issues

def classify(im,hq):
    arr=np.asarray(im)
    if DECK_EN.is_file():
        try:
            s,x,y,score=locate_anchor(arr,gray(rgb(DECK_EN)),709,(308,956),"Average MP Cost")
        except ValueError:
            pass
        else:
            if score>=.66:
                return 'deck',*english_deck(im, s,x,y,hq)
    try:
        d=deck_cards(arr,Catalog(ASSETS),None)
    except ValueError:
        pass
    else:
        if d["layout_score"]>=.58:
            return 'deck',*finish_deck(im,d,hq)
    data, issues, debug=report(im,2)
    rows=choose_battle(debug)
    if rows is None:
        raise ValueError("没能区分单挑和双打，请发包含双方卡牌的完整部队信息截图。")
    if rows==1:
        data,issues,debug=report(im,1)
    return ('1v1' if rows==1 else '2v2'), data, issues

def match_art(patch, allowed_cost=None):
    bank,ids,n=art_bank()
    variants=[(0,0,1,1),(.05,.03,.95,.98),(.08,.10,.96,1),(.03,.13,.96,1)]
    vec=np.stack([feature(relative(patch,r)) for r in variants])
    sims=(bank@vec.T).reshape(len(ids),n,-1).max(axis=(1,2))
    from analyze import apk_data
    costs=apk_data()['CardData']
    if allowed_cost is not None:
        sims=np.array([v if costs[c].get('mpCost')==allowed_cost or costs.get(c+'_Ace',{}).get('mpCost')==allowed_cost else -.1 for c,v in zip(ids,sims)])
    extra=DECK_EN.with_name('deck-art-en.npz')
    if extra.is_file():
        with np.load(extra) as refs:
            for cid in refs.files:
                if cid in ids and (allowed_cost is None or costs[cid].get('mpCost')==allowed_cost):
                    similarity=float(np.max(refs[cid]@vec.T))
                    if similarity>=.84:
                        j=ids.index(cid)
                        sims[j]=max(sims[j],similarity)
    a,b=np.argsort(sims)[-2:][::-1]
    return ids[a],float(sims[a]),float(sims[a]-sims[b])

def finish_deck(im,d,hq):
    from deck_level_zh import read as read_level
    from deck_hq import read_deck_hq
    s=d["scale"]; dx,dy=d["origin"]
    raw=d['players'][0]
    lum=gray(np.asarray(im))
    for k,card in enumerate(raw["cards"]):
        x=(32+183.6*(k%4))*s+dx
        y=(396+252*(k//4))*s+dy
        value,audit=read_level(lum,x,y,s,detail=True)
        if value is not None or (audit and audit["ruling"]=="unresolved"):card["level"]=value
        if audit is not None:card["level_audit"]=audit
    if raw["hq"] is None and hq is None:
        raw["hq"]=read_deck_hq(lum)
    return read_deck_slots(im,s,dx,dy,raw,False,hq)

def english_max_patch(lum,s,dx,dy,idx,ox=0,oy=0):
    x=61+164*(idx%4)+ox
    y=650+222*(idx//4)+oy
    return warp(lum,(dx+x*s,dy+y*s,dx+(x+100)*s,dy+(y+28)*s),(100,28))


def english_deck(im,s,dx,dy,hq):
    from deck_hq import read_deck_hq
    lum=gray(np.asarray(im))
    hq_read=read_deck_hq(lum,allow_suffix_override=True)
    with np.load(DECK_EN.with_name('deck-digits-en.npz')) as f:
        lv={k:f[k] for k in f.files}
    max_bank={}
    max_path=DECK_EN.with_name('deck-max-en.npz')
    if max_path.is_file():
        with np.load(max_path) as f:max_bank={'max':f['max']}
    nine_path=DECK_EN.with_name('deck-level-en-nine.npz')
    nine=None
    if nine_path.is_file():
        with np.load(nine_path,allow_pickle=False) as z:
            nine=({'9':z['digit']},{'9':z['word']})
    cards=[]
    for idx in range(8):
        x=(126+161*(idx%4))*s+dx; y=(652+222*(idx//4))*s+dy
        candidates=[]
        for ox in (-3,0,3):
            for oy in (-3,0,3):
                patch=warp(lum,(x+ox*s,y+oy*s,x+(40+ox)*s,y+(24+oy)*s),(40,24))
                candidates.append(dict(score_ocr(patch,lv,2)))
        ranked=sorted(((k,max(c[k] for c in candidates)) for k in lv),key=lambda x:x[1],reverse=True)
        a,b=ranked[:2]
        level=int(a[0]) if a[1]>=.72 and a[1]-b[1]>=.05 else None
        strength=a[1]
        confirmed_max=False
        if max_bank and (level is None or strength<.82):
            max_score=max(score_ocr(english_max_patch(lum,s,dx,dy,idx,u,v),max_bank,3)[0][1]
                          for u,v in ((0,0),(0,2),(0,-2),(-2,0),(2,0)))
            if level is None and .81<=max_score<.84:
                # Keep the same threshold: wider horizontal review of borderline text.
                for horizontal in (-6,6):
                    scores=[score_ocr(english_max_patch(lum,s,dx,dy,idx,horizontal,v),max_bank,3)[0][1]
                            for v in (-2,0,2)]
                    if min(scores)>=.84:
                        max_score=max(max_score,max(scores))
            if max_score>=.84:
                level,strength=15,max_score
                confirmed_max=True
        audit=None
        # A confirmed Max Level is a separate text class, not a numeric candidate.
        if not confirmed_max:
            evidence={(ox,oy):sorted(((int(key),float(value)) for key,value in c.items()),
                                    key=lambda pair:pair[1],reverse=True)
                      for (ox,oy),c in zip(((u,v) for u in (-3,0,3) for v in (-3,0,3)),candidates)}
            crops=((0,0),(-3,0),(3,0),(0,-3),(0,3))
            level,strength,audit=review_level(lambda u,v:evidence[u,v],evidence[0,0],level,strength,
                                              offsets=crops,high=.91,trigger=.86,minimum=.86,
                                              margin=.16,peak=.93)
        if level is None and nine is not None:
            # Single-digit fallback: require both number-region and full Level 9 evidence.
            digit_ref,word_ref=nine
            offsets=((0,0),(-3,0),(3,0),(0,-3),(0,3))
            digit_scores=[]
            word_scores=[]
            for ox,oy in offsets:
                patch=warp(lum,(x+ox*s,y+oy*s,x+(40+ox)*s,y+(24+oy)*s),(40,24))
                digit_scores.append(score_ocr(patch,digit_ref,2)[0][1])
                word_scores.append(score_ocr(english_max_patch(lum,s,dx,dy,idx,ox,oy),word_ref,3)[0][1])
            if (digit_scores[0]>=.84 and sum(v>=.84 for v in digit_scores)>=2
                    and word_scores[0]>=.66 and sum(v>=.66 for v in word_scores)>=3
                    and max(digit_scores)-a[1]>=.15):
                level,strength=9,max(digit_scores)
                audit={'ruling':'english_deck_level9','level':9,'digits':digit_scores,'whole':word_scores}
        cards.append(dict(level=level,level_score=strength,level_audit=audit))
    return read_deck_slots(im,s,dx,dy,dict(cards=cards,hq=hq_read),True,hq)

def read_deck_slots(im,s,dx,dy,raw,en,hq):
    from analyze import apk_data
    from scan import gold
    from art_review import REVIEW_OFFSETS, confirm_art
    costs=apk_data()['CardData']
    issues=[]; cards=[]; level_audit={}
    for idx,r in enumerate(raw['cards']):
        x,y=((32+164*(idx%4),499+245*(idx//4)) if en else (32+183.6*(idx%4),396+252*(idx//4)))
        def crop(a,b,c,d):
            return im.crop(tuple(round(t) for t in (dx+(x+a)*s,dy+(y+b)*s,dx+(x+c)*s,dy+(y+d)*s)))
        rect=(9,10,147,149) if en else (9,10,154,160)
        art=crop(*rect)
        cost=r.get('cost') if r.get('fee_source')=='ocr' else None
        card,score,margin=match_art(art,cost)
        slot=('上' if idx<4 else '下')+str(idx%4+1)
        if r.get('level_audit') is not None:level_audit['卡组'+slot+'等级']=r['level_audit']
        if score<.63 or margin<.028:
            # Recheck the same slot; do not re-fit the deck, change the fee hint
            # or confirm a different card only because one shifted patch peaks.
            trials=[((0,0),card,score,margin)]
            for ax,ay in REVIEW_OFFSETS:
                if not (ax or ay):continue
                u,v=2*ax,2*ay
                shifted=tuple(n+(v if j%2 else u) for j,n in enumerate(rect))
                trials.append(((ax,ay),*match_art(crop(*shifted),cost)))
            if en:
                trials.append(((0,5),*match_art(crop(12,23,141,146),cost)))
            recovered=confirm_art(trials,peak=.70,margin=.10)
            if recovered is not None and recovered[0]==card:
                card,score,margin=recovered
        if en and idx>=4 and (score<.63 or margin<.028):
            # The English level and crown rows are 222 px apart. Some art
            # references were captured at the legacy 245 px stride; keep
            # successful matches but confirm near misses at the actual row.
            aligned=(y-23)
            def aligned_art(box):
                a,b,c,d=box
                return match_art(im.crop(tuple(round(v) for v in
                    (dx+(x+a)*s,dy+(aligned+b)*s,dx+(x+c)*s,dy+(aligned+d)*s))),cost)
            checks=[((0,0),*aligned_art(rect))]
            for ax,ay in REVIEW_OFFSETS:
                if ax or ay:
                    u,v=2*ax,2*ay
                    checks.append(((ax,ay),*aligned_art(tuple(n+(v if j%2 else u)
                                   for j,n in enumerate(rect)))))
            fixed=confirm_art(checks,peak=.74,margin=.10,support=.69)
            if fixed is not None and fixed[0]==card:
                card,score,margin=fixed
        if score<.63 or margin<.028:issues.append(slot+'卡面')
        if r['level'] is None:issues.append(slot+'等级')
        # Deck badges are centered gold/gray diamonds above the artwork.
        if en:
            # The badge rows are 222 px apart even though the art crops use
            # 245 px. Keep the second badge crop above the card illustration.
            lift=23*(idx//4)
            ace=bool(gold(crop(70,-7-lift,90,11-lift))>115*s*s)
        else:
            ace=bool(gold(crop(61,-13,99,16))>100*s*s)
        if ace and card+'_Ace' not in costs:
            issues.append(slot+'王牌')
        cards.append(dict(card_id=card,level=r['level'],ace=ace))
    if sum(r['ace'] for r in cards)>1:
        issues.append('王牌标记')
    return dict(players=[dict(hq=(hq[0] if hq and len(hq)==1 else raw['hq']),cards=cards)],level_audit=level_audit),issues
