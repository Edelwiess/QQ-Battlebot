"""Draw six-axis deck panels with dedicated and all-target DPS distinguished."""
import argparse
import json
from math import ceil, cos, isfinite, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from target_roles import TARGETS, axis_breakdown, deck_profile, apk_data, building_spawn_specs


def total_fee(deck):
    fee=deck.get("total_cost")
    if fee is None:
        if deck.get("coverage",8)!=8:
            raise ValueError("partial deck requires a verified fee subtotal")
        fee=8*deck["avg_cost"]
    if isinstance(fee,bool) or not isinstance(fee,(int,float)) or not isfinite(fee) or fee<=0:
        raise ValueError("invalid deck fee")
    return fee

def without_general_order(deck):
    cards=[c for c in deck["cards"] if c["card_id"] not in ("GE_Mirror","GE_Mirror_Ace")]
    if len(cards)==len(deck["cards"]):
        return deck
    facts=apk_data()["CardData"]
    fees=[]
    for card in cards:
        cid=card["card_id"]
        if card.get("ace") and not cid.endswith("_Ace"):cid+="_Ace"
        cost=facts.get(cid,{}).get("mpCost")
        if type(cost) is int and cost>0:fees.append(cost)
    if len(fees)!=len(cards) or not fees:
        raise ValueError("General's Order chart requires known cost of the fixed-fee cards")
    return dict(deck,cards=cards,total_cost=sum(fees),avg_cost=sum(fees)/len(fees),
                fee_slots=len(fees),omitted_order=True)


def hold_fee(deck):
    # Keep the existing anti-line rule: Yamato has no hold value.
    removed = deck.get("yamato_fee")
    if removed is None:
        removed = 6*sum(c["card_id"].startswith("JP_YamatoNavalGun") for c in deck["cards"])
    return total_fee(deck)-removed


def efficiency_values(profile, targets, hp, fee, hp_fee=None):
    axes=[axis_breakdown(profile,t) for t in targets]
    split=[{k:b[k]/fee for k in ("total","specialist","all_target","other")} for b in axes]
    hp_fee = fee if hp_fee is None else hp_fee
    return split,[b["total"] for b in split]+[hp/hp_fee if hp_fee>0 else 0]


def render(decks, output, font, title):
    if not decks:
        raise ValueError("provide at least one deck")
    panels = []
    for deck in decks:
        d=without_general_order(deck)
        profile = deck_profile(d["cards"],d.get("battle_mode","2v2"))
        if d["hp"] < 0 or d["avg_cost"] <= 0:
            raise ValueError("invalid HP or average cost")
        a,v=efficiency_values(profile,TARGETS,d["hp"],total_fee(d),hold_fee(d))
        panels.append((d,a,v))
    caps = [max(floor, ceil(max(p[2][i] for p in panels)/step)*step)
            for i,(floor,step) in enumerate(zip([100,120,100,80,1000],[10]*4+[100]))]
    cols = min(2,len(decks))
    rows = ceil(len(decks)/cols)
    yamato=any(hold_fee(d)<total_fee(d) for d,_,_ in panels)
    order=any(d.get("omitted_order") for d,_,_ in panels)
    burst_modes={d.get("battle_mode","2v2") for d,_,_ in panels
                 if any(c["card_id"].startswith("JP_YamatoNavalGun") for c in d["cards"])}
    goliath=any(c["card_id"].startswith("GE_Goliath") for d,_,_ in panels for c in d["cards"])
    hospital=any(c["card_id"] in ("GO_Hospital", "GO_Hospital_Ace")
                 for d,_,_ in panels for c in d["cards"])
    data=apk_data()
    spawn=any(building_spawn_specs(data,c["card_id"]) for d,_,_ in panels for c in d["cards"])
    notes_height=26*(int(yamato)+int(order)+int(bool(burst_modes) or goliath)+int(hospital)+int(spawn))
    width, height = cols*805, 189+rows*542+notes_height
    im = Image.new("RGB",(width,height),"#101a2a")
    dr = ImageDraw.Draw(im)
    def label(x,y,s,n=22,fill="#f4f7fc",anchor="la"):
        dr.text((x,y),str(s),font=ImageFont.truetype(font,n),fill=fill,anchor=anchor)
    label(40,25,title,43)
    label(40,87,"实线：总 DPS/MP　填色：专职 DPS/MP　分项：专职 / 全目标 / 其他兼打",21,"#becde0")
    for j,(d,a,v) in enumerate(panels):
        y0,col = divmod(j,cols)
        x,y = 402+805*col,365+542*y0
        color = ["#75e1ca","#ffac91"][col]
        strip=d.get("nickname_strip")
        if isinstance(strip,Image.Image):
            badge=strip.copy()
            badge.thumbnail((445,31),Image.Resampling.LANCZOS)
            im.paste(badge,(x-badge.width//2,y-226))
            coverage=d.get("coverage",8)
            if coverage<8:
                label(x+badge.width//2+12,y-223,f"{coverage}/8",21,color)
        else:
            label(x,y-228,d["name"],32,color,"ma")
        def pt(i,r):
            a0 = -pi/2+i*pi/3
            return x+121*r*cos(a0),y+121*r*sin(a0)
        for r in (.25,.5,.75,1):
            ring = [pt(i,r) for i in range(6)]
            dr.line(ring+[ring[0]],fill="#3b5169",width=2)
        for i in range(6):
            dr.line([(x,y),pt(i,1)],fill="#3b5169",width=2)
        scale = [q/c for q,c in zip(v,caps)]+[max(0,min(1,(7-d["avg_cost"])/4))]
        total = [pt(i,r) for i,r in enumerate(scale)]
        specialized = [pt(i,b["specialist"]/caps[i]) for i,b in enumerate(a)]
        # Dedicated values exist only for the first four axes. Don't imply a dedicated HP or cost.
        poly = specialized+[(x,y)]
        shade = Image.new("RGBA",im.size)
        ImageDraw.Draw(shade).polygon(poly,fill=(*bytes.fromhex(color[1:]),82))
        im.paste(shade,(0,0),shade)
        dr.line(poly+[poly[0]],fill=color,width=2)
        dr.line(total+[total[0]],fill=color,width=4)
        for i,((dx,dy),name) in enumerate(zip([(0,-191),(128,-99),(128,48),(0,139),(-128,48),(-128,-99)],
                                               ["反步兵","反轻甲","反重甲","反建筑","抗线 HP/MP", (f"基础均 MP（{d.get('fee_slots',7)}张）" if d.get("omitted_order") else "轮转平均 MP")])):
            anc = "ma" if i in (0,3) else "la" if i in (1,2) else "ra"
            label(x+dx,y+dy,name,19,"#becde0",anc)
            if i<4:
                b=a[i]
                label(x+dx,y+dy+25,f'{b["total"]:,.1f} DPS/MP',22,anchor=anc)
                label(x+dx,y+dy+57," / ".join(f"{b[k]:,.1f}" for k in ("specialist","all_target","other")),19,color,anc)
            else:
                label(x+dx,y+dy+27,f'{v[4]:,.1f}' if i==4 else f'{d["avg_cost"]:.2f} MP',24,anchor=anc)
    y = height-87-notes_height
    label(40,y,"本图共用外圈："+ " / ".join(f"{c:,}" for c in caps)+"；平均 MP 外圈 3，中心 7。",18,"#becde0")
    label(40,y+27,"火力按已确认卡组 MP 折算；抗线 MP 另见下方说明（如有）。",18,"#becde0")
    marcks = any(c["card_id"] in ("GE_Marcks", "GE_Marcks_Ace")
                 for d,_,_ in panels for c in d["cards"])
    note = ("马尔克斯支援炮击按 6.5 秒及样本有效伤害估算，仅计反步兵和反甲。"
            if marcks else "只计可主动锁定的名义 DPS；爆发、未出场召唤、命中与仇恨不作推定。")
    label(40,y+54,note,18,"#becde0")
    line_y=y+80
    if burst_modes or goliath:
        notes=[]
        if goliath: notes.append("歌莉娅按命中 2 发")
        if burst_modes: notes.append("大和炮按 50% 命中（"+"/".join(sorted(burst_modes))+"）")
        label(40,line_y,"爆发纳入火力："+ "；".join(notes)+"；统一按 8 秒折算。",18,"#becde0")
        line_y+=26
    if yamato:
        label(40,line_y,"大和炮计入火力 MP，不计入抗线 HP 或抗线 MP。",18,"#becde0")
        line_y+=26
    if order:
        label(40,line_y,"将军令不计六维，实际消耗 MP 未知；轮转仅按其余固定费用卡计算。",18,"#becde0")
        line_y+=26
    if hospital:
        label(40,line_y,"医院仅计本体抗线；出兵编制待核，暂不计出兵火力。",18,"#becde0")
        line_y+=26
    if spawn:
        label(40,line_y,"出兵：单批接敌 8 秒；抗线仅一队，不叠建筑或倒掉波次。",18,"#becde0")
    im.save(output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--title", default="卡组六维 · 火力与抗线效率")
    p.add_argument("--font",default=next((str(x) for x in map(Path,[
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "C:/Windows/Fonts/msyh.ttc"]) if x.is_file()),"NotoSansCJK-Regular.ttc"))
    a=p.parse_args()
    render(json.loads(a.input.read_text(encoding="utf-8-sig")),a.output,a.font,a.title)


if __name__=="__main__":
    main()
