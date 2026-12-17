"""Offline battle analysis for a future QQ bot; never sends a message."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ.get("LPI_SKILL_DIR", Path(__file__).resolve().parents[1]/"road-to-valor-lpi"))
sys.path.insert(1,str(ROOT/"scripts"))
from calculate import calculate, FIELD_HOSPITAL_WAVES
from render_chart import chart
from render_deck_roles import render as render_roles, total_fee
from summon_stats import apk_data,parse_units
import target_roles as roles

FUNCTIONS={"US_SupplyDepot":"building","SU_FlagBearer":"other","GO_ArmeePionier":"other",
           "SU_ZiS5B":"other","US_GuardPost":"range","SU_MPBoosterCamp":"refund",
           "JP_YamatoNavalGun":"damage"}
POSITIONS={1:["卡组"],2:["左方","右方"],4:["左上","右上","左下","右下"]}
BURST={"GE_Goliath","GE_Glider","JP_YamatoNavalGun"}

def analyze(data, out, font, crown_estimate=False):
    db=apk_data()
    inputs,panels=[],[]
    any_partial=False
    pos=POSITIONS.get(len(data["players"]))
    if not pos:
        raise ValueError("需要 1v1 或 2v2 的完整阵容")
    out.mkdir(parents=True,exist_ok=True)
    for i,q in enumerate(data["players"]):
        hq_unknown=q["hq"] is None
        if len(q["cards"])!=8 or not (hq_unknown or type(q["hq"]) is int and 1<=q["hq"]<=15):
            raise ValueError(f"{pos[i]}需确认大本与八张卡")
        known=sum(not row.get("unread",False) for row in q["cards"])
        if known<4:raise ValueError("可确认卡牌太少")
        any_partial |= known!=8
        name=pos[i]+(f"（{known}/8）" if known!=8 else "")
        # No player names from the original screenshot in group results.
        c_lpi,c_dps=[],[]
        hp=fee=fee_slots=0
        yamato_fee=0
        order_present=False
        for idx,row in enumerate(q["cards"],1):
            cid,lvl,ace=row["card_id"],row["level"],row["ace"]
            if cid=="GE_Mirror" and not row.get("fee_unknown"):
                order_present=True
                if not row.get("unread") and type(lvl) is int and 1<=lvl<=15:
                    c_lpi.append(dict(card_id=cid,level=lvl,kind="copy"))
                continue
            if row.get("unread"):
                if not row.get("fee_unknown") and isinstance(cid,str):
                    key=cid+"_Ace" if ace else cid
                    known_fee=db["CardData"].get(key,{}).get("mpCost")
                    if isinstance(known_fee,int) and known_fee>0 and cid!="GE_Mirror":
                        fee+=known_fee
                        fee_slots+=1
                        if cid=="JP_YamatoNavalGun":yamato_fee+=known_fee
                continue
            if type(lvl) is not int or not 1<=lvl<=15 or type(ace) is not bool:
                raise ValueError(f"{pos[i]}第 {idx} 格需确认等级和王牌")
            cardid=cid+"_Ace" if ace else cid
            if cid not in db["CardData"] or cardid not in db["CardData"]:
                raise ValueError(f"{pos[i]}第 {idx} 格卡名未确认")
            card=db["CardData"][cardid]
            if not card.get("mpCost"):
                raise ValueError("此卡费用未确认，暂不回报完整图")
            cost=card["mpCost"];fee+=cost;fee_slots+=1
            if cid=="JP_YamatoNavalGun":yamato_fee+=cost
            c_lpi.append(dict(card_id=cardid,level=lvl,cost=cost,kind=FUNCTIONS.get(cid,"combat")))
            c_dps.append(dict(card_id=cid,level=lvl,ace=ace))
            if cid not in BURST and card.get("unit"):
                hp+=roles.deployed_hold_hp(db,cardid,lvl)
        inputs.append(dict(name=name,hq=15 if hq_unknown else q["hq"],team=None if len(pos)==1 else ("left","right")[i%2],cards=c_lpi))
        if fee_slots==0:raise ValueError("没有可确认的卡牌费用")
        panel=dict(name=name,hp=hp,avg_cost=fee/fee_slots,total_cost=fee,cards=c_dps,
                   coverage=known,nickname_strip=q.get("nickname_strip"),
                   omitted_order=order_present,fee_slots=fee_slots,yamato_fee=yamato_fee,
                   battle_mode="1v1" if len(pos)==2 else "2v2")
        panels.append(panel)
    result=calculate(dict(baseline=15,players=inputs))
    if any_partial:result.update(comparison=None,comparison_scenarios=None)
    unknown_teams=set()
    for p,original,panel in zip(result["players"],data["players"],panels):
        if panel["coverage"]<8:p.update(relative_lpi=None,above_hq_cost_share=None)
        if panel["coverage"]<8:
            # Scenario ranges using missing card slots cannot cover all plausible copies.
            p.pop("general_order",None)
        if original["hq"] is None:
            unknown_teams.add(p["team"])
            p.update(hq="?", relative_lpi=None, above_hq_cost_share=None)
            if p.get("general_order"):
                p["general_order"]["relative_lpi_range"]=None
    for team in result["teams"]:
        if team["team"] in unknown_teams:team["average_hq"]=None
    prior=roles.weapon_profile
    def base_weapon(w, lvl):
        if w.get("suicideEndAtk") or w["id"].startswith("UK_Inf_HeavyCapture"):
            return None
        return prior(w,lvl)
    roles.weapon_profile=base_weapon
    try:
        lines=[]
        for p, panel in zip(result["players"], panels):
            profile=roles.deck_profile(panel["cards"],panel["battle_mode"])
            h=roles.axis_breakdown(profile,"heavy")
            fee=total_fee(panel)
            info=f"；火力按 {fee:g} MP（不计将军令）" if panel.get("omitted_order") else ""
            span=p.get("general_order",{}).get("common_baseline_index_range")
            base="基础等压" if panel.get("omitted_order") else "等压"
            extra=f"；复制情景 {span[0]:.2f}～{span[1]:.2f}" if span else ""
            lines.append(f'{p["name"]}：{base} {p["common_baseline_index"]:.2f}；反重甲 {h["total"]/fee:.1f} DPS/MP（专职 {h["specialist"]/fee:.1f}）'+info+extra)
            for card in profile["cards"]:
                spec=card.get("building_spawns")
                if not spec:continue
                details=f'每 {spec["interval_seconds"]:g} 秒一批'
                if len(spec["periodic"]) > 1:
                    details+="，多种产出按低血量一队估"
                if spec["on_death"]:
                    values="/".join(f'{spec["on_death"]["dps"][t]/fee:.1f}' for t in roles.TARGETS)
                    details+=f'，倒掉一批另算 {values} DPS/MP（人/轻/重/建）'
                lines.append(f'　{card["name"]}：{details}')
        if len(pos)==1 and result["players"][0]["relative_lpi"] is not None:
            own=result["players"][0]
            own_label="自身基础等压" if panels[0].get("omitted_order") else "自身等压"
            lines.append(f'大本 {own["hq"]} 级；{own_label} {own["relative_lpi"]:.2f}')
        render_roles(panels,out/"firepower.png",font,"卡组六维 · 火力与抗线效率"+(" · 缺卡初算" if any_partial else "")+(" · 王牌待确认" if crown_estimate else ""))
    finally:
        roles.weapon_profile=prior
    note="统一 15 级基准；基础部署面板，不计后续召唤与指挥特长。"
    if any_partial:
        note+="\n缺卡初算：只计已识别卡；未知 MP 不计入平均 MP，省略全队等压领先。"
    if any(p.get("omitted_order") for p in panels):
        note+="\n将军令只复制紧邻前一张打出的牌；战报无法确认对象，区间为不出及逐目标情景。"
    if crown_estimate:
        note+="\n部分王牌待确认，未确认卡按普通版初算。"
    if any(p.get("conditional_spawns") for p in result["players"]):
        hospital_note = f"野战医院：默认出 {FIELD_HOSPITAL_WAVES} 队估算，按卡等计等压，不计治疗。"
        lines.append(hospital_note)
        note += "\n" + hospital_note
    for player,panel in zip(result["players"],panels):
        player["nickname_strip"]=panel["nickname_strip"]
        player["coverage"]=panel["coverage"]
    chart(result,None,note,"勇猛之路 · 等压对比",font).save(out/"lpi.png")
    (out/"reply.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return lines

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reviewed",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--font", default=next((f for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc","C:/Windows/Fonts/msyh.ttc") if Path(f).is_file()),"NotoSansCJK-Regular.ttc"))
    a=p.parse_args()
    print("\n".join(analyze(json.loads(a.reviewed.read_text(encoding="utf-8-sig")),a.out,a.font)))
