"""Split nominal DPS by game weapon targeting, not by inferred combat uptime."""
import argparse
from collections import defaultdict
from math import ceil
import json
from pathlib import Path

from summon_stats import SUMMON_CARDS, TARGETS, apk_data, parse_units, summon_profile


def classify(targets):
    t = set(targets)
    if t == {"building"}:
        return "building_specialist"
    if "infantry" not in t and t & {"light", "heavy"}:
        return "armor_specialist"
    if "infantry" in t and "heavy" not in t:
        return "infantry_specialist"
    if t == set(TARGETS):
        return "all_target"
    return "mixed"


def weapon_profile(w, level):
    interval = w.get("atkSpeed", 0)
    if w.get("targetTeam") != 1 or not interval:
        return None
    targets = [t for i,t in enumerate(TARGETS) if not w.get("ignore", 0) & (1 << i)]
    dmg = {t: max(0, w.get(t, [0]*15)[level-1]) * (w.get("projectileCount") or 1)
           / interval if t in targets else 0 for t in TARGETS}
    if not any(dmg.values()):
        return None
    return dict(weapon=w["id"], targets=targets, role=classify(targets),
                dps=dmg, range=w.get("atkRangeMax"), cycle_seconds=interval)


# Estimate one repeatable barrage, not four full hits against one target.
_MARCKS_CYCLE = 6.5
_MARCKS_INFANTRY = ("US_RifleMan", "GE_Volksgrenadier", "SU_Conscript",
                    "US_Ranger", "SU_GuardianTroops")
_MARCKS_LIGHT = ("US_Jeep", "SU_BA64", "US_M8GreyHound", "GO_Sdkfz2342")

def marcks_support_profile(data, cid, level):
    uid = "GE_SignalSmoke_Ace" if cid.endswith("_Ace") else "GE_SignalSmoke"
    w = data["WeaponData"][data["UnitData"][uid]["weapon"]]
    i = level - 1
    # Two inner-ring plus two half-damage outer-ring hits.
    effective_rounds = w["projectileCount"] * (1 + w["splashAtkRate"][1]) / 2
    def benchmark(cards, target):
        nominal = w[target][i] * effective_rounds
        def capped(card):
            return sum(n * min(data["UnitData"][unit]["hp"][i], nominal)
                       for unit,n in parse_units(data["CardData"][card]["unit"]))
        return sum(capped(card) for card in cards) / len(cards)
    volley = dict(infantry=benchmark(_MARCKS_INFANTRY, "infantry"),
                  light=benchmark(_MARCKS_LIGHT, "light"),
                  heavy=w["heavy"][i] * effective_rounds,
                  building=0)
    return dict(weapon=w["id"], unit=cid, count=1, stage="support_estimate",
                slot="support_fire", targets=list(TARGETS), role="all_target",
                dps={t:v/_MARCKS_CYCLE for t,v in volley.items()},
                effective_damage_per_barrage=volley, cycle_seconds=_MARCKS_CYCLE,
                range=w.get("atkRangeMax"))

BURST_WINDOW = 8.0


def burst_profile(data, cid, level, mode):
    if cid.startswith("JP_YamatoNavalGun"):
        suffix = "_Ace" if "_Ace" in cid else ""
        if mode == "2v2" or cid.endswith("_2VS2"):
            suffix += "_2VS2"
        w = data["WeaponData"]["JP_Ski_YamatoCannon" + suffix]
        hits = w["projectileCount"] * 0.5
    elif cid in ("GE_Goliath", "GE_Goliath_Ace"):
        unit, _ = parse_units(data["CardData"][cid]["unit"])[0]
        w = data["WeaponData"][data["UnitData"][unit]["weapon"]]
        hits = 2
    else:
        return None
    targets = [t for i,t in enumerate(TARGETS) if not w.get("ignore", 0) & (1 << i)]
    damage = {t: w.get(t, [0]*15)[level-1] * hits if t in targets else 0 for t in TARGETS}
    return dict(weapon=w["id"], unit=cid, count=1, slot="burst", stage="burst_estimate",
                targets=targets, role="all_target", expected_hits=hits,
                effective_damage_per_barrage=damage, window_seconds=BURST_WINDOW,
                dps={t:v/BURST_WINDOW for t,v in damage.items()})


def building_spawn_specs(data, card_id):
    """Known timed building outputs only; keep death waves and alternatives separate."""
    c = data["CardData"].get(card_id, {})
    if c.get("cardType") != 4 or not c.get("unit"):
        return None
    for uid, _ in parse_units(c["unit"]):
        u = data["UnitData"][uid]
        if u.get("type") != 3 or not u.get("trainingUnit"):
            continue
        options = [parse_units(x) for x in u["trainingUnit"].split("|")]
        death = parse_units(u["spawnOnDeathUnit"]) if u.get("spawnOnDeathUnit") else []
        if any(v not in data["UnitData"] for group in options + [death] for v, _ in group):
            return None
        return {"periodic": options, "on_death": death, "interval": u["trainingSeconds"],
                "lifetime": u["lifeDuration"]}
    return None


def deployed_hold_hp(data, card_id, level):
    spawn = building_spawn_specs(data, card_id)
    if spawn and len(spawn["periodic"]) == 1:
        # One representative mobile wave, not the stationary factory plus its waves.
        group = spawn["periodic"][0]
    elif spawn:
        # Alternate groups: one-wave range is conservative at the lower endpoint.
        return min(sum(data["UnitData"][uid]["hp"][level-1]*n for uid,n in g)
                   for g in spawn["periodic"])
    else:
        c = data["CardData"][card_id]
        group = parse_units(c["unit"]) if c.get("unit") else []
    return sum(data["UnitData"][uid]["hp"][level-1]*n for uid,n in group)


def _wave_weapon_profile(w, level, uid):
    if uid.startswith("GE_Goliath_Spawn"):
        targets = [t for i,t in enumerate(TARGETS) if not w.get("ignore", 0) & (1 << i)]
        return dict(weapon=w["id"], targets=targets, role="all_target",
                    dps={t: w.get(t, [0]*15)[level-1]/BURST_WINDOW if t in targets else 0
                         for t in TARGETS}, cycle_seconds=BURST_WINDOW)
    p = weapon_profile(w, level)
    if p is None:
        return None
    cycle = p["cycle_seconds"]
    attacks = ceil(BURST_WINDOW / cycle)
    p["dps"] = {t:x*cycle*attacks/BURST_WINDOW for t,x in p["dps"].items()}
    return p


def card_profile(card_id, level, ace=False, summon_waves=0, mode="2v2", *, _wave=None):
    if type(level) is not int or not 1 <= level <= 15:
        raise ValueError("card level must be 1–15")
    if type(ace) is not bool:
        raise ValueError("ace must be true or false")
    data = apk_data()
    cid = card_id + "_Ace" if ace and not card_id.endswith("_Ace") else card_id
    c = data["CardData"][cid]
    rows, groups = [], []
    burst = burst_profile(data, cid, level, mode) if _wave is None else None
    if burst is not None:
        return dict(card_id=cid, level=level, name=c["names"]["CHN_S"], weapons=[burst],
                    shared_fire_groups=[], by_role={"all_target":burst["dps"]}, total=burst["dps"])
    if not c.get("unit"):
        return dict(card_id=cid, level=level, name=c["names"]["CHN_S"], weapons=[],
                    shared_fire_groups=[], by_role={}, total={t:0 for t in TARGETS},
                    excluded="一次性伤害或无直接出兵；另计")
    spawn = building_spawn_specs(data, cid) if _wave is None else None
    phases = [("deployment", parse_units(c["unit"]))] if _wave is None else [("wave_8s", _wave)]
    if spawn:
        representative = min(range(len(spawn["periodic"])),
            key=lambda i: sum(data["UnitData"][uid]["hp"][level-1]*n
                              for uid,n in spawn["periodic"][i]))
        phases.append(("wave_8s", spawn["periodic"][representative]))
    if summon_waves:
        if cid not in SUMMON_CARDS:
            raise ValueError(f"no verified summon profile for {cid}")
        s = summon_profile(cid, level)
        if summon_waves == "full":
            summon_waves = s["max_waves"]
        if type(summon_waves) is not int or not 1 <= summon_waves <= s["max_waves"]:
            raise ValueError("summon_waves exceeds supported range")
        phases.append(("reinforcements", [(u, n*summon_waves) for u,n in s["per_wave"]["units"].items()]))
    sums = defaultdict(lambda: dict.fromkeys(TARGETS, 0))
    total = dict.fromkeys(TARGETS, 0)
    for stage, units in phases:
        seen_squad = set()
        for uid,n in units:
            u = data["UnitData"][uid]
            profiles = {}
            for slot in ("weapon", "secondWeapon", "squadWeapon"):
                wid = u.get(slot)
                if not wid or (slot=="secondWeapon" and (u.get("secondWeaponUseAction") or wid=="GO_Lig_Targeting")):
                    continue
                if slot=="squadWeapon" and wid in seen_squad:
                    continue
                w = data["WeaponData"][wid]
                p = _wave_weapon_profile(w, level, uid) if stage == "wave_8s" else weapon_profile(w, level)
                if not p:
                    continue
                if slot=="squadWeapon":
                    seen_squad.add(wid)
                count = 1 if slot=="squadWeapon" else n
                p["dps"] = {t:v*count for t,v in p["dps"].items()}
                p.update(unit=uid, count=count, slot=slot, stage=stage)
                profiles[slot] = p
                rows.append(p)
            main = profiles.get("weapon")
            second = profiles.get("secondWeapon")
            if main and second and not data["WeaponData"][second["weapon"]].get("sameTimeAtk"):
                targets = sorted(set(main["targets"]) | set(second["targets"]), key=TARGETS.index)
                merged = {t:max(main["dps"][t], second["dps"][t]) for t in TARGETS}
                # Same firing channel: other eligible targets can consume that channel.
                role = classify(targets)
                groups.append(dict(unit=uid, stage=stage, role=role, targets=targets, dps=merged))
                for t,v in merged.items():
                    sums[role][t] += v
                    total[t] += v
                profiles.pop("weapon")
                profiles.pop("secondWeapon")
            for p in profiles.values():
                for t,v in p["dps"].items():
                    sums[p["role"]][t] += v
                    total[t] += v
    if cid in ("GE_Marcks", "GE_Marcks_Ace"):
        support = marcks_support_profile(data, cid, level)
        rows.append(support)
        for t,v in support["dps"].items():
            sums["all_target"][t] += v
            total[t] += v
    result = dict(card_id=cid, level=level, name=c["names"]["CHN_S"], weapons=rows,
                  shared_fire_groups=groups, by_role=dict(sums), total=total)
    if spawn:
        def describe(group):
            wave = card_profile(cid, level, mode=mode, _wave=group)
            return dict(units=group, dps=wave["total"],
                        hp=sum(data["UnitData"][uid]["hp"][level-1]*n for uid,n in group))
        result["building_spawns"] = dict(
            window_seconds=BURST_WINDOW, interval_seconds=spawn["interval"],
            lifetime_seconds=spawn["lifetime"], periodic=[describe(g) for g in spawn["periodic"]],
            on_death=describe(spawn["on_death"]) if spawn["on_death"] else None,
            representative_index=representative)
    return result


def deck_profile(cards, mode="2v2"):
    results = [card_profile(c["card_id"],c["level"],c.get("ace",False),c.get("summon_waves",0),mode) for c in cards]
    sums = defaultdict(lambda: dict.fromkeys(TARGETS, 0))
    for card in results:
        for role, values in card["by_role"].items():
            for t,v in values.items():
                sums[role][t] += v
    totals = {t:sum(v[t] for v in sums.values()) for t in TARGETS}
    return {"cards":results, "by_role":dict(sums), "total":totals}


SPECIALIST_FOR = {
    "infantry": "infantry_specialist", "light": "armor_specialist",
    "heavy": "armor_specialist", "building": "building_specialist",
}


def axis_breakdown(profile, target):
    by_role = profile["by_role"]
    dedicated = by_role.get(SPECIALIST_FOR[target], {}).get(target, 0)
    general = by_role.get("all_target", {}).get(target, 0)
    total = profile["total"][target]
    return {"total": total, "specialist": dedicated, "all_target": general,
            "other": max(0, total - dedicated - general)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", nargs="?")
    parser.add_argument("level", nargs="?", type=int)
    parser.add_argument("--ace", action="store_true")
    parser.add_argument("--deck", type=Path, help='JSON array of objects with card_id, level, optional ace and summon_waves')
    parser.add_argument("--mode", choices=("1v1", "2v2"), default="2v2")
    args = parser.parse_args()
    if args.deck:
        result = deck_profile(json.loads(args.deck.read_text(encoding="utf-8-sig")),args.mode)
    elif args.card and args.level:
        result = card_profile(args.card,args.level,args.ace,mode=args.mode)
    else:
        parser.error("provide CARD LEVEL or --deck JSON")
    result["axis_breakdown"] = {t:axis_breakdown(result,t) for t in TARGETS}
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
