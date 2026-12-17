"""Read summon stages and nominal combat statistics from the bundled APK data."""

import argparse
from functools import cache
import json
from pathlib import Path
import re


CHURCHILLS = {"UK_Churchill", "UK_Churchill_Ace"}
MIYAJAKIS = {"JP_Miyajaki", "JP_Miyajaki_Ace"}
LUKIN_ACE = "SU_Alexander_Ace"
SUMMON_CARDS = CHURCHILLS | MIYAJAKIS | {LUKIN_ACE}
TARGETS = ("infantry", "light", "heavy", "building")
APK_DATA = Path(__file__).resolve().parents[1] / "assets" / "road-to-valor-apk-data.json"


@cache
def apk_data():
    return json.loads(APK_DATA.read_text(encoding="utf-8"))


def parse_units(spec):
    units = []
    for part in spec.split("+"):
        match = re.fullmatch(r"\s*(\w+)\s*(?:\*\s*(\d+))?\s*", part)
        if match is None:
            raise ValueError(f"invalid APK unit group: {part}")
        units.append((match[1], int(match[2] or 1)))
    return units


def weapon_dps(weapon, level):
    return [
        0 if weapon.get("ignore", 0) & (1 << bit) else
        weapon[target][level - 1] * weapon.get("projectileCount", 1) / weapon["atkSpeed"]
        for bit, target in enumerate(TARGETS)
    ]


def group_stats(units, level):
    data = apk_data()
    hp = 0
    power = 0
    dps = [0] * len(TARGETS)
    used_squad_weapons = set()
    for unit_id, count in units:
        unit = data["UnitData"][unit_id]
        unit_hp = unit["hp"][level - 1]
        hp += unit_hp * count
        values = weapon_dps(data["WeaponData"][unit["weapon"]], level)
        if unit.get("secondWeapon") and not unit.get("secondWeaponUseAction"):
            second = data["WeaponData"][unit["secondWeapon"]]
            second_values = weapon_dps(second, level)
            values = [a + b if second.get("sameTimeAtk") else max(a, b)
                      for a, b in zip(values, second_values)]
        group_dps = [value * count for value in values]
        squad_id = unit.get("squadWeapon")
        if squad_id and squad_id not in used_squad_weapons:
            used_squad_weapons.add(squad_id)
            group_dps = [a + b for a, b in
                         zip(group_dps, weapon_dps(data["WeaponData"][squad_id], level))]
        dps = [a + b for a, b in zip(dps, group_dps)]
        # Count each unit's HP against its own output, without multiplying the
        # extra units' HP by the summoner's output or vice versa.
        power += unit_hp * sum(group_dps) / len(TARGETS)
    return {"units": dict(units), "hp": hp, "dps": dict(zip(TARGETS, dps)), "power": power}


@cache
def summon_profile(card_id, level):
    if card_id not in SUMMON_CARDS or type(level) is not int or not 1 <= level <= 15:
        raise ValueError("summon profile requires a supported card_id and integer level 1–15")
    data = apk_data()
    cards, units, weapons, effects = (data[key] for key in ("CardData", "UnitData", "WeaponData", "EffectData"))
    deployment = parse_units(cards[card_id]["unit"])
    if card_id in CHURCHILLS:
        parent = units[card_id]
        reinforcements = parse_units(parent["spawnOnEngageUnit"])
        trigger = "engage"
        interval = parent["spawnOnEngageTime"]
        limit = 1
    elif card_id in MIYAJAKIS:
        summon_weapon = weapons[units[card_id]["secondWeapon"]]
        spawn_effect = next(effects[effect_id] for effect_id in summon_weapon["selfEffectId"]
                            if effect_id and effects[effect_id]["type"] == 64)
        child_card = cards[spawn_effect["value2"][0]]
        reinforcements = parse_units(child_card["unit"])
        trigger = "periodic"
        interval = summon_weapon["atkSpeed"]
        limit = int(effects["P_Miyajaki_SpawnCount"]["value"][level - 1])
    else:
        effect = effects["Ace_SU_Alexander"]
        spawn_effect = effects[effect["value2"][0]]
        reinforcements = parse_units(cards[spawn_effect["value2"][0]]["unit"])
        trigger = "periodic"
        interval = int(effect["conditionValue"])
        limit = int(effect["duration"] // interval)
    return {
        "card_id": card_id, "level": level, "apk_version": data["source"]["versionName"],
        "trigger": trigger, "interval_seconds": interval, "max_waves": limit,
        "deployment": group_stats(deployment, level),
        "per_wave": group_stats(reinforcements, level),
    }


def summon_stage(profile, waves):
    if waves != "full" and (type(waves) is not int or waves < 0):
        raise ValueError('summon_waves must be a non-negative integer or "full"')
    count = profile["max_waves"] if waves == "full" else min(waves, profile["max_waves"])
    deployment, wave = profile["deployment"], profile["per_wave"]
    return {
        "waves": count,
        "hp": deployment["hp"] + count * wave["hp"],
        "dps": {target: deployment["dps"][target] + count * wave["dps"][target] for target in TARGETS},
        "power": deployment["power"] + count * wave["power"],
    }


def summon_index(card_id, level, reference_level, waves):
    actual = summon_stage(summon_profile(card_id, level), waves)
    reference = summon_stage(summon_profile(card_id, reference_level), waves)
    return 100 * (actual["power"] / reference["power"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card_id", choices=sorted(SUMMON_CARDS))
    parser.add_argument("level", type=int, choices=range(1, 16))
    parser.add_argument("--baseline", type=int, choices=range(1, 16), default=15)
    args = parser.parse_args()
    profile = summon_profile(args.card_id, args.level)
    result = {
        **profile,
        "baseline": args.baseline,
        "full_potential_lpi": summon_index(args.card_id, args.level, args.baseline, "full"),
        "stages": [
            {**summon_stage(profile, waves),
             "lpi": summon_index(args.card_id, args.level, args.baseline, waves)}
            for waves in range(profile["max_waves"] + 1)
        ],
    }
    print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))
