"""Calculate the Road to Valor level-pressure model from one JSON input."""

import json
import math
from pathlib import Path
import sys

from summon_stats import summon_index, summon_profile, summon_stage


COMBAT_GROWTH = {"combat": 1.21, "damage": 1.10, "unknown": 1.21}
KINDS = set(COMBAT_GROWTH) | {"range", "refund", "building", "other", "copy"}
BUILDINGS = {"range", "refund", "building"}
FIELD_HOSPITAL_IDS = frozenset({"GO_Hospital", "GO_Hospital_Ace"})
FIELD_HOSPITAL_WAVES = 3
FIELD_HOSPITAL_COST = 3


def number(value, label, minimum=0):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < minimum
    ):
        raise ValueError(f"{label} must be a finite number >= {minimum}")
    return value


def level(value, label):
    number(value, label, 1)
    if not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def prepare(data):
    baseline = level(data.get("baseline", 15), "baseline")
    players = data["players"]
    if not players:
        raise ValueError("at least one player is required")
    for player in players:
        level(player["hq"], "hq")
        if not player["cards"]:
            raise ValueError("at least one card per player is required")
        for card in player["cards"]:
            level(card["level"], "card level")
            kind = card.get("kind", "unknown")
            if kind not in KINDS:
                raise ValueError(f"unknown card kind: {kind}")
            hospital = card.get("card_id") in FIELD_HOSPITAL_IDS
            if hospital:
                kind = "combat"
                card["cost"] = FIELD_HOSPITAL_COST
                waves = card.get("hospital_waves", FIELD_HOSPITAL_WAVES)
                if type(waves) is not int or waves < 0:
                    raise ValueError("hospital_waves must be a non-negative integer")
                if "summon_waves" in card:
                    raise ValueError("Field Hospital uses hospital_waves, not summon_waves")
            elif "hospital_waves" in card:
                raise ValueError("hospital_waves requires a Field Hospital")
            if "summon_waves" in card:
                if kind not in {"combat", "unknown"}:
                    raise ValueError("summon_waves requires a combat card")
                summon_stage(summon_profile(card.get("card_id"), card["level"]), card["summon_waves"])
            if kind == "range" or kind == "refund":
                card.setdefault("cost", 2)
            if card.get("cost") is not None:
                number(card["cost"], "card cost")
            card["kind"] = kind
        if sum(c["kind"] == "copy" for c in player["cards"]) > 1:
            raise ValueError("a deck may contain at most one General's Order")
    return baseline, players


def mean(values):
    return math.fsum(values) / len(values)


def weighted(values, weights):
    denominator = math.fsum(weights)
    if not denominator:
        return None
    return math.fsum(value * weight for value, weight in zip(values, weights)) / denominator


def building(card, hq):
    hp_ratio = 1.10 ** (card["level"] - hq)
    life = card.get("life_seconds")
    hq_life = card.get("hq_life_seconds")
    parameters = [card.get(key) for key in ("hq_hp", "decay_rate", "destroy_hp")]
    if all(value is not None for value in parameters):
        hq_hp, decay_rate, destroy_hp = parameters
        if number(hq_hp, "hq_hp") == 0 or number(destroy_hp, "destroy_hp") == 0:
            raise ValueError("building HP and its destruction threshold must be positive")
        if not 0 < number(decay_rate, "decay_rate") < 1:
            raise ValueError("decay_rate must be between 0 and 1")
        decay = -math.log1p(-decay_rate)
        if life is None:
            life = max(0, math.log(hq_hp * hp_ratio / destroy_hp) / decay)
        if hq_life is None:
            hq_life = max(0, math.log(hq_hp / destroy_hp) / decay)
    result = {
        "name": card.get("name"),
        "kind": card["kind"],
        "initial_hp_ratio": hp_ratio,
        "life_seconds": None if life is None else number(life, "life_seconds"),
        "hq_life_seconds": None if hq_life is None else number(hq_life, "hq_life_seconds"),
        "cost": card.get("cost"),
    }
    if card["kind"] == "range":
        result["range_bonus"] = 1
        units = card.get("average_units")
        if units is not None and life is not None:
            result["range_unit_seconds"] = number(units, "average_units") * life
    if card["kind"] == "refund":
        refund_at = card.get("refund_at_seconds")
        result.update(
            refund=1,
            net_cost=None if result["cost"] is None else result["cost"] - 1,
            natural_refund_seconds=life,
            observed_refund_seconds=None if refund_at is None else number(refund_at, "refund_at_seconds"),
        )
    return result


def combat_index(card, reference_level):
    if card.get("card_id") in FIELD_HOSPITAL_IDS:
        # Compare output to the same hospital spawning three squads at reference level.
        # Do not count hospital HP or healing as part of the spawned squad output.
        waves = card.get("hospital_waves", FIELD_HOSPITAL_WAVES)
        return 100 * (waves / FIELD_HOSPITAL_WAVES) * 1.21 ** (card["level"] - reference_level)
    if "summon_waves" in card:
        return summon_index(card["card_id"], card["level"], reference_level, card["summon_waves"])
    return 100 * COMBAT_GROWTH[card["kind"]] ** (card["level"] - reference_level)


def player_result(player, combat_cards, baseline, equal_weight):
    hq = player["hq"]
    cards = player["cards"]
    levels = [card["level"] for card in cards]
    costs = [card.get("cost") for card in cards]
    combat_weights = [1 if equal_weight else card["cost"] for card in combat_cards]
    relative = weighted([combat_index(card, hq) for card in combat_cards], combat_weights)
    common = weighted([combat_index(card, baseline) for card in combat_cards], combat_weights)
    known_costs = all(cost is not None for cost in costs)
    buildings = [building(card, hq) for card in cards if card["kind"] in BUILDINGS]
    bli = None
    if buildings and all(
        item[key] is not None
        for item in buildings
        for key in ("cost", "life_seconds", "hq_life_seconds")
    ):
        denominator = math.fsum(item["cost"] * item["hq_life_seconds"] for item in buildings)
        if denominator > 0:
            bli = 100 * math.fsum(item["cost"] * item["life_seconds"] for item in buildings) / denominator
    result = {
        "name": player.get("name"),
        "team": player.get("team"),
        "hq": hq,
        "card_count": len(cards),
        "combat_cards": len(combat_cards),
        "unconfirmed_combat_cards": sum(card["kind"] == "unknown" for card in combat_cards),
        "average_card_level": mean(levels),
        "cost_weighted_card_level": weighted(levels, costs) if known_costs else None,
        "above_hq_cost_share": weighted([current > hq for current in levels], costs) if known_costs else None,
        "relative_lpi": relative,
        "common_baseline_index": common,
        "building_lifetime_index": bli,
        "buildings": buildings,
    }
    summon_cards = [
        {"card_id": card["card_id"], "level": card["level"], "requested_waves": card["summon_waves"]}
        for card in combat_cards if "summon_waves" in card
    ]
    if summon_cards:
        result["summon_cards"] = summon_cards
    hospitals = [
        {"card_id": c["card_id"], "level": c["level"], "cost": c["cost"],
         "waves": c.get("hospital_waves", FIELD_HOSPITAL_WAVES),
         "basis": "observed" if "hospital_waves" in c else "estimated"}
        for c in combat_cards if c.get("card_id") in FIELD_HOSPITAL_IDS
    ]
    if hospitals:
        result["conditional_spawns"] = hospitals
    return result


def copy_plan(cards):
    for slot, order in enumerate(cards, 1):
        if order["kind"] == "copy":
            break
    else:
        return None
    if order.get("cost") is not None:
        raise ValueError("General's Order has no independent fixed cost")
    others = [i for i in range(1, len(cards) + 1) if i != slot]
    eligible = order.get("copy_candidate_slots", others)
    if not isinstance(eligible, list) or any(type(i) is not int or i not in others for i in eligible):
        raise ValueError("copy_candidate_slots must list other slots in the same deck")
    eligible = list(dict.fromkeys(eligible))
    target = order.get("copy_target_slot")
    if target is not None and (type(target) is not int or (target != 0 and target not in eligible)):
        raise ValueError("copy_target_slot must be 0 (not played) or an eligible card slot")
    return slot, order, eligible, target


def with_copy(cards, order, target):
    if target is None or target["kind"] not in COMBAT_GROWTH:
        return cards
    fee = target.get("cost")
    return cards + [{
        "kind": target["kind"], "level": order["level"],
        "cost": None if fee is None else fee + 1,
        **{key: target[key] for key in ("card_id", "summon_waves") if key in target},
    }]


def copy_result(player, combat, plan, baseline, equal):
    if plan is None:
        return player_result(player, combat, baseline, equal)
    order_slot, order, eligible, confirmed = plan
    def scenario(slot):
        target = player["cards"][slot - 1] if slot else None
        fee = target.get("cost") if target is not None else None
        result = player_result(player, with_copy(combat, order, target), baseline, equal)
        return result, {
            "target_slot": slot, "target_name": target.get("name") if target is not None else None,
            "target_kind": target["kind"] if target is not None else None,
            "deploy_cost": None if fee is None else fee + 1,
            "relative_lpi": result["relative_lpi"],
            "common_baseline_index": result["common_baseline_index"],
        }
    if confirmed is not None:
        result, detail = scenario(confirmed)
        result["general_order"] = {"slot": order_slot, "level": order["level"],
                                    "status": "confirmed", "confirmed": detail}
        return result
    result, excluded = scenario(0)
    scenarios = [excluded] + [scenario(slot)[1] for slot in eligible]
    def bounds(key):
        values = [s[key] for s in scenarios if s[key] is not None]
        return [min(values), max(values)] if len(values) == len(scenarios) else None
    result["general_order"] = {
        "slot": order_slot, "level": order["level"], "status": "unresolved",
        "assumed_all_other_slots_eligible": "copy_candidate_slots" not in order,
        "relative_lpi_range": bounds("relative_lpi"),
        "common_baseline_index_range": bounds("common_baseline_index"),
        "scenarios": scenarios,
    }
    return result


def team_results(players):
    groups = {}
    for player in players:
        if player["team"] is not None:
            groups.setdefault(player["team"], []).append(player)
    teams = []
    for name, members in groups.items():
        scores = [member["common_baseline_index"] for member in members]
        teams.append({
            "team": name,
            "player_count": len(members),
            "average_hq": mean([member["hq"] for member in members]),
            "average_card_level": mean([member["average_card_level"] for member in members]),
            "average_common_index": mean(scores) if all(score is not None for score in scores) else None,
        })
    comparison = None
    if len(teams) == 2 and len(players) == sum(team["player_count"] for team in teams):
        scores = [team["average_common_index"] for team in teams]
        if all(score is not None for score in scores):
            high, low = sorted(teams, key=lambda team: team["average_common_index"], reverse=True)
            comparison = {
                "leading_team": high["team"] if scores[0] != scores[1] else None,
                "lead_percent": 100 * (high["average_common_index"] / low["average_common_index"] - 1),
                "index_share_percent": {
                    team["team"]: 100 * score / sum(scores)
                    for team, score in zip(teams, scores)
                },
            }
    return teams, comparison


def team_copy_ranges(teams, players):
    for team in teams:
        members = [p for p in players if p["team"] == team["team"]]
        ranges = []
        for p in members:
            order = p.get("general_order", {})
            value = p["common_baseline_index"]
            span = order.get("common_baseline_index_range") if order.get("status") == "unresolved" else [value, value]
            if span is None or any(v is None for v in span):
                break
            ranges.append(span)
        team["average_common_index_range"] = [
            mean([span[i] for span in ranges]) for i in (0, 1)
        ] if ranges and len(ranges) == len(members) else None
    if len(teams) != 2 or len(players) != sum(t["player_count"] for t in teams):
        return None
    left, right = (t["average_common_index_range"] for t in teams)
    if left is None or right is None:
        return None
    lead = (teams[0]["team"] if left[0] > right[1] else
            teams[1]["team"] if right[0] > left[1] else None)
    overlap = max(left[0], right[0]) <= min(left[1], right[1])
    return {"robust_leading_team": lead, "ranges_overlap": overlap,
            "always_tied": left[0] == left[1] == right[0] == right[1]}


def calculate(data):
    baseline, players = prepare(data)
    combat_decks = [
        [card for card in player["cards"] if card["kind"] in COMBAT_GROWTH]
        for player in players
    ]
    equal_weight = any(card.get("cost") is None for deck in combat_decks for card in deck)
    plans = [copy_plan(player["cards"]) for player in players]
    results = [copy_result(player, cards, plan, baseline, equal_weight)
               for player, cards, plan in zip(players, combat_decks, plans)]
    teams, comparison = team_results(results)
    result = {
        "common_baseline": baseline,
        "combat_weighting": "equal" if equal_weight else "deployment_cost",
        "players": results,
        "teams": teams,
        "comparison": comparison,
    }
    if any(p.get("general_order", {}).get("status") == "unresolved" for p in results):
        result["comparison_scenarios"] = team_copy_ranges(teams, results)
        if comparison is not None:
            comparison["scope"] = "base_excluding_unresolved_general_order"
    return result


if __name__ == "__main__":
    try:
        raw = Path(sys.argv[1]).read_text(encoding="utf-8-sig") if len(sys.argv) > 1 else sys.stdin.buffer.read()
        print(json.dumps(calculate(json.loads(raw)), ensure_ascii=True, allow_nan=False, indent=2))
    except (KeyError, OSError, TypeError, ValueError, OverflowError) as error:
        raise SystemExit(f"Invalid input: {error}") from error
