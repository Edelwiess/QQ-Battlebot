"""Read the Road to Valor troop-info panel and calculate level pressure."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter

from calculate import COMBAT_GROWTH, calculate

ASSETS = Path(__file__).resolve().parents[1] / "assets"
CARD_X = (124, 188, 252, 317, 398, 462, 526, 591)
CARD_Y = (292, 374, 613, 695)
HQ_CENTERS = ((153.5, 171.5), (622.5, 171.5), (154, 493), (622, 493))
POSITIONS = ("left_top", "right_top", "left_bottom", "right_bottom")
MAX_LEVEL = 15
EN_CARD_X = (124, 180, 237, 294, 364, 419, 477, 534)
EN_CARD_Y = (650, 723, 932, 1004)
EN_HQ_CENTERS = ((149, 543), (560, 543), (149, 826), (560, 826))


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def gray(image):
    return np.asarray(Image.fromarray(image).convert("L")) if image.ndim == 3 else image


def highpass(image, sigma):
    smooth = np.asarray(Image.fromarray(image.astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma)))
    return image.astype(np.float32) - smooth


def warp(image, rect, size):
    x, y, right, bottom = rect
    width, height = size
    return np.asarray(Image.fromarray(image).transform(
        size, Image.Transform.AFFINE, ((right-x)/width, 0, x, 0, (bottom-y)/height, y),
        Image.Resampling.BILINEAR))


def panel_match(image_fft, sums, squares, image_shape, template):
    height, width = template.shape
    ih, iw = image_shape
    template = template - template.mean()
    kernel = np.fft.rfft2(template[::-1, ::-1], s=(ih, iw), axes=(0, 1))
    corr = np.fft.irfft2(image_fft * kernel, s=(ih, iw), axes=(0, 1))[height-1:, width-1:]

    def box_sum(integral):
        return (integral[height:, width:] + integral[:-height, :-width]
                - integral[height:, :-width] - integral[:-height, width:])

    energy = np.maximum(box_sum(squares) - box_sum(sums)**2 / template.size, 0)
    corr /= np.maximum(np.sqrt(energy) * np.linalg.norm(template), 1)
    y, x = np.unravel_index(corr.argmax(), corr.shape)
    return float(corr[y, x]), x, y


def locate_anchor(image, anchor, reference_width, origin, label):
    """Find a rendered UI label independent of screenshot size and vertical position."""
    width = image.shape[1]
    base = width / reference_width
    factor = min(1, 480 / width)
    scan = np.asarray(Image.fromarray(gray(image)).resize(
        (round(width*factor), round(image.shape[0]*factor)), Image.Resampling.BILINEAR))
    processed = highpass(scan, 3)
    # Pad to multiples convenient for the FFT.
    height, width = processed.shape
    padded = np.pad(processed, ((0, (-height) % 16), (0, (-width) % 16)))
    fft = np.fft.rfft2(padded)
    sums = np.pad(padded.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    squares = np.pad((padded.astype(np.float64)**2).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best = (-1, 0, 0, 0)
    for ratio in np.linspace(.70, 1.07, 42):
        scale = base * ratio
        shape = (round(anchor.shape[1]*scale*factor), round(anchor.shape[0]*scale*factor))
        resized = np.asarray(Image.fromarray(anchor).resize(shape, Image.Resampling.BILINEAR))
        score, x, y = panel_match(fft, sums, squares, padded.shape, highpass(resized, 3))
        if score > best[0]:
            best = (score, scale, x / factor, y / factor)
    score, scale, x, y = best
    if score < .52:
        raise ValueError(f"{label} not found. Keep the complete panel title or footer visible.")
    return scale, x-origin[0]*scale, y-origin[1]*scale, score


def refine_panel(image, scale, tx, ty, rows):
    pixels = image.astype(np.float32)
    sweep = range(round(388*scale+tx-9*scale), round(388*scale+tx+9*scale)+1)
    start = round(240*scale+ty)
    stop = round((730 if rows == 2 else 410)*scale+ty)
    chroma = pixels[start:stop, :, 0] - pixels[start:stop, :, 2]
    center = max(sweep, key=lambda x: float(np.median(chroma[:, x:x+3] - chroma[:, x-3:x])))
    cols = round(4*scale)
    two_sides = pixels[:, center+cols:center+cols*2].mean(axis=1) - pixels[:, center-cols*2:center-cols].mean(axis=1)
    contrast = two_sides[:, 0] - two_sides[:, 2]
    top = round(145*scale+ty)
    window = range(max(2,top-round(12*scale)), min(len(contrast)-2,top+round(12*scale)))
    top = next((y for y in window if np.median(contrast[y:y+3]) > 37), top)
    if rows == 2:
        bottom = round(779*scale+ty)
        window = range(max(2,bottom-round(14*scale)), min(len(contrast)-3,bottom+round(14*scale)+1))
        bottom = next((y for y in window if np.median(contrast[y:y+3]) < 18), bottom)
        refined = (bottom-top)/(779-145)
        if abs(refined-scale) < .05*scale:
            scale = refined
    return scale, center-388*scale, top-145*scale


def art_patch(image, box, variant=(0, 0, 0, 0)):
    x, y, w, h = box
    left, top, right, bottom = variant
    return warp(image, (x+w*(.12+left), y+h*(.25+top),
                        x+w*(.88+right), y+h*(.96+bottom)), (28, 28))


def art_vector(patch):
    values = np.asarray(Image.fromarray(patch).filter(ImageFilter.GaussianBlur(.65))).astype(np.float32)
    luminance = gray(patch)
    # Compare color and local texture while tolerating screen brightness and compression.
    vector = np.concatenate(((values-values.mean()).ravel(),
                             (2*highpass(luminance, 1.3)).ravel()))
    return vector / max(np.linalg.norm(vector), 1)


class Catalog:
    def __init__(self, directory):
        self.path = directory
        self.cards = json.loads((directory / "cards.json").read_text(encoding="utf-8"))
        with np.load(directory / "art.npz") as data:
            art = list(data["art"])
            self.badges = {key[5:]: data[key] for key in data.files if key.startswith("cost_")}
        extra_file = directory / "extra.json"
        if extra_file.exists():
            for row in json.loads(extra_file.read_text(encoding="utf-8")):
                item = next((card for card in self.cards if card["id"] == row["id"]), None)
                if item is None:
                    item = {**row, "art": []}
                    self.cards.append(item)
                item["art"].append(len(art))
                art.append(rgb(directory / row["file"]))
        variants = [(left, top, -left, bottom)
                    for left in (0, -.035, .035)
                    for top, bottom in ((0, 0), (.05, .035), (-.05, -.035), (.055, -.035), (-.055, .035))]
        vector_bank = []
        self.owners = []
        for card_index, card in enumerate(self.cards):
            for icon in card["art"]:
                for variant in variants:
                    vector_bank.append(art_vector(art_patch(art[icon], (0, 0, 72, 72), variant)))
                    self.owners.append(card_index)
        self.vectors = np.stack(vector_bank)

    def identify(self, im, box):
        shifts = [(x, y) for x in (-.05, 0, .05) for y in (-.09, -.045, 0, .045, .09)]
        queries = np.stack([art_vector(art_patch(im, box, (x, y, x, y))) for x, y in shifts])
        scores = np.max(self.vectors @ queries.T, axis=1)
        unique = np.full(len(self.cards), -1.0)
        np.maximum.at(unique, self.owners, scores)
        best, second = np.argsort(unique)[-2:][::-1]
        hit, alternate = self.cards[best], self.cards[second]
        score, margin = float(unique[best]), float(unique[best] - unique[second])
        accepted = (score >= .62 and margin >= .065) or (score >= .60 and margin >= .10)
        return {
            "card_id": hit["id"] if accepted else None,
            "card_label": hit["label"] if accepted else None,
            "cost": hit["cost"] if accepted else None,
            "kind": hit["kind"] if accepted else "unknown",
            "match_score": round(score, 3),
            "match_margin": round(margin, 3),
            "suggestions": [hit["id"], alternate["id"]],
        }


def score_ocr(patch, samples, inset):
    # Match rendered letterforms over a small translation window.
    patch = highpass(patch, 2)
    height, width = patch.shape
    windows = np.lib.stride_tricks.sliding_window_view(patch, (height-2*inset, width-2*inset))
    windows = windows.reshape((2*inset+1)**2, -1).copy()
    windows -= windows.mean(1, keepdims=True)
    windows /= np.maximum(np.linalg.norm(windows, axis=1, keepdims=True), 1)
    best_by_value = {}
    for key, bank in samples.items():
        best = -1
        for sample in bank:
            template = highpass(sample, 2)[inset:-inset, inset:-inset].ravel().copy()
            template -= template.mean()
            template /= max(np.linalg.norm(template), 1)
            scores = np.sum(windows * template, axis=1)
            best = max(best, float(scores.max()))
        best_by_value[key] = best
    return sorted(best_by_value.items(), key=lambda row: row[1], reverse=True)


def glyph(patch, threshold):
    mask = np.clip((patch.astype(np.float32)-threshold) / (230-threshold), 0, 1)
    ys, xs = np.where(mask > .22)
    if not len(xs):
        raise ValueError("OCR reference glyph is blank")
    return np.uint8(mask[ys.min():ys.max()+1, xs.min():xs.max()+1]*255)


def make_digit_words(badges, levels, context):
    # The numeral shapes in the production-cost badge can fill missing level/HQ labels.
    digits = {str(d): glyph(badges[str(d)][0][4:29, 4:28], 157) for d in range(1, 10)}
    digits["0"] = glyph(levels["10"][0][6:22, 64:78], 121)
    words = {}
    for value in range(1, MAX_LEVEL+1):
        text = str(value)
        if context == "hq":
            widths, heights, centers = (11, 13), (21, 23), (20, 21, 22)
            shape, top, spacing = (32, 42), 5, 3
        elif context == "level":
            widths, heights, centers = (10, 12), (15, 17), (16, 17, 18)
            shape, top, spacing = (32, 33), 7, 2
        else:
            widths, heights, centers = (9, 11), (18, 20), (13, 14, 15)
            shape, top, spacing = (32, 30), 6, 2
        bank = []
        for width in widths:
            for height in heights:
                for center in centers:
                    word = np.zeros(shape, dtype=np.uint8)
                    x = round(center-(len(text)*width+(len(text)-1)*spacing)/2)
                    if context == "level":
                        x += 12 if len(text) == 1 else 1
                    for digit in text:
                        image = Image.fromarray(digits[digit]).resize((width,height),Image.Resampling.BILINEAR)
                        edge = min(x+width, shape[1])
                        word[top:top+height,x:edge] = np.asarray(image)[:, :edge-x]
                        x += width+spacing
                    bank.append(word)
        words[text] = bank
    return words


def read_number(im, rect, size, samples, words, minimum=.65, gap=.05, inset=4):
    patch = warp(gray(im), rect, size)
    ranks = score_ocr(patch, samples, inset)
    value, score = ranks[0]
    accepted = score >= minimum and (len(ranks) == 1 or score-ranks[1][1] >= gap)
    if score < .73 or not accepted:
        digits = patch[:, 47:] if size[0] == 80 else patch
        digit_ranks = score_ocr(digits, words, 2)
        digit, digit_score = digit_ranks[0]
        # Use the fallback only when its number shape has a clear lead.
        if digit_score >= .58 and digit_score-digit_ranks[1][1] >= .065:
            value, score, ranks, accepted = digit, digit_score, digit_ranks, True
    return (int(value) if accepted else None), round(score, 3), [
        [value, round(similarity, 3)] for value, similarity in ranks[:3]
    ]


def battle_cards(image, catalog, rows, anchor=None):
    if anchor is not None:
        scale, tx, ty, score = anchor
    else:
        title = gray(rgb(catalog.path / "battle-title.png"))
        try:
            scale, tx, ty, score = locate_anchor(image, title, 763, (320, 29), "Troop-info title")
        except ValueError:
            title_en = catalog.path / "battle-title-en.png"
            if not title_en.is_file():
                raise
            scale, tx, ty, score = locate_anchor(
                image, gray(rgb(title_en)), 709, (275, 421), "Troops Info title")
            return english_battle_cards(image, catalog, rows, scale, tx, ty, score)
    language = "zh"
    scale, tx, ty = refine_panel(image, scale, tx, ty, rows)
    with np.load(catalog.path / "ocr.npz") as bank:
        levels = {key[6:]: bank[key] for key in bank.files if key.startswith("level_")}
        hqs = {key[3:]: bank[key] for key in bank.files if key.startswith("hq_")}
    level_words = make_digit_words(catalog.badges, levels, "level")
    hq_words = make_digit_words(catalog.badges, levels, "hq")

    def mapped(rect):
        x, y, right, bottom = rect
        return x*scale+tx, y*scale+ty, right*scale+tx, bottom*scale+ty

    players = []
    for index in range(rows*2):
        side, group = index % 2, index // 2
        hx, hy = HQ_CENTERS[index]
        hq, hq_score, hq_suggestions = read_number(
            image, mapped((hx-14, hy-11, hx+14, hy+11)), (42, 32), hqs, hq_words)
        cards = []
        for row in range(2):
            for column in range(4):
                x, y = CARD_X[side*4+column], CARD_Y[group*2+row]
                left, top, right, bottom = mapped((x+2, y+2, x+55, y+51))
                match = catalog.identify(image, (left, top, right-left, bottom-top))
                level, level_score, level_suggestions = read_number(
                    image, mapped((x+3,y+50,x+53,y+69)), (80,32), levels, level_words, inset=5)
                cards.append({"slot": row*4+column+1, "level": level, "level_score": level_score,
                              "level_suggestions": level_suggestions, **match,
                              "fee_source": "catalog" if match["cost"] is not None else None})
        players.append({"name": POSITIONS[index], "team": "left" if side == 0 else "right",
                        "hq": hq, "hq_score": hq_score, "hq_suggestions": hq_suggestions, "cards": cards})
    return {"layout": "battle", "language": language, "layout_score": round(score, 3), "scale": round(scale, 4),
            "origin": [round(tx, 2), round(ty, 2)], "players": players}


def english_number_rect(x, y, hq=False):
    if hq:
        return (x-12, y-9, x+12, y+9)
    return (x+27, y+43, x+48, y+59)


def english_battle_cards(image, catalog, rows, scale, tx, ty, score):
    """Read the English battle grid with independent geometry and level labels."""
    try:
        from level_review import review as review_level
    except ModuleNotFoundError:
        # The legacy standalone skill CLI may run without the bot app directory.
        review_level = None
    with np.load(catalog.path / "ocr-en.npz") as bank:
        labels = {key[6:]: bank[key] for key in bank.files if key.startswith("level_")}
        hqs = {key[3:]: bank[key] for key in bank.files if key.startswith("hq_")}
    extra_labels = {}
    extra_path = Path(__file__).resolve().parents[1] / "app" / "battle-level-en-extra.npz"
    # NAS installs its bot files beside the skill at /app.
    if not extra_path.is_file():
        extra_path = Path("/app/battle-level-en-extra.npz")
    if extra_path.is_file():
        with np.load(extra_path, allow_pickle=False) as extra:
            extra_labels = {key[6:]: extra[key] for key in extra.files if key.startswith("level_")}
    luminance = gray(image)

    def mapped(rect):
        x, y, right, bottom = rect
        return x*scale+tx, y*scale+ty, right*scale+tx, bottom*scale+ty

    def read(rect, size, templates):
        patch = warp(luminance, mapped(rect), size)
        ranks = score_ocr(patch, templates, 5)
        value, strength = ranks[0]
        valid = strength >= .63 and strength-ranks[1][1] >= .055
        return int(value) if valid else None, round(strength, 3), [
            [candidate, round(similarity, 3)] for candidate, similarity in ranks[:3]]

    players = []
    for index in range(rows*2):
        side, group = index % 2, index // 2
        hq, hq_score, hq_suggestions = read(
            english_number_rect(*EN_HQ_CENTERS[index], hq=True), (42, 32), hqs)
        cards = []
        for slot in range(8):
            x, y = EN_CARD_X[side*4+slot%4], EN_CARD_Y[group*2+slot//4]
            left, top, right, bottom = mapped((x+2, y+2, x+46, y+46))
            match = catalog.identify(image, (left, top, right-left, bottom-top))
            rect = english_number_rect(x, y)
            level, strength, suggestions = read(rect, (80, 32), labels)
            if level is None or strength < .66:
                # Retry only the label, not the card grid. Require agreement across
                # neighboring crops and a clear lead over every alternate integer.
                trials = []
                for dx, dy in ((1,0),(2,0),(3,0),(-1,0),(-2,0),(-3,0),
                               (0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                    shifted = tuple(v + (dx if i % 2 == 0 else dy) for i,v in enumerate(rect))
                    trials.append(read(shifted, (80, 32), labels))
                best = max(trials, key=lambda v: v[1])
                label, peak, ranked = best
                votes = [v for v in trials if v[0] == label and v[1] >= .77
                         and v[2][0][1] - v[2][1][1] >= .10]
                competitor = max((val for _,_,rs in trials for cand,val in rs
                                  if str(cand) != str(label)), default=0)
                if label is not None and peak >= .80 and len(votes) >= 2 and peak-competitor >= .08:
                    level, strength, suggestions = best
            if level is None and extra_labels:
                # Supplemental glyphs are fallback-only, not a change to baseline reads.
                fallback = []
                for dx, dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
                    shifted = tuple(v + (dx if i % 2 == 0 else dy) for i,v in enumerate(rect))
                    fallback.append(read(shifted, (80, 32), labels | extra_labels))
                peak = max(fallback, key=lambda row: row[1])
                label, conf, ranks = peak
                votes = [v for v in fallback if v[0] == label and v[1] >= .89
                         and v[2][0][1] - v[2][1][1] >= .12]
                if (str(label) in extra_labels and conf >= .92 and len(votes) >= 3
                        and conf - max(v for _,v in suggestions) >= .15):
                    level, strength, suggestions = peak
            audit=None
            if review_level is not None:
                def numeric(dx,dy):
                    shifted=tuple(v+(dx if i%2==0 else dy) for i,v in enumerate(rect))
                    return [(int(k),v) for k,v in score_ocr(warp(luminance,mapped(shifted),(80,32)),
                                                           labels | extra_labels,5)]
                # This English format has a number-only crop; validate across crops
                # using its own template bank rather than reusing a Chinese suffix.
                center=numeric(0,0)
                level,strength,audit=review_level(numeric,center,level,strength,
                    high=.91,trigger=.89,minimum=.86,margin=.17,peak=.93)
            cards.append(dict(match, slot=slot+1, level=level, level_score=strength,
                              level_suggestions=suggestions, level_audit=audit,
                              fee_source="catalog" if match["cost"] is not None else None))
        players.append(dict(name=POSITIONS[index], team="right" if side else "left", hq=hq,
                            hq_score=hq_score, hq_suggestions=hq_suggestions, cards=cards))
    return {"layout": "battle", "language": "en", "layout_score": round(score, 3),
            "scale": round(scale, 4), "origin": [round(tx, 2), round(ty, 2)], "players": players}


def cost_badge(image, box, badges):
    x, y, w, h = box
    gray_image = gray(image)
    rect = (x+.054*w, y+.051*h, x+.225*w, y+.218*h)
    patch = warp(gray_image, rect, (32, 32))
    ranks = score_ocr(patch, badges, 6)
    value, score = ranks[0]
    if score < .55 or score-ranks[1][1] < .08:
        return None, round(score, 3), False
    return (None if value == "?" else int(value, 16)), round(score, 3), value == "?"


def deck_cards(image, catalog, hq):
    anchor = np.asarray(Image.open(catalog.path / "deck-anchor.png").convert("L"))
    scale, tx, ty, score = locate_anchor(image, anchor, 785, (282, 909), "Average-cost footer")
    with np.load(catalog.path / "ocr.npz") as bank:
        labels = {key[5:]: bank[key] for key in bank.files if key.startswith("deck_")}
        levels = {key[6:]: bank[key] for key in bank.files if key.startswith("level_")}
        hqs = {key[3:]: bank[key] for key in bank.files if key.startswith("hq_")}
    hq_words = make_digit_words(catalog.badges, levels, "hq")
    deck_words = make_digit_words(catalog.badges, levels, "deck")
    number_labels = {value: patches[:,:,44:74] for value, patches in labels.items()}
    hq_score, hq_suggestions = None, []
    # The footer anchors the card grid. The optional HUD above it can be cropped.
    if hq is None:
        x, y = image.shape[1]*.078, -67*scale+ty
        if y-12*scale >= 0:
            candidates = [
                read_number(image, (x+(dx-15)*scale,y+(dy-12)*scale,
                                    x+(dx+15)*scale,y+(dy+12)*scale), (42,32), hqs, hq_words)
                for dx in (-5, 0, 5) for dy in (-3, 0, 3)
            ]
            hq, hq_score, hq_suggestions = max(candidates, key=lambda result: (result[0] is not None, result[1]))
    cards = []
    for row in range(2):
        for column in range(4):
            x = (32 + 183.6*column)*scale+tx
            y = (396+252*row)*scale+ty
            w, h = 163*scale, 164*scale
            candidates = []
            for delta in (-7, -3, 0, 3, 7):
                observed_cost, fee_score, variable = cost_badge(
                    image, (x,y+delta*scale,w,h), catalog.badges)
                candidates.append((observed_cost,fee_score,variable,delta))
            observed_cost, fee_score, variable, delta = max(candidates, key=lambda entry: entry[1])
            y += delta*scale
            match = catalog.identify(image, (x+4*scale,y+4*scale,w-8*scale,h-4*scale))
            level_patch = warp(gray(image), (x+12*scale,y+h-2*scale,x+w-12*scale,y+h+32*scale), (80,32))
            number_patch = level_patch[:,44:74]
            number_ranks = dict(score_ocr(number_patch, number_labels, 5))
            ranks = sorted(((key, .35*full+.65*number_ranks[key])
                            for key,full in score_ocr(level_patch, labels, 7)),
                           key=lambda entry: entry[1], reverse=True)
            value, level_score = ranks[0]
            accepted = level_score >= .55 and level_score-ranks[1][1] >= .045
            if level_score < .72 or not accepted:
                digit_ranks = score_ocr(number_patch, deck_words, 3)
                digit, digit_score = digit_ranks[0]
                if digit_score >= .58 and digit_score-digit_ranks[1][1] >= .065:
                    value, level_score, ranks, accepted = digit, digit_score, digit_ranks, True
            level = int(value) if accepted else None
            catalog_cost = match["cost"]
            conflict = observed_cost is not None and catalog_cost is not None and observed_cost != catalog_cost
            variable = variable or match["kind"] == "copy"
            cost = None if conflict or variable else observed_cost if observed_cost is not None else catalog_cost
            fee_source = None if cost is None else "ocr" if observed_cost is not None else "catalog"
            cards.append({
                "slot": row*4+column+1, "level": level, "level_score": round(level_score,3),
                "level_suggestions": [[number,round(rank,3)] for number,rank in ranks[:3]],
                **match, "cost": cost, "fee_source": fee_source, "fee_score": fee_score,
                "fee_conflict": [observed_cost,catalog_cost] if conflict else None, "variable_cost": variable,
            })
    return {"layout":"deck", "layout_score":round(score,3), "scale":round(scale,4),
            "origin":[round(tx,2),round(ty,2)], "players":[{
                "name":"deck", "team":None, "hq":hq, "hq_score":hq_score,
                "hq_suggestions":hq_suggestions, "cards":cards,
            }]}


def apply_overrides(result, overrides):
    valid_names = {player["name"] for player in result["players"]}
    unknown_names = set(overrides) - valid_names
    if unknown_names:
        raise ValueError(f"Unknown player positions in overrides: {sorted(unknown_names)}")
    for player in result["players"]:
        changes = overrides.get(player["name"], {})
        if "hq" in changes:
            player["hq"] = changes["hq"]
        for slot, card_changes in changes.get("cards", {}).items():
            card = next((card for card in player["cards"] if card["slot"] == int(slot)), None)
            if card is None or set(card_changes) - {
                "level", "cost", "kind", "copy_candidate_slots", "copy_target_slot", "card_id", "summon_waves",
            }:
                raise ValueError(f"Invalid override for {player['name']} slot {slot}")
            card.update(card_changes)
            if card["kind"] == "copy":
                card.update(cost=None, fee_source=None, variable_cost=True)
            elif "cost" in card_changes:
                card["fee_source"] = "override"


def calculate_available(result, baseline):
    valid = [player for player in result["players"] if player["hq"] is not None
             and all(card["level"] is not None for card in player["cards"])]
    if not valid:
        return {"complete": False, "result": None}
    # If one faction's library is incomplete, retain a comparable equal-weight match result.
    # A fully identified player's own cost-weighted result is also useful on its own.
    def input_for(players):
        return {"baseline": baseline, "players": [
            {"name": player["name"], "team": player["team"], "hq": player["hq"],
            "cards": [{"name": card.get("card_label"), "level": card["level"], "kind": card["kind"], "cost": card["cost"],
                       **{k: card[k] for k in ("copy_candidate_slots", "copy_target_slot", "card_id", "summon_waves")
                          if k in card}}
                       for card in player["cards"]]}
            for player in players
        ]}
    complete = len(valid) == len(result["players"])
    comparison = calculate(input_for(valid))
    if not complete:
        comparison["teams"] = []
        comparison["comparison"] = None
        comparison.pop("comparison_scenarios", None)
    fully_priced = [player for player in valid if all(card["cost"] is not None
                    for card in player["cards"] if card["kind"] in COMBAT_GROWTH)]
    individual = [calculate(input_for([player]))["players"][0] for player in fully_priced]
    return {"complete": complete, "result": comparison, "individually_cost_weighted": individual}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--catalog", type=Path, default=ASSETS)
    parser.add_argument("--layout", choices=["battle", "deck"], default="battle")
    parser.add_argument("--players", type=int, choices=[2, 4], default=4)
    parser.add_argument("--hq", type=int, help="Set the HQ level for a deck screenshot with a cropped HUD.")
    parser.add_argument("--baseline", type=int, default=15)
    parser.add_argument("--overrides", type=Path, help="Optional corrections keyed by player and slot.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        image, catalog = rgb(args.image), Catalog(args.catalog)
        result = (deck_cards(image, catalog, args.hq) if args.layout == "deck"
                  else battle_cards(image, catalog, args.players // 2))
        if args.overrides:
            apply_overrides(result, json.loads(args.overrides.read_text(encoding="utf-8-sig")))
        result["calculation"] = calculate_available(result, args.baseline)
        serialized = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        if args.output:
            args.output.write_text(serialized + "\n", encoding="utf-8")
        else:
            sys.stdout.buffer.write((serialized + "\n").encode("utf-8"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
