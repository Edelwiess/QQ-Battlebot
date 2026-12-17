import argparse
import json
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH = 1080
MARGIN = 56
BACKGROUND = "#101A2A"
PANEL = "#172438"
INK = "#F4F7FC"
MUTED = "#BAC8DB"
RULE = "#31425A"
COLORS = ("#75E1CA", "#FFAC91", "#B9C7FF", "#F3D184")
TEAM_NAMES = {"left": "左队", "right": "右队"}


def font_path(custom):
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = [
        windows / "msyh.ttc",
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ]
    if custom:
        candidates = [custom]
    for path in candidates:
        if path.is_file():
            return path
    raise ValueError("需要中文字体，请通过 --font 指定 TTF、TTC 或 OTF 文件。")


def metric(value):
    return "—" if value is None else f"{value:.2f}"


def lines_for(draw, text, font, width):
    lines = []
    for paragraph in text.splitlines():
        line = ""
        for char in paragraph:
            if line and draw.textlength(line + char, font=font) > width:
                lines.append(line)
                line = ""
            line += char
        lines.append(line)
    return lines


def chart(result, score, note, title, font_file):
    players = result["players"]
    if not players:
        raise ValueError("至少需要一条玩家或模拟结果。")
    teams = result["teams"]
    comparison = result["comparison"]
    team_colors = {
        team: COLORS[index % len(COLORS)]
        for index, team in enumerate(dict.fromkeys(p["team"] for p in players if p["team"]))
    }
    baseline = result["common_baseline"]
    weighting = "等权初算" if result["combat_weighting"] == "equal" else "费用加权"
    player_start = 380 if comparison else 234
    row_height = 82
    chart_end = player_start + len(players) * row_height
    caption = f"作战指数以 {baseline} 级为 100。自身 LPI 以各自大本等级为 100。"
    scenario_notes = []
    for p in players:
        order = p.get("general_order", {})
        if order.get("status") == "unresolved":
            spans = [order.get(k) for k in ("relative_lpi_range", "common_baseline_index_range")]
            fmt = lambda span: f"{span[0]:.2f}～{span[1]:.2f}" if span else "未能计算"
            scenario_notes.append(f"{p['name']}：将军令对象未确认。自身范围 {fmt(spans[0])}，统一范围 {fmt(spans[1])}。")
    if scenario_notes:
        caption += " 主图不计复制对象未确认的将军令。"
    interval = result.get("comparison_scenarios")
    if interval:
        for t in teams:
            span = t.get("average_common_index_range")
            if span:
                scenario_notes.append(f"{TEAM_NAMES.get(t['team'], t['team'])}队伍范围：{span[0]:.2f}～{span[1]:.2f}。")
        lead = interval["robust_leading_team"]
        scenario_notes.append(f"{TEAM_NAMES.get(lead, lead)}在所有复制情景下都领先。" if lead else
                              "所有复制情景均持平。" if interval["always_tied"] else "情景范围重叠，不能确认固定领先方。")
    footer = "\n".join(filter(None, (caption, *scenario_notes, note)))

    fonts = {size: ImageFont.truetype(str(font_file), size) for size in (18, 20, 22, 24, 26, 34, 40, 56)}
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    footer_lines = lines_for(measure, footer, fonts[20], WIDTH - 2 * MARGIN)
    im = Image.new("RGB", (WIDTH, chart_end + 73 + len(footer_lines) * 29), BACKGROUND)
    draw = ImageDraw.Draw(im)

    def label(x, y, value, size, color=INK, anchor="lm"):
        draw.text((x, y), value, font=fonts[size], fill=color, anchor=anchor)

    def rule(y):
        draw.line((MARGIN, y, WIDTH - MARGIN, y), fill=RULE, width=1)

    draw.rounded_rectangle((MARGIN, 46, MARGIN + 38, 51), radius=2, fill=COLORS[0])
    label(MARGIN, 79, "勇猛之路：二战", 20, MUTED)
    label(MARGIN, 129, title, 40)
    label(MARGIN, 177, f"{baseline} 级统一基准  /  {weighting}", 22, MUTED)
    if score:
        label(WIDTH - MARGIN, 92, score, 40, INK, "rm")
        label(WIDTH - MARGIN, 135, "战报比分", 20, MUTED, "rm")

    if comparison:
        draw.rounded_rectangle((MARGIN, 213, WIDTH - MARGIN, 319), radius=17, fill=PANEL)
        for index, team in enumerate(teams):
            name = team["team"]
            x = MARGIN + 29 + 208 * index
            label(x, 242, f"{TEAM_NAMES.get(name, name)}均值", 20, MUTED)
            label(x, 282, metric(team["average_common_index"]), 40, team_colors[name])
        leader = comparison["leading_team"]
        if leader:
            suffix = "基础指数领先" if comparison.get("scope") else "作战指数领先"
            label(994, 242, f"{TEAM_NAMES.get(leader, leader)}{suffix}", 20, MUTED, "rm")
            label(994, 281, f"+{comparison['lead_percent']:.2f}%", 40, team_colors[leader], "rm")
        else:
            label(994, 270, "双方作战指数持平", 24, MUTED, "rm")

    plot_left, plot_right = 377, 792
    value_x, lpi_x = 913, WIDTH - MARGIN
    largest = max([100, *(p["common_baseline_index"] or 0 for p in players)])
    magnitude = 10 ** math.floor(math.log10(largest / 4))
    steps = (1, 2, 2.5, 5, 10)
    step = next(unit * magnitude for unit in steps if unit * magnitude >= largest / 4)
    axis_max = math.ceil(largest / step) * step

    def x_for(value):
        return plot_left + round((plot_right - plot_left) * value / axis_max)

    heading_y = player_start - 32
    label(MARGIN, heading_y, "玩家 / 大本", 20, MUTED)
    label(value_x, heading_y, f"{baseline} 级指数", 20, MUTED, "rm")
    label(lpi_x, heading_y, "自身 LPI", 20, MUTED, "rm")
    for tick in range(round(axis_max / step) + 1):
        value = tick * step
        x = x_for(value)
        label(x, heading_y, f"{value:g}", 18, MUTED, "mm")
        draw.line((x, player_start - 10, x, chart_end - 9), fill=RULE, width=1)

    for index, player in enumerate(players):
        row_y = player_start + index * row_height
        color = team_colors.get(player["team"], COLORS[0])
        name = player["name"] or f"卡组 {index + 1}"
        name_lines = lines_for(draw, name, fonts[22], 297)
        if len(name_lines) > 2:
            name_lines = [name_lines[0], name_lines[1][:-1] + "…"]
        meta = TEAM_NAMES.get(player["team"], player["team"])
        details = "  ·  ".join(filter(None, (meta, f"{player['hq']} 级大本")))
        strip=player.get("nickname_strip")
        if isinstance(strip,Image.Image):
            badge=strip.copy()
            badge.thumbnail((292,26),Image.Resampling.LANCZOS)
            im.paste(badge,(MARGIN,row_y+13))
            coverage=player.get("coverage",8)
            if coverage<8:
                details+=f"  ·  {coverage}/8"
            label(MARGIN,row_y+48,details,18,MUTED)
        else:
            label(MARGIN, row_y + 20, name_lines[0], 22)
            if len(name_lines) == 2:
                label(MARGIN, row_y + 44, name_lines[1], 22)
            label(MARGIN, row_y + (67 if len(name_lines) == 2 else 48), details, 18, MUTED)
        score_value = player["common_baseline_index"]
        if score_value is not None:
            draw.rounded_rectangle(
                (plot_left, row_y + 22, max(plot_left + 1, x_for(score_value)), row_y + 47),
                radius=5, fill=color,
            )
        label(value_x, row_y + 35, metric(score_value), 24, color, "rm")
        label(lpi_x, row_y + 35, metric(player["relative_lpi"]), 24, INK, "rm")

    rule(chart_end + 14)
    for index, line in enumerate(footer_lines):
        label(MARGIN, chart_end + 43 + index * 29, line, 20, MUTED)
    return im


def main():
    parser = argparse.ArgumentParser(description="用已复核的 LPI 计算结果生成中文 PNG 图表。")
    parser.add_argument("result", type=Path, help="calculate.py 的 JSON 输出")
    parser.add_argument("output", type=Path)
    parser.add_argument("--score", help="比分，按队伍顺序填写，例如 3 : 0")
    parser.add_argument("--note", help="图下注记，例如费用待确认或已单列的卡牌")
    parser.add_argument("--title", default="等压指数对比")
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    try:
        result = json.loads(args.result.read_text(encoding="utf-8-sig"))
        chart(result, args.score, args.note, args.title, font_path(args.font)).save(args.output)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
