"""Draw paired SM peak-density profiles from validated 2048-token buckets."""

import csv
from pathlib import Path

from scripts.locomo344 import ROOT, UNITS

COLORS = {
    "local": "#b67409",
    "full": "#755abb",
    "first_token": "#ca4034",
    "reset": "#526982",
    "em_llm": "#01826b",
}


def main():
    with (ROOT / "SM_position.csv").open() as f:
        rows = list(csv.DictReader(f))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 450" width="1040" height="450">',
        "<title>LoCoMo10 · SM 每千 token 初始惊奇点数</title>",
        '<rect width="1040" height="450" fill="#fff"/>',
        '<g font-family="Arial, sans-serif" font-size="14" fill="#203045">',
        '<text x="35" y="36" font-size="21" font-weight="bold">LoCoMo10 · 每千 token 初始惊奇点数</text>',
        '<text x="1000" y="34" text-anchor="end">Llama 3 8B Instruct  /  SM  /  γ = 3.0</text>',
    ]
    for i, (arm, color) in enumerate(COLORS.items()):
        x = 52 + 182 * i
        name = ("Recall / " if arm in ("first_token", "em_llm") else "") + arm
        svg.append(
            f'<circle cx="{x}" cy="70" r="5" fill="{color}"/><text x="{x + 11}" y="75">{name}</text>'
        )
    for i, unit in enumerate(UNITS):
        x = 57 + i * 505
        svg.append(f'<text x="{x}" y="111" font-size="18" font-weight="bold">{unit}</text>')
        svg.append(f'<rect x="{x + 160}" y="126" width="280" height="240" fill="#f3f6fa"/>')
        for n in range(0, 21, 5):
            y = 366 - n * 11
            svg.append(
                f'<path d="M{x} {y}h440" stroke="#d6e0e9"/><text x="{x - 10}" y="{y + 5}" text-anchor="end">{n}</text>'
            )
        for j in range(0, 11, 2):
            svg.append(f'<text x="{x + j * 40}" y="388" text-anchor="middle">{j * 2048}</text>')
        svg.append(f'<path d="M{x + 160} 126V366" stroke="#798694" stroke-dasharray="4 4"/>')
        for arm, color in COLORS.items():
            points = []
            dots = []
            for r in rows:
                if (r["unit"], r["arm"]) != (unit, arm):
                    continue
                start = int(r["start"])
                v = float(r["peaks_per_k"])
                px = x + 20 + 40 * (start // 2048)
                py = 366 - v * 11
                points.append(f"{px},{py:.2f}")
                dots.append(
                    f'<circle cx="{px}" cy="{py:.2f}" r="3" fill="{color}"><title>{arm} · {start}–{start + 2047} · {v:.2f}</title></circle>'
                )
            dash = ' stroke-dasharray="5 4"' if arm == "full" else ""
            svg.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.4"{dash} points="{" ".join(points)}"/>'
            )
            svg.extend(dots)
    svg.extend(
        [
            '<text x="520" y="429" text-anchor="middle">对话累计 token 位置 · 每 2048 个 token 汇总一次，灰色区从 8192 开始，末段仅计实际输入</text>',
            "</g></svg>",
        ]
    )
    Path("docs/locomo344_SM.svg").write_text("\n".join(svg))


if __name__ == "__main__":
    main()
