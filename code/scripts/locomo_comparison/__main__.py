"""Run from the code directory with python -m scripts.locomo_comparison."""

import argparse
import json
import os
import zipfile
from pathlib import Path

from . import analysis, build_stats, extract
from .extract import ECNU, FLASH, OUT

HERE = Path(__file__).parent


def render():
    raw = (OUT / "report-data.json").read_text()
    obj = json.loads(raw)
    groups = obj["models"][ECNU]
    templates = OUT / "local-templates"
    if not (templates / "tables.md.in").is_file():
        templates = HERE
    html = (templates / "template.html").read_text().replace("__DATA__", raw.replace("<", r"\u003c"))
    (OUT / "report.html").write_text(html)
    table = []
    for g in groups.values():
        m = g["metrics"]
        metrics = m["0"]
        values = [
            g["name"],
            g["structure"]["events"],
            metrics["correct"],
            *[f"{m[c]['acc']:.2f}" for c in "065"],
            *[f"{metrics[k]:.2f}" for k in ("f1", "rec", "r30")],
            f"{metrics['tin']:,.0f}",
            f"{metrics['input']:,}",
            f"{metrics['output']:,}",
        ]
        table.append("| " + " | ".join(map(str, values)) + " |")
    md = (templates / "tables.md.in").read_text().replace("__TABLE__", "\n".join(table))
    builds = []
    for group in groups.values():
        b = group["build"]
        values = [
            group["name"],
            *[
                f"{b[k]:,}"
                for k in (
                    "summary_tin",
                    "summary_tout",
                    "extraction_tin",
                    "extraction_tout",
                    "nodes",
                    "edges",
                    "valid_edges",
                )
            ],
            f"{b['mib']:.1f}",
        ]
        builds.append("| " + " | ".join(values) + " |")
    (OUT / "analysis.md").write_text(md.replace("__BUILDS__", "\n".join(builds)))
    files = ["analysis.md", "report.html"]
    for model in (ECNU, FLASH):
        files.extend(
            f"{model}/{f}.csv"
            for f in (
                "summary",
                "by-type",
                "by-dialogue",
                "questions",
                "build",
                "build-by-dialogue",
            )
        )
    files.extend(f"{ECNU}/{f}.csv" for f in ("pairs", "dp-evidence", "dp-cases"))
    with zipfile.ZipFile(OUT / "locomo-comparison.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for f in files:
            archive.write(OUT / f, f)
    print(OUT.resolve(), len(files), "files bundled")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse", action="store_true", help="Reuse the local verified.json snapshot"
    )
    args = parser.parse_args()
    if not args.reuse:
        extract.main()
        build_stats.main()
    analysis.main()
    render()
