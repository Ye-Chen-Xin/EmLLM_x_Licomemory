"""Validate v3.4.4 round against the saved message trajectories."""

import csv
from unittest.mock import patch
from scripts import report_v344 as report
from scripts.sweep_v344 import ROOT, MODELS, ARMS
from lico_events.common import require, load

ROUND = ROOT / "round"


def compare():
    rows = []
    for model, profile in MODELS.items():
        for policy in ARMS:
            path = f"{model}/{policy}/c0/segment/{profile}/SM"
            old, new = (load(root / path, "segments") for root in (ROOT, ROUND))
            a, b = old["config"], new["config"]
            require(
                a["profiles"] == b["profiles"] and a["code"] == b["code"],
                "different weights or code",
            )
            require(
                a["segment"]["update_unit"] == "message"
                and b["segment"] == dict(a["segment"], update_unit="round"),
                "different settings",
            )
            for x, y in zip(old["data"], new["data"], strict=True):
                require(
                    x["sid"] == y["sid"]
                    and [t["id"] for t in x["tokens"]] == [t["id"] for t in y["tokens"]],
                    "different tokens",
                )
                ends = x["update_ends"]
                require(
                    y["update_ends"] == ends[1::2] + (ends[-1:] if len(ends) % 2 else []),
                    "wrong round endpoints",
                )
                p, q = [set(z["bounds"][1:-1]) for z in (x, y)]
                rows.append(
                    dict(
                        model=model,
                        policy=policy,
                        session=x["sid"],
                        messages=len(ends),
                        rounds=len(y["update_ends"]),
                        shared=len(p & q),
                        message_only=len(p - q),
                        round_only=len(q - p),
                    )
                )
    report.write("unit_comparison.csv", rows)
    summary = []
    for name, folder in [("message", ROOT), ("round", ROUND)]:
        with (folder / "metrics.csv").open() as f:
            summary.extend(dict(unit=name, **r) for r in csv.DictReader(f))
    report.write("unit_metrics.csv", summary)
    print((ROOT / "unit_metrics.csv").read_text())


if __name__ == "__main__":
    with patch.object(report, "ROOT", ROUND):
        report.main()
    compare()
