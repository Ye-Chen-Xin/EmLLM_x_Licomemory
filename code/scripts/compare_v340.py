"""Cross-check the full forward against the unprotected v3.3.6 baseline."""

import csv
import json
from pathlib import Path

from lico_events.common import require, sha
from scripts.sweep_v340 import ROOT, PROFILE, GROUPS, MODES


def rows(folder, filename):
    with (folder / filename).open() as f:
        return list(csv.DictReader(f))


def compare():
    checks = rows(ROOT, "verification.csv")
    require(
        {(r["group"], r["cid"]) for r in checks}
        == {(g, f"c{i}") for g in GROUPS for i in range(10)},
        "incomplete verification",
    )
    baseline = Path("artifacts/v3.3.6")
    for r in checks:
        path = baseline / r["group"] / r["cid"] / "segment" / PROFILE / "S/manifest.json"
        data = json.loads(path.read_bytes())["data"]
        require(
            sha([(s["tokens"], s["initial"]) for s in data]) == r["token_trace_sha"],
            f"unexpected Surprise trace difference in {path}",
        )
    records = []
    for folder in (baseline, Path("artifacts/v3.3.9"), ROOT):
        group = rows(folder, "metrics.csv")
        require(
            {(r["group"], r["mode"]) for r in group} == {(g, m) for g in GROUPS for m in MODES},
            "incomplete metrics",
        )
        for r in group:
            records.append(
                dict(
                    version=folder.name,
                    **{
                        k: r.get(k, "")
                        for k in (
                            "group",
                            "mode",
                            "sessions",
                            "tokens",
                            "events",
                            "initial",
                            "aligned_pct",
                            "turn_pct",
                            "inside_word",
                            "inside_word_pct",
                            "merged",
                            "forced",
                            "short_tail",
                        )
                    },
                )
            )
    with (ROOT / "comparison.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print("50 matching token traces, 75 comparison rows")


if __name__ == "__main__":
    compare()
