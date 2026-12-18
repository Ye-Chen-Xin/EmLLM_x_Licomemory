"""Native EM-LLM refinement and accumulation for LoCoMo."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import yaml

from lico_events.common import require
from scripts import sweep_v333 as baseline
from scripts.sweep_v333 import GROUPS, MODES, PROFILE

ROOT = Path("artifacts/v3.4.0")
OLD = Path("artifacts/v3.3.9")


def setup():
    ROOT.mkdir()
    (ROOT / "claims").mkdir()
    import shutil
    from lico_events import common as io
    from lico_events import models

    shutil.copytree(OLD / "input", ROOT / "input")
    proof = json.loads((ROOT / "input/verification.json").read_text())
    require(
        io.filehash(ROOT / "input/locomo10.json") == proof["verified_snapshot"]["sha256"],
        "source mismatch",
    )
    for g in GROUPS:
        cfg = yaml.safe_load((OLD / g / "server.yaml").read_text())
        require(
            cfg["segment"]["tie_break"] == "first" and cfg["segment"]["modes"] == list(MODES),
            "bad baseline",
        )
        cfg["segment"].update(
            first_event_min_tokens=0,
            include_role=False,
            search_policy="native",
            event_finalization="em_llm",
            min_block_size=8,
            max_block_size=512,
        )
        for key in ("search_radius", "search_radius_right"):
            cfg["segment"].pop(key)
        cfg["dataset"]["root"] = str(ROOT / "input/locomo10.json")
        cfg["output"] = str(ROOT / g)
        (ROOT / g).mkdir()
        (ROOT / g / "server.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    jobs = json.loads((OLD / "jobs.json").read_text())
    require(
        len(jobs) == 50
        and {(g, cid) for _, g, cid in jobs} == {(g, f"c{i}") for g in GROUPS for i in range(10)},
        "incomplete jobs",
    )
    for _, g, cid in jobs:
        require(
            io.sha(io.load(OLD / g / cid / "source", "source")["data"])
            == proof["source_hashes"][cid],
            "input mismatch",
        )
    io.write(ROOT / "jobs.json", jobs)
    io.trace = ROOT / "setup.jsonl"
    p = models.profile(cfg, PROFILE)
    require(p == json.loads((OLD / "profile.json").read_text()), "model mismatch")
    io.write(ROOT / "profile.json", p)
    for name in ("config.json", "README.md", "generation_config.json"):
        shutil.copy(Path(baseline.LOCAL) / name, ROOT / ("model_" + name))


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup()
    else:
        with patch.multiple(baseline, ROOT=ROOT, OLD=OLD):
            baseline.run(sys.argv[1])
