"""Run cross-update buffers with and without speaker labels."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import yaml

from lico_events.common import require
from scripts import sweep_v333 as baseline
from scripts.sweep_v333 import MODES, PROFILE

GROUPS = ("message_C", "round_C")


def paths(version):
    require(version in ("2", "3"), "expected 2 or 3")
    return Path("artifacts/v3.4." + version), Path("artifacts/v3.4." + str(int(version) - 2))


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
        require(cfg["segment"]["include_role"] == (ROOT.name == "v3.4.3"), "role mismatch")
        cfg["segment"]["buffer_max_tokens"] = 512
        cfg["dataset"]["root"] = str(ROOT / "input/locomo10.json")
        cfg["output"] = str(ROOT / g)
        (ROOT / g).mkdir()
        (ROOT / g / "server.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    jobs = [j for j in json.loads((OLD / "jobs.json").read_text()) if j[1] in GROUPS]
    require(
        len(jobs) == 20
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
    ROOT, OLD = paths(sys.argv[1])
    if sys.argv[2] == "setup":
        setup()
    else:
        with patch.multiple(baseline, ROOT=ROOT, OLD=OLD):
            baseline.run(sys.argv[2], GROUPS[0])
