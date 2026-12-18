"""Fresh alpha .85 sweep. Each job owns a complete group/conversation/gamma."""

import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import yaml

from lico_events import common as io
from lico_events import models
from lico_events.__main__ import main as cli
from scripts.progress_v322 import GROUPS, MODES

ROOT = Path("artifacts/v3.2.3")
OLD = Path("artifacts/v3.2.1")
GAMMAS = {"g20": 2.0, "g25": 2.5}


def setup():
    ROOT.mkdir()
    (ROOT / "claims").mkdir()
    shutil.copytree(OLD / "input", ROOT / "input")
    proof = json.loads((ROOT / "input/verification.json").read_text())
    io.require(
        io.filehash(ROOT / "input/locomo10.json") == proof["verified_snapshot"]["sha256"],
        "input hash",
    )
    jobs = []
    for tag, gamma in GAMMAS.items():
        for g in GROUPS:
            cfg = yaml.safe_load((OLD / g / "server.yaml").read_text())
            dest = ROOT / tag / g
            dest.mkdir(parents=True)
            cfg["output"] = str(dest)
            cfg["dataset"]["root"] = str(ROOT / "input/locomo10.json")
            cfg["segment"]["surprisal_threshold_gamma"] = gamma
            cfg["segment"]["smc"]["alpha"] = 0.85
            io.require(cfg["segment"]["modes"] == list(MODES), "unexpected modes")
            (dest / "server.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            for i in range(10):
                cid = f"c{i}"
                src = io.load(OLD / g / cid / "source", "source")
                io.require(io.sha(src["data"]) == proof["source_hashes"][cid], "unverified source")
                size = sum(len(s["text"]) for s in src["data"]["sessions"])
                factor = {"message_C": 1.7, "round_C": 1.25}.get(g, 1.0)
                jobs.append((size * factor, tag, g, cid))
    io.write(ROOT / "jobs.json", sorted(jobs, reverse=True))
    io.trace = ROOT / "setup.jsonl"
    p = models.profile(cfg, cfg["segment"]["profile"])
    io.require(
        p["resolved_revision"]
        == io.load(OLD / "b256_C/c0/segment/q25_7b_inst/SMC")["config"]["profiles"]["segment"][
            "resolved_revision"
        ],
        "different weights",
    )
    io.write(ROOT / "profile.json", p)


def run(worker):
    import torch

    io.require(torch.cuda.device_count() == 1, "single GPU required")
    torch.backends.cuda.matmul.allow_tf32 = False
    p = json.loads((ROOT / "profile.json").read_text())
    runtime = yaml.safe_load((ROOT / "g20/b256_C/server.yaml").read_text())["runtime"]
    io.trace = ROOT / f"worker_{worker}.jsonl"
    model = models.local(p, runtime)

    def resident(profile, settings):
        io.require(profile == p and settings == runtime, "different model request")
        return model

    with patch.object(models, "profile", return_value=p), patch.object(models, "local", resident):
        for _, tag, g, cid in json.loads((ROOT / "jobs.json").read_text()):
            claim = ROOT / "claims" / f"{tag}_{g}_{cid}"
            try:
                with claim.open("x") as f:
                    f.write(f"{worker} {os.environ['CUDA_VISIBLE_DEVICES']}")
            except FileExistsError:
                continue
            dest = ROOT / tag / g
            print(io.now(), tag, g, cid, flush=True)
            src = io.load(OLD / g / cid / "source", "source")
            sid = io.save(
                dest / cid / "source", "source", src["data"], src["parents"], src["config"]
            )
            io.require(sid == src["id"], "source mismatch")
            with patch.object(
                sys,
                "argv",
                [
                    "lico_events",
                    "segment",
                    "--config",
                    str(dest / "server.yaml"),
                    "--conversation",
                    cid,
                    "--offline",
                ],
            ):
                cli()
    print(io.now(), "done", worker, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup()
    else:
        run(sys.argv[1])
