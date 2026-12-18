"""Local Llama 3 8B Instruct, first optimal boundary, 6-token prefix, GPU KV cache."""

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

GROUPS = ("b128_C", "b256_C", "b512_C", "round_C", "message_C")

ROOT = Path("artifacts/v3.3.3")
OLD = Path("artifacts/v3.3.1")
MODES = ("S", "SM", "SC", "SMC", "SMC_RATIO")
PROFILE = "llama3_8b_inst"
MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
LOCAL = "models/meta-llama/Llama-3.1-8B-Instruct"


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
    for g in GROUPS:
        cfg = yaml.safe_load(Path("configs/llama_first.yaml").read_text())
        dest = ROOT / g
        dest.mkdir()
        cfg["output"] = str(dest)
        cfg["dataset"]["root"] = str(ROOT / "input/locomo10.json")
        params = cfg["segment"]
        if g.startswith("b"):
            params.pop("update_unit", None)
            params["exc_block_size"] = int(g[1:-2])
        else:
            params.update(update_unit=g[:-2], exc_block_size=None)
        io.require(
            params["modes"] == list(MODES) and params["profile"] == PROFILE,
            "unexpected modes or model",
        )
        (dest / "server.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        for i in range(10):
            cid = f"c{i}"
            src = io.load(OLD / g / cid / "source", "source")
            io.require(io.sha(src["data"]) == proof["source_hashes"][cid], "unverified source")
            size = sum(len(s["text"]) for s in src["data"]["sessions"])
            factor = {"message_C": 4, "round_C": 2.5}.get(g, 1.0)
            jobs.append((size * factor, g, cid))
    io.write(ROOT / "jobs.json", sorted(jobs, reverse=True))
    io.trace = ROOT / "setup.jsonl"
    p = models.profile(cfg, PROFILE)
    io.require(p == json.loads((OLD / "profile.json").read_text()), "model changed")
    for name in ("config.json", "README.md", "generation_config.json"):
        shutil.copy(Path(LOCAL) / name, ROOT / ("model_" + name))
    io.write(ROOT / "profile.json", p)


def run(worker, runtime_group="b256_C"):
    import torch

    io.require(torch.cuda.device_count() == 1, "single GPU required")
    torch.backends.cuda.matmul.allow_tf32 = False
    p = json.loads((ROOT / "profile.json").read_text())
    runtime = yaml.safe_load((ROOT / runtime_group / "server.yaml").read_text())["runtime"]
    io.trace = ROOT / f"worker_{worker}.jsonl"
    model = models.local(p, runtime)

    def resident(profile, settings):
        io.require(profile == p and settings == runtime, "different model request")
        return model

    with patch.object(models, "profile", return_value=p), patch.object(models, "local", resident):
        for _, g, cid in json.loads((ROOT / "jobs.json").read_text()):
            claim = ROOT / "claims" / f"{g}_{cid}"
            try:
                with claim.open("x") as f:
                    f.write(f"{worker} {os.environ['CUDA_VISIBLE_DEVICES']}")
            except FileExistsError:
                continue
            dest = ROOT / g
            print(io.now(), g, cid, flush=True)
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
