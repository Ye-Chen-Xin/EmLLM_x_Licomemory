"""Run one C-precision group using the standard CLI caches and a resident 7B model."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import yaml

from lico_events import common as io
from lico_events import models
from lico_events.__main__ import main as cli

ROOT = Path("artifacts/v3.2.2")
GROUPS = ("b128_C", "b256_C", "b512_C", "b1024_C", "b2048_C", "round_C", "message_C")
MODES = ("S", "SM", "SC", "SMC")


def run(group):
    import torch

    io.require(group in GROUPS and torch.cuda.device_count() == 1, "one GPU per group")
    torch.backends.cuda.matmul.allow_tf32 = False
    dest = ROOT / group
    dest.mkdir(parents=True)
    cfg = yaml.safe_load(Path("configs/smc.yaml").read_text())
    cfg["output"] = str(dest)
    params = cfg["segment"]
    params["modes"] = list(MODES)
    params["surprisal_threshold_gamma"] = 3.0
    cfg["dataset"]["root"] = str(ROOT / "input/locomo10.json")
    if group.startswith("b"):
        params["exc_block_size"] = int(group[1:-2])
    else:
        params.update(update_unit=group[:-2], exc_block_size=None)
    path = dest / "server.yaml"
    if path.exists():
        io.require(yaml.safe_load(path.read_text()) == cfg, "incompatible experiment")
    else:
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    # Reuse the same revision and model for the ten isolated conversations.
    io.trace = dest / "worker.jsonl"
    p = models.profile(cfg, params["profile"])
    model = None

    def resident(profile, runtime):
        nonlocal model
        io.require(profile == p and runtime == cfg["runtime"], "different model request")
        if model is None:
            model = models_local(profile, runtime)
        return model

    models_local = models.local
    with patch.object(models, "profile", return_value=p), patch.object(models, "local", resident):
        for i in range(10):
            cid = f"c{i}"
            source = io.load(Path("artifacts/v3.2.1") / group / cid / "source", "source")
            sid = io.save(
                dest / cid / "source",
                "source",
                source["data"],
                source["parents"],
                source["config"],
                True,
            )
            io.require(sid == source["id"], "different source")
            print(io.now(), group, cid, os.getenv("CUDA_VISIBLE_DEVICES"), flush=True)
            with patch.object(
                sys,
                "argv",
                [
                    "lico_events",
                    "segment",
                    "--config",
                    str(path),
                    "--conversation",
                    cid,
                    "--offline",
                ],
            ):
                cli()
    print(io.now(), group, "complete", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
