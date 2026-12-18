"""Fresh SMC_RATIO supplement to the two paired gamma runs."""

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
from lico_events.source import replay
from scripts.progress_v322 import GROUPS

ROOTS = [Path("artifacts/v3.2.1"), Path("artifacts/v3.2.2")]
LOG = ROOTS[1] / "ratio_run"
BASE = "segment/q25_7b_inst"


def setup():
    LOG.mkdir()
    (LOG / "claims").mkdir()
    io.trace = LOG / "setup.jsonl"
    jobs = []
    profile = None
    for root, gamma in zip(ROOTS, (2, 3), strict=True):
        proof = json.loads((root / "input/verification.json").read_text())
        for g in GROUPS:
            d = root / g
            cfg = yaml.safe_load((d / "server.yaml").read_text())
            cfg["dataset"]["root"] = str(root / "input/locomo10.json")
            cfg["output"] = str(d)
            s = cfg["segment"]
            assert s["surprisal_threshold_gamma"] == gamma and s["graph_precision"] == "C"
            s.pop("smc")
            s.update(
                modes=["SMC_RATIO"],
                smc_ratio={"epsilon": 1e-8},
                mode_overrides={
                    "SMC_RATIO": {"similarity_refinement": True, "similarity_metric": "smc_ratio"}
                },
            )
            if profile is None:
                profile = models.profile(cfg, s["profile"])
            with (d / "smc_ratio.yaml").open("x") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            for i in range(10):
                cid = f"c{i}"
                src = io.load(d / cid / "source", "source")
                assert io.sha(src["data"]) == proof["source_hashes"][cid]
                path = d / cid / BASE
                assert (
                    not (path / "SMC_RATIO").exists() and not (path / "smc_ratio_sessions").exists()
                )
                assert (path / "SMC/_SUCCESS").exists()
                size = sum(len(s["text"]) for s in src["data"]["sessions"])
                jobs.append((size * {"message_C": 1.7, "round_C": 1.25}.get(g, 1), str(d), cid))
        baseline = io.load(root / "b256_C/c0" / BASE / "SMC")
        assert (
            profile["resolved_revision"]
            == baseline["config"]["profiles"]["segment"]["resolved_revision"]
        )
        snap = root / "ratio_snapshot"
        snap.mkdir()
        for f in [
            *Path("lico_events").glob("*.py"),
            Path(__file__),
            Path("scripts/sweep_ratio.sh"),
        ]:
            shutil.copy(f, snap)
    io.write(LOG / "profile.json", profile)
    io.write(LOG / "jobs.json", sorted(jobs, reverse=True))


def run(worker):
    import torch

    assert torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = False
    p = json.loads((LOG / "profile.json").read_text())
    runtime = yaml.safe_load((ROOTS[0] / "b128_C/smc_ratio.yaml").read_text())["runtime"]
    io.trace = LOG / f"{worker}.jsonl"
    model = models.local(p, runtime)

    def resident(profile, settings):
        assert profile == p and settings == runtime
        return model

    with patch.object(models, "profile", return_value=p), patch.object(models, "local", resident):
        for _, dest, cid in json.loads((LOG / "jobs.json").read_text()):
            d = Path(dest)
            path = d / cid / BASE
            if (path / "SMC_RATIO/_SUCCESS").exists():
                continue
            claim = LOG / "claims" / f"{d.parent.name}_{d.name}_{cid}"
            try:
                claim.mkdir()
            except FileExistsError:
                continue
            print(io.now(), dest, cid, worker, os.environ["CUDA_VISIBLE_DEVICES"], flush=True)
            tmp = path / "ratio_run"
            tmp.mkdir()
            with patch.object(
                sys,
                "argv",
                [
                    "lico_events",
                    "segment",
                    "--config",
                    str(d / "smc_ratio.yaml"),
                    "--conversation",
                    cid,
                    "--offline",
                    "--out",
                    str(tmp),
                ],
            ):
                cli()
            obj = io.load(tmp / "SMC_RATIO", "segments")
            src = io.load(d / cid / "source", "source")
            replay(src, obj)
            assert obj["parents"]["source"] == src["id"]
            (tmp / "smc_ratio_sessions").rename(path / "smc_ratio_sessions")
            (tmp / "SMC_RATIO").rename(path / "SMC_RATIO")


def progress():
    for root in ROOTS:
        for g in GROUPS:
            paths = [root / g / f"c{i}" / BASE for i in range(10)]
            done = sum((p / "SMC_RATIO/_SUCCESS").exists() for p in paths)
            rows = sum(
                1
                for p in paths
                for sub in (p, p / "ratio_run")
                for _ in sub.glob("smc_ratio_sessions/*/*/row.json")
            )
            print(root.name, g, f"{done}/10", f"{rows}/272")
    for f in LOG.glob("*.status"):
        if f.read_text().strip() != "0":
            print("failed", f)
    if (LOG / "exit_status").exists():
        print("exit", (LOG / "exit_status").read_text().strip())


if __name__ == "__main__":
    if len(sys.argv) == 1:
        progress()
    elif sys.argv[1] == "setup":
        setup()
    else:
        run(sys.argv[1])
