"""Fresh LoCoMo10 runs. Recall has an isolated cache and model trajectory per method."""

import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import yaml

from lico_events import common as io
from lico_events import models
from scripts.sweep_v333 import MODES, cli

MODEL = os.environ.get("LOCOMO344_MODEL", "llama")
io.require(MODEL in ("llama", "qwen"), "unknown model")
QWEN = MODEL == "qwen"
PROFILE = "q25_7b_inst" if QWEN else "llama3_8b_inst"
DEPTH = 28 if QWEN else 32
LLAMA_ROOT = Path("artifacts/v3.4.4/locomo10")
ROOT = LLAMA_ROOT.with_name("locomo10_qwen") if QWEN else LLAMA_ROOT
BASE = Path("artifacts/v3.4.2")
UNITS = ("message", "round")
RECALL = ("first_token", "em_llm")
CONTIGUITY = os.environ.get("LOCOMO345") == "1"
CONTROL = ROOT
ARMS = RECALL if CONTIGUITY else ("reset", "local", "full", *RECALL)
if CONTIGUITY:
    ROOT = Path("artifacts/v3.4.5") / CONTROL.name


def setup():
    if QWEN:
        pilot = LLAMA_ROOT.parent / "qwen/em_llm/c0/segment" / PROFILE / "SM"
        expected = io.load(pilot, "segments")["config"]["profiles"]["segment"]
    else:
        expected = json.loads((BASE / "profile.json").read_text())
    ROOT.mkdir(parents=True)
    (ROOT / "claims").mkdir()
    shutil.copytree(BASE / "input", ROOT / "input")
    proof = json.loads((ROOT / "input/verification.json").read_text())
    io.require(
        io.filehash(ROOT / "input/locomo10.json") == proof["verified_snapshot"]["sha256"],
        "input hash",
    )
    jobs = []
    for unit in UNITS:
        for arm in ARMS:
            recall = arm in RECALL
            root = ROOT / unit / arm
            root.mkdir(parents=True)
            cfg = yaml.safe_load((BASE / (unit + "_C") / "server.yaml").read_text())
            cfg["output"] = str(root)
            cfg["dataset"]["root"] = str(ROOT / "input/locomo10.json")
            seg = cfg["segment"]
            if QWEN:
                cfg["profiles"] = {
                    PROFILE: {k: v for k, v in expected.items() if k != "resolved_revision"}
                }
                seg["profile"] = PROFILE
            seg.update(
                context_scope={"reset": "session", "full": "full_conversation"}.get(
                    arm, "conversation"
                ),
                allow_rope_extrapolation=arm in ("local", "full", "first_token"),
                event_kv={"enabled": recall, "n_mem": 4096},
            )
            if recall:
                seg["event_kv"]["policy"] = arm
            if arm == "em_llm":
                seg["event_kv"]["repr_topk"] = 4
            if QWEN:
                ref = yaml.safe_load((LLAMA_ROOT / unit / arm / "server.yaml").read_text())[
                    "segment"
                ]
                io.require(seg == dict(ref, profile=PROFILE), "segment config differs")
            if CONTIGUITY:
                prior = yaml.safe_load((CONTROL / unit / arm / "server.yaml").read_text())
                io.require(prior["segment"] == seg, "v3.4.4 mismatch")
                seg["event_kv"].update(use_contiguity_buffer=True, contiguity_buffer_size=0.3)
            (root / "server.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            for i in range(10):
                cid = f"c{i}"
                src = BASE / (unit + "_C") / cid / "source"
                io.require(
                    io.sha(io.load(src, "source")["data"]) == proof["source_hashes"][cid],
                    "wrong source",
                )
                shutil.copytree(src, root / cid / "source")
                for mode in MODES if recall else ("all",):
                    jobs.append([unit, arm, cid, mode])
    lengths = {
        r[2]: r[0] for r in json.loads((BASE / "jobs.json").read_text()) if r[1] == "message_C"
    }
    jobs.sort(
        key=lambda r: (
            r[3] not in ("SM", "all"),
            -lengths[r[2]] * (1.7 if r[0] == "message" else 1) * (2 if r[1] == "em_llm" else 1),
        )
    )
    if CONTIGUITY:
        prior_jobs = json.loads((CONTROL / "jobs.json").read_text())
        io.require(jobs == [j for j in prior_jobs if j[1] in RECALL], "wrong recall jobs")
    elif QWEN:
        io.require(jobs == json.loads((LLAMA_ROOT / "jobs.json").read_text()), "job mismatch")
    io.write(ROOT / "jobs.json", jobs)
    io.trace = ROOT / "setup.jsonl"
    p = models.profile(cfg, PROFILE)
    io.require(p == expected, "model changed")
    io.write(ROOT / "profile.json", p)


def worker(name):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    p = json.loads((ROOT / "profile.json").read_text())
    runtime = yaml.safe_load((ROOT / "message" / ARMS[0] / "server.yaml").read_text())["runtime"]
    io.trace = ROOT / (name + ".jsonl")
    model = models.local(p, runtime)
    with (
        patch.object(models, "profile", return_value=p),
        patch.object(models, "local", return_value=model),
    ):
        for unit, arm, cid, mode in json.loads((ROOT / "jobs.json").read_text()):
            key = f"{unit}_{arm}_{cid}_{mode}"
            try:
                with (ROOT / "claims" / key).open("x") as f:
                    f.write(name)
            except FileExistsError:
                continue
            root = ROOT / unit / arm
            target = root / cid / "segment" / PROFILE
            args = [
                "lico_events",
                "segment",
                "--offline",
                "--conversation",
                cid,
                "--config",
                str(root / "server.yaml"),
            ]
            if mode != "all":
                work = target / "runs" / mode
                args += ["--modes", mode, "--out", str(work)]
            print(io.now(), key, flush=True)
            with patch.object(sys, "argv", args):
                cli()
            if mode != "all":
                (work / mode).rename(target / mode)
            (ROOT / "claims" / (key + ".done")).touch()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup()
    else:
        worker(sys.argv[1])
