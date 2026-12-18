"""Paired c0 SM runs for the two EM retrieval policies on both models."""

import argparse
import shutil
from pathlib import Path

import yaml
from lico_events.common import load
from scripts.context_pilot import BASE

ROOT = Path("artifacts/v3.4.4")
MODELS = {"llama": "llama3_8b_inst", "qwen": "q25_7b_inst"}
ARMS = ("first_token", "em_llm")


def setup(unit="message"):
    folder_root = ROOT if unit == "message" else ROOT / "round"
    source = BASE / "c0/source"
    load(source, "source")
    profiles = yaml.safe_load(Path("configs/server.yaml").read_text())["profiles"]
    folder_root.mkdir(parents=True)
    for model, profile in MODELS.items():
        for policy in ARMS:
            folder = folder_root / model / policy
            cfg = yaml.safe_load((BASE / "server.yaml").read_text())
            cfg["output"] = str(folder)
            cfg["profiles"] = {profile: cfg["profiles"].get(profile) or profiles[profile]}
            opts = dict(enabled=True, policy=policy, n_mem=4096)
            if policy == "em_llm":
                opts["repr_topk"] = 4
            cfg["segment"].update(
                update_unit=unit,
                profile=profile,
                modes=["SM"],
                context_scope="conversation",
                allow_rope_extrapolation=policy == "first_token",
                event_kv=opts,
            )
            folder.mkdir(parents=True)
            shutil.copytree(source, folder / "c0/source")
            (folder / "server.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit", choices=["message", "round"], default="message")
    setup(parser.parse_args().unit)
