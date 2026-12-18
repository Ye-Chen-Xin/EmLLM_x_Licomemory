"""Reproduce the local Llama cache comparison in a fresh output directory."""

import argparse
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from lico_events import common as io
from lico_events import models
from lico_events.__main__ import main
from lico_events.segment import forward


def probe(m, tok):
    sentences = ["I adopted a dog named Max", "I bought a car named Max"]
    ids = [tok(t, add_special_tokens=False).input_ids for t in sentences]
    assert len(ids[0]) == len(ids[1]) and ids[0][-1] == ids[1][-1]

    def keys(seq, cache):
        return (
            torch.cat(
                [
                    b[2]
                    for b in forward(
                        m, seq, [0, 20, 31], 4, 4096, kv_cache=cache, sink=128 if cache else 0
                    )
                ],
                dim=-2,
            )[0, :, :, -1, :]
            .flatten(1)
            .float()
        )

    a, b = [keys(x, True) for x in ids]
    z = keys(ids[0], False)
    result = dict(
        text=sentences,
        token=tok.decode(ids[0][-1:]),
        ids=ids,
        layers=[0, 20, 31],
        context_cos=torch.cosine_similarity(a, b).tolist(),
        cache_cos=torch.cosine_similarity(a, z).tolist(),
        context_l2=torch.linalg.vector_norm(a - b, dim=1).tolist(),
    )
    print(result, flush=True)
    return result


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/llama_kv.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    dest = Path(cfg["output"])
    old = Path("artifacts/v3.3.1/message_C")
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copy(args.config, dest / "server.yaml")
    io.trace = dest / "init.jsonl"
    p = models.profile(cfg, cfg["segment"]["profile"])
    assert p == io.load(old / "c0/segment/llama3_8b_inst/SM")["config"]["profiles"]["segment"]
    m, tok = models.local(p, cfg["runtime"])
    io.write(dest / "key_comparison.json", probe(m, tok))
    with (
        patch.object(models, "profile", return_value=p),
        patch.object(models, "local", return_value=(m, tok)),
    ):
        for i in range(10):
            cid = f"c{i}"
            if not (dest / cid / "source").exists():
                shutil.copytree(old / cid / "source", dest / cid / "source")
            with patch.object(
                sys,
                "argv",
                [
                    "lico_events",
                    "segment",
                    "--offline",
                    "--config",
                    str(dest / "server.yaml"),
                    "--conversation",
                    cid,
                ],
            ):
                main()


if __name__ == "__main__":
    run()
