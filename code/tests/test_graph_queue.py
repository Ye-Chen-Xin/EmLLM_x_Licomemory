import json
import os
import sys
from types import SimpleNamespace

import pytest
import yaml

from scripts import graph_queue as queue


def test_graph_groups_share_facts_and_continue_on_error(tmp_path, monkeypatch, capsys):
    root = tmp_path / "version" / "locomo10" / "message" / "em_llm"
    root.mkdir(parents=True)
    cfg = {"output": str(root), "models": str(tmp_path), "memory": {"embedding": "model"}}
    config = tmp_path / "test.yaml"
    config.write_text(yaml.safe_dump(cfg))
    queue.io.write(tmp_path / "model" / "config.json", {"hidden_size": 2})
    monkeypatch.setattr(sys, "argv", ["graph_queue", "--config", str(config), "--gpu", "6"])
    monkeypatch.setattr(queue, "CONVERSATIONS", ("c0", "c1"))
    monkeypatch.setattr(queue.os, "umask", lambda mask: None)
    monkeypatch.setattr(queue.os, "environ", os.environ.copy())
    cuda = SimpleNamespace(device_count=lambda: 1, is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))

    def device(cmd, text):
        assert cmd[1:3] == ["-i", "6"]
        return "GPU-six\n"

    calls = []

    def stage(args, cfg, out):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-six"
        assert args.stage == "build" and args.resume and not args.allow_paid
        assert args.facts == root / args.conversation / "facts"
        assert args.summaries == out.parent / "summaries"
        calls.append(out)
        vector = [1.0] if len(calls) == 2 else [1.0, 0.0]
        data = {
            "nodes": [["A", {"entity_name": "A", "embedding": vector}], ["B", {}]],
            "rels": [{"embedding": [1.0, 0.0]}],
            "chunks": [],
            "summaries": [],
            "memberships": [],
        }
        queue.io.save(out, "graph", data, {}, {})

    monkeypatch.setattr(queue.subprocess, "check_output", device)
    monkeypatch.setattr(queue, "stage", stage)
    with pytest.raises(SystemExit, match="1"):
        queue.main()
    assert calls == [
        queue.paths(root, group, cid)[2] / "graph"
        for group in queue.GROUPS
        for cid in queue.CONVERSATIONS
    ]
    folder = root / "graph_queue"
    run = json.loads((folder / "current_run.json").read_bytes())["run"]
    report = json.loads((folder / "timings" / run / "queue.json").read_bytes())
    assert report["failed"] == [["original", "c1"]]
    queue.status(folder)
    output = capsys.readouterr().out
    assert "original 1/2 failed" in output and "v6.1-w2 2/2 finished" in output
