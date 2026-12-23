import json
import os
import sys
from queue import Queue
from types import SimpleNamespace

import pytest

from scripts import summary_queue as queue


def test_serial_groups_record_separate_times(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1))
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(queue, "Generator", lambda *_: SimpleNamespace(workers=4))
    timings = tmp_path / "summary_queue" / "timings" / "trial"
    calls = []

    def process(cfg, group, cid, gen):
        assert gen.workers == 4
        assert queue.timing_status(timings, group).startswith("running ")
        calls.append((group, cid, os.environ["CUDA_VISIBLE_DEVICES"], gen))
        return dict(total=1, regex=1, retries=0, fallbacks=0)

    monkeypatch.setattr(queue, "process_conversation", process)
    cfg = {"output": str(tmp_path)}
    pending = Queue()
    for group in [*queue.GROUPS[2:], None, None]:
        pending.put(group)
    with queue.timer(timings, "queue"):
        for gpu, first in zip(queue.GPUS, queue.GROUPS):
            queue.worker(cfg, {}, gpu, str(gpu), first, pending, timings)
    assert len(calls) == 50 and pending.empty()
    assert len({id(gen) for _, _, _, gen in calls}) == 2
    for group in queue.GROUPS:
        record = json.loads((timings / f"{group}.json").read_bytes())
        assert record["state"] == "finished" and record["elapsed_seconds"] >= 0
        assert record["finished"] >= record["started"]
        assert [(cid, gpu) for g, cid, gpu, _ in calls if g == group] == [
            (f"c{i}", str(record["gpu"])) for i in range(10)
        ]
    assert queue.timing_status(timings, "queue").startswith("finished ")


def test_interrupted_timer_saves_failure(tmp_path):
    with pytest.raises(KeyboardInterrupt), queue.timer(tmp_path, "group"):
        raise KeyboardInterrupt
    info = json.loads((tmp_path / "group.json").read_bytes())
    assert info["state"] == "failed" and info["elapsed_seconds"] >= 0
