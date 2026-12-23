import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from lico_events import common as io
from lico_events.memory import extraction_inputs
from lico_events.models import Generator
from scripts.extraction_queue import results, stage


@pytest.mark.parametrize("workers", [1, 4])
def test_bad_chunk_is_isolated_and_retry_limit_survives_resume(tmp_path, monkeypatch, workers):
    cfg = yaml.safe_load(Path("configs/server.yaml").read_text())
    cfg["output"] = str(tmp_path)
    cfg["memory"].update(enable_concurrent=True, local_batch_size=workers)
    gen = Generator(cfg["profiles"][cfg["memory"]["extraction"]], cfg, False, "extraction")
    rows = [
        dict(
            chunk_id=i,
            session_id="D1",
            session_time="2023/01/01",
            dia_ids=[f"D1:{i}"],
            text=f"marker-{i}",
        )
        for i in range(7)
    ]
    calls = Counter()

    def generate(messages, budget):
        prompt = messages[0]["content"]
        i = next(i for i in range(len(rows)) if f"marker-{i}" in prompt)
        calls[i] += 1
        if i == 1 or (i == 2 and calls[i] < 3):
            return '("entity"|Partial|person)##', "length", 40, budget
        if i == 3:
            return " ", "stop", 40, 1
        return f'("entity"|Person{i}|person)####END##', "stop", 40, 10

    monkeypatch.setattr(gen, "_generate_local", generate)
    path = tmp_path / "chunks"
    io.save(path, "chunks", dict(chunks=rows), dict(source="src"), {})
    _, parents = extraction_inputs(io.load(path))
    args = SimpleNamespace(
        stage="extract", conversation="c0", chunks=path, allow_paid=False, resume=True, profile=None
    )
    folder = tmp_path / "c0" / "facts"
    stage(args, cfg, folder, extraction_generator=gen)
    assert calls == {0: 1, 1: 3, 2: 3, 3: 3, 4: 1, 5: 1, 6: 1}
    facts = io.load(folder, "facts")
    assert [f["chunk"] for f in facts["data"]] == list(range(len(rows)))
    for i in [1, 3]:
        failure = facts["data"][i]
        assert failure["entities"] == failure["relationships"] == []
        assert failure["extraction_error"]["attempts"] == 3
    assert facts["data"][2]["entities"][0]["entity"] == "Person2"
    assert facts["data"][-1]["entities"][0]["entity"] == "Person6"
    assert results(tmp_path, "c0", rows, parents)["skipped"] == [1, 3]
    failed = json.loads((folder / "failed_chunks.json").read_bytes())
    assert [(r["chunk"], r["dia_ids"]) for r in failed] == [(1, ["D1:1"]), (3, ["D1:3"])]
    monkeypatch.setattr(gen, "_generate_local", lambda *_: pytest.fail("extra generation"))
    # Reconstruct the manifest from the raw cache alone, including exhausted chunks.
    replayed = tmp_path / "replayed"
    stage(args, cfg, replayed, extraction_generator=gen)
    assert io.load(replayed) == facts
    assert gen.cfg is cfg and "scope" not in cfg
