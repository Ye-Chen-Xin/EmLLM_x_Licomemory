from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from lico_events import common as io
from lico_events import source
from scripts import event_window_queue as win


def test_make_chunk_before_v3_summaries_and_keep_raw(tmp_path, monkeypatch):
    cfg = yaml.safe_load(Path("configs/server.yaml").read_text())
    monkeypatch.syspath_prepend(cfg["repos"]["lico"])
    v3 = tmp_path / "v3.4.5/locomo10/message/em_llm"
    v4 = tmp_path / "v4.4.5/locomo10/message/em_llm"
    monkeypatch.setitem(win.V3, "445", v3)
    monkeypatch.setitem(win.ROOT, "445", v4)
    raw = {"dia_id": "D1:1", "speaker": "A", "text": 'I read "Perfect".'}
    doc = {
        "conversation": {"session_1": [raw], "session_1_date_time": "5:00 pm on 1 May, 2023"},
        "qa": [],
    }
    data, _, _ = source.prepare(doc, "c0")
    sess = data["sessions"][0]
    sess["text"] = "A: I read"
    sess["text_hash"] = io.sha(sess["text"])
    n = len(sess["text"])
    sess["turns"][0]["span"] = [0, n]
    src_path, seg_path, v3target = win.paths(v3, "v5-w2", "c0")
    sid = io.save(src_path, "source", data, {}, {})
    src = io.load(src_path)
    raw_id = io.save(src_path.parent / "segment/llama3_8b_inst/SM", "segments", [], {}, {})
    params = {"method": "topic_choice_v5", "window_size": 2}
    segdata = [
        {
            "sid": "D1",
            "text_hash": sess["text_hash"],
            "bounds": [0, n],
            "message_postprocess": {"event_ranges": [[0, 1]]},
        }
    ]

    def write_seg(group):
        io.save(
            win.paths(v3, group, "c0")[1],
            "segments",
            segdata,
            {"source": sid, "segments": raw_id},
            {"segment": {"message_postprocess": params}},
        )

    write_seg("v5-w2")
    parents = {"source": sid, "events": "session"}
    rec = win.prepare_cell("445", "v5-w2", "c0", src, parents, {})
    assert rec["restored"] == [0]
    assert not v3target.exists()
    _, _, dest = win.paths(v4, "v5-w2", "c0")
    m = io.load(dest / "chunks", "chunks")
    assert m["data"]["chunks"][0]["text"] == 'A: I read "Perfect".'
    assert m["data"]["chunks"][0]["event_ids"] == ["D1"]
    assert io.load(src_path) == src
    assert io.load(seg_path)["data"] == segdata
    assert win.prepare_cell("445", "v5-w2", "c0", src, parents, {}) == rec
    write_seg("v5")
    with pytest.raises(ValueError, match="incorrect upstream"):
        win.prepare_cell("445", "v5", "c0", src, parents, {})


def test_share_identical_input_but_not_chunk_ids(tmp_path, monkeypatch):
    cfg = yaml.safe_load(Path("configs/server.yaml").read_text())
    cfg["output"] = str(tmp_path)
    gen = win.SharedGenerator({"id": "local", "max_tokens": 6144}, cfg, False, "extraction")
    gen.aliases = {"legacy": "current", "current": "current", "other": "other"}
    requests = []

    def generate(msgs, budget):
        requests.append(msgs)
        return "ok", "stop", 10, 1

    monkeypatch.setattr(gen, "_generate_local", generate)

    def call(src, seq, prompt):
        parents = {"source": src, "original_chunks": seq}
        gen.bind(parents)
        return gen(prompt, lambda raw: (seq, raw), scope=io.sha(parents))

    assert call("legacy", "a", "one") == ("a", "ok")
    assert call("current", "b", "one") == ("b", "ok")
    assert len(requests) == 1
    call("other", "b", "one")
    call("current", "c", "two")
    assert len(requests) == 3


def test_source_aliases_reject_different_raw(tmp_path, monkeypatch):
    monkeypatch.setattr(win.q, "CONVERSATIONS", ("c0",))
    monkeypatch.setattr(win, "ROOT", {"445": tmp_path / "445", "446": tmp_path / "446"})
    src = {
        "cid": "c0",
        "sessions": [{"sid": "D1", "time": "2023", "turns": [{"raw": {"text": "abc"}}]}],
    }
    other = deepcopy(src)
    other["sessions"][0]["turns"][0]["raw"]["text"] = "xyz"
    for version, item in zip(win.ROOT, [src, other], strict=True):
        io.save(win.ROOT[version] / "c0/source", "source", item, {}, {})
    with pytest.raises(ValueError, match="different input"):
        win.shared_sources()
