import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from lico_events.models import Generator


def config():
    return yaml.safe_load(Path("configs/server.yaml").read_text())


def test_paper_roles_and_original_retrieval(monkeypatch):
    from lico_events.memory import native_config

    cfg = config()
    monkeypatch.syspath_prepend(cfg["repos"]["lico"])
    retriever = native_config(cfg).retriever
    assert (
        retriever.top_k,
        retriever.top_k_triples,
        retriever.top_chunks,
        retriever.top_summary,
    ) == (5, 20, 15, 1)
    assert cfg["memory"]["embedding"] == "BAAI/bge-m3"
    for role in ("extraction", "summary"):
        model = cfg["profiles"][cfg["memory"][role]]
        assert model["id"].endswith("Meta-Llama-3-8B-Instruct")
        assert (model["temperature"], model["max_tokens"]) == (0.1, 1000)


@pytest.mark.parametrize("role", ["answer", "query", "judge"])
def test_generation_request(tmp_path, monkeypatch, role):
    cfg = config()
    cfg["output"] = str(tmp_path)
    cfg["runtime"].update(allow_paid_api=True, max_requests=1, max_usd=1)
    profile = cfg["profiles"][cfg["qa"][role]]
    profile.update(verified=True, usd_per_million=[1, 1])
    monkeypatch.setenv(profile["api_key_env"], "test")
    monkeypatch.setenv("LLAMA_BASE_URL", "https://example.invalid/v1")

    def create(**kwargs):
        assert kwargs["temperature"] == (0 if role == "judge" else 0.1)
        assert kwargs["max_tokens"] == (10 if role == "judge" else 1000)
        assert "reasoning_effort" not in kwargs
        assert "max_completion_tokens" not in kwargs
        choice = SimpleNamespace(message=SimpleNamespace(content="yes"), finish_reason="stop")
        usage = SimpleNamespace(prompt_tokens=5, completion_tokens=1)
        return SimpleNamespace(choices=[choice], id="test", usage=usage)

    def client(**kwargs):
        if role == "judge":
            assert kwargs["base_url"] == "https://example.invalid/v1"
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=client))
    assert Generator(profile, cfg, True, role)("test") == "yes"


@pytest.mark.parametrize("script", ["downstream", "run_pair"])
def test_refined_segments_are_used(script):
    env = dict(os.environ, CONFIG="configs/server.yaml", CID="c0", PROFILE="llama3_8b_inst")
    cmd = ["bash", f"scripts/{script}.sh", "--dry-run"]
    output = subprocess.run(cmd, env=env, text=True, capture_output=True, check=True)
    group = "artifacts/v-default/post-messages-v6-greedy-w2/c0"
    assert f"--segments {group}/segment/llama3_8b_inst/SM" in output.stderr
    assert f"summarize --events {group}/llama3_8b_inst/licomemory/events" in output.stderr
    assert (
        output.stderr.index("summarize --")
        < output.stderr.index("chunk --")
        < output.stderr.index("extract --")
    )
    assert f"extract --chunks {group}/llama3_8b_inst/licomemory/chunks" in output.stderr
    count = 2 if script == "run_pair" else 1
    assert output.stderr.count("--out ./artifacts/v-default/c0/facts ") == count
    assert output.stderr.count("--facts ./artifacts/v-default/c0/facts --summaries") == count
    assert "--facts ./artifacts/v-default/c0/facts --runs" in output.stderr
    if script == "run_pair":
        assert "extract --chunks ./artifacts/v-default/c0/E0/chunks" in output.stderr
        assert output.stderr.count("extract --chunks") == 2
    if script == "downstream":
        assert "--mode original" not in output.stderr


def test_adversarial_overrides_even_nonempty_answer(monkeypatch):
    from lico_events import qa

    monkeypatch.syspath_prepend(config()["repos"]["lico"])
    rows = [dict(qid=i, question="When?", response="Not mentioned.", dia_ids=[]) for i in range(4)]
    gold = [
        dict(qid=i, question="When?", category=c, answer=a, adversarial_answer="never use this")
        for i, (c, a) in enumerate([(5, None), ("5", "wrong"), (1, "today"), (2, None)])
    ]
    prompts = []

    def generate(prompt, validate):
        prompts.append(prompt)
        return validate("yes")

    records = qa.judge(rows, gold, generate)
    assert [r["reference"] for r in records] == [qa.ADVERSARIAL_REFERENCE] * 2 + ["today", None]
    assert [r["correct"] for r in records] == [True, True, True, None]
    assert len(prompts) == 3 and all("never use this" not in p for p in prompts)
    assert prompts[0] == prompts[1] and qa.ADVERSARIAL_REFERENCE in prompts[0]
    assert gold[1]["answer"] == "wrong"


def test_ranking_routes(monkeypatch):
    from lico_events import memory, qa

    monkeypatch.syspath_prepend(config()["repos"]["lico"])
    from query.triple_reranker import TripleReranker

    ranker = TripleReranker(memory.native_config(config()))
    items, lookup = [], {}
    for i, st in enumerate([0.9, 0.6]):
        items.append(
            dict(
                src="A",
                tgt="B",
                relation=str(i),
                similarity_score=st,
                timestamp="2023/01/01",
                session_id=str(i),
            )
        )
        path = dict(oid=i, session_id=str(i), chunk_id=i, timestamp="2023/01/01")
        lookup["A", "B", str(i)] = dict(paths=[path])
    scores = {"0": 0.1, "1": 0.6}
    weighted = qa.rank(ranker, items, lookup, scores, "")
    paper = qa.rank(ranker, items, lookup, scores, "", "paper")
    assert [t["relation"] for t in weighted] == ["0", "1"]
    assert [t["relation"] for t in paper] == ["1", "0"]
    assert weighted[0]["reranked_score"] == pytest.approx(0.74)
    assert paper[1]["reranked_score"] == pytest.approx(0.18)
    assert paper[1]["paths"][0]["temporal_weight"] == 1
    timed = qa.rank(ranker, items, lookup, scores, "2023/01/06", "paper")
    assert timed[0]["reranked_score"] == pytest.approx(0.6 * 0.36787944117)
    assert qa.rank(ranker, items, lookup, {}, "", "paper")[0]["reranked_score"] == 0
    with pytest.raises(ValueError):
        qa.rank(ranker, items, lookup, scores, "", "unknown")


def test_concurrent_original_extraction_order(monkeypatch):
    import json
    from threading import Barrier

    from lico_events import memory

    monkeypatch.syspath_prepend(config()["repos"]["lico"])
    from prompt.entity_prompt import LOCOMO_EXTRACTION_PROMPT

    chunks = [
        dict(text=str(i), session_time="2020/01/01", session_id="D1", chunk_id=i) for i in range(4)
    ]
    expected = [
        LOCOMO_EXTRACTION_PROMPT.format(
            text=json.dumps({k: c[k] for k in ("text", "session_time", "session_id")})
        )
        for c in chunks
    ]
    barrier = Barrier(2, timeout=5)

    def generate(prompt, validate):
        i = expected.index(prompt)
        barrier.wait()
        return validate(
            f'("entity"|Lin|person)##("relationship"|2020/01/01|D1|Lin|City{i}|visited|9)##END##'
        )

    result = memory.extract(dict(chunks=chunks), generate, workers=2)
    assert [r["relationships"][0]["tgt"] for r in result] == [f"City{i}" for i in range(4)]
    assert all("evidence" not in r["relationships"][0] for r in result)


def test_local_batches_cache_and_padding(tmp_path, monkeypatch):
    import torch

    from lico_events import memory, models

    cfg = config()
    cfg["output"] = str(tmp_path)
    calls = []

    class Tokenizer:
        eos_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            return torch.tensor([[int(t) for t in messages[0]["content"]]])

        def decode(self, ids, **kwargs):
            return str(ids[0])

    class Model:
        generation_config = SimpleNamespace(eos_token_id=[0, 9])

        def get_input_embeddings(self):
            return SimpleNamespace(weight=torch.empty(0))

        def generate(self, x, attention_mask, **kwargs):
            assert torch.equal(x.ne(0), attention_mask.bool())
            calls.append(len(x))
            return torch.cat((x, x[:, -1:], torch.zeros((len(x), 1), dtype=torch.long)), dim=1)

    g = models.Generator(cfg["profiles"]["memory_llama"], cfg, False, "extraction")
    monkeypatch.setattr(models, "local", lambda *a: (Model(), Tokenizer()))
    messages = ["1", "22", "333", "4444"] * 3
    assert memory.ordered_map(g, messages, g.workers) == list("1234" * 3)
    assert sum(calls) == 4
    assert g._local_batch([[{"content": "1"}], [{"content": "22"}]], 3) == [
        ("1", "stop", 1, 2),
        ("2", "stop", 2, 2),
    ]
    assert calls[-1] == 2


def test_paper_outputs_are_separate(tmp_path):
    cfg = config()
    cfg["memory"]["ranking"] = "paper"
    path = tmp_path / "paper.yaml"
    path.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ, CONFIG=str(path), CID="c0", PROFILE="llama3_8b_inst")
    plan = subprocess.run(
        ["bash", "scripts/run_pair.sh", "--dry-run"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert plan.stderr.count("/answers-paper") == 4
    assert plan.stderr.count("/judge-paper") == 4
    assert "paired-report-paper" in plan.stderr


def test_summary_example_is_valid_before_inserting_dialogue(monkeypatch):
    import json

    from lico_events import memory

    monkeypatch.syspath_prepend(config()["repos"]["lico"])
    context = 'A: storytelling on The Daily."\nB: charm of the show.",\n'
    doc = dict(session_id="D1", session_time="2023/05/08", context=context)

    def generate(prompt, parse):
        example = prompt.split("-Examples-", 1)[1].split("-Real Input Text-", 1)[0]
        obj = json.loads(example[example.index("{") : example.rindex("}") + 1])
        assert obj["context"]["theme_3"] == "Comedy podcasts"
        assert context in prompt
        assert "Session ID: D1" in prompt
        return parse(json.dumps(obj))

    (summary,) = memory.summarize([doc], generate)
    assert summary["session_id"] == "D1"
    assert summary["session_time"] == "2023/05/08"
    assert summary["context"]["theme_2"] == "News podcast"


@pytest.mark.parametrize(
    "raw",
    [
        '{"keys":"Tokyo","context":{"theme_1":"Trip","summary_1":"Tokyo"}}',
        'Summary:\n```json\n{"keys":"Tokyo","context":{"theme_1":"Trip"}}\n```\nDone.',
        '{"keys":"Tokyo","context":',
        "Unstructured output " * 25,
    ],
)
def test_summary_uses_native_parser(monkeypatch, raw):
    from lico_events import memory

    monkeypatch.syspath_prepend(config()["repos"]["lico"])
    from coregraph.session_summarizer import SessionSummarizer

    doc = dict(session_id="event-A", session_time="2023/05/08", context="A: ...")
    (result,) = memory.summarize([doc], lambda prompt, parse: parse(raw))
    expected = SessionSummarizer(None)._parse_summary_response(
        raw, doc["session_id"], doc["session_time"]
    )
    assert result == expected


def test_summary_recovers_complete_json_without_retry(monkeypatch):
    import json

    from lico_events import memory

    monkeypatch.syspath_prepend(config()["repos"]["lico"])
    doc = dict(session_id="event-A", session_time="2023/05/08", context="A: ...")
    context = dict(theme_1='A "quoted" theme', summary_1='See } and { in "quotes".')
    obj = dict(session_id="wrong", session_time="wrong", keys="Osaka", context=context)
    raw = 'Intro {comment} {"other":1}\n' + json.dumps(obj) + '\nEnd. {"other":2}'
    calls = []
    stats = {}

    def generate(prompt, parse):
        calls.append(prompt)
        return parse(raw)

    (result,) = memory.summarize([doc], generate, stats=stats)
    assert len(calls) == 1
    assert result == dict(obj, session_id="event-A", session_time="2023/05/08")
    assert stats["embedded_json"] == 1
    assert stats["failed_attempts"] == stats["retries"] == stats["fallbacks"] == 0


def test_summary_regex_preserves_fields_and_cached_reply(tmp_path, monkeypatch):
    import json

    from lico_events import memory

    cfg = config()
    cfg["output"] = str(tmp_path)
    monkeypatch.syspath_prepend(cfg["repos"]["lico"])
    doc = dict(session_id="D7", session_time="2023/07/12", context="A: ...")
    raw = r"""Here is the summary:
{
  "session_id": "other",
  "session_time": "other",
  "keys": "July, "Becoming Nicole", books",
  "context" : {
    "theme_1": "Reading "Becoming Nicole""
    "summary_1": "Caroline recommended "Becoming Nicole" by Amy Ellis Nutt.",
    "theme_2": "Movies",
    "summary_2": "See \"Home Alone\" and \"Elf\".",
  },
}
End of summary."""
    gen = Generator(cfg["profiles"]["memory_llama"], cfg, False, "summary")
    calls = []

    def model(*_):
        calls.append(1)
        return raw, "stop", 10, 10

    monkeypatch.setattr(gen, "_generate_local", model)
    for _ in range(2):
        stats = {}
        (row,) = memory.summarize([doc], gen, stats=stats)
        assert row == dict(
            session_id="D7",
            session_time="2023/07/12",
            keys='July, "Becoming Nicole", books',
            context=dict(
                theme_1='Reading "Becoming Nicole"',
                summary_1='Caroline recommended "Becoming Nicole" by Amy Ellis Nutt.',
                theme_2="Movies",
                summary_2='See "Home Alone" and "Elf".',
            ),
        )
        assert stats["attempts"] == stats["regex"] == 1
        assert stats["native"] == stats["embedded_json"] == 0
        assert stats["failed_attempts"] == stats["retries"] == stats["fallbacks"] == 0
        assert stats["records"][0]["method"] == "regex"
    assert len(calls) == 1
    assert json.loads(next(tmp_path.rglob("attempt0.json")).read_bytes())["raw"] == raw


@pytest.mark.parametrize(
    "broken",
    [
        '"theme_1": "Books",',
        '"summary_1": "Unpaired",',
        '"theme_1": "Books",\n"summary_2": "Wrong index",',
        '"theme_1": "Books",\n"summary_1": "",',
        '"theme_1": "Books",\n"summary_1": "One",\n"summary_1": "Two",',
        '"theme_1": "Books",\n"summary_1": "One", "extra": "Two",',
        '"theme_1": "Books",\n"summary_1": "Line 1\nLine 2",',
        '"theme_1": "Books",\n"summary_1": "Unclosed "book",',
    ],
)
def test_summary_regex_rejects_incomplete_or_ambiguous_fields(monkeypatch, broken):
    from lico_events import memory

    monkeypatch.syspath_prepend(config()["repos"]["lico"])
    doc = dict(session_id="D7", session_time="2023/07/12", context="A: ...")
    header = '{\n"keys": "July, books",\n"context": {\n'
    valid = header + '"theme_1": "Books",\n"summary_1": "Read it.",\n}\n}'
    replies = iter([header + broken + "\n}\n}", valid[:-1], valid])
    stats = {}
    (row,) = memory.summarize([doc], lambda _, parse: parse(next(replies)), stats=stats)
    assert row["context"] == dict(theme_1="Books", summary_1="Read it.")
    assert stats["attempts"] == 3 and stats["retries"] == 2
    assert stats["regex"] == 1 and stats["fallbacks"] == 0


def test_regex_only_runs_after_native_and_embedded_json(monkeypatch):
    from lico_events import memory

    monkeypatch.syspath_prepend(config()["repos"]["lico"])
    monkeypatch.setattr(memory, "_summary_from_lines", lambda *_: pytest.fail("unexpected regex"))
    raw = '{"keys":"Books","context":{"theme_1":"Reading","summary_1":"Read it."}}'
    replies = iter([raw, "Intro\n" + raw + "\nDone."])
    docs = [dict(session_id=s, session_time="2023/07/12", context="A: ...") for s in ("D1", "D2")]
    stats = {}
    memory.summarize(docs, lambda _, parse: parse(next(replies)), stats=stats)
    assert stats["native"] == stats["embedded_json"] == 1 and stats["regex"] == 0


@pytest.mark.parametrize("valid_attempt", [1, 2, 3, None])
def test_summary_total_attempt_limit_and_replay(monkeypatch, tmp_path, valid_attempt):
    from lico_events import memory

    cfg = config()
    cfg["output"] = str(tmp_path)
    monkeypatch.syspath_prepend(cfg["repos"]["lico"])
    from coregraph.session_summarizer import SessionSummarizer

    gen = Generator(cfg["profiles"]["memory_llama"], cfg, False, "summary")
    doc = dict(session_id="D1", session_time="2023/05/08", context="A: ...")
    complete = '{"keys":"Tokyo","context":{"theme_1":"Trip","summary_1":"Tokyo"}}'
    invalid = [('{"keys":"Tokyo",', "length"), ("", "stop"), ("invalid " * 40, "stop")]
    calls = []

    def model(messages, budget):
        calls.append(messages)
        if len(calls) == valid_attempt:
            return complete, "stop", 10, 10
        raw, finish = invalid[len(calls) - 1]
        return raw, finish, 10, 10

    monkeypatch.setattr(gen, "_generate_local", model)
    stats = {}
    (row,) = memory.summarize([doc], gen, stats=stats)
    assert len(calls) == (valid_attempt or 3)
    assert stats["retries"] == len(calls) - 1
    assert stats["failed_attempts"] == (valid_attempt - 1 if valid_attempt else 3)
    assert stats["fallbacks"] == int(valid_attempt is None)
    assert stats["records"][0]["attempts"] == len(calls)
    assert stats["records"][0]["session_id"] == "D1"
    if valid_attempt:
        assert row["keys"] == "Tokyo"
    else:
        assert row == SessionSummarizer(None)._parse_summary_response(
            invalid[-1][0], "D1", "2023/05/08"
        )
    monkeypatch.setattr(gen, "_generate_local", lambda *a: pytest.fail("cache miss"))
    again = {}
    assert memory.summarize([doc], gen, stats=again) == [row]
    assert again == stats


def test_invalid_summary_object_is_not_success(monkeypatch):
    from lico_events import memory

    monkeypatch.syspath_prepend(config()["repos"]["lico"])
    doc = dict(session_id="D1", session_time="2023/05/08", context="...")
    replies = iter(['{"other":{}}', '{"keys":"x","context":{}}', '{"keys":"x"}'])
    stats = {}
    (row,) = memory.summarize([doc], lambda _, parse: parse(next(replies)), stats=stats)
    assert stats["failed_attempts"] == 3 and stats["fallbacks"] == 1
    assert row["keys"] == "session, conversation"
    assert row["context"]["summary_1"] == '{"keys":"x"}'


def test_legacy_invalid_summary_is_recovered_or_retried_once(monkeypatch, tmp_path):
    from lico_events import memory
    from lico_events.common import sha, write

    cfg = config()
    cfg["output"] = str(tmp_path)
    monkeypatch.syspath_prepend(cfg["repos"]["lico"])
    gen = Generator(cfg["profiles"]["memory_llama"], cfg, False, "summary")
    doc = dict(session_id="D1", session_time="2023/05/08", context="A: ...")
    good = '{"keys":"Tokyo","context":{"theme_1":"Trip","summary_1":"Tokyo"}}'
    monkeypatch.setattr(gen, "_generate_local", lambda *a: (good, "stop", 10, 10))
    memory.summarize([doc], gen)
    dest = next(tmp_path.rglob("response.json"))
    bad = "not a summary"
    write(dest, dict(raw=bad, sha=sha(bad)))
    write(dest.parent / "attempt0.json", dict(raw=bad, finish="stop"))
    stats = {}
    (row,) = memory.summarize([doc], gen, stats=stats)
    assert row["keys"] == "Tokyo" and stats["retries"] == 1
    monkeypatch.setattr(gen, "_generate_local", lambda *a: pytest.fail("cache miss"))
    replayed = {}
    memory.summarize([doc], gen, stats=replayed)
    assert replayed == stats


def test_summary_stage_writes_counts_without_modifying_records(tmp_path, monkeypatch):
    import json

    from lico_events import memory
    from lico_events.__main__ import run
    from lico_events.common import load, save

    cfg = config()
    cfg["output"] = str(tmp_path)
    model_path = tmp_path / "test-model"
    model_path.mkdir()
    cfg["profiles"][cfg["memory"]["summary"]]["path"] = str(model_path)
    cfg["memory"]["enable_concurrent"] = False
    source = tmp_path / "source"
    events = tmp_path / "events"
    out = tmp_path / "summaries"
    src_id = save(source, "source", {}, {}, {})
    save(events, "events", {}, dict(source=src_id), {})
    args = SimpleNamespace(
        stage="summarize", source=source, events=events, allow_paid=False, resume=True, profile=None
    )
    docs = [dict(session_id=s, session_time="2023/05/08", context="A") for s in ("D1", "D2")]
    monkeypatch.setattr(memory, "session_documents", lambda *a, **kw: docs)
    replies = iter(
        ["oops", 'Intro {"keys":"test","context":{"theme_1":"test"}}', "bad", "bad", "last"]
    )
    monkeypatch.setattr(Generator, "_generate_local", lambda *a: (next(replies), "stop", 2, 3))
    run(args, cfg, out)
    stats = json.loads((out / "summary_stats.json").read_text())
    assert stats["total"] == 2 and stats["attempts"] == 5
    assert stats["failed_attempts"] == 4 and stats["retries"] == 3
    assert stats["embedded_json"] == stats["fallbacks"] == 1
    assert [r["failures"] for r in stats["records"]] == [1, 3]
    first, second = load(out)["data"]
    assert "failures" not in first and first["keys"] == "test"
    assert second["context"]["summary_1"] == "last"
