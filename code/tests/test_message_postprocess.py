import json
from argparse import Namespace
from copy import deepcopy

import pytest

from lico_events import common as io
from lico_events.message_postprocess import SYSTEM, process_session, transform
from lico_events.source import message_ranges
from scripts.postprocess_messages import run
from scripts.segment_viewer import catalog, detail, overview


def fixture(letters, cuts):
    text = "\n".join(f"{x}: {x}" for x in letters)
    turns = [
        {
            "dia_id": x,
            "speaker": x,
            "span": [i, i + 4],
            "speaker_span": [i, i + 1],
            "content_span": [i + 3, i + 4],
        }
        for i, x in zip(range(0, len(text), 5), letters, strict=True)
    ]
    s = {
        "sid": "D1",
        "time": "",
        "date": "",
        "text": text,
        "text_hash": io.sha(text),
        "turns": turns,
        "base": 0,
    }
    r = {
        "sid": "D1",
        "text_hash": s["text_hash"],
        "bounds": sorted({0, *cuts, len(text)}),
        "token_count": len(text),
        "tokens": [{"offset": [i, i + 1]} for i in range(len(text))],
        "initial": [],
        "valid_nll_count": 0,
        "nll_sum": 0,
        "event_lengths": [],
    }
    return s, r


def decide(letters, cuts, answers, calls):
    s, r = fixture(letters, cuts)
    original = deepcopy((s, r))

    def judge(messages):
        assert messages[0] == {"role": "system", "content": SYSTEM}
        group = json.loads(messages[1]["content"])
        assert all(m["text"] == m["speaker"] for m in group)
        name = "".join(m["text"] for m in group)
        calls.append(name)
        return answers[name]

    result = process_session(s, r, judge)
    assert (s, r) == original
    assert result["final_cuts"] == result["bounds"][1:-1]
    assert sum(result["event_lengths"]) == len(s["text"])
    return "|".join(letters[i:j] for i, j in message_ranges(s, result["bounds"]))


@pytest.mark.parametrize(
    "left,right,expected",
    [("yes", "yes", "ABC"), ("yes", "no", "AB|C"), ("no", "yes", "A|BC"), ("no", "no", "A|B|C")],
)
@pytest.mark.parametrize("cuts", [[6], [6, 7, 8], [4, 9], [5, 10]])
def test_truth_table_for_overlap_and_original_singletons(cuts, left, right, expected):
    calls = []
    assert decide("ABC", cuts, {"AB": left, "BC": right}, calls) == expected
    assert calls == ["AB", "BC"]


def test_chain_keeps_original_windows_and_does_not_rejudge():
    calls = []
    assert decide("ABCDE", [6, 16], {"AB": "yes", "BCD": "yes", "DE": "no"}, calls) == "ABCD|E"
    assert calls == ["AB", "BCD", "DE"]
    assert decide("ABCDE", [6, 16], {"AB": "yes", "BCD": "no", "DE": "yes"}, []) == "AB|C|DE"
    assert decide("ABCDE", [10, 15], {"ABC": "no", "CDE": "yes"}, []) == "AB|CDE"
    assert decide("ABCD", [6, 11], {"AB": "no", "BC": "yes", "CD": "no"}, []) == "A|BC|D"


def test_edges_no_cut_and_fixed_boundary():
    assert decide("ABC", [], {}, []) == "ABC"
    assert decide("ABCD", [9, 10], {}, []) == "AB|CD"
    assert decide("ABC", [4], {"ABC": "no"}, []) == "A|BC"
    assert decide("ABC", [1], {"ABC": "yes"}, []) == "ABC"
    assert decide("ABC", [12], {"ABC": "no"}, []) == "AB|C"
    assert decide("A", [1, 2], {}, []) == "A"
    assert decide("", [], {}, []) == ""
    with pytest.raises(ValueError, match="yes or no"):
        decide("ABC", [6], {"AB": "no."}, [])


def test_browser_output_is_independent(tmp_path, capsys):
    s, r = fixture("ABC", [6])
    base = tmp_path / "v3.4.4/locomo10/message/em_llm/c0"
    mode = "segment/llama3_8b_inst/SM"
    sid = io.save(base / "source", "source", {"sessions": [s], "chunks": [], "hard": []}, {}, {})
    cfg = {"mode": "SM", "profiles": {"segment": {"id": "fixture"}}, "segment": {}}
    segid = io.save(base / mode, "segments", [r], {"source": sid}, cfg)
    before = {f: f.read_bytes() for f in base.rglob("*") if f.is_file()}
    args = Namespace(
        root=tmp_path,
        version="v3.4.4/locomo10/message/em_llm",
        name="messages",
        model="llama3-8b",
        mode="SM",
        conversation="c0",
        preview=1,
    )
    capsys.readouterr()
    run(args, lambda _: pytest.fail("model loaded in preview"))
    assert len(json.loads(capsys.readouterr().out)["messages"]) == 2
    assert len(catalog(tmp_path)[1]) == 1
    args.preview = 0
    run(args, lambda _: lambda messages: "no")
    paths, rows = catalog(tmp_path)
    overview(paths, rows)
    assert len(rows) == 2
    row = next(x for x in rows if x["group"] == "post-messages/locomo10/message/em_llm")
    assert row["version"] == "v3.4.4" and "message_postprocess" in row["summary"]
    new = paths[row["key"]]
    assert io.load(new)["parents"] == {"source": sid, "segments": segid}
    session = detail(new, 0)["sessions"][0]
    assert session["counts"]["shared"] == 0 and session["cuts"] == [5, 10]
    with pytest.raises(ValueError, match="output exists"):
        run(args)
    assert before == {f: f.read_bytes() for f in base.rglob("*") if f.is_file()}


def test_hard_session_isolation():
    s, r = fixture("A", [])
    s2, r2 = fixture("B", [])
    s2["sid"] = r2["sid"] = "D2"
    src = {"id": "s", "data": {"sessions": [s, s2], "chunks": [], "hard": []}}
    seg = {"parents": {"source": "s"}, "data": [r, r2]}
    out = transform(src, seg, lambda _: pytest.fail("cross-session judge"))
    assert [x["bounds"] for x in out] == [[0, 4], [0, 4]]


@pytest.mark.parametrize(
    "answers,expected",
    [
        ("yes", ["AB", "BC"]),
        ("no yes yes", ["ABC"]),
        ("no yes no", ["AB", "C"]),
        ("no no yes", ["A", "BC"]),
        ("no no no", ["A", "B", "C"]),
    ],
)
@pytest.mark.parametrize("method", ["v2", "v3", "v3-ablated", "v4"])
def test_topic_branch(answers, expected, method):
    from lico_events.message_postprocess import TOPIC_SYSTEM, TRANSITION_PROMPTS
    from lico_events.source import replay

    s, r = fixture("ABC", [6, 7, 8])
    todo = answers.split()
    calls = []

    def judge(messages):
        data = json.loads(messages[1]["content"])
        if not calls:
            assert messages[0]["content"] == TRANSITION_PROMPTS[method]
            assert [data["A"][0]["text"], data["B"]["text"], data["C"][0]["text"]] == list("ABC")
            calls.append("pivot")
        else:
            assert messages[0]["content"] == TOPIC_SYSTEM
            calls.append("".join(m["text"] for m in data))
        return todo.pop(0)

    src = {"id": "s", "data": {"sessions": [s], "chunks": [], "hard": []}}
    seg = {"parents": {"source": "s"}, "data": [r]}
    result = transform(src, seg, judge, method=method)
    assert not todo
    assert calls == (["pivot"] if answers == "yes" else ["pivot", "AB", "BC"])
    assert result[0]["message_postprocess"]["shared_turns"] == ([1] if answers == "yes" else [])
    for flag in (False, True):
        events = replay(src, dict(seg, data=result), whole_messages=flag)["events"]
        assert ["".join(e["dia_ids"]) for e in events] == expected
    result[0]["message_postprocess"]["event_ranges"] = []
    with pytest.raises(ValueError, match="inconsistent"):
        replay(src, dict(seg, data=result))


@pytest.mark.parametrize("method", ["v2", "v3", "v3-ablated", "v4"])
def test_topic_chains_and_edges(method):
    for text, cuts, answers, expected in [
        ("ABCD", [6, 11], ["yes", "yes"], ["AB", "BC", "CD"]),
        ("ABCD", [6, 11], ["yes", "no", "no"], ["AB", "BC", "D"]),
        ("ABCDE", [6, 16], ["no", "yes", "no", "yes"], ["A", "BCD", "DE"]),
        ("ABC", [1], ["no"], ["A", "BC"]),
        ("ABC", [4, 9], ["yes", "no"], ["AB", "C"]),
    ]:
        s, r = fixture(text, cuts)
        out = process_session(s, r, lambda _, queue=answers: queue.pop(0), method=method)
        assert not answers
        assert [text[a:b] for a, b in out["message_postprocess"]["event_ranges"]] == expected


@pytest.mark.parametrize("method", ["v2", "v3", "v3-ablated", "v4"])
def test_topic_browser_and_metadata(tmp_path, method):
    s, r = fixture("ABC", [6, 7])
    base = tmp_path / "v3.4.5/locomo10/round/em_llm/c0"
    mode = "segment/llama3_8b_inst/SM"
    sid = io.save(base / "source", "source", {"sessions": [s], "chunks": [], "hard": []}, {}, {})
    cfg = {"mode": "SM", "profiles": {"segment": {"id": "fixture"}}, "segment": {}}
    segid = io.save(base / mode, "segments", [r], {"source": sid}, cfg)
    args = Namespace(
        root=tmp_path,
        version="v3.4.5/locomo10/round/em_llm",
        model="llama3-8b",
        mode="SM",
        conversation="c0",
        method=method,
        name=None,
        preview=None,
    )
    run(args, lambda _: lambda messages: "yes")
    paths, rows = catalog(tmp_path)
    overview(paths, rows)
    new = next(r for r in rows if r["group"] == f"post-messages-{method}/locomo10/round/em_llm")
    settings = new["summary"]["message_postprocess"]
    assert settings["method"] == f"topic_transition_{method}"
    assert "specific topic" in settings["system_prompt"]
    from lico_events.message_postprocess import TRANSITION_PROMPTS

    assert settings["transition_prompt"] == TRANSITION_PROMPTS[method]
    path = paths[new["key"]]
    data = io.load(path)
    assert data["parents"] == {"segments": segid, "source": sid}
    assert data["data"][0]["message_postprocess"]["decisions"] == []
    session = detail(path, 0)["sessions"][0]
    assert session["counts"]["shared"] == 1
    assert session["ranges"] == [(0, 2), (1, 3)]
    assert session["cuts"] == [6]


@pytest.mark.parametrize(
    "size,expected",
    [
        (0, ["ABCDEFG", "ABCD", "DEFG"]),
        (1, ["CDE", "CD", "DE"]),
        (2, ["BCDEF", "BCD", "DEF"]),
        (4, ["ABCDEFG", "ABCD", "DEFG"]),
    ],
)
def test_pivot_not_charged_to_window(size, expected):
    s, r = fixture("ABCDEFG", [16])
    calls = []

    def judge(messages):
        body = json.loads(messages[1]["content"])
        if isinstance(body, dict):
            assert body["B"]["text"] == "D"
            body = [*body["A"], body["B"], *body["C"]]
        calls.append("".join(m["text"] for m in body))
        return "no"

    result = process_session(s, r, judge, method="v4", window_size=size)
    assert calls == expected
    pp = result["message_postprocess"]
    assert pp["candidate_ranges"] == [[0, 4], [3, 7]]
    assert pp["event_ranges"] == [[0, 3], [3, 4], [4, 7]]
    assert [
        "ABCDEFG"[a:b] for q in pp["transitions"] + pp["decisions"] for a, b in [q["turns"]]
    ] == expected


def test_window_edges_and_two_ends_of_one_long_event():
    from lico_events.message_postprocess import plan, transitions

    s, r = fixture("ABCDEFGH", [6, 31])
    ranges, _, windows = plan(s, r["bounds"], window_size=2)
    assert list(transitions(ranges, window_size=2)) == [(0, 1, 4), (4, 6, 8)]
    assert windows == {1: (0, 2), 2: (1, 4), 6: (4, 7), 7: (6, 8)}
    s, r = fixture("ABCDEFGH", [5, 35])
    assert plan(s, r["bounds"], window_size=2)[2] == {1: (0, 3), 7: (5, 8)}
    with pytest.raises(ValueError):
        plan(s, r["bounds"], window_size=-1)


def test_ablation_and_group_isolation():
    from lico_events.message_postprocess import TRANSITION_PROMPTS
    from scripts.postprocess_messages import group_name

    v3 = TRANSITION_PROMPTS["v3"]
    deleted = v3.splitlines()[3].split(" A reaction")[0] + " "
    assert TRANSITION_PROMPTS["v3-ablated"] == v3.replace(deleted, "")
    assert TRANSITION_PROMPTS["v4"].startswith(
        "Determine whether message B contains a semantic boundary"
    )
    assert group_name("v4", 2) == "messages-v4-w2"
    assert group_name("v4", 0) == "messages-v4"


def v5_run(text, cuts, answers, window=0, method="v5"):
    s, r = fixture(text, cuts)
    before = deepcopy((s, r))
    calls = []

    def judge(messages):
        body = json.loads(messages[1]["content"])
        calls.append("".join(m["text"] for m in [*body["A"], body["B"], *body["C"]]))
        answer = answers[len(calls) - 1]
        return {x: float(x == answer) for x in "12345"}

    out = process_session(s, r, judge, method=method, window_size=window)
    assert (s, r) == before and len(calls) == len(answers)
    pp = out["message_postprocess"]
    assert "transitions" not in pp
    assert sum(len(d.get("ballots", [d])) for d in pp["decisions"]) == len(calls)
    return [text[a:b] for a, b in pp["event_ranges"]], calls, pp


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("1", ["ABC"]),
        ("2", ["AB", "BC"]),
        ("3", ["AB", "C"]),
        ("4", ["A", "BC"]),
    ],
)
@pytest.mark.parametrize("method", ["v5", "v5.1", "v5.1.1", "v5.1.2", "v5.1.3"])
def test_v5_joint_decision(answer, expected, method):
    rounds = 2 if method in ("v5.1.1", "v5.1.2", "v5.1.3") else 1
    labels = answer + str(5 - int(answer)) if rounds == 2 else answer
    events, calls, pp = v5_run("ABC", [6, 7, 8], labels, method=method)
    assert events == expected and calls == ["ABC"] * rounds
    assert pp["shared_turns"] == ([1] if answer == "2" else [])
    decision = pp["decisions"][0]
    assert decision["answer"] == answer and decision["gaps"] == [1, 2]
    assert decision["pivot"] == 1 and decision["logits"][answer] == rounds


@pytest.mark.parametrize("window,seen", [(0, "ABCDEFG"), (1, "CDE"), (2, "BCDEF"), (6, "ABCDEFG")])
def test_v5_local_input_full_output(window, seen):
    events, calls, _ = v5_run("ABCDEFG", [16], "3", window)
    assert events == ["ABCD", "EFG"] and calls == [seen]


def test_v5_chain_conflicts():
    events, calls, pp = v5_run("ABCD", [6, 11], "31")
    assert calls == ["ABC", "BCD"] and events == ["ABCD"]
    assert pp["conflict_gaps"] == [2]
    assert v5_run("ABCD", [6, 11], "34")[0] == ["AB", "CD"]
    assert v5_run("ABCD", [6, 11], "24")[0] == ["AB", "BCD"]
    assert v5_run("ABCD", [6, 11], "22")[0] == ["AB", "BC", "CD"]
    assert v5_run("ABCDE", [6, 16], "34")[:2] == (["AB", "C", "DE"], ["ABCD", "BCDE"])
    assert v5_run("ABCDEFGHI", list(range(6, 37, 5)), "1" * 7, 2)[1] == [
        "ABC",
        "BCD",
        "CDE",
        "DEF",
        "EFG",
        "FGH",
        "GHI",
    ]


def test_v5_fifth_option_only_in_comparison():
    from lico_events.message_postprocess import V5ComparisonJudge, V5Judge

    assert V5Judge.labels == tuple("1234")
    assert V5ComparisonJudge.labels == tuple("12345")
    assert v5_run("ABC", [6], "5")[0] == ["ABC"]
    assert v5_run("ABC", [6], "5", method="v5-5way")[0] == ["A", "B", "C"]


def test_v5_edges_fixed_and_singletons():
    assert v5_run("A", [1, 2], "")[0] == ["A"]
    assert v5_run("ABCD", [10], "")[0] == ["AB", "CD"]
    assert v5_run("AB", [5], "3")[0] == ["A", "B"]
    assert v5_run("ABC", [1], "3")[0] == ["A", "BC"]
    assert v5_run("ABC", [12], "1")[0] == ["ABC"]
    assert v5_run("ABC", [5, 10], "4")[0] == ["A", "BC"]
    # An invalid preference for sharing is masked. Ties favor keeping context.
    events, _, pp = v5_run("ABCDE", [10, 15], "2", 1)
    assert events == ["ABCDE"] and set(pp["decisions"][0]["logits"]) == set("134")
    assert v5_run("ABCDE", [5], "2", 2)[:2] == (["ABCDE"], ["ABC"])
    s, r = fixture("ABC", [6])
    with pytest.raises(ValueError, match="logits"):
        process_session(s, r, lambda _: dict.fromkeys("12345", float("nan")), method="v5")


@pytest.mark.parametrize("method", ["v5", "v5.1", "v5.1.1", "v5.1.2", "v5.1.3"])
def test_v5_preview_publish_and_browser(tmp_path, capsys, method):
    s, r = fixture("ABCDEFG", [16])
    base = tmp_path / "v3.4.5/locomo10/message/em_llm/c0"
    mode = "segment/llama3_8b_inst/SM"
    sid = io.save(base / "source", "source", {"sessions": [s], "chunks": [], "hard": []}, {}, {})
    cfg = {"mode": "SM", "profiles": {"segment": {"id": "fixture"}}, "segment": {}}
    segid = io.save(base / mode, "segments", [r], {"source": sid}, cfg)
    args = Namespace(
        root=tmp_path,
        version="v3.4.5/locomo10/message/em_llm",
        model="llama3-8b",
        mode="SM",
        conversation="c0",
        method=method,
        window_size=2,
        name=None,
        preview=10,
    )
    capsys.readouterr()
    run(args, lambda _: pytest.fail("model loaded in preview"))
    previews = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(previews) == (2 if method in ("v5.1.1", "v5.1.2", "v5.1.3") else 1)
    rounds = len(previews)
    preview = previews[0]
    instruction = preview["messages"][0]["content"]
    assert "5." not in instruction
    assert ("Locate the event boundary" in instruction) == (method == "v5.1")
    assert ("When uncertain" in instruction) == (method == "v5")
    assert preview["kind"].startswith("topic_choice") and preview["turns"] == [1, 6]
    args.preview = None

    def judge(messages):
        label = "23"[rounds - len(previews)]
        assert previews.pop(0)["messages"] == messages
        return {x: float(x == label) for x in "12345"}

    run(args, lambda _: judge)
    paths, rows = catalog(tmp_path)
    overview(paths, rows)
    new = next(
        row for row in rows if row["group"] == f"post-messages-{method}-w2/locomo10/message/em_llm"
    )
    settings = new["summary"]["message_postprocess"]
    assert set(settings["options"]) == set("1234")
    assert instruction == "\n".join(
        [settings["system_prompt"], *(f"{k}. {settings['options'][k]}" for k in "1234")]
    )
    assert settings["method"] == f"topic_choice_{method}" and settings["context_side_limit"] == 2
    path = paths[new["key"]]
    assert io.load(path)["parents"] == {"segments": segid, "source": sid}
    assert detail(path, 0)["sessions"][0]["ranges"] == [(0, 4), (3, 7)]


@pytest.mark.parametrize(
    "cuts,choices", [([1], "13"), ([12], "14"), ([5, 10], "134"), ([6], "1234")]
)
def test_v51_keeps_v5_context_and_choice_mask(cuts, choices):
    from lico_events.message_postprocess import v5_candidates, v5_prompt

    s, r = fixture("ABC", cuts)
    ranges = message_ranges(s, r["bounds"])
    windows = list(v5_candidates(ranges, method="v5.1", window_size=1))
    assert windows == list(v5_candidates(ranges, method="v5", window_size=1))
    assert len(windows) == 1 and windows[0][-1] == choices
    v5 = v5_prompt(s, *windows[0], method="v5")
    v51 = v5_prompt(s, *windows[0], method="v5.1")
    assert v5[1] == v51[1] and v5[0] != v51[0]
    assert [line[0] for line in v51[0]["content"].splitlines() if line[0].isdigit()] == list(
        choices
    )

    v511 = v5_prompt(s, *windows[0], method="v5.1.1")
    assert v511[1] == v51[1]
    assert windows == list(v5_candidates(ranges, method="v5.1.1", window_size=1))
    lines = v51[0]["content"].splitlines()
    expected = [lines[1], lines[2], lines[5]]
    for line in lines[6:]:
        label, _, text = line.split(". ", 2)
        expected.append(f"{label}. {text.replace('event', 'topic')}")
    assert v511[0]["content"].splitlines() == expected
    assert not any(term in v511[0]["content"].lower() for term in ("event", "boundary", "locate"))


@pytest.mark.parametrize("method", ["v5.1.1", "v5.1.2", "v5.1.3"])
def test_forward_reverse_ties_and_edges(method):
    from lico_events.message_postprocess import v5_decision

    _, _, pp = v5_run("ABC", [6], "23", method=method)
    d = pp["decisions"][0]
    assert d["answer"] == "2" and d["votes"] == {"1": 0, "2": 2, "3": 0, "4": 0}
    assert not d["tie_break"]
    assert ["".join(b["mapping"].values()) for b in d["ballots"]] == ["1234", "4321"]
    scores = [{"1": x, "2": 0, "3": 0, "4": 0} for x in (1, 3)]
    d = v5_decision("1234", [[], []], scores)
    assert d["tie_break"] and d["answer"] == "4"
    scores[0]["1"] = 3
    assert v5_decision("1234", [[], []], scores)["answer"] == "1"
    scores[0]["2"] = scores[1]["3"] = 2.9
    assert v5_decision("1234", [[], []], scores)["answer"] == "1"
    _, _, pp = v5_run("AB", [5], "31", method=method)
    assert pp["decisions"][0]["votes"] == {"1": 0, "3": 2}
    _, _, pp = v5_run("ABC", [5, 10], "14", method=method)
    assert pp["decisions"][0]["votes"] == {"1": 2, "3": 0, "4": 0}
    assert v5_run("ABCD", [6, 11], "3214", method=method)[0] == ["ABCD"]


def test_v512_changes_only_comparison_instruction():
    from lico_events.message_postprocess import v5_prompt

    s, _ = fixture("ABC", [6])
    for i in range(2):
        a, b = [
            v5_prompt(s, 0, 1, 3, "1234", method=m, reverse=bool(i)) for m in ["v5.1.1", "v5.1.2"]
        ]
        assert a[1] == b[1]
        assert (
            a[0]["content"].replace(
                "Compare the end of A, the content of B and the start of C. Ignore changes farther away and any empty context.",
                "Compare the semantic relationships among A, B and C. Ignore any empty context.",
            )
            == b[0]["content"]
        )


def test_v5_batch_reads_last_real_token_per_independent_prompt():
    from types import SimpleNamespace

    import torch

    from lico_events.message_postprocess import V5Judge

    # This causal model exposes its prefix sums, including any padding read by mistake.
    class PrefixModel:
        def __init__(self):
            self.lm_head = torch.nn.Linear(1, 4, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.arange(1, 5).view(4, 1))

        def get_input_embeddings(self):
            return self.lm_head

        def model(self, input_ids, use_cache):
            assert use_cache is False
            hidden = (input_ids.float() + 1).cumsum(dim=1).unsqueeze(-1)
            return SimpleNamespace(last_hidden_state=hidden)

    judge = V5Judge({"profiles": {"segment": {"resolved_revision": "test"}}, "runtime": {}})
    judge.model = PrefixModel()
    judge.choices = list(range(4))
    judge.chat_tokens = lambda prompt: torch.tensor([prompt])
    samples = [[1, 2, 3], [7], [2, 3], [1] * 1500] * 5
    assert judge.score_batch(samples) == [judge(x) for x in samples]


@pytest.mark.parametrize("cuts", [[1], [12], [5, 10], [6]])
@pytest.mark.parametrize("reverse", [False, True])
def test_v513_quotes_context_names_in_every_prompt(cuts, reverse):
    import re

    from lico_events.message_postprocess import v5_candidates, v5_prompt

    session, row = fixture("ABC", cuts)
    ranges = message_ranges(session, row["bounds"])
    (candidate,) = v5_candidates(ranges, method="v5.1.3")
    old = v5_prompt(session, *candidate, method="v5.1.2", reverse=reverse)
    new = v5_prompt(session, *candidate, method="v5.1.3", reverse=reverse)
    assert old[1] == new[1]
    expected = old[0]["content"].replace(
        "semantic relationships", "semantic or topic relationships"
    )
    assert new[0]["content"] == re.sub(r"\b[ABC]\b", lambda m: f"'{m[0]}'", expected)
    body = json.loads(new[1]["content"])
    assert bool(body["A"]) == (cuts != [1])
    assert bool(body["C"]) == (cuts != [12])
    assert body["B"]["text"]


def fixed_v6(score, side="A"):
    return {
        "score": {x: 1000.0 * (x == str(score)) for x in ("0", "5", "10")},
        "side": {x: 1000.0 * (x == side) for x in ("A", "C")},
    }


@pytest.mark.parametrize(
    "score,side,expected",
    [(10, "C", ["ABC"]), (5, "A", ["AB", "BC"]), (0, "A", ["AB", "C"]), (0, "C", ["A", "BC"])],
)
@pytest.mark.parametrize("cuts", [[6, 7], [5, 10]])
def test_v6_grouping_and_replay(cuts, score, side, expected):
    from lico_events.message_postprocess import V6_SYSTEM
    from lico_events.source import replay

    s, r = fixture("ABC", cuts)
    src = {"id": "s", "data": {"sessions": [s], "chunks": [], "hard": []}}
    seg = {"parents": {"source": "s"}, "data": [r]}
    before = deepcopy(seg)

    def judge(messages):
        assert messages[0]["content"] == V6_SYSTEM
        return fixed_v6(score, side)

    rows = transform(src, seg, judge, method="v6")
    pp = rows[0]["message_postprocess"]
    (d,) = pp["decisions"]
    assert d["scores"] == [score] * 3 and d["level"] == d["mean"] == score
    assert d["affiliation"] == (side if score == 0 else None)
    assert pp["shared_turns"] == ([1] if score == 5 else [])
    assert seg == before
    assert ["".join(e["dia_ids"]) for e in replay(src, dict(seg, data=rows))["events"]] == expected


@pytest.mark.parametrize("cuts,allowed", [([1], "13"), ([12], "14")])
@pytest.mark.parametrize("answer", ["yes", "no"])
def test_v6_edges_use_binary_prompt(cuts, allowed, answer):
    from lico_events.message_postprocess import V6_EDGE_SYSTEM

    s, r = fixture("ABC", cuts)

    def judge(messages):
        assert messages[0]["content"] == V6_EDGE_SYSTEM
        body = json.loads(messages[1]["content"])
        assert bool(body["A"]) != bool(body["C"])
        return {"binary": {x: 1000.0 * (x == answer) for x in ["yes", "no"]}}

    (d,) = process_session(s, r, judge, method="v6")["message_postprocess"]["decisions"]
    assert d["samples"] == [answer] * 3 and d["answer"] == allowed[int(answer == "no")]
    assert "mean" not in d


def test_v6_all_triplets_and_side_ties():
    from itertools import product

    from lico_events.message_postprocess import v6_decision

    raw = {"score": dict.fromkeys(["0", "5", "10"], 0.0), "side": {"A": 0.1, "C": 0.2}}
    observed = set()
    tie = False
    for seed in range(600):
        d = v6_decision(raw, "1234", seed)
        assert d == v6_decision(raw, "1234", seed)
        scores = tuple(d["scores"])
        observed.add(scores)
        assert d["mean"] == sum(scores) / 3
        expected = 0 if sum(scores) <= 5 else 10 if sum(scores) >= 25 else 5
        assert d["level"] == expected
        assert all((s["side"] is None) == (s["score"] != 0) for s in d["samples"])
        if d["side_tie"]:
            tie = True
            assert d["affiliation"] == "C" and d["answer"] == "4"
    assert tie and observed == set(product((0, 5, 10), repeat=3))
    for temp in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            v6_decision(raw, "1234", 1, temp)
    raw["score"]["10"] = float("nan")
    with pytest.raises(ValueError):
        v6_decision(raw, "1234", 2)


def test_v6_window_chain_and_gap_conflict():
    s, r = fixture("ABCD", [6, 11])
    raw = iter([fixed_v6(0, "A"), fixed_v6(10)])
    out = process_session(s, r, lambda _: next(raw), method="v6", window_size=2)
    assert out["message_postprocess"]["conflict_gaps"] == [2]
    assert out["message_postprocess"]["event_ranges"] == [[0, 4]]
    s, r = fixture("ABCDEFG", [16])
    for window, turns in [(0, [0, 7]), (2, [1, 6])]:
        out = process_session(s, r, lambda _: fixed_v6(5), method="v6", window_size=window)
        (d,) = out["message_postprocess"]["decisions"]
        assert d["turns"] == turns
        assert out["message_postprocess"]["event_ranges"] == [[0, 4], [3, 7]]


def test_default_greedy_cli(tmp_path):
    from scripts.postprocess_messages import parse_args

    args = parse_args(["--root", str(tmp_path)])
    assert (args.version, args.model, args.mode) == ("v-default", "llama3-8b", "SM")
    assert (args.method, args.window_size) == ("v6-greedy", 2)
    assert parse_args(["--window-size", "0"]).window_size == 0
    assert parse_args(["--method", "v5"]).window_size == 0
    s, r = fixture("ABCDEFG", [16])
    base = tmp_path / args.version / "c0"
    mode = "segment/llama3_8b_inst/SM"
    sid = io.save(base / "source", "source", {"sessions": [s], "chunks": [], "hard": []}, {}, {})
    cfg = {"mode": "SM", "profiles": {"segment": {"id": "fixture"}}, "segment": {}}
    io.save(base / mode, "segments", [r], {"source": sid}, cfg)
    run(args, lambda _: lambda messages: fixed_v6(5))
    result = io.load(base.parent / "post-messages-v6-greedy-w2/c0" / mode, "segments")
    meta = result["config"]["segment"]["message_postprocess"]
    assert meta["samples"] == 1 and meta["temperature"] is None and meta["seed"] is None
    (decision,) = result["data"][0]["message_postprocess"]["decisions"]
    assert decision["turns"] == [1, 6] and decision["scores"] == [5]
    args.resume = True
    run(args, lambda _: pytest.fail("resume should not load weights"))
    args.name = "messages-v6-greedy-w2"
    args.window_size = 3
    with pytest.raises(ValueError, match="stale postprocessing"):
        run(args, lambda _: pytest.fail("mismatched window should fail"))


def test_v6_cli_browser(tmp_path, capsys):
    s, r = fixture("ABC", [6])
    base = tmp_path / "v3.4.5/locomo10/message/em_llm/c0"
    mode = "segment/llama3_8b_inst/SM"
    sid = io.save(base / "source", "source", {"sessions": [s], "chunks": [], "hard": []}, {}, {})
    cfg = {"mode": "SM", "profiles": {"segment": {"id": "fixture"}}, "segment": {}}
    segid = io.save(base / mode, "segments", [r], {"source": sid}, cfg)
    args = Namespace(
        root=tmp_path,
        version="v3.4.5/locomo10/message/em_llm",
        model="llama3-8b",
        mode="SM",
        conversation="c0",
        method="v6",
        window_size=2,
        name=None,
        preview=1,
    )
    capsys.readouterr()
    run(args, lambda _: pytest.fail("model loaded in preview"))
    preview = json.loads(capsys.readouterr().out)
    assert preview["kind"] == "continuity"

    def judge(messages):
        assert messages == preview["messages"]
        return fixed_v6(5)

    args.preview = None
    run(args, lambda _: judge)
    paths, rows = catalog(tmp_path)
    overview(paths, rows)
    record = next(x for x in rows if x["group"] == "post-messages-v6-w2/locomo10/message/em_llm")
    params = record["summary"]["message_postprocess"]
    assert params["scores"] == [0, 5, 10] and params["samples"] == 3
    path = paths[record["key"]]
    assert io.load(path)["parents"] == {"segments": segid, "source": sid}
    assert detail(path, 0)["sessions"][0]["ranges"] == [(0, 2), (1, 3)]

    args.method = "v6.1"
    args.reuse_v6 = True
    run(args, lambda _: pytest.fail("loaded model during replay"))
    paths, rows = catalog(tmp_path)
    overview(paths, rows)
    updated = next(x for x in rows if x["group"] == "post-messages-v6.1-w2/locomo10/message/em_llm")
    new_path = paths[updated["key"]]
    assert updated["summary"]["message_postprocess"]["sample_source"] == io.load(path)["id"]
    assert detail(new_path, 0)["sessions"][0]["ranges"] == [(0, 2), (1, 3)]
    args.name = "wrong-seed"
    args.v6_seed = 100
    with pytest.raises(ValueError, match="matching V6 seed"):
        run(args)


def test_v61_all_samples_keep_side_votes():
    from itertools import product

    from lico_events.message_postprocess import aggregate_v6

    for labels in product(("0A", "0C", "5", "10"), repeat=3):
        samples = [
            {"score": 0, "side": x[1]} if x.startswith("0") else {"score": int(x), "side": None}
            for x in labels
        ]
        result = aggregate_v6(samples, {"A": 0.1, "C": 0.9}, pair_zeros=True)
        a, c = labels.count("0A"), labels.count("0C")
        raw = 5 * labels.count("5") + 10 * labels.count("10")
        bonus = 5 if a and c else 0
        total = raw + bonus
        assert result["side_counts"] == {"A": a, "C": c}
        assert result["zero_pairs"] == bonus // 5 and result["pair_bonus"] == bonus
        assert result["raw_total"] == raw and result["total"] == total
        assert result["mean"] == total / 3
        assert result["level"] == (0 if total <= 5 else 10 if total >= 25 else 5)
        assert result["answer"] == (
            ("3" if a > c else "4") if total <= 5 else "1" if total >= 25 else "2"
        )


@pytest.mark.parametrize(
    "sides,expected",
    [
        ("AAC", [[0, 2], [2, 3]]),
        ("ACC", [[0, 1], [1, 3]]),
        ("AC", [[0, 2], [1, 3]]),
    ],
)
def test_v61_replay(sides, expected):
    s, r = fixture("ABC", [6])
    saved = process_session(s, r, lambda _: fixed_v6(0, "A"), method="v6")["message_postprocess"]
    (d,) = saved["decisions"]
    d["samples"] = [{"score": 0, "side": x} for x in sides] + [{"score": 5, "side": None}] * (
        3 - len(sides)
    )
    d["scores"] = [x["score"] for x in d["samples"]]
    before = deepcopy(saved)
    new = process_session(s, r, None, method="v6.1", saved=saved)["message_postprocess"]
    assert new["event_ranges"] == expected
    assert saved == before
    d["prompt_hash"] = "invalid"
    with pytest.raises(ValueError, match="prompt mismatch"):
        process_session(s, r, None, method="v6.1", saved=saved)


def test_v6_score_and_conditional_side_use_correct_token_positions():
    from types import SimpleNamespace

    import torch

    from lico_events.message_postprocess import V6_EDGE_SYSTEM, V6_SYSTEM, V6Judge

    class PrefixModel:
        def __init__(self):
            self.config = SimpleNamespace(max_position_embeddings=100)
            self.lm_head = torch.nn.Linear(1, 7, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.arange(1, 8).view(7, 1))

        def get_input_embeddings(self):
            return self.lm_head

        def model(self, input_ids, use_cache):
            assert not use_cache
            return SimpleNamespace(
                last_hidden_state=(input_ids.float() + 1).cumsum(1).unsqueeze(-1)
            )

    judge = V6Judge({"profiles": {"segment": {"resolved_revision": "test"}}, "runtime": {}})
    judge.model = PrefixModel()
    judge.choices = list(range(7))
    judge.chat_tokens = lambda m: torch.tensor([m[1]])
    prompts = [[{"content": V6_SYSTEM}, [2, 4, 3]], [{"content": V6_EDGE_SYSTEM}, [1]]]
    scores, edge = judge.score_batch(prompts)
    assert scores["score"] == {"0": 12, "5": 24, "10": 36}
    assert scores["side"] == {"A": 52, "C": 65}
    assert edge["binary"] == {"yes": 12, "no": 14}


@pytest.mark.parametrize(
    "score,side,ranges",
    [
        (10, "A", [[0, 3]]),
        (5, "A", [[0, 2], [1, 3]]),
        (0, "A", [[0, 2], [2, 3]]),
        (0, "C", [[0, 1], [1, 3]]),
    ],
)
def test_v6_greedy(score, side, ranges, monkeypatch):
    import lico_events.message_postprocess as mod

    monkeypatch.setattr(mod.random, "Random", lambda *a: pytest.fail("unexpected sampling"))
    s, r = fixture("ABC", [6])
    raw = fixed_v6(score, side)
    out = process_session(s, r, lambda _: raw, method="v6-greedy")["message_postprocess"]
    assert out["event_ranges"] == ranges
    (d,) = out["decisions"]
    assert d["scores"] == [score] and d["logits"] == raw and "seed" not in d


def test_v6_greedy_ties_and_edges():
    from lico_events.message_postprocess import v6_greedy_decision

    raw = {"score": dict.fromkeys(["0", "5", "10"], 1.0), "side": {"C": 1.0, "A": 1.0}}
    assert v6_greedy_decision(raw, "1234")["level"] == 10
    raw["score"]["0"] = 2
    assert v6_greedy_decision(raw, "1234")["affiliation"] == "A"
    raw["score"]["5"] = float("nan")
    with pytest.raises(ValueError):
        v6_greedy_decision(raw, "1234")
    for allowed in ("13", "14"):
        assert v6_greedy_decision({"binary": {"yes": 1, "no": 1}}, allowed)["answer"] == "1"
        assert v6_greedy_decision({"binary": {"yes": 0, "no": 1}}, allowed)["answer"] == allowed[-1]


def test_replay_cli_uses_refined_parent_and_retains_overlap(tmp_path):
    import subprocess
    import sys

    from scripts.postprocess_messages import parse_args

    s, r = fixture("ABCDEFG", [16])
    args = parse_args(["--root", str(tmp_path)])
    base = tmp_path / args.version / "c0"
    mode = "segment/llama3_8b_inst/SM"
    sid = io.save(base / "source", "source", {"sessions": [s], "chunks": [], "hard": []}, {}, {})
    cfg = {"mode": "SM", "profiles": {"segment": {"id": "fixture"}}, "segment": {}}
    raw = io.save(base / mode, "segments", [r], {"source": sid}, cfg)
    run(args, lambda _: lambda messages: fixed_v6(5))
    refined = base.parent / "post-messages-v6-greedy-w2/c0" / mode
    target = tmp_path / "events"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lico_events",
            "replay",
            "--source",
            base / "source",
            "--segments",
            refined,
            "--out",
            target,
        ],
        check=True,
    )
    events = io.load(target, "events")
    assert events["parents"]["segments"] == io.load(refined)["id"] != raw
    assert [e["dia_ids"] for e in events["data"]["events"]] == [list("ABCD"), list("DEFG")]
