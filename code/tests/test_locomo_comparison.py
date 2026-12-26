from scripts.locomo_comparison.analysis import contrasts, flip, paired, score, transition
from scripts.locomo_comparison.extract import BUDGETS, ECNU, FLASH, groups, tag


def test_experiment_scope():
    keys = [tag(v, g) for v, g in groups(ECNU)]
    assert len(set(keys)) == len(keys) == 19
    assert len(list(groups(FLASH))) == 4
    assert all(a in keys and b in keys and a != b for a, b in contrasts(keys))
    assert sum(k.startswith(("346-", "446-")) for k in keys) == 4


def test_flip_uses_conversations_as_units():
    assert flip([1] * 10) == 2 / 1024
    assert flip([0] * 9 + [300]) == 1
    assert flip([-1, 1] * 5) == 1
    assert flip([0] * 7 + [-1, -2, -5]) == 0.25


def test_transition_and_discordant_pairs():
    rows = [
        {"cid": "c0", "qid": "c0:0", "cat": 1, "evidence": 2, "unknown": 0, "hits": 1, "ok": 0},
        {"cid": "c0", "qid": "c0:1", "cat": 3, "evidence": 0, "unknown": 0, "hits": 0, "ok": 1},
    ]
    other = [dict(rows[0], hits=2, ok=1), dict(rows[1], ok=0)]
    assert transition(rows[0], other[0]) == "缺 → 全"
    assert transition(rows[1], other[1]) == "未标注"
    p = paired(rows, other)
    assert p["win"] == p["loss"] == p["p"] == 1
    assert p["gain"] == p["nplus"] == p["nminus"] == 0
    assert p["evidence"]["more"] == [1, 1]
    assert p["evidence"]["none"] == [1, -1]


def test_recall_denominators():
    def row(n, hits, unknown):
        r = hits / n if n else None
        return dict(
            ok=1,
            f1=0,
            rec=r,
            evidence=n,
            hits=hits,
            unknown=unknown,
            tin=8,
            tout=1,
            chunks=2,
            messages=3,
            fallback=0,
            **{f"r{k}": r for k in BUDGETS},
        )

    s = score([row(2, 1, 0), row(0, 0, 0), row(1, 0, 1)])
    assert (s["n"], s["nrec"], s["nvalid"]) == (3, 2, 1)
    assert s["rec"] == s["r30"] == 25
    assert s["valid_rec"] == s["valid_r30"] == 50
    assert s["input"] == 24


def test_time_and_negation_markers():
    from scripts.locomo_comparison.extract import NEGATIVE, RELATIVE

    assert RELATIVE.fullmatch("Last Friday.")
    assert RELATIVE.fullmatch("Two years ago.")
    assert not RELATIVE.fullmatch("Last week (relative to October 24, 2023).")
    assert NEGATIVE.match("The context doesn’t include this.")
    assert not NEGATIVE.match("The context describes this.")


def test_build_attempts_count_failures_and_retries_once():
    from scripts.locomo_comparison.build_stats import totals

    s = totals([(904, 6144, "invalid"), (904, 120, "ok")])
    assert (s["units"], s["attempts"], s["success"]) == (1, 2, 1)
    assert (s["tin"], s["tout"]) == (1808, 6264)
    assert s["retry_out"] == s["success_out"] == 120
    failed = totals([(903, 1000, "invalid"), (903, 1000, "failed")])
    assert failed["success"] == failed["success_out"] == 0
    assert failed["tout"] == 2000


def test_build_reuse_scope():
    from scripts.locomo_comparison.build_stats import origin

    assert origin("445", "extraction") == origin("446", "extraction")
    assert origin("447", "extraction") != origin("446", "extraction")
    assert origin("345", "summary") != origin("346", "summary")
