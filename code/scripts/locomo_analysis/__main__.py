"""Recreate LoCoMo comparison tables from a completed five-group ecnu-max run."""

import argparse
import csv
import json
import os
import re
from html import escape as esc
from itertools import combinations, product
from math import comb
from pathlib import Path
from statistics import mean

import yaml

from scripts.summary_queue import paths

from .extract import extract


def analyze(root, src, here, audit):
    gs = audit["groups"]
    base, v5, greedy, five, v61 = gs
    labels = dict(zip(gs, ["Session", "V5 关窗", "V6 Greedy", "五选开窗", "V6.1"]))
    cats = ["全部", "多跳", "时间", "开放域", "单跳", "对抗", "前四类"]
    rows = audit["rows"]
    cids = [f"c{i}" for i in range(10)]

    def take(cat):
        return [r for r in rows if cat == 0 or r["cat"] == cat or (cat == 6 and r["cat"] < 5)]

    def get(r, g):
        return r["groups"][g]

    def net(r, g, b=base):
        return get(r, g)["ok"] - get(r, b)["ok"]

    def rec(r, g):
        return get(r, g)["rec"]

    def count(rs, g):
        return sum(get(r, g)["ok"] for r in rs)

    def raw(rs, g):
        vs = [get(r, g) for r in rs]
        ev = [v["rec"] for v in vs if v["rec"] is not None]
        return {
            "n": len(rs),
            "ok": count(rs, g),
            "acc": 100 * count(rs, g) / len(rs),
            "f1": 100 * mean(v["f1"] for v in vs),
            "recall": 100 * mean(ev),
            "n_recall": len(ev),
            "all_hits": ev.count(1),
            "no_hits": ev.count(0),
            "avg_chars": mean(v["chars"] for v in vs),
            "avg_chunks": mean(len(v["chunks"]) for v in vs),
        }

    def pair(rs, g, b=base):
        diff = [net(r, g, b) for r in rs]
        w = diff.count(1)
        l = diff.count(-1)
        n = len(diff)
        p = min(1.0, sum(comb(w + l, i) for i in range(min(w, l) + 1)) * 2 / 2 ** (w + l))
        conv = [sum(net(r, g, b) for r in rs if r["cid"] == cid) for cid in cids]
        # Equal weight per question. Swap an entire conversation as one unit.
        pcon = (
            sum(
                abs(sum(a * b1 for a, b1 in zip(conv, sign))) >= abs(w - l)
                for sign in product((-1, 1), repeat=10)
            )
            / 1024
        )
        return dict(
            n=n,
            wins=w,
            losses=l,
            net=w - l,
            pp=100 * (w - l) / n,
            p_mcnemar=p,
            p_paired_conversations=pcon,
            gain_conversations=sum(x > 0 for x in conv),
            loss_conversations=sum(x < 0 for x in conv),
            **dict(zip(cids, conv)),
        )

    def export(name, ls):
        with (here / name).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(ls[0]))
            w.writeheader()
            w.writerows(ls)

    def export_scores():
        pairs = [(g, base) for g in gs[1:]] + [(v61, greedy), (five, v5), (v5, greedy)]
        export(
            "scores.csv",
            [
                dict(group=g, subset=cats[cat], **raw(take(cat), g))
                for cat in [0, 6, 1, 2, 3, 4, 5]
                for g in gs
            ],
        )
        export(
            "pairs.csv",
            [
                dict(group=g, baseline=b, subset=cats[cat], **pair(take(cat), g, b))
                for g, b in pairs
                for cat in [0, 6, 1, 2, 3, 4, 5]
            ],
        )
        export(
            "questions.csv",
            [
                dict(
                    qid=r["qid"],
                    category=r["cat"],
                    question=r["question"],
                    reference=r["ref"],
                    evidence=" ".join(r["evidence"]),
                    **{
                        g + "_" + k: (v if not isinstance(v, list) else " ".join(map(str, v)))
                        for g in gs
                        for k, v in get(r, g).items()
                        if k in ["ok", "answer", "f1", "rec", "hits", "chunks", "chars"]
                    },
                )
                for r in rows
            ],
        )

    def compare_chunks():
        index = {r["qid"]: r for r in rows}

        def read(t):
            return json.loads((t / "manifest.json").read_bytes())["data"]

        for cid in cids:
            for g in gs:
                t = paths(root, g, cid)[2]
                chunks = {str(d["chunk_id"]): d for d in read(t / "chunks")["chunks"]}
                for ans in read(t / "answers-ecnu-max"):
                    r = index[ans["qid"]]
                    d = get(r, g)
                    assert d["chunks"] == ans["chunks"]
                    rank = ans["ranked"]
                    assert all(
                        abs(
                            0.8 * rr["similarity_score"]
                            + 0.2 * p["session_similarity"]
                            - p["score"]
                        )
                        < 1e-6
                        for rr in rank
                        for p in rr["paths"]
                    )
                    ids = list(dict.fromkeys(k for rr in rank[:20] for k in rr["chunk_ids"]))
                    assert ids[:15] == d["chunks"]
                    ev = set(r["evidence"])

                    def hits(ids, ev=ev, chunks=chunks):
                        return ev.intersection(x for k in ids for x in chunks[str(k)]["dia_ids"])

                    possible = hits([k for rr in rank for k in rr["chunk_ids"]])
                    assert hits(d["chunks"]) == set(d["hits"])
                    pool = {k for rr in rank for k in rr["chunk_ids"]}
                    if g == base:
                        r["possible"] = possible
                        r["pool"] = pool
                    assert r["possible"] == possible and r["pool"] == pool
                    d["top"] = {(rr["src"], rr["tgt"], rr["relation"]) for rr in rank[:20]}
                    d["cross"] = {k for k in d["chunks"] if len(chunks[str(k)]["event_ids"]) > 1}
                    d["prefix"] = {
                        k: len(hits(d["chunks"][:k])) / len(ev) if ev else None
                        for k in (1, 3, 5, 10, 15)
                    }
        for c in (0, 6, 5):
            rs = [r for r in take(c) if r["evidence"]]
            print(
                "subset",
                c,
                "n",
                len(rs),
                "possible",
                100 * mean(len(r["possible"]) / len(r["evidence"]) for r in rs),
                "unreachable",
                sum(not r["possible"] for r in rs),
                "all_hit_possible_baseline",
                sum(set(get(r, base)["hits"]) == r["possible"] for r in rs),
                "n_headroom",
                sum(set(get(r, base)["hits"]) != r["possible"] for r in rs),
            )
            for g in gs:
                print(
                    g,
                    [
                        round(100 * mean(get(r, g)["prefix"][k] for r in rs), 2)
                        for k in (1, 3, 5, 10, 15)
                    ],
                )

        def comp(b, g, rs):
            x = [(get(r, b), get(r, g)) for r in rs]

            def frac(k):
                return sum(len(set(i["chunks"][:k]) & set(j["chunks"][:k])) for i, j in x) / sum(
                    len(i["chunks"][:k]) for i, j in x
                )

            return dict(
                a=b,
                b=g,
                n=len(rs),
                avg_a=mean(len(i["chunks"]) for i, j in x),
                avg_shared=mean(len(set(i["chunks"]) & set(j["chunks"])) for i, j in x),
                overlap_top_triples=sum(len(i["top"] & j["top"]) for i, j in x)
                / sum(len(i["top"]) for i, j in x),
                **{"overlap_top" + str(k): frac(k) for k in (1, 3, 5, 10, 15)},
                same_set=sum(set(i["chunks"]) == set(j["chunks"]) for i, j in x),
                same_order=sum(i["chunks"] == j["chunks"] for i, j in x),
                same_answer=sum(i["answer"] == j["answer"] for i, j in x),
                same_hits=sum(i["hits"] == j["hits"] and i["rec"] is not None for i, j in x),
                n_evidence=sum(i["rec"] is not None for i, j in x),
                wins=sum(i["ok"] < j["ok"] for i, j in x),
                losses=sum(i["ok"] > j["ok"] for i, j in x),
                identical_grade=sum(i["ok"] == j["ok"] for i, j in x),
            )

        stats = [comp(b, g, rows) for b, g in combinations(gs, 2)]
        export("chunk_overlap.csv", stats)
        print("pool length", mean(len(r["pool"]) for r in rows))
        for s in stats:
            print(
                s["a"],
                s["b"],
                "relationship overlap %",
                round(100 * s["overlap_top_triples"], 2),
                "chunk overlap %",
                round(100 * s["overlap_top15"], 2),
                "same hits %",
                round(100 * s["same_hits"] / s["n_evidence"], 2),
            )
        for g in gs[1:]:
            print(
                g,
                "cross",
                sum(len(get(r, g)["cross"]) for r in rows)
                / sum(len(get(r, g)["chunks"]) for r in rows),
            )
            for cond in ("same", ">=.8", "<.8", "same hit", "different hit"):

                def use(r, g=g, cond=cond):
                    a = get(r, base)
                    b = get(r, g)
                    x, y = set(a["chunks"]), set(b["chunks"])
                    if cond == "same":
                        return x == y
                    if cond == ">=.8":
                        return len(x & y) / len(x) >= 0.8
                    if cond == "<.8":
                        return len(x & y) / len(x) < 0.8
                    return bool(r["evidence"]) and (a["hits"] == b["hits"]) == (cond == "same hit")

                s = comp(base, g, [r for r in rows if use(r)])
                print(
                    cond,
                    s["n"],
                    s["wins"],
                    s["losses"],
                    round(100 * (s["wins"] + s["losses"]) / s["n"], 2),
                )

    def render_report():
        ds = json.loads(src.read_bytes())
        assert len(ds) == 10 and all(
            ds[int(r["cid"][1:])]["qa"][int(r["qid"].split(":")[1])]["question"] == r["question"]
            for r in rows
        )
        assert audit["configs"] == [1, 1, 1]
        assert all(
            get(r, g)[k] == get(r, base)[k]
            for g in gs
            for r in rows
            for k in ("entities", "candidate")
        )
        assert all(
            len({get(r, g)["answer"] for g in gs})
            == len({(get(r, g)["answer"], get(r, g)["ok"]) for g in gs})
            for r in rows
        )

        def norm(s):
            return " ".join(s.casefold().strip(" ?.!").split())

        def match(r):
            conv = ds[int(r["cid"][1:])]["conversation"]
            a, b = conv["speaker_a"], conv["speaker_b"]
            s = r["question"]
            rev = re.sub(
                r"\b(" + re.escape(a) + "|" + re.escape(b) + r")\b",
                lambda m: b if m[0] == a else a,
                s,
            )
            if s == rev:
                return []
            return [t for t in take(6) if t["cid"] == r["cid"] and norm(t["question"]) == norm(rev)]

        matched = []
        for r in take(5):
            ls = match(r)
            if len(ls) == 1:
                t = ls[0]
                if t["evidence"] != r["evidence"] or t["cat"] != 4:
                    continue
                matched.append((t, r))

        def copied(t, r, g):
            return (
                get(t, g)["ok"]
                and not get(r, g)["ok"]
                and norm(get(t, g)["answer"]) == norm(get(r, g)["answer"])
            )

        export(
            "speakers.csv",
            [
                dict(
                    qid=t["qid"],
                    swapped_qid=r["qid"],
                    question=t["question"],
                    swapped=r["question"],
                    evidence=" ".join(t["evidence"]),
                    **{
                        g + "_" + k: v
                        for g in gs
                        for k, v in [
                            ("normal", get(t, g)["answer"]),
                            ("adversarial", get(r, g)["answer"]),
                            ("normal_ok", get(t, g)["ok"]),
                            ("adversarial_ok", get(r, g)["ok"]),
                            ("same_wrong", int(copied(t, r, g))),
                        ]
                    },
                )
                for t, r in matched
            ],
        )

        def table(columns, body, alt=""):
            def tr(line, tag):
                return (
                    "<tr>"
                    + "".join("<" + tag + ">" + str(x) + "</" + tag + ">" for x in line)
                    + "</tr>"
                )

            return (
                '<div class="scroll"><table class="'
                + alt
                + '"><thead>'
                + tr(columns, "th")
                + "</thead><tbody>"
                + "".join(tr(line, "td") for line in body)
                + "</tbody></table></div>"
            )

        def pm(x):
            return (
                f'<span class="{("pos" if x > 0 else "neg" if x < 0 else "")}">{x:+d}</span>'
                if x
                else "0"
            )

        def pct(x):
            return f"{x:.2f}%"

        def cell(g, cat, metric="acc"):
            value = raw(take(cat), g)[metric]
            best = max(raw(take(cat), h)[metric] for h in gs)
            return "<b>" + pct(value) + "</b>" if value == best else pct(value)

        def top(g):
            s = audit["seg"][g]
            return [
                labels[g],
                s["events"],
                f"{s['messages'] / s['events']:.2f}",
                s["shared"],
                s["cross"],
                count(rows, g),
                cell(g, 0),
                cell(g, 6),
                cell(g, 5),
                cell(g, 0, "recall"),
                cell(g, 0, "f1"),
            ]

        def stats(g, cat):
            rs = take(cat)
            p = pair(rs, g)
            return [
                labels[g],
                p["wins"],
                p["losses"],
                pm(p["net"]),
                f"{p['pp']:+.2f}",
                str(p["gain_conversations"])
                + " / "
                + str(10 - p["loss_conversations"] - p["gain_conversations"])
                + " / "
                + str(p["loss_conversations"]),
                f"{p['p_paired_conversations']:.4f}",
                f"{p['p_mcnemar']:.4f}",
            ]

        def evidence(g, cat):
            rs = [r for r in take(cat) if r["evidence"]]
            delta = [sum(rec(r, g) - rec(r, base) for r in rs if r["cid"] == c) for c in cids]
            p = (
                sum(
                    abs(sum(d * s for d, s in zip(delta, signs))) >= abs(sum(delta)) - 1e-9
                    for signs in product([-1, 1], repeat=10)
                )
                / 1024
            )
            subsets = [
                [r for r in rs if fn(rec(r, g), rec(r, base))]
                for fn in [lambda x, y: x > y, lambda x, y: x == y, lambda x, y: x < y]
            ]
            return dict(
                group=g,
                category=cats[cat],
                n=len(rs),
                delta_pp=100 * sum(delta) / len(rs),
                improved_conversations=sum(v > 1e-12 for v in delta),
                p_conversations=p,
                **{
                    k + "_" + field: v
                    for k, sub in zip(("up", "equal", "down"), subsets)
                    for field, v in [("n", len(sub)), ("net", count(sub, g) - count(sub, base))]
                },
            )

        ev = [evidence(g, c) for c in (0, 6, 5) for g in gs[1:]]
        export("retrieval.csv", ev)

        def evtab(cat):
            return table(
                [
                    "相对 Session",
                    "召回变化（百分点）",
                    "提高的对话数",
                    "对话配对 p",
                    "召回提高",
                    "召回不变",
                    "召回降低",
                ],
                [
                    [
                        labels[t["group"]],
                        f"{t['delta_pp']:+.2f}",
                        t["improved_conversations"],
                        f"{t['p_conversations']:.4f}",
                    ]
                    + [
                        str(t[k + "_n"]) + " / " + pm(t[k + "_net"])
                        for k in ["up", "equal", "down"]
                    ]
                    for t in ev
                    if t["category"] == cats[cat]
                ],
            )

        def switches(g):
            x = sum(get(r, g)["ok"] for _, r in matched)
            return [
                labels[g],
                sum(get(t, g)["ok"] for t, r in matched),
                x,
                sum(get(t, g)["ok"] * get(r, g)["ok"] for t, r in matched),
                sum(copied(t, r, g) for t, r in matched),
            ]

        subset = [r for r in take(6) if r["evidence"] and not r["missing"]]
        across = [r for r in subset if len({e.split(":")[0] for e in r["evidence"]}) > 1]
        within = [r for r in subset if r not in across]

        source = {}
        for i, d in enumerate(ds):
            for k, turns in d["conversation"].items():
                if re.fullmatch(r"session_\d+", k):
                    for t in turns:
                        source["c" + str(i) + "/" + t["dia_id"]] = (
                            t["speaker"]
                            + " · "
                            + t["text"]
                            + (" [" + t["blip_caption"] + "]" if t.get("blip_caption") else "")
                        )
        twins = {r["qid"]: t["qid"] for t, r in matched}
        payload = [
            {
                "id": r["qid"],
                "cat": r["cat"],
                "q": r["question"],
                "ref": r["ref"],
                "ev": [
                    [e, source.get(r["cid"] + "/" + e, "未匹配到原文编号")] for e in r["evidence"]
                ],
                "ans": [
                    [get(r, g)["ok"], get(r, g)["answer"], get(r, g)["hits"], get(r, g)["rec"]]
                    for g in gs
                ],
                "twin": twins.get(r["qid"]),
            }
            for r in rows
        ]

        def embed(data):
            return (
                json.dumps(data, ensure_ascii=False, separators=(",", ":"))
                .replace("<", "\\u003c")
                .replace(">", "\\u003e")
            )

        bycat = [1, 2, 3, 4, 5]
        metrics = table(
            [
                "分组",
                "摘要数",
                "消息/摘要",
                "共享消息",
                "跨事件块",
                "答对",
                "全题",
                "前四类",
                "对抗",
                "原文召回",
                "词级 F1",
            ],
            [top(g) for g in gs],
        )
        difficulty = table(
            ["分组"]
            + [cats[c] + " · " + str(len(take(c))) for c in bycat]
            + ["前四类净增", "总净增"],
            [
                [labels[g]]
                + [
                    cell(g, c)
                    + ("　" + pm(count(take(c), g) - count(take(c), base)) if g != base else "")
                    for c in bycat
                ]
                + [pm(count(take(c), g) - count(take(c), base)) for c in (6, 0)]
                for g in gs
            ],
        )
        cross = table(
            ["证据位置", "题数"] + [labels[g] for g in gs],
            [
                [label, len(sub)] + [pct(100 * count(sub, g) / len(sub)) for g in gs]
                for label, sub in [("跨原始 Session", across), ("同一原始 Session", within)]
            ],
        )
        conv = table(
            ["相对 Session"] + cids + ["合计"],
            [
                [labels[g]]
                + [pm(sum(net(r, g) for r in rows if r["cid"] == c)) for c in cids]
                + [pm(count(rows, g) - count(rows, base))]
                for g in gs[1:]
            ],
        )
        st = [
            "分组",
            "错变对",
            "对变错",
            "净增",
            "百分点",
            "对话胜 / 平 / 负",
            "对话配对 p",
            "逐题配对 p",
        ]
        tables = {
            "METRICS": metrics,
            "DIFFICULTY": difficulty,
            "WITHIN": cross,
            "CONV": conv,
            "RECALL": evtab(0),
            "NONADV": evtab(6),
            "ADV": evtab(5),
            "SWAP": table(
                ["分组", "原问题答对", "换人后答对", "两题都对", "换人后照搬且答错"],
                [switches(g) for g in gs],
            ),
            "LABELS": embed(list(labels.values())),
            "CATS": embed(cats),
            "ROWS": embed(payload),
            "RUN": esc(audit["run"]),
            "MATCHED": str(len(matched)),
            "N": str(len(rows)),
            "GROUPS": str(len(gs)),
            "TOTAL": str(len(rows) * len(gs)),
        }
        for c in [0, 5, 6]:
            tables["PAIR" + str(c)] = table(st, [stats(g, c) for g in gs[1:]])
        html = Path(__file__).with_name("template.html").read_text()
        html = re.sub(r"\{\{([A-Z]+\d*)\}\}", lambda key: tables[key[1]], html)
        (here / "report.html").write_text(html)
        print("Matched", len(matched), [switches(g) for g in gs])

    export_scores()
    compare_chunks()
    render_report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("results/licomemory-1835.yaml"))
    parser.add_argument("--run", help="Judge timing directory name, defaults to the current run")
    parser.add_argument("--out", type=Path, default=Path("results/locomo-judge-analysis"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so the integrity checks are active")
    os.umask(0o077)
    cfg = yaml.safe_load(args.config.read_text())
    src = Path(cfg["dataset"]["root"])
    root = Path(cfg["output"])
    audit = extract(root, args.run, src)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, separators=(",", ":"))
    )
    analyze(root, src, args.out, audit)
    print(args.out / "report.html")


if __name__ == "__main__":
    main()
