"""Descriptive metrics and exact sign-flip tests with one sign per LoCoMo conversation."""

import csv
import itertools
import json
import math
import os
from collections import Counter
from statistics import mean

from .extract import BASE, BUDGETS, CATS, CID, ECNU, FLASH, METHODS, OUT, TITLES, groups, tag

SIGNS = list(itertools.product((-1, 1), repeat=len(CID)))
LAYOUTS = {
    "345": "事件摘要 · 双消息块",
    "445": "Session 摘要 · 事件块",
    "347": "事件摘要 · 双消息块",
    "447": "Session 摘要 · 事件块",
    "346": "事件摘要 · 双消息块",
    "446": "Session 摘要 · 事件块",
    "E0": "Session 摘要 · 双消息块",
}


def label(k):
    return TITLES[BASE] if k == BASE else f"{k[:3]} {TITLES[k[4:]]}"


def pick(rows, cat):
    return [r for r in rows if cat == 0 or r["cat"] == cat or (cat == 6 and r["cat"] < 5)]


def score(rows):
    ev = [r for r in rows if r["rec"] is not None]

    valid = [r for r in ev if r["unknown"] == 0]

    def avg(field, items):
        return sum(r[field] for r in items) / len(items)

    r = {
        "n": len(rows),
        "correct": sum(x["ok"] for x in rows),
        "nrec": len(ev),
        "nvalid": len(valid),
        "valid_rec": 100 * avg("rec", valid),
        "valid_r30": 100 * avg("r30", valid),
        "acc": 100 * avg("ok", rows),
        "f1": 100 * avg("f1", rows),
        "rec": 100 * avg("rec", ev),
        "tin": avg("tin", rows),
        "tout": avg("tout", rows),
        "input": sum(x["tin"] for x in rows),
        "output": sum(x["tout"] for x in rows),
        "messages": avg("messages", rows),
        "chunks": avg("chunks", rows),
        "zero": sum(x["hits"] == 0 for x in ev),
        "full": sum(x["hits"] == x["evidence"] for x in ev),
        "fallback": sum(x["fallback"] for x in rows),
    }
    for b in BUDGETS:
        r[f"r{b}"] = 100 * avg(f"r{b}", ev)
    return r


def flip(deltas):
    limit = abs(sum(deltas))
    if not limit:
        return 1.0
    return sum(
        abs(sum(x * s for x, s in zip(deltas, signs, strict=True))) >= limit for signs in SIGNS
    ) / len(SIGNS)


def paired(a, b):
    conv = Counter()
    wins = losses = 0
    evidence = {k: [0, 0] for k in ("more", "same", "less", "none")}
    for x, y in zip(a, b, strict=True):
        assert x["qid"] == y["qid"] and x["cat"] == y["cat"]
        change = y["ok"] - x["ok"]
        conv[x["cid"]] += change
        wins += int(change > 0)
        losses += int(change < 0)
        grp = (
            "none"
            if not x["evidence"]
            else "more"
            if x["hits"] < y["hits"]
            else "less"
            if x["hits"] > y["hits"]
            else "same"
        )
        evidence[grp][0] += 1
        evidence[grp][1] += change
    ds = [conv[c] for c in CID]
    assert sum(ds) == wins - losses
    return {
        "win": wins,
        "loss": losses,
        "gain": wins - losses,
        "delta": 100 * (wins - losses) / len(a),
        "conv": ds,
        "nplus": sum(v > 0 for v in ds),
        "nminus": sum(v < 0 for v in ds),
        "p": flip(ds),
        "evidence": evidence,
    }


def write(path, cols, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            assert len(r) == len(cols)
            w.writerow([round(x, 6) if type(x) == float else x for x in r])


METRICS = {
    "n": "题数",
    "correct": "正确数",
    "acc": "准确率 (%)",
    "f1": "F1 (%)",
    "rec": "证据召回率 (%)",
    "nrec": "有证据题数",
    "nvalid": "有证据且编号均有效的题数",
    "valid_rec": "证据编号均有效时召回率 (%)",
    "valid_r30": "证据编号均有效时前30条召回率 (%)",
    "full": "证据全命中题数",
    "zero": "证据零命中题数",
    "input": "作答输入 token 总数",
    "output": "作答输出 token 总数",
    "tin": "每题输入 token",
    "tout": "每题输出 token",
    "messages": "每题去重消息",
    "chunks": "每题召回块",
    "fallback": "发生检索回退的题数",
    **{f"r{b}": f"前{b}条去重消息召回率 (%)" for b in BUDGETS},
}
DETAIL = {
    "cid": "对话",
    "qid": "题号",
    "ok": "判对",
    "f1": "F1 (0–1)",
    "rec": "证据召回率 (0–1)",
    "hits": "命中证据数",
    "evidence": "标注证据数",
    "unknown": "无效证据编号数",
    "relative": "时间题仅回答相对时间短语",
    "negative": "对抗题以 The context does not 或缩写开头",
    "tin": "输入 token",
    "tout": "输出 token",
    "chunks": "召回块数",
    "messages": "去重消息数",
    "r30": "前30条召回率 (0–1)",
}
PAIRHEADER = [
    "A",
    "B",
    "题型",
    "配对方案数",
    "题数/方案",
    "错转对合计",
    "对转错合计",
    "净增正确数合计",
    "每方案平均净增正确数",
    "准确率差 (百分点)",
    "F1差 (百分点)",
    "召回率差 (百分点)",
    "前30条召回差 (百分点)",
    "每题输入差 (token)",
    "改善对话数",
    "退步对话数",
    "对话配对双侧p值",
    *[f"{c} 净增正确数合计" for c in CID],
    *[
        f"{g}{h}"
        for g in ["证据增多", "证据不变", "证据变少", "无证据标注"]
        for h in ["题次", "净增正确数"]
    ],
]


def contrasts(order):
    for k in order[1:]:
        yield BASE, k
    for g in METHODS:
        yield "345-" + g, "445-" + g
    for g in ("v6-greedy", "v6-greedy-w2"):
        yield "346-" + g, "446-" + g
        for x in "34":
            yield x + "45-" + g, x + "46-" + g
    for x in "34":
        yield x + "45-v6-greedy-w2", x + "47-dp"
    yield "347-dp", "447-dp"
    yield "445-v5", "447-dp"
    yield "445-v5-w2", "447-dp"
    for v in ("345", "445", "346", "446"):
        for g in ("v5", "v6-greedy", "v6.1"):
            k = v + "-" + g
            if k in order:
                yield k, k + "-w2"
        if v.endswith("5"):
            for suffix in ("", "-w2"):
                yield v + "-v6-greedy" + suffix, v + "-v6.1" + suffix


def summarize(model, data):
    out = OUT / model
    out.mkdir(exist_ok=True)
    order = [tag(v, g) for v, g in groups(model)]
    assert set(order) == set(data)
    result = {}
    slices = {}
    cats = []
    overview = []
    question = []
    talks = []
    for key in order:
        d = data[key]
        v = key[:3] if key != BASE else BASE
        method = TITLES[key[4:] if key != BASE else BASE]
        info = list(d["meta"].values())
        stats = {
            f: sum(row[f] for row in info)
            for f in ("events", "chunks", "duplicates", "failures", "summaries")
        }
        result[key] = {"name": label(key), "layout": LAYOUTS[v], "structure": stats, "metrics": {}}
        for cat, title in CATS.items():
            rows = pick(d["rows"], cat)
            slices[key, cat] = rows
            s = score(rows)
            result[key]["metrics"][cat] = s
            cols = [s[f] for f in METRICS]
            cats.append([v, method, title, *cols])
            if cat == 0:
                overview.append(
                    [
                        v,
                        method,
                        LAYOUTS[v],
                        stats["events"],
                        stats["summaries"],
                        stats["chunks"],
                        stats["duplicates"],
                        stats["failures"],
                        *cols,
                    ]
                )
        for cid in CID:
            s = score([r for r in d["rows"] if r["cid"] == cid])
            talks.append([v, method, cid, *[s[f] for f in METRICS]])
        question.extend([v, method, CATS[r["cat"]], *[r[f] for f in DETAIL]] for r in d["rows"])
    write(
        out / "summary.csv",
        [
            "版本",
            "方法",
            "记忆结构",
            "事件数（基线为 Session 数）",
            "摘要数",
            "块数",
            "跨事件共享消息数",
            "关系抽取失败块数",
            *METRICS.values(),
        ],
        overview,
    )
    write(out / "by-type.csv", ["版本", "方法", "题型", *METRICS.values()], cats)
    write(out / "by-dialogue.csv", ["版本", "方法", "对话", *METRICS.values()], talks)
    write(out / "questions.csv", ["版本", "方法", "题型", *DETAIL.values()], question)
    if model == FLASH:
        return result
    specs = [(label(a), label(b), [a], [b]) for a, b in contrasts(order)]
    for v, w in [("345", "445"), ("346", "446")]:
        left = [k for k in order if k.startswith(v)]
        right = [w + k[3:] for k in left]
        specs.append((f"{v} 均值", f"{w} 均值", left, right))
    ps = []
    for name1, name2, left, right in specs:
        for c, title in CATS.items():
            a = [r for k in left for r in slices[k, c]]
            b = [r for k in right for r in slices[k, c]]
            p = paired(a, b)

            def delta(f, left=left, right=right, c=c):
                return mean(result[key]["metrics"][c][f] for key in right) - mean(
                    result[key]["metrics"][c][f] for key in left
                )

            assert math.isclose(p["delta"], delta("acc"), abs_tol=1e-9)
            ps.append(
                [
                    name1,
                    name2,
                    title,
                    len(left),
                    len(a) // len(left),
                    p["win"],
                    p["loss"],
                    p["gain"],
                    p["gain"] / len(left),
                    p["delta"],
                    delta("f1"),
                    delta("rec"),
                    delta("r30"),
                    delta("tin"),
                    p["nplus"],
                    p["nminus"],
                    p["p"],
                    *p["conv"],
                    *[n for cell in p["evidence"].values() for n in cell],
                ]
            )
    write(out / "pairs.csv", PAIRHEADER, ps)
    return result


def transition(x, y):
    assert (x["qid"], x["evidence"], x["unknown"]) == (y["qid"], y["evidence"], y["unknown"])
    if not x["evidence"]:
        return "未标注"
    return " → ".join("全" if r["hits"] == r["evidence"] else "缺" for r in (x, y))


def diagnostic(data):
    a, b = (data[k]["rows"] for k in ("347-dp", "447-dp"))
    details = []
    counts = []
    for x, y in zip(a, b, strict=True):
        details.append(
            [
                x["qid"],
                CATS[x["cat"]],
                x["evidence"],
                x["unknown"],
                transition(x, y),
                x["hits"],
                y["hits"],
                x["ok"],
                y["ok"],
                y["ok"] - x["ok"],
                x["tin"],
                y["tin"],
                x["relative"],
                y["relative"],
                x["negative"],
                y["negative"],
            ]
        )
    for cat, title in CATS.items():
        groupset = {}
        for x, y in zip(pick(a, cat), pick(b, cat), strict=True):
            groupset.setdefault(transition(x, y), []).append((x, y))
        for code, rows in sorted(groupset.items()):
            left, right = zip(*rows, strict=True)
            p = paired(left, right)
            sa, sb = (sum(r["ok"] for r in items) for items in (left, right))
            counts.append([title, code, len(rows), sa, sb, p["win"], p["loss"], p["gain"]])
    d = OUT / ECNU
    write(
        d / "dp-evidence.csv",
        [
            "题型",
            "证据全命中 347 → 447",
            "题数",
            "347 正确数",
            "447 正确数",
            "错转对",
            "对转错",
            "净增正确数",
        ],
        counts,
    )
    write(
        d / "dp-cases.csv",
        [
            "题号",
            "题型",
            "证据数",
            "无效证据编号数",
            "证据全命中 347 → 447",
            "347 命中",
            "447 命中",
            "347 判对",
            "447 判对",
            "净变化",
            "347 输入 token",
            "447 输入 token",
            "347 时间题仅相对时间短语",
            "447 时间题仅相对时间短语",
            "347 对抗题以 The context does not 或缩写开头",
            "447 对抗题以 The context does not 或缩写开头",
        ],
        details,
    )


def main():
    os.umask(0o077)
    raw = json.loads((OUT / "verified.json").read_bytes())
    summary = {m: summarize(m, raw[m]) for m in (ECNU, FLASH)}
    build_data = json.loads((OUT / "build-verified.json").read_bytes())
    for model, results in summary.items():
        attach_build(model, results, build_data)
    diagnostic(raw[ECNU])
    payload = {
        "models": summary,
        "cats": CATS,
        "budgets": BUDGETS,
        "dialogs": CID,
        "correct": {},
        "qs": [],
    }
    for k, a in raw[ECNU].items():
        qs = [[r["cat"], int(r["cid"][1:])] for r in a["rows"]]
        if payload["qs"]:
            assert payload["qs"] == qs
        payload["qs"] = qs
        payload["correct"][k] = "".join(str(r["ok"]) for r in a["rows"])
    (OUT / "report-data.json").write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    print("Verified groups and tables", [(k, len(v)) for k, v in summary.items()])


BUILD_FIELDS = {
    "summary_tin": "摘要输入 token",
    "summary_tout": "摘要输出 token",
    "extraction_tin": "关系抽取输入 token",
    "extraction_tout": "关系抽取输出 token",
    "build_in": "建库输入 token",
    "build_out": "建库输出 token",
    "build_total": "建库输入输出 token 合计",
    "nodes": "保存节点数",
    "edges": "去重关系记录数",
    "valid_edges": "三字段非空边数",
    "mib": "图文件 MiB",
    "summaries": "摘要数",
    "chunks": "原文块数",
    "failed": "抽取失败块数",
    "raw_entities": "抽取实体条数（去重前）",
    "raw_rels": "抽取关系条数（去重前）",
    "entity_vectors": "有向量的节点数",
    "isolated": "无关联的保存节点数",
    "qa_nodes": "QA 加载节点数",
    "pairs": "有向端点对数（含空端点）",
    "paths": "关系来源路径数",
    "memberships": "摘要与块关联数",
    "bytes": "图文件字节数",
    **{
        op + "_" + field: label + title
        for op, label in [("summary", "摘要"), ("extraction", "关系抽取")]
        for field, title in [
            ("units", "处理单元数"),
            ("attempts", "含重试生成次数"),
            ("success", "成功单元数"),
            ("avg_in", "平均每单元输入 token"),
            ("avg_out", "平均每单元输出 token"),
            ("success_in", "仅成功调用输入 token"),
            ("success_out", "仅成功调用输出 token"),
            ("retry_in", "重试输入 token"),
            ("retry_out", "重试输出 token"),
            ("reused", "直接复用基线单元数"),
            ("cached_calls", "缓存命中调用数"),
            ("new_attempts", "本组实际新增生成次数"),
            ("new_in", "本组实际新增输入 token"),
            ("new_out", "本组实际新增输出 token"),
        ]
    },
    "new_in": "实际新增建库输入 token",
    "new_out": "实际新增建库输出 token",
}


def build_totals(rows):
    result = Counter()
    for record in rows:
        result.update(record)
    assert result["summaries"] == result["summary_units"] == result["summary_success"]
    assert (
        result["chunks"]
        == result["extraction_units"]
        == result["extraction_success"] + result["failed"]
    )
    for stage in ("summary", "extraction"):
        units = result[stage + "_units"]
        result[stage + "_avg_in"] = result[stage + "_tin"] / units
        result[stage + "_avg_out"] = result[stage + "_tout"] / units
    result["build_in"] = result["summary_tin"] + result["extraction_tin"]
    result["build_out"] = result["summary_tout"] + result["extraction_tout"]
    result["build_total"] = result["build_in"] + result["build_out"]
    result["new_in"] = result["summary_new_in"] + result["extraction_new_in"]
    result["new_out"] = result["summary_new_out"] + result["extraction_new_out"]
    result["mib"] = result["bytes"] / 2**20
    return {k: result[k] for k in BUILD_FIELDS}


def attach_build(model, summary, raw):
    overview = []
    detail = []
    for key, g in summary.items():
        group = raw[key]
        assert set(group) == set(CID)
        b = build_totals(group.values())
        assert all(g["structure"][field] == b[field] for field in ("chunks", "summaries"))
        assert g["structure"]["failures"] == b["failed"]
        g["build"] = b
        overview.append([g["name"], *b.values()])
        for cid in CID:
            detail.append([g["name"], cid, *build_totals([group[cid]]).values()])
    write(OUT / model / "build.csv", ["组别", *BUILD_FIELDS.values()], overview)
    write(OUT / model / "build-by-dialogue.csv", ["组别", "对话", *BUILD_FIELDS.values()], detail)


if __name__ == "__main__":
    main()
