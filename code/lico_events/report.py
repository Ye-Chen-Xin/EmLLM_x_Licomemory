import html
import json
import statistics
from pathlib import Path

from .common import load, require, write


def report(paths, out, facts_path=None):
    require(paths, "--runs required")
    data = []
    stats = []
    roots = []
    for p in paths:
        root = Path(p)
        m = load(root / "judge" if (root / "judge").exists() else root, "judges")
        roots.append(root.parent if root.name in ("judge", "judge-paper") else root)
        rows = m["data"]
        if data:
            require(
                [x["qid"] for x in data[0]] == [x["qid"] for x in rows]
                and m["parents"]["gold"] == stats[0]["gold"],
                "unpaired runs",
            )
        data.append(rows)

        def metrics(items):
            d = dict(total=len(items))
            for k in ("correct", "recall", "f1"):
                values = [float(x[k]) for x in items if x[k] is not None]
                d[k] = statistics.mean(values) if values else None
                d[k + "_n"] = len(values)
            return d

        stats.append(
            dict(
                path=p,
                gold=m["parents"]["gold"],
                all=metrics(rows),
                categories={
                    str(c): metrics([r for r in rows if r["category"] == c])
                    for c in set(r["category"] for r in rows)
                },
            )
        )
    write(out / "metrics.json", stats)
    page = "<meta charset=utf-8><title>LiCoMemory replay</title><h1>离线回放</h1><style>body{font:16px system-ui;margin:4%}pre{white-space:pre-wrap;overflow-wrap:anywhere}section{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(0,1fr);gap:2em}</style>"

    def show(x):
        return "<pre>" + html.escape(json.dumps(x, ensure_ascii=False, indent=2)) + "</pre>"

    page += show(stats)
    facts = None
    if facts_path and (Path(facts_path) / "_SUCCESS").exists():
        facts = load(facts_path, "facts")
        page += "<details><summary>实体关系抽取结果</summary>" + show(facts["data"]) + "</details>"
    page += "<section>" + "".join(details(root, show, facts) for root in roots) + "</section>"
    for pair in zip(*data):
        page += (
            "<details><summary>"
            + html.escape(pair[0]["qid"] + " " + pair[0]["question"])
            + "</summary><section>"
            + "".join(show(r) for r in pair)
            + "</section></details>"
        )
    (out / "index.html").write_text(page)
    print(out / "index.html")


def chart(row):
    tokens = row["tokens"]
    if not tokens:
        return ""
    top = max([1.0] + [t[k] or 0 for k in ("nll", "threshold") for t in tokens])
    width = max(1, len(tokens) - 1)
    svg = '<svg viewBox="0 0 1000 140" width="100%"><title>NLL / threshold</title>'
    for k, c in [("nll", "#0f766e"), ("threshold", "#c2410c")]:
        points = " ".join(
            f"{1000 * t['t'] / width:.2f},{136 - 130 * t[k] / top:.2f}"
            for t in tokens
            if t[k] is not None
        )
        svg += f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="1.3"/>'
    for t in row["refined"]:
        svg += f'<path stroke="#5354aa" opacity=".45" d="M{1000 * t / width:.2f} 0v140"/>'
    return svg + "</svg>"


def details(root, show, facts=None):
    from collections import defaultdict

    page = "<h2>" + html.escape(str(root)) + "</h2>"
    times = defaultdict(list)
    for log in root.glob("*/trace.jsonl"):
        for line in log.read_text().splitlines():
            r = json.loads(line)
            times[log.parent.name + "/" + r["operation"]].append(r)
    timing = {}
    for key, rows in times.items():
        ms = sorted(r["elapsed_ms"] for r in rows)
        timing[key] = dict(
            count=len(ms),
            failed=sum(r["status"] != "ok" for r in rows),
            cache_hits=sum(bool(r.get("cache_hit")) for r in rows),
            sum_ms=sum(ms),
            median_ms=statistics.median(ms),
            p95_ms=ms[(95 * len(ms) - 1) // 100],
            max_ms=max(ms),
        )
    page += "<details><summary>各步骤耗时（含历次运行）</summary>" + show(timing) + "</details>"
    for name, kind in [("events", "events"), ("summaries", "summaries"), ("graph", "graph")]:
        if not (root / name / "_SUCCESS").exists():
            continue
        obj = load(root / name, kind)
        content = obj["data"]
        if name == "graph":
            content = [
                {k: r[k] for k in ("src", "tgt", "relation", "paths")} for r in content["rels"]
            ]
            if "facts" in obj["data"]:  # Older standalone graphs embedded the extraction.
                content = dict(paths=content, facts=obj["data"]["facts"])
            else:
                if facts is not None:
                    require(obj["parents"]["facts"] == facts["id"], "wrong report facts")
                content = dict(paths=content, facts_id=obj["parents"]["facts"])
        page += "<details><summary>" + name + "</summary>" + show(content) + "</details>"
        if name == "events" and "segments" in obj["parents"]:
            base = root.parent.parent / "segment" / root.parent.name
            for mode in ("S", "SM", "SC", "IIS", "SMC", "SMC_RATIO"):
                if not (base / mode / "_SUCCESS").exists():
                    continue
                seg = load(base / mode, "segments")
                if seg["parents"]["source"] != obj["parents"]["source"]:
                    continue
                page += (
                    "<details><summary>"
                    + mode
                    + " · 惊奇度（绿） / 阈值（橙） / 切点（紫）</summary>"
                )
                for row in seg["data"]:
                    page += chart(row) + show(
                        {k: row[k] for k in ("sid", "initial", "refined", "bounds", "ppl")}
                    )
                page += "</details>"
    return page
