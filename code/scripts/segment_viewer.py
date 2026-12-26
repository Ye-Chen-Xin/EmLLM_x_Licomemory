"""Read-only LoCoMo viewer. Run python3 -m scripts.segment_viewer from code/."""

import argparse
import hashlib
import json
import re
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lico_events.common import load
from lico_events.source import message_ranges, replay
from scripts.viewer_graph import graph_catalog, read_graph

UI = Path(__file__).with_name("segment_ui")


def catalog(root):
    paths = {}
    rows = []
    markers = sorted(root.glob("v*/**/segment/*/*/_SUCCESS"))
    markers.extend(sorted(root.glob("context_pilot/*/c*/segment/*/*/_SUCCESS")))
    for marker in markers:
        path = marker.parent
        base = path.parents[2]
        if not (base / "source/_SUCCESS").is_file() or not (path / "manifest.json").is_file():
            continue
        version, *groups, cid = base.relative_to(root).parts
        # A refresh in another tab must never reassign an existing run ID.
        key = hashlib.sha256(str(path.relative_to(root)).encode()).hexdigest()
        paths[key] = path
        rows.append(dict(key=key, version=version, group="/".join(groups) or "默认",
                         model=path.parent.name, mode=path.name, cid=cid))
    # report_context_pilot uses the existing message_C run for the reset control.
    pilot = {(r["cid"], r["model"], r["mode"]) for r in rows if r["version"] == "context_pilot"}
    for r in list(rows):
        if (r["version"] == "v3.4.2" and r["group"] == "message_C"
                and (r["cid"], r["model"], r["mode"]) in pilot):
            alias = "reset-" + r["key"]
            paths[alias] = paths[r["key"]]
            rows.append(dict(r, key=alias, version="context_pilot", group="reset", alias=True))
    return paths, rows


def parameters(config):
    seg = config["segment"]
    mode = config["mode"]
    return dict(mode=mode, active=seg.get("mode_overrides", {}).get(mode, {}),
                segment=seg, model=config["profiles"]["segment"], runtime=config.get("runtime"))


def overview(paths, rows):
    # Config is the first field in common.encode. Read only the header for the index.
    seen = set()
    for row in rows:
        group = row["version"], row["group"], row["model"], row["mode"]
        if group in seen:
            continue
        path = paths[row["key"]]
        try:
            with (path / "manifest.json").open() as stream:
                header = stream.read(32768)
            if not header.startswith('{"config":'):
                continue
            config, _ = json.JSONDecoder().raw_decode(header, len('{"config":'))
            seg = config["segment"]
            # Group identity and method-specific overrides belong in the drill-down.
            row["summary"] = {k: v for k, v in seg.items()
                              if k not in {"profile", "modes", "mode_overrides"}}
            seen.add(group)
        except (OSError, ValueError, KeyError):
            continue


def cut_offsets(row, points):
    """Project recorded token moves to final character boundaries, retaining collisions."""
    offsets = {}
    for block in row.get("debug", []):
        for search in block.get("search", []):
            if "selected" not in search or "initial" not in search:
                continue
            token = block["start"] + search["selected"]
            if not 0 <= token < len(row["tokens"]):
                continue
            char = row["tokens"][token]["offset"][0]
            if token:
                char = max(char, row["tokens"][token - 1]["offset"][1])
            if char in points:
                offsets.setdefault(char, []).append(search["selected"] - search["initial"])
    for item in row.get("reasons", []):
        if item["char"] in points and "surprise" in item["reasons"]:
            offsets.setdefault(item["char"], [0])
    return offsets


def summarize(session, row, sink=128):
    text = session["text"]
    cuts = row["bounds"][1:-1]
    points = set(cuts)
    turns = session["turns"]
    counts = dict(
        cuts=len(cuts), events=len(row["bounds"]) - 1, tokens=row["token_count"],
        initial=len(row["initial"]), chars=len(text), turns=len(turns),
        turn=sum(t["span"][0] in points for t in turns),
        aligned=sum(text[p-1] == "\n" or bool(re.search(r"[.!?]\s*$", text[:p])) for p in cuts),
        colon=sum(t["speaker_span"][1] in points for t in turns),
        punct=sum(text[p] in ".,!?;:" for p in cuts),
        inside=sum(text[p-1].isalpha() and text[p].isalpha() for p in cuts),
        apostrophe=sum(m.start() in points for m in re.finditer(r"(?<=[A-Za-z])['’](?=[A-Za-z])", text)),
        nll=row["nll_sum"], valid=row["valid_nll_count"],
    )
    memory = row.get("event_kv") or {}
    updates = memory.get("updates", [])
    counts.update(
        recall=len(updates),
        ranked=sum(memory["spans"][u["available"] - 1][1] - sink > memory["n_mem"]
                   for u in updates if u["available"]),
        extrapolated=int(row.get("rope_extrapolated", False)),
    )
    return dict(sid=session["sid"], time=session["time"], text=text, cuts=cuts, counts=counts,
                offsets=cut_offsets(row, points))


@lru_cache(maxsize=24)
def detail(path, stamp):
    source = load(path.parents[2] / "source", "source")
    manifest = load(path, "segments")
    replay(source, manifest)
    sink = manifest["config"]["segment"].get("n_init", 128)
    sessions = []
    for s, r in zip(source["data"]["sessions"], manifest["data"]):
        session = summarize(s, r, sink)
        ranges = message_ranges(s, r["bounds"])
        turns = s["turns"]
        session["messages"] = [(*t["span"], t["dia_id"]) for t in turns]
        session["ranges"] = ranges
        session["savedRanges"] = r.get("message_postprocess", {}).get("event_ranges") is not None
        session["counts"].update(
            messageEvents=len(ranges),
            shared=sum(left[1] > right[0] for left, right in zip(ranges, ranges[1:])),
            eventChars=sum(turns[j-1]["span"][1] - turns[i]["span"][0] for i, j in ranges),
        )
        sessions.append(session)
    return dict(params=parameters(manifest["config"]), sessions=sessions)


class Viewer(BaseHTTPRequestHandler):
    def do_POST(self):
        if not self.path.startswith("/search/") or self.path[8:] not in self.server.graphs:
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                return self.send_error(400)
            args = json.loads(self.rfile.read(length))
            graph = read_graph(self.server.graphs[self.path[8:]])
            result = graph.search(args["query"], args["kind"], args["k"], args["method"])
            self.reply(json.dumps(result, allow_nan=False).encode(), "application/json")
        except (ValueError, KeyError, TypeError, OSError, ImportError, RuntimeError) as error:
            self.log_error("%s", error)
            self.send_error(422, "Search unavailable")

    def do_GET(self):
        assets = {
            "/": ("index.html", "text/html"),
            "/app.js": ("app.js", "text/javascript"),
            "/graph.js": ("graph.js", "text/javascript"),
            "/style.css": ("style.css", "text/css"),
        }
        kind = "application/json"
        if self.path in assets:
            name, kind = assets[self.path]
            body = (UI / name).read_bytes()
        elif self.path == "/graphs":
            self.server.graphs, rows = graph_catalog(self.server.root)
            body = json.dumps(rows, ensure_ascii=False).encode()
        elif self.path.startswith("/graph/"):
            paths = self.server.graphs.get(self.path[7:])
            if not paths:
                return self.send_error(404)
            try:
                body = json.dumps(
                    read_graph(paths).public(), ensure_ascii=False, allow_nan=False
                ).encode()
            except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
                self.log_error("%s", error)
                return self.send_error(422, "Invalid graph or source")
        elif self.path == "/index":
            paths, rows = catalog(self.server.root)
            overview(paths, rows)
            self.server.paths = paths
            body = json.dumps(rows, ensure_ascii=False).encode()
        elif self.path.startswith("/run/"):
            path = self.server.paths.get(self.path[5:])
            if path is None:
                self.send_error(404)
                return
            try:
                stamp = tuple((d / f).stat().st_mtime_ns for d in (path, path.parents[2] / "source")
                              for f in ("manifest.json", "_SUCCESS"))
                body = json.dumps(detail(path, stamp), ensure_ascii=False, allow_nan=False).encode()
            except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
                self.log_error("%s", error)
                self.send_error(422, "Invalid artifact")
                return
        else:
            self.send_error(404)
            return
        self.reply(body, kind)

    def reply(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    paths, rows = catalog(args.root)
    graphs, _ = graph_catalog(args.root)
    if not rows and not graphs:
        parser.error("没有找到已完成的分割结果或图谱，请检查 --root")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Viewer) as server:
        server.paths = paths
        server.graphs = graphs
        server.root = args.root
        print(f"http://127.0.0.1:{server.server_port}  ·  {len(rows)} 份结果", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
