"""Read-only index into completed LiCoMemory graphs. No extraction or generation."""

import hashlib
import importlib.util
import math
import re
from array import array
from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import Lock

from lico_events.common import load, require
from lico_events.source import message_content

MODEL = Path(__file__).resolve().parents[1] / "models/BAAI/bge-m3"
SEMANTIC = (MODEL / "modules.json").is_file() and importlib.util.find_spec(
    "sentence_transformers"
) is not None
MODEL_LOCK = Lock()


def graph_catalog(root):
    paths = {}
    rows = []
    for marker in sorted(root.glob("v*/**/graph/_SUCCESS")):
        graph = marker.parent
        base = next((p for p in graph.parents if re.fullmatch(r"c\d+", p.name)), None)
        if not base or not all(
            (p / "_SUCCESS").is_file() and (p / "manifest.json").is_file()
            for p in (graph, graph.parent / "events", base / "source")
        ):
            continue
        version, *parts, cid = base.relative_to(root).parts
        if graph.parent.name == "E0":
            group = "original"
        elif parts and parts[0].startswith("post-messages-"):
            group = parts[0].removeprefix("post-messages-")
        else:
            group = graph.parent.relative_to(base).as_posix()
        key = hashlib.sha256(graph.relative_to(root).as_posix().encode()).hexdigest()
        paths[key] = (graph, graph.parent / "events", base / "source")
        rows.append(
            dict(
                key=key,
                version=version,
                group=group,
                cid=cid,
                path=graph.relative_to(root).as_posix(),
            )
        )
    return paths, rows


def terms(text):
    return re.findall(r"[\u3400-\u9fff]|[^\W_]+", text.casefold())


@lru_cache(maxsize=1)
def encoder():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    return SentenceTransformer(str(MODEL), device="cpu", local_files_only=True)


@lru_cache(maxsize=64)
def embed_query(text):
    return encoder().encode(text, normalize_embeddings=True, show_progress_bar=False)


class Graph:
    def __init__(self, graph, events, source):
        self.nodes = []
        self.edges = []
        self.vectors = {}
        self.origins = {}
        self.by_message = {}
        self.sessions = {}
        self.degree = Counter()
        self.documents = []
        self.frequency = Counter()
        self.labels = []
        for s in source["sessions"]:
            self.sessions[s["sid"]] = dict(
                time=s["time"],
                messages=[
                    [t["dia_id"], t["speaker"] + ": " + message_content(t["raw"])]
                    for t in s["turns"]
                ],
            )

        def add(kind, title, text="", vector=None, **data):
            idx = len(self.nodes)
            self.nodes.append(dict(kind=kind, title=title, text=text, **data))
            for message in data.get("ids", []):
                self.by_message.setdefault(message.casefold(), []).append(idx)
            if vector:
                self.vectors[idx] = array("f", vector)
            label = " ".join([title, str(data.get("ref", "")), *data.get("ids", [])])
            self.labels.append(label.casefold())
            extra = " ".join(
                str(data.get(k, "")) for k in ("summary", "keys", "themes", "category")
            )
            words = Counter(terms(f"{label} {text} {extra}"))
            self.documents.append(words)
            self.frequency.update(words.keys())
            return idx

        def link(start, end, role):
            self.edges.append([start, end, role])
            self.degree.update((start, end))

        def origin(record):
            sid = record.get("source_session") or record.get("sid")
            ids = record["dia_ids"]
            require(ids and all(mid in positions[sid] for mid in ids), "unknown source message")
            raw = "\n".join(positions[sid][mid] for mid in ids)
            return dict(sid=sid, ids=ids, sourceDiffers=raw != record["text"])

        positions = {sid: dict(s["messages"]) for sid, s in self.sessions.items()}
        summaries = {s["session_id"]: s for s in graph["summaries"]}
        event_ids = {}
        previous = None
        for number, e in enumerate(events["events"], 1):
            # E0 uses source session IDs in the graph, hashed IDs in events.
            ref = e["event"] if e["event"] in summaries else e["sid"]
            require(ref not in event_ids and ref in summaries, "inconsistent event index")
            summary = summaries[ref]
            content = summary["context"]
            desc = "\n".join(str(v) for k, v in content.items() if k.startswith("summary"))
            themes = " · ".join(str(v) for k, v in content.items() if k.startswith("theme"))
            idx = add(
                "event",
                f"事件 {number} · {e['sid']}",
                e["text"],
                ref=ref,
                summary=desc,
                themes=themes,
                keys=summary.get("keys", ""),
                date=e["date"],
                **origin(e),
            )
            event_ids[ref] = idx
            if previous is not None:
                link(previous, idx, "下一事件")
            previous = idx
        chunks = {}
        previous = None
        for c in graph["chunks"]:
            ref = c["chunk_id"]
            idx = add(
                "chunk",
                f"Chunk {ref} · {c['source_session']}",
                c["text"],
                ref=ref,
                date=c["session_time"],
                **origin(c),
            )
            chunks[ref] = idx
            if previous is not None:
                link(previous, idx, "下一片段")
            previous = idx
        for m in graph["memberships"]:
            link(event_ids[m["event"]], chunks[m["chunk"]], "覆盖")

        def connect(idx, record):
            # Keep actual chunk/event pairs rather than a Cartesian product.
            refs = list(
                dict.fromkeys(
                    (chunks[p["chunk_id"]], event_ids[p["session_id"]])
                    for p in record.get("paths", [])
                )
            )
            self.origins[idx] = refs
            self.nodes[idx]["paths"] = refs
            for chunk in dict.fromkeys(c for c, _ in refs):
                link(chunk, idx, "提及" if self.nodes[idx]["kind"] == "entity" else "证据")

        entities = {}
        for name, record in graph["nodes"]:
            idx = add(
                "entity",
                name,
                record.get("description", ""),
                record.get("embedding"),
                category=record.get("entity_type", "未分类"),
            )
            entities[name] = idx
            connect(idx, record)
        for r in graph["rels"]:
            title = f"{r['src'] or '（缺失）'} → {r['relation']} → {r['tgt'] or '（缺失）'}"
            idx = add(
                "relation",
                title,
                vector=r.get("embedding"),
                ref=r["triple_id"],
                relation=r["relation"],
                strength=r.get("strength"),
                weight=r.get("weight"),
            )
            # Some stored triples have a blank endpoint. Keep their provenance only.
            if r["src"]:
                link(entities[r["src"]], idx, "主语")
            if r["tgt"]:
                link(idx, entities[r["tgt"]], "宾语")
            connect(idx, r)
        self.lengths = [sum(doc.values()) for doc in self.documents]
        self.avg = sum(self.lengths) / max(1, len(self.nodes)) or 1

    def public(self):
        return dict(
            nodes=self.nodes,
            edges=self.edges,
            sessions=self.sessions,
            semantic=SEMANTIC and bool(self.vectors),
        )

    def keyword(self, query):
        """BM25 with an exact title, identifier and phrase bonus."""
        q = query.casefold()
        if re.fullmatch(r"d[0-9]+:[0-9]+", q):
            return {i: 25 for i in self.by_message.get(q, [])}
        if re.fullmatch(r"(?:chunk|事件)\s+[0-9]+", q):
            return {
                i: 25
                for i, node in enumerate(self.nodes)
                if node["title"].casefold().split(" · ")[0] == q
            }
        size = len(self.nodes)
        idf = {
            w: math.log(1 + (size - self.frequency[w] + 0.5) / (self.frequency[w] + 0.5))
            for w in dict.fromkeys(terms(q))
        }
        scores = {}
        for i, doc in enumerate(self.documents):
            norm = 1.2 * (0.25 + 0.75 * self.lengths[i] / self.avg)
            score = sum(
                weight * doc[w] * 2.2 / (doc[w] + norm) for w, weight in idf.items() if w in doc
            )
            node = self.nodes[i]
            if q in (node["title"].casefold(), str(node.get("ref", "")).casefold()):
                score += 25
            elif q in self.labels[i]:
                score += 7
            elif q in node["text"].casefold():
                score += 3
            if score:
                scores[i] = score
        return scores

    def semantic(self, query, kind):
        import numpy as np

        with MODEL_LOCK:
            vector = embed_query(query)
        require(
            all(len(v) == len(vector) for v in self.vectors.values()), "incompatible dimensions"
        )
        ids = list(self.vectors)
        matrix = np.stack([np.frombuffer(self.vectors[i], dtype=np.float32) for i in ids])
        cosine = np.einsum("ij,j->i", matrix, vector) / np.maximum(
            np.linalg.norm(matrix, axis=1), 1e-9
        )
        scores = dict(zip(ids, map(float, cosine)))
        if kind in ("chunk", "event"):
            # Only entities and triples have stored vectors.
            for i in ids:
                for pair in self.origins[i]:
                    target = pair[0 if kind == "chunk" else 1]
                    scores[target] = max(scores.get(target, -math.inf), scores[i])
        return scores

    def search(self, query, kind, k, method):
        require(kind in ("all", "chunk", "event", "entity", "relation"), "unknown node type")
        require(type(k) is int and 1 <= k <= 100, "invalid top k")
        require(isinstance(query, str) and len(query) <= 512, "invalid query")
        require(method in ("keyword", "semantic"), "unknown scoring")
        query = query.strip()
        if not query:
            scores = {i: self.degree[i] for i in range(len(self.nodes))}
        elif method == "semantic":
            require(SEMANTIC and self.vectors, "local model unavailable")
            scores = self.semantic(query, kind)
        else:
            scores = self.keyword(query)
        ranked = [i for i in scores if kind == "all" or self.nodes[i]["kind"] == kind]
        ranked.sort(key=lambda i: (-scores[i], i))
        return dict(total=len(ranked), hits=[[i, scores[i]] for i in ranked[:k]])


@lru_cache(maxsize=3)
def _read(paths, stamp):
    graph, events, source = (
        load(path, kind) for path, kind in zip(paths, ("graph", "events", "source"))
    )
    require(graph["parents"]["events"] == events["id"], "wrong events")
    require(
        graph["parents"]["source"] == events["parents"]["source"] == source["id"], "wrong source"
    )
    return Graph(graph["data"], events["data"], source["data"])


def read_graph(paths):
    stamp = tuple(
        ((path / "manifest.json").stat().st_mtime_ns, (path / "_SUCCESS").read_bytes())
        for path in paths
    )
    return _read(paths, stamp)
