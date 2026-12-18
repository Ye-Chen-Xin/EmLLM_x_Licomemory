import copy
import json
import re
from types import SimpleNamespace

from .common import Path, require, sha, span


def native_config(cfg):
    from init.config import Config

    conf = Config.parse(Path(cfg["repos"]["lico"]) / "config/Memory.yaml")
    conf.data_type = "LOCOMO"
    conf.retriever.enable_CogniRank = True
    conf.embedding.api_type = "hf"
    conf.embedding.model = str(Path(cfg["models"]) / cfg["memory"]["embedding"])
    return conf


def locate(c, e):
    q = e["quote"]
    n = e["occurrence"]
    require(
        isinstance(q, str) and q.strip() and type(n) == int and n >= 0,
        "invalid evidence",
    )
    matches = [m.start() for m in re.finditer("(?=" + re.escape(q) + ")", c["text"])]
    require(n < len(matches), "quote mismatch")
    i = matches[n]
    a = c["start"] + i
    z = a + len(q)
    return dict(
        e,
        id=sha([c["logical_id"], a, z]),
        local=[i, i + len(q)],
        span=[a, z],
        global_span=[a + c["global_base"], z + c["global_base"]],
    )


def extract(src, gen):
    from coregraph.dialogue_extractor import DialogueExtractor

    parser = DialogueExtractor(None, "LOCOMO")
    results = []
    for c in src["chunks"]:
        prompt = parser.extraction_prompt.format(
            text=json.dumps({k: c[k] for k in ["text", "session_time", "session_id"]})
        )
        prompt += '\nOutput only a JSON object with arrays "entities" and "relationships". Entities are original entity tuple strings. Each relationship is {"tuple":"original relationship tuple string","evidence":[{"quote":"shortest sufficient verbatim substring of text","occurrence":0}]}. Count occurrences from zero. Include all necessary quotes. Use [] for no facts. No ## separators.'

        def parse(raw, c=c):
            obj = json.loads(raw)
            require(
                all(isinstance(obj[k], list) for k in ["entities", "relationships"]),
                "invalid arrays",
            )
            entities = []
            for t in obj["entities"]:
                require(isinstance(t, str), "entity tuple")
                e = parser._parse_entity(t)
                require(e and e["entity"], "bad entity")
                entities.append(dict(e, chunk_id=c["chunk_id"]))
            occurrences = []
            for j, r in enumerate(obj["relationships"]):
                require(isinstance(r["tuple"], str), "relationship tuple")
                rel = parser._parse_relationship(r["tuple"])
                require(
                    rel and rel["src"] and rel["tgt"] and rel["relation"] and r["evidence"],
                    "invalid relationship",
                )
                evidence = [locate(c, e) for e in r["evidence"]]
                occurrences.append(
                    dict(
                        rel,
                        session_time=c["session_time"],
                        session_id=c["session_id"],
                        chunk_id=c["chunk_id"],
                        oid=sha([c["logical_id"], j, r]),
                        evidence=evidence,
                    )
                )
            return dict(chunk=c["chunk_id"], entities=entities, occurrences=occurrences)

        results.append(gen(prompt, parse))
    return results


def summarize(events, gen):
    from coregraph.session_summarizer import SessionSummarizer
    from prompt.summary_prompt import ADDITION_PROMPT, SUMMARY_PROMPT

    parser = SessionSummarizer(None)
    rows = []
    for e in events["events"]:
        sid = e["event"]
        date = e["date"]
        state = None
        fragments = e["fragments"] or [dict(text=e["text"], speakers=[])]
        for f in fragments:
            text = f["text"]
            if state is None:
                prompt = SUMMARY_PROMPT.replace(
                    "{text}",
                    f"Session ID: {sid}\nSession Time: {date}\nContext: {text}",
                )
            else:
                fields = dict(summary=json.dumps(state, ensure_ascii=False, indent=2), text=text)
                prompt = re.sub(
                    r"{(text|summary)}", lambda m, fields=fields: fields[m[1]], ADDITION_PROMPT
                )

            def parse(raw, sid=sid, date=date):
                x = json.loads(re.sub(r"^\s*```(?:json)?|```\s*$", "", raw))
                require(
                    isinstance(x, dict) and isinstance(x.get("keys"), str) and x.get("context"),
                    "invalid summary",
                )
                return dict(
                    parser._parse_summary_response(json.dumps(x), sid, date),
                    session_id=sid,
                    session_time=date,
                )

            state = gen(prompt, parse)
        rows.append(dict(state, updates=len(fragments) - 1))
    return rows


def paths_for(r, events):
    paths = []
    for m in events["memberships"]:
        if m["chunk"] != r["chunk_id"]:
            continue
        parts = []
        for ev in r["evidence"]:
            a, b = ev["span"]
            i, j = max(a, m["span"][0]), min(b, m["span"][1])
            if i < j:
                parts.append(dict(id=ev["id"], span=[i, j], fraction=(j - i) / (b - a)))
        if parts:
            paths.append(
                dict(
                    session_id=m["event"],
                    timestamp=r["session_time"],
                    chunk_id=r["chunk_id"],
                    oid=r["oid"],
                    parts=parts,
                    partial_support=len(parts) != len(r["evidence"])
                    or any(p["fraction"] < 1 for p in parts),
                )
            )
    require(paths, "unlinked occurrence")
    return paths


def key(r):
    return tuple(r[k].lower() for k in ("src", "tgt", "relation"))


def associate(facts, events, conf):
    from coregraph.dialogue_extractor import DialogueExtractor

    parser = DialogueExtractor(None, "LOCOMO")
    entities = [e for f in facts for e in f["entities"]]
    occ = [r for f in facts for r in f["occurrences"]]
    nodes, mapping = parser.deduplicate_entities(
        copy.deepcopy(entities), conf.graph.entity_merge_threshold
    )
    rels = parser.deduplicate_relationships(
        copy.deepcopy(occ), mapping, conf.graph.relationship_merge_threshold
    )
    bykey = {key(r): r for r in rels}
    for r in rels:
        r["paths"] = []
        r["triple_id"] = sha(key(r))
    for r in parser._update_relationship_entity_references(occ, mapping):
        bykey[key(r)]["paths"].extend(paths_for(r, events))
    return nodes, rels


async def build(src, events, facts, sums, conf, embed):
    from coregraph.dynamic_memory import DynamicMemory
    from coregraph.graph_builder import GraphBuilder

    require(
        [f["chunk"] for f in facts] == [c["chunk_id"] for c in src["chunks"]],
        "fact coverage",
    )
    require(
        [s["session_id"] for s in sums] == [e["event"] for e in events["events"]],
        "summary coverage",
    )
    with span("native_dedup"):
        nodes, rels = associate(facts, events, conf)
    builder = GraphBuilder(conf)
    builder.build_from_entities_and_relationships(nodes, rels)
    mem = SimpleNamespace(embedding_manager=embed, graph_builder=builder)
    with span("entity_embeddings"):
        await DynamicMemory._precompute_entity_embeddings(mem, nodes)
    # Preserve parallel relations, which DiGraph otherwise overwrites.
    with span("relationship_embeddings"):
        vectors = (
            await embed.get_embeddings([f"{r['src']} - {r['relation']} - {r['tgt']}" for r in rels])
            if rels
            else []
        )
        require(len(vectors) == len(rels), "missing embeddings")
        for r, v in zip(rels, vectors):
            r["embedding"] = v
    return dict(
        nodes=list(builder.graph.nodes(data=True)),
        rels=rels,
        chunks=src["chunks"],
        summaries=sums,
        memberships=events["memberships"],
        facts=facts,
    )
