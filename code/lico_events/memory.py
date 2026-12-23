import copy
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace

from .common import Path, require, sha, span
from .source import message_content


def native_config(cfg):
    from init.config import Config

    conf = Config.parse(Path(cfg["repos"]["lico"]) / "config/Memory.yaml")
    conf.data_type = "LOCOMO"
    conf.retriever.enable_CogniRank = True
    conf.embedding.api_type = "hf"
    conf.embedding.model = str(Path(cfg["models"]) / cfg["memory"]["embedding"])
    return conf


def ordered_map(fn, items, workers):
    """Parallelize independent requests only. Preserve the original merge order."""
    require(type(workers) is int and workers > 0, "invalid worker count")
    if workers == 1:
        return [fn(item) for item in items]
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        jobs = [pool.submit(copy_context().run, fn, item) for item in items]
        return [job.result() for job in jobs]
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def session_documents(src, events, *, original=False):
    """Treat each whole-message event as one LiCoMemory session."""
    from dataset.locomo import build_context, parse_date

    sessions = {s["sid"]: s for s in src["sessions"]}
    docs = []
    for e in events["events"]:
        s = sessions[e["sid"]]
        a, z = e["span"]
        turns = [t for t in s["turns"] if a <= t["span"][0] and t["span"][1] <= z]
        require(
            turns
            and turns[0]["span"][0] == a
            and turns[-1]["span"][1] == z
            and [t["dia_id"] for t in turns] == e["dia_ids"]
            and e["text"] == s["text"][a:z],
            "expected complete event messages, use message postprocessing or replay --whole-messages",
        )
        if original:
            require(a == 0 and z == len(s["text"]), "incomplete original session")
        docs.append(
            dict(
                session_id=s["sid"] if original else e["event"],
                session_time=parse_date(s["time"] or ""),
                source_session=s["sid"],
                context=build_context([t["raw"] for t in turns]),
                dia_ids=e["dia_ids"],
            )
        )
    require(len({d["session_id"] for d in docs}) == len(docs), "duplicate session ID")
    return docs


def chunk_sessions(src, docs):
    """Pair original LoCoMo messages once and index each chunk by all overlapping events."""
    from chunking.chunk_processor import ChunkProcessor
    from chunking.dialog_chunk_processor import DialogChunkProcessor
    from dataset.locomo import parse_date
    from init.config import ChunkConfig

    class ParsedTurns(DialogChunkProcessor):
        # prepare() already parsed these turns. Re-parsing the final message
        # of a session would truncate it at an internal double quote.
        def parse_dialog_turns(self, context_text):
            return context_text

    cfg = ChunkConfig(dialogue_input=True)
    processor = ChunkProcessor(cfg, "LOCOMO")
    processor.dialog_processor = ParsedTurns(cfg, "LOCOMO")
    # Message ordinals are local to their original session. A shared message
    # contributes to both summaries but must not occur twice in the raw sequence.
    owners = {}
    for doc in docs:
        for mid in doc["dia_ids"]:
            owners.setdefault((doc["source_session"], mid), []).append(doc["session_id"])
    sessions = [
        dict(
            session_id=s["sid"],
            session_time=parse_date(s["time"] or ""),
            context=[
                dict(speaker=t["speaker"], content=message_content(t["raw"]), dia_id=t["dia_id"])
                for t in s["turns"]
            ],
        )
        for s in src["sessions"]
        if s["turns"]
    ]
    chunks = processor.process_corpus(sessions)
    cursor = 0
    for session in sessions:
        sid, turns = session["session_id"], session["context"]
        for start in range(0, len(turns), 2):
            c = chunks[cursor]
            require(c["chunk_id"] == cursor and c["session_id"] == sid, "chunk order")
            pair = turns[start : start + 2]
            require(
                c["text"] == "\n".join(f"{t['speaker']}: {t['content']}" for t in pair),
                "chunk text",
            )
            ids = [t["dia_id"] for t in pair]
            event_ids = {}
            for mid in ids:
                linked = owners.pop((sid, mid), [])
                require(mid and linked, "missing or duplicate message in chunk index")
                event_ids.update(dict.fromkeys(linked))
            c.update(dia_ids=ids, source_session=sid, event_ids=list(event_ids))
            cursor += 1
    require(cursor == len(chunks) and not owners, "chunk coverage")
    return dict(chunks=chunks, session_ids=[d["session_id"] for d in docs])


def extraction_inputs(manifest):
    """Keep original chunk identity and text, independent of event memberships."""
    fields = ("chunk_id", "session_id", "session_time", "dia_ids", "text")
    chunks = [{k: c[k] for k in fields} for c in manifest["data"]["chunks"]]
    parents = dict(source=manifest["parents"]["source"], original_chunks=sha(chunks))
    return dict(chunks=chunks), parents


def extract(corpus, gen, workers=1):
    from coregraph.dialogue_extractor import DialogueExtractor

    from .models import EXTRACTION_MAX_ATTEMPTS, ExtractionExhausted

    parser = DialogueExtractor(None, "LOCOMO")

    def one(c):
        payload = dict(
            text=c["text"], session_time=str(c["session_time"]), session_id=str(c["session_id"])
        )
        prompt = parser.extraction_prompt.format(text=json.dumps(payload))

        def parse(raw):
            entities, relationships = parser._parse_dialogue_response(raw)
            for entity in entities:
                entity["chunk_id"] = c["chunk_id"]
            for j, rel in enumerate(relationships):
                rel.update(
                    session_time=c["session_time"],
                    session_id=c["session_id"],
                    chunk_id=c["chunk_id"],
                    oid=sha([c["chunk_id"], j, rel]),
                )
            return dict(
                chunk=c["chunk_id"],
                session_id=c["session_id"],
                entities=entities,
                relationships=relationships,
            )

        with span("extract_chunk", chunk_id=c["chunk_id"], session_id=c["session_id"]) as info:
            try:
                return gen(prompt, parse)
            except ExtractionExhausted as exc:
                error = dict(attempts=EXTRACTION_MAX_ATTEMPTS, reason=str(exc), cache_key=exc.key)
                info.update(status="skipped", **error)
                # Keep the source position without accepting any partial output.
                return dict(
                    chunk=c["chunk_id"],
                    session_id=c["session_id"],
                    entities=[],
                    relationships=[],
                    extraction_error=error,
                )

    return ordered_map(one, corpus["chunks"], workers)


SUMMARY_MAX_ATTEMPTS = 3

_SUMMARY_CONTEXT = re.compile(r'"context"\s*:\s*\{')
_SUMMARY_FIELD = re.compile(r'"(session_id|session_time|keys)"\s*:\s*"(.*)"\s*,?')
_TOPIC_FIELD = re.compile(r'"((?:theme|summary)_[1-9][0-9]*)"\s*:\s*"(.*)"\s*,?')


def _summary_from_lines(raw, sid, date):
    """Recover one complete, line-oriented summary without rewriting the model's reply."""
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if lines.count("{") != 1:
        return None
    fields, context = {}, {}
    target = fields
    for line in lines[lines.index("{") + 1 :]:
        if target is fields and line == "}":
            break
        if _SUMMARY_CONTEXT.fullmatch(line):
            if "context" in fields:
                return None
            fields["context"] = context
            target = context
            continue
        if target is context and re.fullmatch(r"}\s*,?", line):
            target = fields
            continue
        pattern = _TOPIC_FIELD if target is context else _SUMMARY_FIELD
        match = pattern.fullmatch(line)
        if not match:
            return None
        name, value = match.groups()
        if name in target:
            return None
        # The first and last quotes delimit a value. Never swallow a second field.
        if re.search(r'"\s*,?\s*"[^"]+"\s*:', value):
            return None
        if "\\" in value:
            # Preserve JSON escapes that were already valid in an otherwise broken object.
            try:
                value = json.loads(line[match.start(2) - 1 : match.end(2) + 1])
            except json.JSONDecodeError:
                return None
        elif value.count('"') % 2:
            return None
        if not value.strip():
            return None
        target[name] = value
    else:
        return None  # The outer closing brace is missing.

    if "keys" not in fields or not context:
        return None
    expected = {
        f"{prefix}_{i}" for i in range(1, len(context) // 2 + 1) for prefix in ("theme", "summary")
    }
    if set(context) != expected:
        return None
    # As in the native path, the input document owns the ID and date.
    return dict(fields, session_id=sid, session_time=date)


def parse_summary(parser, raw, sid, date):
    """Try native parsing, embedded JSON, then a validated field-by-field recovery."""
    from .models import InvalidSummary

    def structured(obj):
        return (
            isinstance(obj, dict)
            and isinstance(obj.get("keys"), str)
            and bool(obj["keys"].strip())
            and isinstance(obj.get("context"), dict)
            and bool(obj["context"])
        )

    def native(text):
        result = parser._parse_summary_response(text, sid, date)
        return dict(result, session_id=sid, session_time=date)

    result = native(raw)
    # Upstream returns a synthetic object instead of raising on parse failure.
    is_fallback = (
        result.get("keys") == "session, conversation"
        and isinstance(result.get("context"), dict)
        and result["context"].get("theme_1") == "General conversation"
    )
    if structured(result) and not is_fallback:
        return result, "native"

    # raw_decode respects nested objects, escaped quotes and braces inside strings.
    decoder = json.JSONDecoder()
    offset = 0
    while (start := raw.find("{", offset)) != -1:
        try:
            obj, offset = decoder.raw_decode(raw, start)
        except json.JSONDecodeError:
            offset = start + 1
            continue
        if structured(obj):
            return native(raw[start:offset]), "embedded_json"
    recovered = _summary_from_lines(raw, sid, date)
    if recovered is not None:
        return recovered, "regex"
    raise InvalidSummary(raw, fallback=result if is_fallback else None)


def summarize(docs, gen, workers=1, *, stats=None):
    """Original batch mode makes one summary from the entire session."""
    from coregraph.session_summarizer import SessionSummarizer
    from prompt.summary_prompt import SUMMARY_PROMPT

    from .models import Generator, InvalidSummary

    # Fix the two misplaced commas in the read-only upstream example before
    # inserting the actual dialogue. Keep the model response untouched.
    template = SUMMARY_PROMPT.replace(
        'storytelling on The Daily."\n', 'storytelling on The Daily.",\n'
    )
    template = template.replace('charm of the show.",\n', 'charm of the show."\n')
    parser = SessionSummarizer(None)

    def one(doc):
        sid, date = doc["session_id"], doc["session_time"]
        prompt = template.replace(
            "{text}", f"Session ID: {sid}\nSession Time: {date}\nContext: {doc['context']}"
        )

        def parse(raw):
            return parse_summary(parser, raw, sid, date)

        with span("summary_parse", session_id=sid) as log:
            for attempt in range(SUMMARY_MAX_ATTEMPTS):
                try:
                    if isinstance(gen, Generator):
                        row, method = gen(prompt, parse, summary_attempt=attempt)
                    else:
                        row, method = gen(prompt, parse)
                    failures = attempt
                    break
                except InvalidSummary as error:
                    if attempt + 1 < SUMMARY_MAX_ATTEMPTS:
                        continue
                    row = error.fallback
                    if row is None:
                        # Empty, truncated or schema-invalid replies may not have
                        # produced an upstream fallback. Fill its excerpt from the last try.
                        row = parser._parse_summary_response("", sid, date)
                        text = error.raw.strip()
                        row["context"]["summary_1"] = text[:200] + (
                            "..." if len(error.raw) > 200 else ""
                        )
                    method = "fallback"
                    failures = SUMMARY_MAX_ATTEMPTS
            info = dict(session_id=sid, method=method, attempts=attempt + 1, failures=failures)
            log.update(info)
            return row, info

    pairs = ordered_map(one, docs, workers)
    if stats is not None:
        rows = [info for _, info in pairs]
        stats.update(
            total=len(rows),
            attempts=sum(r["attempts"] for r in rows),
            native=sum(r["method"] == "native" for r in rows),
            failed_attempts=sum(r["failures"] for r in rows),
            retries=sum(r["attempts"] - 1 for r in rows),
            fallbacks=sum(r["method"] == "fallback" for r in rows),
            embedded_json=sum(r["method"] == "embedded_json" for r in rows),
            regex=sum(r["method"] == "regex" for r in rows),
            records=rows,
        )
    return [row for row, _ in pairs]


def key(r):
    return tuple(r[k].lower() for k in ("src", "tgt", "relation"))


def index_paths(record):
    """Keep each (chunk, session) pair intact. Don't choose a winner until ranking."""
    paths = record["paths"]
    record["chunk_ids"] = list(dict.fromkeys(p["chunk_id"] for p in paths))
    sessions = list(dict.fromkeys(p["session_id"] for p in paths))
    record["session_ids"] = sessions
    record["session_id"] = sessions[0] if len(sessions) == 1 else None


def associate(facts, conf, event_ids_by_chunk):
    from coregraph.dialogue_extractor import DialogueExtractor

    parser = DialogueExtractor(None, "LOCOMO")
    entities = [e for f in facts for e in f["entities"]]
    occ = [r for f in facts for r in f["relationships"]]
    nodes, mapping = parser.deduplicate_entities(
        copy.deepcopy(entities), conf.graph.entity_merge_threshold
    )
    rels = parser.deduplicate_relationships(
        copy.deepcopy(occ), mapping, conf.graph.relationship_merge_threshold
    )
    entity_chunks = defaultdict(set)
    for e in entities:
        entity_chunks[mapping[e["entity"]]].add(e["chunk_id"])
    bykey = {key(r): r for r in rels}
    for r in rels:
        r["paths"] = []
        r["triple_id"] = sha(key(r))
    for r in parser._update_relationship_entity_references(occ, mapping):
        # Include endpoints even if the extractor omitted their separate entity line.
        for name in (r["src"], r["tgt"]):
            entity_chunks[name].add(r["chunk_id"])
        # A fact is extracted once. Each linked event can supply its summary score.
        for event_id in event_ids_by_chunk[r["chunk_id"]]:
            bykey[key(r)]["paths"].append(
                dict(
                    session_id=event_id,
                    timestamp=r["session_time"],
                    chunk_id=r["chunk_id"],
                    oid=r["oid"],
                )
            )
    for r in rels:
        index_paths(r)
    return nodes, rels, entity_chunks


def validate_facts(chunks, facts):
    require(len(facts) == len(chunks), "fact coverage")
    for f, c in zip(facts, chunks):
        if "extraction_error" in f:
            require(not f["entities"] and not f["relationships"], "partial facts from failed chunk")
        require(
            f["chunk"] == c["chunk_id"]
            and f["session_id"] == c["session_id"]
            and all(e["chunk_id"] == c["chunk_id"] for e in f["entities"])
            and all(
                r["session_id"] == c["session_id"]
                and r["session_time"] == c["session_time"]
                and r["chunk_id"] == c["chunk_id"]
                for r in f["relationships"]
            ),
            "wrong fact source",
        )


async def build(corpus, facts, sums, conf, embed):
    import networkx as nx
    from coregraph.dynamic_memory import DynamicMemory
    from coregraph.graph_builder import GraphBuilder

    chunks = corpus["chunks"]
    validate_facts(chunks, facts)
    require([s["session_id"] for s in sums] == corpus["session_ids"], "summary coverage")
    event_ids_by_chunk = {c["chunk_id"]: c["event_ids"] for c in chunks}
    require(
        all(event_ids_by_chunk.values())
        and {eid for ids in event_ids_by_chunk.values() for eid in ids}
        == set(corpus["session_ids"]),
        "chunk event coverage",
    )
    with span("native_dedup"):
        nodes, rels, entity_chunks = associate(facts, conf, event_ids_by_chunk)
    builder = GraphBuilder(conf)
    builder.graph = nx.MultiDiGraph()
    builder.build_from_entities_and_relationships(nodes, rels)
    for name, node in builder.graph.nodes(data=True):
        node["paths"] = [
            dict(chunk_id=cid, session_id=sid)
            for cid in sorted(entity_chunks[name])
            for sid in event_ids_by_chunk[cid]
        ]
        index_paths(node)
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
        chunks=chunks,
        summaries=sums,
        memberships=[
            dict(event=eid, chunk=cid) for cid, ids in event_ids_by_chunk.items() for eid in ids
        ],
    )
