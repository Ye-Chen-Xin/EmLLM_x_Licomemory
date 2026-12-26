"""LiCoMemory's original-session baseline on LongMemEval-S, without QA inference."""

import json
from collections import Counter

from . import common as io
from . import memory
from .models import EXTRACTION_MAX_ATTEMPTS, ExtractionExhausted

DATA_SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
DATA_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/main/longmemeval_s_cleaned.json"


def prepare(row, cid):
    """Keep each haystack occurrence. Only role and text enter the model context."""
    from dataset.longmem import process_item

    sessions = row["haystack_sessions"]
    io.require(
        len(sessions) == len(row["haystack_dates"]) == len(row["haystack_session_ids"]) > 0,
        "misaligned LongMemEval metadata",
    )
    native = process_item(row)
    source = []
    for i, (doc, messages) in enumerate(zip(native["corpus"], sessions, strict=True)):
        turns = []
        for j, msg in enumerate(messages):
            role = msg["role"]
            io.require(role in ("user", "assistant"), "unexpected LongMemEval speaker")
            turns.append(dict(speaker=role, content=msg["content"], dia_id=f"{i}:{j}"))
        io.require(turns and doc["session_time"] and doc["session_id"], "incomplete session")
        source.append(dict(sid=doc["session_id"], time=doc["session_time"], turns=turns))
    q = native["question"][0]
    question = dict(qid=row["question_id"], question=q["question"], time=q["question_time"])
    gold = dict(
        qid=question["qid"],
        answer=q["answer"],
        category=row["question_type"],
        evidence=row["answer_session_ids"],
    )
    return dict(cid=cid, sessions=source), [question], [gold]


def documents(src):
    """Match DynamicMemory.generate_session_summaries, including repeated session IDs."""
    from dataset.longmem import build_context

    docs = {}
    for s in src["sessions"]:
        context = build_context([dict(role=t["speaker"], content=t["content"]) for t in s["turns"]])
        doc = docs.setdefault(
            s["sid"], dict(session_id=s["sid"], session_time=s["time"], context=context)
        )
        if context and context not in doc["context"]:
            doc["context"] += "\n\n" + context
    return list(docs.values())


def chunk_sessions(src):
    """Use upstream role pairing on structured turns so quotes in messages survive."""
    from chunking.chunk_processor import ChunkProcessor
    from chunking.dialog_chunk_processor import DialogChunkProcessor
    from init.config import ChunkConfig

    class ParsedTurns(DialogChunkProcessor):
        def parse_dialog_turns(self, context_text):
            return context_text

    options = ChunkConfig(dialogue_input=True)
    processor = ChunkProcessor(options, "LongmemEval")
    processor.dialog_processor = ParsedTurns(options, "LongmemEval")
    sessions = [
        dict(session_id=s["sid"], session_time=s["time"], context=s["turns"])
        for s in src["sessions"]
    ]
    chunks = processor.process_corpus(sessions)
    cursor = 0
    for session in sessions:
        turns = session["context"]
        i = 0
        sid = session["session_id"]
        while i < len(turns):
            pair = (
                i + 1 < len(turns)
                and turns[i]["speaker"] == "user"
                and turns[i + 1]["speaker"] == "assistant"
            )
            group = turns[i : i + (2 if pair else 1)]
            c = chunks[cursor]
            text = "\n".join(f"{t['speaker'].capitalize()}: {t['content']}" for t in group)
            io.require(
                c["chunk_id"] == cursor and c["session_id"] == sid and c["text"] == text,
                "chunk coverage mismatch",
            )
            c.update(source_session=sid, event_ids=[sid], dia_ids=[t["dia_id"] for t in group])
            i += len(group)
            cursor += 1
    io.require(cursor == len(chunks), "incomplete LongMemEval chunk index")
    return dict(chunks=chunks, session_ids=list(dict.fromkeys(s["sid"] for s in src["sessions"])))


def prepare_all(path, root):
    io.require(io.filehash(path) == DATA_SHA, "LongMemEval-S cleaned checksum mismatch")
    rows = json.loads(path.read_bytes())
    io.require(len(rows) == len({r["question_id"] for r in rows}) == 500, "expected 500 questions")
    plan = []
    meta = dict(dataset="LongMemEval-S", sha256=DATA_SHA)
    for i, row in enumerate(rows):
        cid = f"c{i}"
        folder = root / cid
        src, questions, gold = prepare(row, cid)
        source = io.save(folder / "source", "source", src, {}, meta, True)
        qid = io.save(folder / "questions", "questions", questions, dict(source=source), meta, True)
        io.save(folder / "gold", "gold", gold, dict(questions=qid), meta, True)
        corpus = chunk_sessions(src)
        io.save(folder / "chunks", "chunks", corpus, dict(source=source), meta, True)
        plan.append(
            dict(
                cid=cid,
                question_id=questions[0]["qid"],
                source=source,
                sessions=len(src["sessions"]),
                summaries=len(corpus["session_ids"]),
                chunks=len(corpus["chunks"]),
                messages=sum(len(s["turns"]) for s in src["sessions"]),
            )
        )
    counts = {k: sum(r[k] for r in plan) for k in ("sessions", "summaries", "chunks", "messages")}
    io.require(
        counts == dict(sessions=23867, summaries=23854, chunks=124366, messages=246750),
        f"unexpected LongMemEval-S coverage {counts}",
    )
    io.write(root / "plan.json", dict(**meta, url=DATA_URL, counts=counts, conversations=plan))
    return plan


def input_budget(model):
    """Count the chat template exactly as Generator._local_batch does."""
    from transformers import AutoTokenizer

    path = io.Path(model["path"])
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    limit = json.loads((path / "config.json").read_bytes())["max_position_embeddings"]
    budget = limit - model["max_tokens"]
    io.require(budget > 0, "no space for model input")

    def fits(prompt):
        tokens = tok.apply_chat_template(
            [dict(role="user", content=prompt)], add_generation_prompt=True, enable_thinking=False
        )
        return len(tokens) <= budget

    return fits


def window(text, render, fits):
    """Split only on overflow. Count the complete rendered request and retain every character."""
    prompt = render(text)
    if fits(prompt):
        return prompt, len(text)
    lo, hi = 0, len(text)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(render(text[:mid])):
            lo = mid
        else:
            hi = mid
    io.require(lo > 0, "no room for text after rendering the prompt")
    for sep in ("\n", " "):
        pos = text.rfind(sep, lo * 9 // 10, lo)
        if pos >= 0 and fits(render(text[: pos + 1])):
            lo = pos + 1
            break
    return render(text[:lo]), lo


def addition_prompt(summary, text):
    from prompt.summary_prompt import ADDITION_PROMPT

    # The upstream example has unescaped JSON braces and misplaced commas.
    template = ADDITION_PROMPT
    template = template.replace('charm of the show.",\n', 'charm of the show."\n')
    template = template.replace('The Daily."\n    "theme_3"', 'The Daily.",\n    "theme_3"')
    template = template.replace('background.",\n', 'background."\n')
    left, right = template.split("{summary}")
    before, after = right.split("{text}")
    return left + json.dumps(summary, ensure_ascii=False, indent=2) + before + text + after


def summarize(docs, gen, fits):
    """Reuse the current prompt, parser, three attempts and fallback on each window."""

    def summarize_part(doc, offset, previous):
        attempts = iter(range(memory.SUMMARY_MAX_ATTEMPTS))
        text = doc["context"]
        stats = {}
        request, consumed = None, 0

        def generate(whole_prompt, validate):
            nonlocal request, consumed
            if request is None:
                # Derive the first window from the exact prompt produced by memory.summarize.
                head, match, tail = whole_prompt.rpartition(text)
                io.require(match, "missing session text in summary prompt")

                def render(fragment):
                    if previous is None:
                        return head + fragment + tail
                    return addition_prompt(previous, fragment)

                request, consumed = window(text[offset:], render, fits)
            return gen(request, validate, summary_attempt=next(attempts))

        (summary,) = memory.summarize([doc], generate, stats=stats)
        io.require(consumed > 0, "summary did not advance")
        return summary, dict(stats["records"][0], start=offset, end=offset + consumed)

    def one(doc):
        previous = None
        offset = 0
        parts = []
        while offset < len(doc["context"]):
            previous, part = summarize_part(doc, offset, previous)
            parts.append(part)
            offset = part["end"]
        return previous, parts

    results = memory.ordered_map(one, docs, gen.workers)
    records = [r for _, parts in results for r in parts]
    methods = Counter(r["method"] for r in records)
    stats = dict(
        total=len(results),
        windows=len(records),
        split_sessions=[
            doc["session_id"] for doc, (_, parts) in zip(docs, results) if len(parts) > 1
        ],
        retries=sum(r["attempts"] - 1 for r in records),
        fallbacks=methods["fallback"],
        methods=dict(methods),
        records=records,
    )
    rows = [v for v, _ in results]
    io.require(
        [v["session_id"] for v in rows] == [doc["session_id"] for doc in docs], "summary coverage"
    )
    return rows, stats


def extract(chunks, gen, fits, scope):
    """Use LongMemEval's prompt and retain a single fact record for each original chunk."""
    from coregraph.dialogue_extractor import DialogueExtractor

    parser = DialogueExtractor(None, "LongmemEval")

    def one(c):
        sid, cid, date = c["session_id"], c["chunk_id"], c["session_time"]

        def render(text):
            payload = dict(text=text, session_time=str(date), session_id=str(sid))
            return parser.extraction_prompt.format(text=json.dumps(payload))

        text = c["text"]
        result = dict(chunk=cid, session_id=sid, entities=[], relationships=[])
        spans = []
        start = 0
        with io.span("extract_chunk", chunk_id=cid, session_id=sid) as info:
            while start < len(text):
                request, consumed = window(text[start:], render, fits)
                spans.append([start, start + consumed])
                try:
                    entities, rels = gen(request, parser._parse_dialogue_response, scope=scope)
                except ExtractionExhausted as error:
                    failure = dict(
                        reason=str(error),
                        cache_key=error.key,
                        attempts=EXTRACTION_MAX_ATTEMPTS,
                        span=spans[-1],
                    )
                    info.update(status="skipped", **failure)
                    return dict(
                        chunk=cid,
                        session_id=sid,
                        entities=[],
                        relationships=[],
                        extraction_error=failure,
                    ), spans
                for entity in entities:
                    result["entities"].append(dict(entity, chunk_id=cid))
                for r in rels:
                    r.update(session_time=date, session_id=sid, chunk_id=cid)
                    r["oid"] = io.sha([cid, len(result["relationships"]), r])
                    result["relationships"].append(r)
                start += consumed
        return result, spans

    results = memory.ordered_map(one, chunks, gen.workers)
    facts = [v for v, _ in results]
    memory.validate_facts(chunks, facts)
    stats = dict(
        total=len(facts),
        windows=sum(len(parts) for _, parts in results),
        split_chunks={str(r["chunk"]): parts for r, parts in results if len(parts) > 1},
        skipped=[r["chunk"] for r in facts if "extraction_error" in r],
        empty=sum(
            not r["entities"] and not r["relationships"] and "extraction_error" not in r
            for r in facts
        ),
        entities=sum(len(r["entities"]) for r in facts),
        relationships=sum(len(r["relationships"]) for r in facts),
    )
    return facts, stats
