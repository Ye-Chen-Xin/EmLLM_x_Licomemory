import math
import re
import statistics
from collections import Counter
from types import SimpleNamespace

from .common import require, span

ADVERSARIAL_REFERENCE = "Context insufficient to answer"


def rank(ranker, candidates, lookup, scores, time, ranking="weighted"):
    require(ranking in ("weighted", "paper"), "unknown memory.ranking")
    if not candidates:
        return []
    baseline = [dict(t) for t in candidates]
    ranker._apply_cognirank(baseline, scores, time)
    scale = max(1, statistics.median(t["time_gap_days"] for t in baseline))
    ranked = []
    for t in candidates:
        r = lookup[t["src"], t["tgt"], t["relation"]]
        paths = []
        seen = set()
        for p in r["paths"]:
            k = (p["oid"], p["session_id"], p["chunk_id"])
            if k in seen:
                continue
            seen.add(k)
            ss = scores.get(p["session_id"], 0)
            st = float(t["similarity_score"])
            if ranking == "paper":
                # Harmonic fusion assumes nonnegative relevance. A nonpositive
                # cosine supplies no positive support and cannot be a divisor.
                sem = 2 * ss * st / (ss + st) if ss > 0 and st > 0 else 0.0
            else:
                ss = ss or 0.01
                sem = ranker.weights["summary"] * ss + ranker.weights["similarity"] * st
            gap = (
                ranker._calculate_time_gap_days(time.split()[0][:10], p["timestamp"])
                if time and p["timestamp"]
                else 0
            )
            w = math.exp(-((gap / scale) ** ranker.rerank_k)) if gap >= 0 else 1.0
            paths.append(
                dict(
                    p,
                    session_similarity=ss,
                    semantic_score=sem,
                    time_gap_days=gap,
                    temporal_weight=w,
                    score=w * sem,
                )
            )
        require(paths, "missing provenance")
        best = max(paths, key=lambda p: p["score"])
        ranked.append(
            dict(
                t,
                paths=paths,
                session_id=best["session_id"],
                chunk_id=best["chunk_id"],
                chunk_ids=list(dict.fromkeys(p["chunk_id"] for p in paths)),
                reranked_score=best["score"],
                scale=scale,
            )
        )
    return sorted(ranked, key=lambda t: -t["reranked_score"])


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [plain(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    return x


async def query(g, questions, conf, embed, parse, answer, ranking="weighted"):
    import networkx as nx
    from base.llm import LLMManager
    from query.query_processor import QueryProcessor
    from query.summary_retriever import SummaryRetriever
    from query.triple_reranker import TripleReranker

    from .native_candidates import _get_relevant_triples

    class Processor(QueryProcessor):
        async def _find_similar_entities_fallback(self, names):
            self.fallbacks.append("entity_string")
            return await super()._find_similar_entities_fallback(names)

        async def _get_chunk_content(self, cid, session_id=""):
            require(str(cid) in self.dynamic_memory.chunk_storage, "unknown chunk")
            text = await super()._get_chunk_content(cid, session_id)
            if text:
                self.used.append(cid)
            return text

    class Parser:
        model = "query"
        _parse_entity_extraction_response = LLMManager._parse_entity_extraction_response

        async def generate(self, prompt):
            return parse(prompt)

    graph = nx.MultiDiGraph()
    graph.add_nodes_from(g["nodes"])
    lookup = {}
    for r in g["rels"]:
        k = (r["src"], r["tgt"], r["relation"])
        lookup[k] = r
        # Older graphs kept raw Session IDs on edges. Paths reflect the active grouping.
        sessions = list(dict.fromkeys(p["session_id"] for p in r["paths"]))
        graph.add_edge(
            *k,
            relation_name=r["relation"],
            embedding=r["embedding"],
            session_time=r.get("create_time") or r["session_time"],
            session_id=sessions[0] if len(sessions) == 1 else None,
            session_ids=sessions,
            chunk_id=r["chunk_id"],
            chunk_ids=r.get("chunk_ids", []),
        )
    proc = Processor.__new__(Processor)
    proc.config = conf
    proc.embedding_manager = embed
    proc.summary_retriever = SummaryRetriever(embed, None, conf)
    proc.summary_retriever.summaries = g["summaries"]
    storage = {str(c["chunk_id"]): c for c in g["chunks"]}
    proc.dynamic_memory = SimpleNamespace(
        graph_builder=SimpleNamespace(graph=graph),
        entity_name_to_index=dict.fromkeys(graph.nodes),
        chunk_storage=storage,
    )
    ranker = TripleReranker(conf)
    rows = []
    for q in questions:
        question = q["question"]
        time = q["time"]
        with span("retrieve", qid=q["qid"]):
            names = [
                e["entity"]
                for e in await LLMManager.extract_entities(Parser(), question, time)
                if e.get("entity")
            ]
            proc.fallbacks = []
            typed = await proc._prepare_entities_with_types_from_extracted(names)
            if hasattr(embed, "similar_entities"):
                entities = embed.similar_entities(question, typed, conf.retriever.top_k)
            else:
                entities = await proc._find_similar_entities(question, typed)
            pool = plain(await _get_relevant_triples(proc, question, entities))
            if hasattr(embed, "summary_scores"):
                scores, sums = embed.summary_scores(
                    question, names, getattr(conf.retriever, "top_summary", 2)
                )
            else:
                scores, sums = await proc._calculate_all_summary_scores(question, names)
            if len(scores) != len(g["summaries"]):
                proc.fallbacks.append("summary_incomplete")
            ranked = rank(ranker, pool, lookup, scores, time, ranking)
            top = ranker.get_top_k_triples(ranked)
            proc.used = []
            chunks = await proc._get_chunks_for_triples(top)
            prompt = await proc._create_unified_prompt(question, top, chunks, sums, time)
            dia = [d for cid in proc.used for d in storage[str(cid)]["dia_ids"] if d]
        rows.append(
            plain(
                dict(
                    q,
                    entities=entities,
                    fallbacks=proc.fallbacks,
                    ranking=ranking,
                    candidates=pool,
                    summary_scores=scores,
                    ranked=ranked,
                    chunks=proc.used,
                    dia_ids=dia,
                    prompt=prompt,
                    response=answer(prompt),
                )
            )
        )
    return rows


def verdict(x):
    v = x.strip().lower()
    require(v in ("yes", "no"), "invalid judge")
    return v == "yes"


def judge(rows, gold, gen):
    from evaluation.llm_evaluator import LLMEvaluator

    require([x["qid"] for x in rows] == [x["qid"] for x in gold], "QA mismatch")
    results = []
    for r, g in zip(rows, gold):
        require(
            r["question"] == g["question"] and r["response"].strip(),
            "question mismatch or empty response",
        )
        evidence = set(g.get("evidence", []))
        recall = len(evidence.intersection(r["dia_ids"])) / len(evidence) if evidence else None
        # The reference is supplied only to the judge, never to the answer model.
        ref = ADVERSARIAL_REFERENCE if str(g.get("category")) == "5" else g.get("answer")
        record = dict(
            r,
            category=g.get("category"),
            reference=ref,
            recall=recall,
            correct=None,
            f1=None,
            status="no_reference",
        )
        if ref is not None and str(ref).strip():
            prompt = LLMEvaluator.get_anscheck_prompt(
                None, str(g.get("category")), r["question"], str(ref), r["response"]
            )
            a, b = [Counter(re.findall(r"\w+", s.casefold())) for s in [str(ref), r["response"]]]
            f1 = 2 * sum((a & b).values()) / max(1, a.total() + b.total())
            result = gen(prompt, lambda x: dict(raw=x, correct=verdict(x)))
            record.update(**result, f1=f1, status="ok")
        results.append(record)
    return results
