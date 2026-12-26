import argparse
import asyncio
import json
import logging
import os
import re
import sys
from functools import partial
from pathlib import Path

import yaml

from . import common as io
from .common import inventory, load, lock, require, save, sha, span, write
from .source import prepare, replay


def pinned_code(files, name):
    path = Path("locks") / (name + ".json")
    mapping = json.loads(path.read_text()) if path.exists() else {}
    return {k: mapping.get(k, {}).get(v, v) for k, v in files.items()}


def resume_code(stage, out, files, current):
    """Recognize existing manifests only for pinned equivalent code."""
    known = {
        sha(pinned_code(files, name))
        for name in (
            "pre_smc",
            "pre_ratio",
            "pre_kv",
            "pre_333",
            "pre_335",
            "pre_337",
            "pre_340",
            "pre_342",
            "pre_event_kv",
            "pre_em_attention",
        )
    }
    paths = [out]
    if stage == "segment":
        paths = [out / mode for mode in ("S", "SM", "SC", "IIS")]
    elif stage == "prepare":
        paths = [out / "source"]
    for path in paths:
        if (path / "_SUCCESS").exists():
            saved = load(path)["config"].get("code")
            return saved if saved in known else current
    return current


def run(a, cfg, out, *, summary_generator=None, extraction_generator=None):
    stage = a.stage
    if stage == "audit":
        from .audit import audit

        return audit(cfg, out)
    if stage in ("report", "demo"):
        from .report import report

        return report(a.runs, out, a.facts)
    repo = cfg["repos"]
    if stage not in ("prepare", "segment", "replay"):
        sys.path.insert(0, str(Path(repo["lico"]).resolve()))
    logging.disable(logging.CRITICAL)
    components = {
        "prepare": ["source"],
        "segment": ["segment", "models"],
        "replay": ["source"],
        "chunk": ["memory", "source"],
        "build": ["memory"],
        "extract": ["memory", "models"],
        "summarize": ["memory", "source", "models"],
        "query": ["qa", "models", "native_candidates"],
        "judge": ["qa", "models"],
    }
    if stage == "segment" and (
        "event_kv" in cfg["segment"]
        or any("event_kv" in p.get("segment", {}) for p in cfg["profiles"].values())
    ):
        components[stage].append("event_kv")
        if any(
            options.get("event_kv", {}).get("policy") == "em_llm"
            for options in [
                cfg["segment"],
                *(p.get("segment", {}) for p in cfg["profiles"].values()),
            ]
        ):
            components[stage].append("em_attention")
    if "models" in components[stage]:
        components[stage].append("devices")
    files = {
        name: io.filehash(Path("lico_events") / (name + ".py"))
        for name in components[stage] + ["__main__", "common"]
    }
    if stage != "segment" or "IIS" not in (a.modes or cfg["segment"]["modes"]):
        files = pinned_code(files, "pre_iis")
    # Chunk retries and the shared model instance only change extraction.
    if stage != "extract":
        files = pinned_code(files, "pre_extraction_retry")
    # The corrected example and native parser affect only the summary stage.
    if stage != "summarize":
        files = pinned_code(files, "pre_summary_parser")
    # Sharing facts changes only extraction and graph construction. Keep existing
    # segmentations, event mappings, summaries and original chunk IDs reusable.
    if stage not in ("extract", "build"):
        files = pinned_code(files, "pre_shared_facts")
    if stage in ("prepare", "segment", "replay"):
        files = pinned_code(files, "pre_parallel_memory")
    if stage == "segment":
        # Only Generator changed in models.py. Segmentation uses local() and profile().
        files = pinned_code(files, "pre_downstream_generation")
    if stage != "replay" or not a.whole_messages:
        files = pinned_code(files, "pre_whole_messages")
    # Preserve legacy fingerprints only for the pinned, unchanged routing behavior.
    if stage != "segment" or not any(
        "use_contiguity_buffer" in options.get("event_kv", {})
        for options in [cfg["segment"], *(p.get("segment", {}) for p in cfg["profiles"].values())]
    ):
        files = pinned_code(files, "pre_contiguity")
    code = sha(files)
    if (
        a.resume
        and stage != "extract"
        and (
            stage != "segment"
            or not {"SMC", "SMC_RATIO"}.intersection(a.modes or cfg["segment"]["modes"])
        )
    ):
        code = resume_code(stage, out, files, code)
    meta = dict(code=code)
    if stage not in ("replay", "prepare"):
        root = repo["em" if stage == "segment" else "lico"]
        meta["upstream"] = sha(inventory(Path(root), {".py", ".yaml"}))
    if stage == "prepare":
        path = Path(cfg["dataset"]["root"])
        with span("read") as info:
            raw = path.read_bytes()
            info["bytes_read"] = len(raw)
            row = json.loads(raw)[int(a.conversation[1:])]
        src, questions, gold = prepare(row, a.conversation)
        # Older segment manifests reference a source that also stored fixed
        # pairs. Reuse its ID only after checking every original message/date.
        if a.resume and (out / "source" / "_SUCCESS").exists():
            old = load(out / "source", "source")
            if "chunks" in old["data"]:

                def inputs_for_segmentation(data):
                    return (
                        data["cid"],
                        [
                            (s["sid"], s["time"], [t["raw"] for t in s["turns"]])
                            for s in data["sessions"]
                        ],
                    )

                require(
                    inputs_for_segmentation(old["data"]) == inputs_for_segmentation(src),
                    "different source messages",
                )
                src, meta = old["data"], old["config"]
        sid = save(out / "source", "source", src, {}, meta, a.resume)
        qid = save(out / "questions", "questions", questions, dict(source=sid), meta, a.resume)
        save(
            out / "gold",
            "gold",
            gold,
            dict(questions=qid),
            dict(meta, dataset_sha256=io.hashlib.sha256(raw).hexdigest()),
            a.resume,
        )
        return
    needs = dict(
        segment="source",
        replay="source",
        chunk="source events",
        extract="chunks",
        summarize="source events",
        build="source events chunks facts summaries",
        query="graph questions",
        judge="answers gold",
    )
    inputs = {}
    for name in needs[stage].split():
        p = getattr(a, name)
        if name == "source" and not p:
            p = Path(cfg["output"]) / a.conversation / "source"
        require(p, "missing --" + name)
        with span("read_" + name):
            inputs[name] = load(p, name)
    if stage == "replay":
        require(
            bool(a.segments) != (a.mode == "original"),
            "choose --segments or --mode original",
        )
        if a.segments:
            inputs["segments"] = load(a.segments, "segments")
    parents = {k: v["id"] for k, v in inputs.items()}
    data = {k: v["data"] for k, v in inputs.items()}
    for kind, m in inputs.items():
        for k, v in m["parents"].items():
            # A refined segmentation points to its raw predecessor, not itself.
            if stage == "replay" and kind == k == "segments":
                require(
                    m["config"]["segment"].get("message_postprocess"), "unexpected segments parent"
                )
                continue
            if k in parents:
                require(parents[k] == v, "different " + k)
    if stage == "replay":
        with span("materialize", forward_calls=0):
            result = replay(
                inputs["source"], inputs.get("segments"), whole_messages=a.whole_messages
            )
        if a.whole_messages:
            meta["whole_messages"] = True
        if a.resume and (out / "_SUCCESS").exists():
            old = load(out, "events")
            if "memberships" in old["data"]:
                # Legacy fragment references are ignored by the new pipeline.
                projected = dict(old["data"])
                projected.pop("memberships")
                projected["events"] = [
                    {k: v for k, v in e.items() if k != "fragments"} for e in projected["events"]
                ]
                require(old["parents"] == parents and projected == result, "different events")
                return old["id"]
        return save(out, "events", result, parents, meta, a.resume)
    if stage in ("chunk", "summarize"):
        from .memory import chunk_sessions, session_documents

        docs = session_documents(
            data["source"], data["events"], original="segments" not in inputs["events"]["parents"]
        )
        if stage == "chunk":
            return save(
                out, "chunks", chunk_sessions(data["source"], docs), parents, meta, a.resume
            )
    if stage in ("extract", "build"):
        from .memory import extraction_inputs

        corpus, fact_parents = extraction_inputs(inputs["chunks"])
    if stage == "build":
        require(inputs["facts"]["parents"] == fact_parents, "wrong chunk extraction")
        require(
            inputs["summaries"]["parents"].get("events") == parents["events"], "wrong summaries"
        )
    from .models import EXTRACTION_MAX_ATTEMPTS, Generator, local, profile

    roles = {
        "query": ["query", "answer"],
        "judge": ["judge"],
        "extract": ["extraction"],
        "summarize": ["summary"],
        "segment": ["segment"],
    }
    profiles = {}
    for role in roles.get(stage, []):
        name = (
            (a.profile or cfg["segment"]["profile"])
            if role == "segment"
            else (a.profile or cfg["memory"][role])
            if role in ("extraction", "summary")
            else cfg["qa"][role]
        )
        supplied = {"summary": summary_generator, "extraction": extraction_generator}.get(role)
        if supplied is not None:
            require(
                supplied.role == role
                and supplied.cfg is cfg
                and not a.profile
                and not supplied.paid,
                f"wrong local {role} generator",
            )
            profiles[role] = supplied.p
        else:
            profiles[role] = profile(cfg, name)
    meta.update(
        profiles=profiles,
        runtime={
            k: v
            for k, v in cfg["runtime"].items()
            if k not in ("allow_paid_api", "allow_full_run", "max_requests")
        },
    )
    if stage == "segment":
        base = yaml.safe_load((Path(root) / "config/llama31.yaml").read_text())["model"]
        params = {
            k: base[k]
            for k in [
                "n_init",
                "n_local",
                "min_block_size",
                "max_block_size",
                "exc_block_size",
                "surprisal_threshold_gamma",
            ]
        }
        params.update(cfg["segment"])
        params.update(profiles["segment"].get("segment", {}))
        recall = params.get("event_kv", {})
        if isinstance(recall, dict) and recall.get("use_contiguity_buffer"):
            require(recall.get("enabled") is True, "contiguity requires event_kv.enabled")
        if params.get("kv_cache"):
            require(
                not params.get("persist_local_keys") and not params.get("kv_offload"),
                "KV cache is memory-only",
            )
            params.setdefault("attention_sink", True)
            params["kv_offload"] = False
        modes = a.modes or params["modes"]
        require(
            modes and set(modes) <= {"S", "SM", "SC", "IIS", "SMC", "SMC_RATIO"},
            "unknown segmentation mode",
        )
        if "IIS" in modes:
            params["mode_overrides"] = dict(
                params.get("mode_overrides", {}),
                IIS={"similarity_refinement": True, "similarity_metric": "intra_inter_sim"},
            )
        sessions = out / "sessions"
        joint_modes = [m for m in ("SMC", "SMC_RATIO") if m in modes]
        if joint_modes:
            from .smc import options, ratio_options

            if params.get("update_unit") in ("message", "round"):
                params["exc_block_size"] = None
            params["modes"] = modes
            overrides = params["mode_overrides"] = dict(params.get("mode_overrides", {}))
            for method in joint_modes:
                name = method.lower()
                params[name] = (options if method == "SMC" else ratio_options)(params)
                overrides[method] = {
                    "similarity_refinement": True,
                    "similarity_metric": name,
                    **params[name],
                }
            meta["smc_code"] = io.filehash(Path("lico_events/smc.py"))
            if "SMC_RATIO" in modes:
                settings = {m.lower(): params[m.lower()] for m in joint_modes}
                sessions = out / "smc_ratio_sessions" / sha([modes, settings])
            else:
                settings = params["smc"]
                sessions = out / "smc_sessions" / sha([modes, settings])
                snapshot = sessions / "config.json"
                if a.resume and snapshot.is_file():
                    saved = json.loads(snapshot.read_bytes())
                    pinned = pinned_code({**files, "smc": meta["smc_code"]}, "pre_ratio")
                    old_smc = pinned.pop("smc")
                    if saved.get("code") == sha(pinned) and saved.get("smc_code") == old_smc:
                        meta.update(code=sha(pinned), smc_code=old_smc)
            for method in joint_modes:
                if (out / method / "_SUCCESS").exists():
                    previous = load(out / method, "segments")
                    require(
                        a.resume
                        and previous["parents"] == parents
                        and previous["config"]["segment"] == params,
                        f"existing or incompatible {method} run, select another --out",
                    )

        require(
            params["layer_policy"] in ("native_abs20", "relative_20_of_32")
            and params["reset_per_original_session"]
            and params["total_session_token_cap"] is None,
            "unsupported settings",
        )
        meta.update(segment=params, modes=modes, devices=os.getenv("CUDA_VISIBLE_DEVICES"))
        from .segment import segment

        if joint_modes:
            with lock(sessions):
                snapshot = sessions / "config.json"
                if snapshot.exists():
                    saved = json.loads(snapshot.read_bytes())
                    if (
                        a.resume
                        and not params.get("kv_cache")
                        and saved.get("code") == sha(pinned_code(files, "pre_kv"))
                    ):
                        meta["code"] = saved["code"]
                    if (
                        a.resume
                        and "tie_break" not in params
                        and params.get("first_event_min_tokens", 0) >= params["min_block_size"]
                        and saved.get("code") == sha(pinned_code(files, "pre_333"))
                    ):
                        meta["code"] = saved["code"]
                    if (
                        a.resume
                        and params.get("first_event_min_tokens", 0) > 0
                        and saved.get("code") == sha(pinned_code(files, "pre_335"))
                    ):
                        meta["code"] = saved["code"]
                    if (
                        a.resume
                        and "search_radius_right" not in params
                        and saved.get("code") == sha(pinned_code(files, "pre_337"))
                    ):
                        meta["code"] = saved["code"]
                    if (
                        a.resume
                        and "event_finalization" not in params
                        and saved.get("code") == sha(pinned_code(files, "pre_340"))
                    ):
                        meta["code"] = saved["code"]
                    if (
                        a.resume
                        and "buffer_max_tokens" not in params
                        and saved.get("code") == sha(pinned_code(files, "pre_342"))
                    ):
                        meta["code"] = saved["code"]
                    if (
                        a.resume
                        and "event_kv" not in params
                        and saved.get("code") == sha(pinned_code(files, "pre_event_kv"))
                    ):
                        meta["code"] = saved["code"]
                    if (
                        a.resume
                        and "em_attention" not in files
                        and saved.get("code") == sha(pinned_code(files, "pre_em_attention"))
                    ):
                        meta["code"] = saved["code"]
                    require(saved == meta, "stale SMC configuration")
                else:
                    write(snapshot, meta)
        model = None
        rows = []
        continuous = params.get("context_scope", "session") != "session"
        context = {} if continuous else None
        # Partial resume must rebuild earlier KV in order, never persist tensors.
        inputs = data["source"]["sessions"]
        rebuild = continuous and not all(
            (sessions / s["sid"] / "row.json").exists() for s in inputs
        )
        for s in inputs:
            entry = sessions / s["sid"]
            with lock(entry):
                path = entry / "row.json"
                key = sha([meta, parents, s["sid"]])
                if path.exists():
                    saved = json.loads(path.read_bytes())
                    require(
                        a.resume and saved["key"] == key and saved["checksum"] == sha(saved["row"]),
                        "stale session cache",
                    )
                    row = saved["row"]
                    if rebuild:
                        if model is None:
                            model, tok = local(profiles["segment"], cfg["runtime"])
                        with span("rebuild_context", sid=s["sid"]):
                            restored = segment(s, model, tok, params, modes, root, context=context)
                            require(sha(restored) == saved["checksum"], "context replay mismatch")
                    if joint_modes:
                        with span("session", sid=s["sid"], cache_hit=True, **settings):
                            pass
                else:
                    if model is None:
                        model, tok = local(profiles["segment"], cfg["runtime"])
                    with span("session", sid=s["sid"]):
                        row = segment(
                            s,
                            model,
                            tok,
                            params,
                            modes,
                            root,
                            **({"context": context} if continuous else {}),
                        )
                    write(path, dict(key=key, checksum=sha(row), row=row))
                rows.append(row)
        for m in modes:
            save(
                out / m,
                "segments",
                [r[m] for r in rows],
                parents,
                dict(meta, mode=m),
                a.resume,
            )
        return
    from . import memory, qa

    if stage in ("build", "query"):
        conf = memory.native_config(cfg)
        model = Path(conf.embedding.model)
        require(model.is_dir(), f"missing local BGE {model}")
        meta["embedding"] = sha(inventory(model))
        if stage == "query":
            ranking = cfg["memory"].get("ranking", "weighted")
            if ranking == "upstream_with_valid_provenance":
                ranking = "weighted"
            require(ranking in ("weighted", "paper"), "unknown memory.ranking")
            meta.update(ranking=ranking, rerank_k=conf.retriever.rerank_k)
            graph = inputs["graph"]
            require(
                graph["parents"]["source"] == inputs["questions"]["parents"]["source"],
                "wrong questions",
            )
            require(graph["config"]["embedding"] == meta["embedding"], "wrong BGE revision")
    if stage in ("extract", "summarize"):
        meta["concurrency"] = {
            k: cfg["memory"].get(k)
            for k in ("enable_concurrent", "max_concurrent", "local_batch_size")
        }
    if stage == "extract":
        meta["max_attempts"] = EXTRACTION_MAX_ATTEMPTS
        # save() takes its own short publication lock. Serialize the full
        # check/generate/publish cycle separately, even across processes.
        with lock(out / ".extraction"):
            if (out / "_SUCCESS").exists():
                existing = load(out, "facts")
                require(
                    existing["parents"] == fact_parents, "different original chunks: " + str(out)
                )
                require(
                    existing["config"] == meta, "different extraction configuration: " + str(out)
                )
                memory.validate_facts(corpus["chunks"], existing["data"])
                print("cache hit", out)
                return existing["id"]
            scope = sha(fact_parents)
            if extraction_generator is None:
                gen = Generator(
                    profiles["extraction"], dict(cfg, scope=scope), a.allow_paid, "extraction"
                )
                generate = gen
            else:
                gen = extraction_generator
                generate = partial(gen, scope=scope)
            result = memory.extract(corpus, generate, gen.workers)
            memory.validate_facts(corpus["chunks"], result)
            failed = [
                dict(
                    chunk=r["chunk"],
                    session_id=r["session_id"],
                    dia_ids=c["dia_ids"],
                    **r["extraction_error"],
                )
                for c, r in zip(corpus["chunks"], result)
                if "extraction_error" in r
            ]
            write(out / "failed_chunks.json", failed)
            return save(out, "facts", result, fact_parents, meta)
    if stage == "judge":
        require(
            inputs["answers"]["parents"]["questions"] == inputs["gold"]["parents"]["questions"],
            "wrong gold",
        )
        meta.update(qa=cfg["qa"], adversarial_reference=qa.ADVERSARIAL_REFERENCE)
    kind = dict(
        summarize="summaries",
        build="graph",
        query="answers",
        judge="judges",
    )[stage]
    if (out / "_SUCCESS").exists():
        old = load(out, kind)
        require(
            a.resume and old["parents"] == parents and old["config"] == meta,
            "existing or stale output",
        )
        print("cache hit", out)
        return
    if stage in ("build", "query"):
        from base.embeddings import EmbeddingManager

        embed = EmbeddingManager(conf.embedding)
        require(
            embed.client is not None and hasattr(embed.client, "encode"),
            "BGE unavailable",
        )
    gen = {
        k: summary_generator
        if k == "summary" and summary_generator is not None
        else Generator(p, cfg, a.allow_paid, k)
        for k, p in profiles.items()
    }
    if stage == "summarize":
        stats = {}
        result = memory.summarize(docs, gen["summary"], gen["summary"].workers, stats=stats)
        write(out / "summary_stats.json", stats)
    elif stage == "build":
        result = asyncio.run(
            memory.build(
                data["chunks"],
                data["facts"],
                data["summaries"],
                conf,
                embed,
            )
        )
    elif stage == "query":
        result = asyncio.run(
            qa.query(
                data["graph"],
                data["questions"],
                conf,
                embed,
                gen["query"],
                gen["answer"],
                ranking=ranking,
            )
        )
    else:
        result = qa.judge(data["answers"], data["gold"], gen["judge"])
    save(out, kind, result, parents, meta, a.resume)


def main():
    os.umask(0o077)
    sys.dont_write_bytecode = True
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "audit",
            "prepare",
            "segment",
            "replay",
            "chunk",
            "extract",
            "summarize",
            "build",
            "query",
            "judge",
            "report",
            "demo",
        ],
    )
    parser.add_argument("--config", default="configs/server.yaml")
    parser.add_argument("--conversation", default="c0")
    for k in [
        "profile",
        "source",
        "segments",
        "events",
        "chunks",
        "facts",
        "summaries",
        "graph",
        "questions",
        "answers",
        "gold",
        "out",
    ]:
        parser.add_argument("--" + k)
    parser.add_argument("--mode", choices=["original"])
    parser.add_argument(
        "--whole-messages",
        action="store_true",
        help="replay: include an internally split message in both events",
    )
    parser.add_argument("--modes", nargs="+", choices=["S", "SM", "SC", "IIS", "SMC", "SMC_RATIO"])
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--runs", nargs="+")
    for k in ["resume", "dry-run", "offline", "allow-paid"]:
        parser.add_argument("--" + k, action="store_true")
    a = parser.parse_args()
    if a.whole_messages and a.stage != "replay":
        parser.error("--whole-messages requires replay")
    require(re.fullmatch(r"c\d+", a.conversation), "expected c0, c1, ...")
    cfg = yaml.safe_load(Path(a.config).read_text())
    require(cfg["schema_version"] == 1, "schema")
    if a.alpha is not None or a.epsilon is not None:
        modes = a.modes or cfg["segment"]["modes"]
        require(
            a.stage == "segment" and {"SMC", "SMC_RATIO"}.intersection(modes),
            "--alpha/--epsilon require a joint mode",
        )
        if a.alpha is not None:
            require("SMC" in modes, "--alpha requires weighted SMC")
            cfg["segment"].setdefault("smc", {})["alpha"] = a.alpha
        if a.epsilon is not None:
            for method in {"SMC", "SMC_RATIO"}.intersection(modes):
                cfg["segment"].setdefault(method.lower(), {})["epsilon"] = a.epsilon
    root = Path(cfg["output"]) / a.conversation
    if a.stage == "extract" and not a.out:
        a.out = root / "facts"
    if a.stage == "build" and not a.facts:
        a.facts = root / "facts"
    out = (
        Path(a.out)
        if a.out
        else Path("docs")
        if a.stage == "audit"
        else root
        if a.stage == "prepare"
        else root / ("replay_messages" if a.whole_messages else a.stage)
    )
    if a.stage == "segment" and not a.out:
        out = out / (a.profile or cfg["segment"]["profile"])
    if a.dry_run:
        print(
            a.stage,
            a.conversation,
            out,
            "local paths",
            cfg["models"],
            cfg["dataset"]["root"],
        )
        return
    if a.offline:
        require(not a.allow_paid, "offline forbids API")
    out.mkdir(parents=True, exist_ok=True)
    io.trace = out / "trace.jsonl"
    with span(a.stage, conversation_id=a.conversation):
        run(a, cfg, out)


if __name__ == "__main__":
    main()
