"""Read one saved segmentation group and write a new browser-visible group."""

import argparse
import json
import re
from functools import partial
from pathlib import Path

import yaml

from lico_events import common as io
from lico_events.message_postprocess import (
    SYSTEM,
    TOPIC_SYSTEM,
    TRANSITION_PROMPTS,
    V5_METHODS,
    V6_EDGE_SYSTEM,
    V6_METHODS,
    V6_SAMPLES,
    V6_SEED,
    V6_SYSTEM,
    V6_TEMPERATURE,
    BinaryJudge,
    V5ComparisonJudge,
    V5Judge,
    V6Judge,
    check_sampling,
    check_window,
    plan,
    prompt,
    transform,
    transitions,
    v5_candidates,
    v5_prompt,
    v5_rounds,
    v6_prompt,
)
from lico_events.source import replay
from scripts.view_segments import MODELS


def destination(root, version, name):
    relative = Path(version)
    io.require(
        not relative.is_absolute() and relative.parts and ".." not in relative.parts,
        "use a relative version/group path",
    )
    top, *group = relative.parts
    io.require(
        re.fullmatch(r"v[\w.-]+", top) and re.fullmatch(r"[\w-]+(?:\.[\w-]+)*", name),
        "invalid version or output name",
    )
    base = root / top
    original = base.joinpath(*group)
    io.require(
        original.is_dir() and original.resolve().is_relative_to(base.resolve()),
        "missing input group or escaped version",
    )
    io.require(
        not any(part.startswith("post-") for part in group),
        "use original segments, not postprocessed output",
    )
    return original, base.joinpath("post-" + name, *group)


def group_name(method, window_size):
    check_window(window_size)
    base = "messages" if method == "v1" else f"messages-{method}"
    return f"{base}-w{window_size}" if window_size else base


def post_config(
    segments,
    *,
    method="v1",
    window_size=0,
    temperature=V6_TEMPERATURE,
    seed=V6_SEED,
    sample_source=None,
):
    old = segments["config"]
    settings = {
        "method": "whole_message_yes_no_v1",
        "system_prompt": SYSTEM,
        "decision": "yes if logit(yes) > logit(no), else no",
        "input": "ordered JSON speaker/text pairs",
        "original_mode": old["mode"],
        "window_size": window_size,
        "window_enabled": bool(window_size),
        "transition_side_limit": window_size or None,
        "coherence_context_limit": window_size or None,
        "pivot_counts_toward_limit": False,
        "source_code": io.filehash(
            Path(__file__).resolve().parents[1] / "lico_events/message_postprocess.py"
        ),
    }
    if method in TRANSITION_PROMPTS:
        settings.update(
            method=f"topic_transition_{method}",
            system_prompt=TOPIC_SYSTEM,
            transition_prompt=TRANSITION_PROMPTS[method],
            input="JSON A/B/C for transitions, ordered speaker/text pairs for coherence",
            overlap="event_ranges; first original interior marker per shared turn",
        )
    if method in V5_METHODS:
        instruction, options, edge_options = V5_METHODS[method]
        del settings["transition_side_limit"], settings["coherence_context_limit"]
        settings.update(
            method=f"topic_choice_{method}",
            system_prompt=instruction,
            options=options,
            edge_options=edge_options,
            decision="highest allowed digit logit, first listed on ties",
            conflict_policy="split only if all votes split",
            input="JSON A/B/C, one complete B, one call per candidate",
            context_side_limit=window_size or None,
            overlap="option 2 only for original interior cuts, retain first marker",
        )
        if v5_rounds(method) == 2:
            settings.update(
                rounds=2,
                option_order="forward, reversed; displayed labels stay fixed",
                decision="map labels to meanings, most votes, then highest summed logit among tied meanings, then first canonical option",
                input="JSON A/B/C, one complete B, two independent prompts per candidate",
                logits="ballots store displayed logits; decision stores summed semantic logits and first prompt hash",
                inference="independent right-padded causal sequences, max 15 per batch",
            )
    if method in V6_METHODS:
        del settings["transition_side_limit"], settings["coherence_context_limit"]
        settings.update(
            method=f"continuity_{method}",
            system_prompt=V6_SYSTEM,
            edge_prompt=V6_EDGE_SYSTEM,
            input="JSON A/B/C, one complete B",
            context_side_limit=window_size or None,
            scores=[0, 5, 10],
            samples=V6_SAMPLES,
            temperature=temperature,
            seed=seed,
            sampling="independent draws with replacement from restricted softmax; seed by session text hash, sid and pivot",
            decision="nearest to arithmetic mean; 10 joins, 5 shares B, 0 assigns B by zero-sample majority, then conditional probability, then A",
            edge_decision="three same-topic yes/no samples; majority yes joins, otherwise split",
            answers={"1": "ABC", "2": "AB and BC", "3": "AB|C", "4": "A|BC"},
            overlap="first original interior marker, else first interior token start for newly shared B",
            conflict_policy="split only if all votes split",
        )
        if method == "v6-greedy":
            settings.update(
                samples=1,
                temperature=None,
                seed=None,
                sampling="none (greedy argmax on raw logits)",
                decision="highest score logit, conditional A/C argmax only at zero",
                edge_decision="highest yes/no logit, yes joins",
                tie_order=[["10", "5", "0"], ["A", "C"], ["yes", "no"]],
            )
        if method == "v6.1":
            settings.update(
                pair_rule="total = sum(scores) + 5 * min(count_0A, count_0C); keep all side votes",
                decision="nearest to adjusted total / 3; 10 joins, 5 shares B, 0 uses original A/C majority",
                sample_source=sample_source,
            )
    return dict(old, segment=dict(old["segment"], message_postprocess=settings))


def publish(output, source, segments, result, **kwargs):
    cfg = post_config(segments, **kwargs)
    src = output.parents[2] / "source"
    src_id = io.save(
        src, "source", source["data"], source["parents"], source["config"], resume=True
    )
    io.require(src_id == source["id"], "changed source")
    io.save(output, "segments", result, {"source": src_id, "segments": segments["id"]}, cfg)


def run(args, factory=None):
    method = getattr(args, "method", "v1")
    reuse = getattr(args, "reuse_v6", False)
    io.require(not reuse or method == "v6.1", "--reuse-v6 requires --method v6.1")
    temperature = getattr(args, "v6_temperature", V6_TEMPERATURE)
    seed = getattr(args, "v6_seed", V6_SEED)
    if method == "v6-greedy":
        io.require(
            not hasattr(args, "v6_temperature") and not hasattr(args, "v6_seed"),
            "v6-greedy does not use temperature or seed",
        )
        temperature = seed = None
    elif method in V6_METHODS:
        check_sampling(temperature, seed)
    if factory is None:
        factory = BinaryJudge
        if method in V6_METHODS:
            factory = partial(V6Judge, temperature=temperature, seed=seed)
        if method in V5_METHODS:
            factory = V5ComparisonJudge if method == "v5-5way" else V5Judge
    window_size = getattr(args, "window_size", 0)
    check_window(window_size)
    name = args.name or group_name(method, window_size)
    original, dest = destination(args.root, args.version, name)
    profile = MODELS[args.model]
    suffix = Path("segment") / profile / args.mode
    cids = [f"c{i}" for i in range(10)] if args.conversation == "all" else [args.conversation]
    jobs = []
    for cid in cids:
        io.require(re.fullmatch(r"c\d+", cid), "invalid conversation")
        base = original / cid
        path = base / suffix
        io.require((path / "_SUCCESS").is_file(), f"missing input {path}")
        output = dest / cid / suffix
        if not args.preview:
            if not getattr(args, "resume", False):
                io.require(not output.exists(), f"output exists: {output}. Choose another --name")
            current = output
            while current != args.root:
                io.require(not current.is_symlink(), f"refusing symlink in output: {current}")
                current = current.parent
            io.require(not (dest / cid / "source").is_symlink(), "refusing linked source")
        jobs.append((base, path, output))
    judge = None
    remaining = args.preview
    for base, path, output in jobs:
        source = io.load(base / "source", "source")
        segments = io.load(path, "segments")
        cfg = segments["config"]
        io.require(
            cfg["mode"] == args.mode and not cfg["segment"].get("message_postprocess"),
            "expected original segments for selected mode",
        )
        if args.preview:
            replay(source, segments)
            for session, row in zip(source["data"]["sessions"], segments["data"], strict=True):
                ranges, _, windows = plan(session, row["bounds"], window_size=window_size)
                previews = []
                if method in V6_METHODS:
                    for a, pivot, b, choices in v5_candidates(ranges, window_size=window_size):
                        kind = "same_topic" if len(choices) == 2 else "continuity"
                        previews.append((a, b, kind, v6_prompt(session, a, pivot, b)))
                elif method in V5_METHODS:
                    for a, pivot, b, choices in v5_candidates(
                        ranges, method=method, window_size=window_size
                    ):
                        for index in range(v5_rounds(method)):
                            messages = v5_prompt(
                                session, a, pivot, b, choices, method=method, reverse=bool(index)
                            )
                            kind = (
                                "topic_choice"
                                if v5_rounds(method) == 1
                                else "topic_choice_reverse"
                                if index
                                else "topic_choice_forward"
                            )
                            previews.append((a, b, kind, messages))
                elif method in TRANSITION_PROMPTS:
                    for a, pivot, b in transitions(ranges, window_size=window_size):
                        previews.append(
                            (
                                a,
                                b,
                                "transition",
                                prompt(
                                    session, a, b, pivot=pivot, system=TRANSITION_PROMPTS[method]
                                ),
                            )
                        )
                if method not in V5_METHODS and method not in V6_METHODS:
                    for a, b in dict.fromkeys(windows.values()):
                        system = TOPIC_SYSTEM if method in TRANSITION_PROMPTS else SYSTEM
                        previews.append(
                            (a, b, "coherence_candidate", prompt(session, a, b, system=system))
                        )
                for a, b, kind, messages in previews:
                    print(
                        json.dumps(
                            {
                                "conversation": base.name,
                                "session": session["sid"],
                                "turns": [a, b],
                                "kind": kind,
                                "messages": messages,
                            },
                            ensure_ascii=False,
                        )
                    )
                    remaining -= 1
                    if not remaining:
                        return
            continue
        previous = None
        if reuse:
            _, prior = destination(args.root, args.version, group_name("v6", window_size))
            previous = io.load(prior / base.name / suffix, "segments")
            saved_settings = previous["config"]["segment"]["message_postprocess"]
            io.require(
                saved_settings["seed"] == seed and saved_settings["temperature"] == temperature,
                "reuse requires matching V6 seed and temperature",
            )
        if getattr(args, "resume", False) and output.exists():
            saved = io.load(output, "segments")
            expected = post_config(
                segments,
                method=method,
                window_size=window_size,
                temperature=temperature,
                seed=seed,
                sample_source=previous["id"] if reuse else None,
            )
            io.require(
                saved["parents"] == {"source": source["id"], "segments": segments["id"]}
                and saved["config"] == expected,
                f"stale postprocessing output: {output}",
            )
            replay(source, saved)
            print(f"cache hit {output}")
            continue
        if not reuse:
            if judge is None:
                judge = factory(cfg)
                identity = cfg["profiles"]["segment"]
            io.require(identity == cfg["profiles"]["segment"], "inconsistent segmenter profiles")
        result = transform(
            source, segments, judge, method=method, window_size=window_size, reuse_v6=previous
        )
        publish(
            output,
            source,
            segments,
            result,
            method=method,
            window_size=window_size,
            temperature=temperature,
            seed=seed,
            sample_source=previous["id"] if reuse else None,
        )
        calls = sum(
            len(pp["decisions"]) * (V6_SAMPLES if method in ("v6", "v6.1") else v5_rounds(method))
            + len(pp.get("transitions", []))
            for pp in (r["message_postprocess"] for r in result)
        )
        units = "saved samples" if reuse else "decisions"
        print(f"{base.name}  {calls} {units}  {sum(len(r['bounds']) - 1 for r in result)} events")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    methods = ("v1", *TRANSITION_PROMPTS, *V5_METHODS, *V6_METHODS)
    parser.add_argument("--config", type=Path, default=Path("configs/server.yaml"))
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--version", help="Input group relative to --root, defaults to config output"
    )
    parser.add_argument(
        "--model", choices=MODELS, help="Defaults to the configured segment profile"
    )
    parser.add_argument("--mode", choices=("S", "SM", "SC", "SMC", "SMC_RATIO"), default="SM")
    parser.add_argument("--conversation", default="c0", help="c0 through c9, or all for LoCoMo10")
    parser.add_argument(
        "--method",
        choices=methods,
        help="v3-ablated removes the personal-experience sentence, v4 uses three general criteria, v5 selects one of four groupings, v5.1 asks where the event boundary falls, v5.1.1 through v5.1.3 use forward and reversed option orders, v5.1.3 compares semantic or topic relationships, v5-5way adds an independent B for comparison, v6 samples topic continuity three times, v6-greedy uses a single argmax without temperature, v6.1 adds five points for each 0A/0C pair",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        nargs="?",
        const=2,
        help="0 disables limits. Default: 2 per side for v6-greedy, full window for other methods.",
    )
    parser.add_argument(
        "--v6-temperature",
        type=float,
        default=argparse.SUPPRESS,
        help="V6 restricted sampling temperature, default 1.0",
    )
    parser.add_argument(
        "--v6-seed", type=int, default=argparse.SUPPRESS, help="V6 sampling seed, default 42"
    )
    parser.add_argument(
        "--reuse-v6",
        action="store_true",
        help="rescore matching V6 samples with v6.1 without model inference",
    )
    parser.add_argument("--resume", action="store_true", help="reuse verified matching results")
    parser.add_argument("--name", help="write under post-NAME in the same version")
    parser.add_argument(
        "--preview",
        type=int,
        default=None,
        help="print first N prompts without inference or writes",
    )
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    if args.version is None:
        output = Path(cfg["output"])
        if output.is_relative_to(args.root):
            args.version = str(output.relative_to(args.root))
        elif output.is_relative_to("artifacts"):
            args.version = str(output.relative_to("artifacts"))
        else:
            parser.error("config output outside --root, specify --version")
    if args.model is None:
        profile = cfg["segment"]["profile"]
        args.model = next((key for key, value in MODELS.items() if value == profile), None)
        if args.model is None:
            parser.error(f"unsupported profile {profile}, specify --model")
    defaults = cfg.get("postprocess", {})
    configured = defaults.get("method", "v1")
    if args.method is None:
        args.method = configured
    if args.method not in methods:
        parser.error("unknown postprocess.method")
    if args.window_size is None:
        # Explicit alternative methods keep their original full-window behavior.
        args.window_size = defaults.get("window_size", 0) if args.method == configured else 0
    if type(args.window_size) is not int or args.window_size < 0:
        parser.error("--window-size must be a nonnegative integer")
    if args.preview is not None and args.preview < 1:
        parser.error("--preview must be positive")
    return args


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
