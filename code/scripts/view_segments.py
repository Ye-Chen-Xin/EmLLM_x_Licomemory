"""Offline event viewer. Run from code/ with python -m scripts.view_segments."""

import argparse
from pathlib import Path

from lico_events.common import load
from lico_events.source import replay

MODELS = {
    "llama3-8b": "llama3_8b_inst",
    "llama31-8b": "llama31_8b_inst",
    "7b": "q25_7b_inst",
    "1.5b": "q25_15b_inst",
    "0.5b": "q25_05b_inst",
}


def main():
    parser = argparse.ArgumentParser(description="查看 LoCoMo 分割文本和切点")
    parser.add_argument("--version")
    parser.add_argument("--model", type=str.lower, choices=MODELS, default="llama3-8b")
    parser.add_argument(
        "--mode", type=str.upper, choices=["S", "SM", "SC", "IIS", "SMC", "SMC_RATIO"], default="SM"
    )
    parser.add_argument(
        "--baseline-model", type=str.lower, choices=MODELS, help="对照组模型，默认与 --model 相同"
    )
    parser.add_argument("--conversation", default="c0")
    parser.add_argument("--session", type=str.upper)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=30, help="0 表示全部")
    parser.add_argument("--inline", action="store_true", help="在原文中插入切点标记")
    parser.add_argument("--compare", action="store_true", help="按同一字符坐标显示两个版本的边界")
    parser.add_argument("--baseline", default="v-default", help="对比时的基准版本")
    parser.add_argument(
        "--baseline-mode",
        type=str.upper,
        choices=["S", "SM", "SC", "IIS", "SMC", "SMC_RATIO"],
        help="对照组分割方法，默认与 --mode 相同",
    )
    args = parser.parse_args()
    if args.version is None:
        args.version = "v-default/post-messages-v6-greedy-w2" if args.compare else "v-default"
    if min(args.start, args.limit) < 0:
        parser.error("start 和 limit 必须非负")
    versions = [args.baseline, args.version] if args.compare else [args.version]
    views = {}
    source_id = None
    for index, version in enumerate(versions):
        mode = (
            args.baseline_mode if args.compare and index == 0 and args.baseline_mode else args.mode
        )
        root = Path("artifacts") / version / args.conversation
        model = (
            args.baseline_model
            if args.compare and index == 0 and args.baseline_model
            else args.model
        )
        path = root / "segment" / MODELS[model] / mode
        if not (path / "_SUCCESS").exists():
            parser.error(f"{path} 尚未生成完整结果，请检查运行进度或参数")
        source = load(root / "source", "source")
        if source_id and source_id != source["id"]:
            parser.error("两个版本的原文不一致")
        source_id = source["id"]
        manifest = load(path, "segments")
        events = replay(source, manifest)["events"]
        views[index] = {r["sid"]: r for r in manifest["data"]}
        cfg = manifest["config"]["segment"]
        recall = cfg.get("event_kv", {})
        left = cfg.get("search_radius", 16)
        right = cfg.get("search_radius_right", left)
        interval = f"±{left}" if right == left else f"[-{left},{right}]"
        print(
            f"{version} {model} {mode} {args.conversation} | 共 {len(events)} 个事件 | "
            f"gamma={cfg['surprisal_threshold_gamma']} min={cfg['min_block_size']} "
            f"角色输入={'开启' if cfg.get('include_role', True) else '关闭'} "
            f"首段保护={cfg.get('first_event_min_tokens', 0)} 执行块={cfg.get('update_unit') or cfg['exc_block_size']}"
            + (
                f" alpha={cfg['smc']['alpha']} epsilon={cfg['smc']['epsilon']}"
                if mode == "SMC"
                else f" M_norm/(C_norm+epsilon) epsilon={cfg['smc_ratio']['epsilon']}"
                if mode == "SMC_RATIO"
                else ""
            )
            + (
                f" 检索={recall.get('policy', 'first_token')} n_mem={recall.get('n_mem')}"
                if recall.get("enabled")
                else ""
            )
            + (
                f" 短段累积 max={cfg['max_block_size']}"
                if cfg.get("event_finalization") == "em_llm"
                else ""
            )
            + (
                f" 跨块Buffer上限={cfg['buffer_max_tokens']}"
                if cfg.get("buffer_max_tokens")
                and cfg.get("buffer", True)
                and mode != "S"
                and cfg.get("update_unit") in ("message", "round")
                else ""
            )
            + (
                " 搜索=EM-LLM原生向左"
                if cfg.get("search_policy") == "native" and mode != "S"
                else ""
            )
            + (
                f" 搜索={interval} 精度={cfg.get('graph_precision', 'A')}"
                f" 并列={cfg.get('tie_break', 'nearest')}"
                if cfg.get("search_policy") == "bidirectional" and mode != "S"
                else ""
            )
        )
    if args.session and args.session not in views[0]:
        parser.error("未知 Session，可选 " + ", ".join(views[0]))
    if args.inline or args.compare:
        if args.compare:
            print("【1】仅旧版  【2】仅新版  【1+2】两个版本都有")
        for s in source["data"]["sessions"]:
            sid = s["sid"]
            if args.session and sid != args.session:
                continue
            print(f"\n===== {sid}  {s['time']} =====")
            cuts = {}
            for i, rows in enumerate(views.values(), 1):
                for pos in rows[sid]["bounds"][1:-1]:
                    cuts.setdefault(pos, []).append(str(i))
            last = 0
            for pos in sorted(cuts):
                mark = "【" + "+".join(cuts[pos]) + "】" if args.compare else "│"
                print(s["text"][last:pos], end=mark)
                last = pos
            print(s["text"][last:])
        return
    selected = [
        (i, e) for i, e in enumerate(events) if not args.session or e["sid"] == args.session
    ]
    print(f"匹配 {len(selected)} 个事件")
    for i, e in selected[args.start : args.start + args.limit if args.limit else None]:
        print(f"\n========== Event {i} ==========")
        print("原始 Session:", e["sid"], " 时间:", e["time"])
        print("字符区间:", e["span"], " 对话 ID:", e["dia_ids"])
        print("内容:", e["text"])


if __name__ == "__main__":
    main()
