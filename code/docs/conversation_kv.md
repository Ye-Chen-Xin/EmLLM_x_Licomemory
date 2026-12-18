# 同一 Conversation 的连续模型上下文

分割仍然按原始 Session 输出。每个 Session 重置 Surprise 统计、候选、图 Buffer 和短段累计，首 Token 不计损失。Session 边界不插入人工文字。每次 CLI 仅处理一个 Conversation，进程内上下文不会流入其他对话。默认 context_scope 为 session，维持原有行为。

```yaml
segment:
  context_scope: conversation
  reset_per_original_session: true
  kv_cache: true
  kv_offload: false
  persist_local_keys: false
  attention_sink: true
  n_init: 128
  n_local: 4096
  event_kv:
    enabled: true
    n_mem: 4096
  allow_rope_extrapolation: false
```

- conversation 加上 event_kv.enabled 为 true 时，在每层 Attention 读入已离开局部窗口的闭合历史事件。保留 Sink，不重复召回。n_mem 是每层额外 Token 预算，至少容纳一个最大事件。短尾在 Session 结束时封口。历史不足预算则全取，超过预算时根据当前更新首 Token 的 Query 与事件平均旋转后 Key 的内积排序，按预算装入完整事件，按时间顺序读入。使用首 Token 以免后续 Token 影响本块较早的预测。该实现沿用 HF 原始 RoPE 位置，区别于官方 EM-LLM 的代表 Token、整块 Query 和全局位置处理。
- conversation 加上 event_kv.enabled 为 false 时，仅跨 Session 保留 Sink 和局部 KV。适合隔离检索带来的影响。
- full_conversation 配合 event_kv.enabled 为 false 时，每次前向直接可见同一对话全部已读 Token。无需重复检索。上下文扩展时显存与计算量上升。
- 模型 KV 只在内存中。独立方法使用各自的检索记忆，启用检索后不再假设方法间惊奇点一致。部分断点续跑时重放已完成的 Session 恢复状态。结果只保存事件范围、选择索引和统计，不保存 KV。
- 对话总长超过模型 max_position_embeddings 时默认停止。试验显式允许位置外推，并标记 rope_extrapolated。对照时观察超限前后的变化，避免将外推效果当成检索收益。

在 code 目录运行 bash scripts/context_pilot.sh 0 1 2 可在空目录创建 c0 的 local、recall、full 三组试验。使用已有 v3.4.2/message_C 的本地输入和 SM 配置。运行后用 python -m scripts.report_context_pilot 核对。对照表位于 artifacts/context_pilot/summary.csv 与 sessions.csv。每组单独的 server.yaml 可用于其他 Conversation，需先按正常流程 prepare。试验版本目录已存在时不覆盖。
