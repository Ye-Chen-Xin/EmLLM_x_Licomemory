# LongMemEval-S 的 LiCoMemory 原始 Session 基线

在项目的 `code/` 目录运行。数据来自 [LongMemEval-S cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/main/longmemeval_s_cleaned.json)。输入放在 `data/longmemeval_s_cleaned.json`，准备阶段会校验文件 SHA-256。输出位于 `artifacts/longmemeval-s/session-baseline/`，和 LoCoMo 分开存放。

## 运行与检查

首次使用时先生成输入和索引。该操作只使用 CPU。

```bash
.envs/lico-core/bin/python -B -m scripts.longmemeval_queue --prepare
```

确认卡 5 和卡 7 有足够的剩余显存后，在 tmux 内执行。相同命令可在进程退出后续跑，队列锁会拒绝重复启动。

```bash
set -o pipefail
umask 077
.envs/lico-core/bin/python -B -u -m scripts.longmemeval_queue --run 2>&1 | tee -a artifacts/longmemeval-s/session-baseline/queue/run.log
```

随时可查询进度。

```bash
.envs/lico-core/bin/python -B -m scripts.longmemeval_queue --status
```

状态中的 saved 按已完成整段对话统计。in progress 显示当前正在处理的对话中已有处理记录的 Session 或 Chunk 数。分段摘要需要等最后一段完成后才会写入最终的对话清单。进程意外退出时，计时文件可能仍显示 running，可同时检查 tmux 和 GPU 进程。

## 数据和模型

- 500 段历史分别处理。模型仅接收原文、角色、Session ID 和日期。每段历史的问题、标注单独保存。这个队列不启动事件切分、问答或判分。
- 总计 23,867 次 Session 出现。原版 LiCoMemory 在同一历史内对相同 Session ID 合并摘要，保留首个日期。当前数据中 13 个重复项的正文相同，共生成 23,854 份摘要。每次出现的日期和原文仍保留在 Chunk 中。
- 使用 LongMemEval 原版角色配对规则。用户发言和紧随其后的助手回复组成一块，落单消息独立成块。从结构化记录直接读出发言，保留原文中的引号和换行。246,750 条消息形成 124,366 块。
- 读取 `configs/server.yaml` 中的本地模型配置。摘要和抽取使用 Llama 3 8B Instruct，BF16，温度 0.1，最多生成 1,000 tokens。每个请求包含聊天模板、提示词和预留输出，合计上限 8,192 tokens。仅超限时拆分。摘要从第二段起使用上次摘要和 LiCoMemory 的 ADDITION_PROMPT。抽取结果合回同一 Chunk，保留原位置。
- 每个请求总共最多尝试 3 次。摘要无法解析时保留原版回退结果，抽取失败时记录原 Chunk、失败段和原因，忽略该 Chunk 的部分结果并继续下一块。
- 两卡各加载一份当前阶段的本地模型，按对话领取任务，阶段内保留并发。全部摘要完成后运行抽取，全部抽取完成后使用 BGE-M3 建图。每阶段会核验完成标记，缺少完整对话时会中止转入下一阶段。

## 输出检查

`plan.json` 记录 c0 至 c499 对应的问题 ID 和预期数量。每段历史的 `summaries/`、`facts/`、`graph/` 保存清单、完成标记和统计。`facts/failed_chunks.json` 列出被跳过的块。每次执行的阶段和对话级计时保存在 `queue/timings/`，各请求耗时记录在对应阶段的 `trace.jsonl`。模型回复缓存在 `responses/` 下。
