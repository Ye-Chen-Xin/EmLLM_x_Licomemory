# LoCoMo10 v4.4.6

## 记忆结构

原始 Session 保留一份会话摘要。v3.4.6 消息后处理得到的每个事件成为一个完整的原文块，保留说话人、图片说明、发言编号和跨事件共享的消息。Llama 读取整块原文，逐块抽取实体与关系。建图按对话和方案分别进行，每条关系的来源记录指向原始 Session 和该方案的事件块。

| 输入 | 取自 | 校验 |
| --- | --- | --- |
| 原文、问题和标准答案 | v3.4.6 | 与基线按原始消息、日期、题号和内容核对 |
| 272 份 Session 摘要 | 已有原始 Session 基线，位于 v3.4.5 | 核对原始 Session 的摘要来源与消息覆盖 |
| 四组事件边界 | v3.4.6 的 V5、V6 Greedy、五选、V6.1 | 重放消息级边界，逐事件核对原文和消息编号 |
| 关系与图 | v4.4.6 各组独立生成 | 抽取按原文块校验，图按 Session 来源及向量维数校验 |

在 v4 中，块的 `source_event` 指向 v3.4.6 的分割事件。图的 `event_ids` 字段沿用上层摘要索引，其值为该块所属的原始 Session 编号，例如 `["D1"]`。同一句话可以出现在相邻两个 Chunk 中。各组的块编号从每段对话的 0 开始。

## 启动和恢复

在仓库的 `code/` 目录运行。任务按 V5 关窗、V6 Greedy 开窗、五选开窗、V6.1 开窗的顺序完成抽取。抽取进程退出后，另一个进程在同一张物理卡 5 上逐组用 BGE-M3 建图。整条流程只使用本地模型，停在建图后。

```bash
tmux new-session -d -s lico446 'bash scripts/run446.sh run'
bash scripts/run446.sh status
tail -n 20 results/locomo446/queue.log
```

可通过 `bash scripts/run446.sh chunk`、`extract`、`build` 单独运行相应阶段。抽取和建图前都会重新验证切块。异常中断后再次启动相同的 run 命令，进程会校验已完成的清单，复用保存的回复。单个块最多尝试 3 次，失败记录写入 `facts/failed_chunks.json` 后继续。若整段对话发生异常，抽取队列在处理其余对话后以非零状态退出，暂停自动建图，避免发布不完整的组。

抽取使用本地 Meta-Llama-3-8B-Instruct，温度 0.1，批量 4。每次最多输出 6,144 token。实际允许的最大输出为模型窗口 8,192 减去完整提示词长度，再与 6,144 取较小值。相同对话内完全相同的模型配置、Session、日期和原文共用 v4 原始回复，解析时重新绑定当前组的块编号。

## 文件位置

- `artifacts/v4.4.6/locomo10/fixed512/em_llm-g3.5/` 存放独立配置、原始回复和每段对话共享的原文、Session 摘要、问题与标准答案。
- 上述目录下的 `event_chunk_queue/timings/<启动时间>/` 分阶段记录整轮、分组和对话耗时。抽取和建图各有一份计时目录。
- `artifacts/v4.4.6/post-messages-<组名>/locomo10/fixed512/em_llm-g3.5/c*/llama3_8b_inst/licomemory/` 下的 `chunks`、`facts` 和 `graph` 为各组独立产物。
- `results/locomo446/exit_status` 在后台队列运行时为 `running`，正常退出时为 `0`。强制终止后还需核对进程与日志。


## v4.4.5 和 v4.4.6 开关窗补跑

双卡队列在物理卡 0 和 3 各加载一份本地模型，按「版本、方案、对话」动态分配任务。只覆盖 V5、V6 Greedy 和 V6.1，各有 `window_size=0`（关窗）及 `window_size=2`（开窗），后者在路径中以 `-w2` 结尾。两版分别读取 v3.4.5 和 v3.4.6 的消息级分割边界，不等待 v3 的事件摘要。v4.4.5 仍按旧分割坐标定位消息，原文块使用消息原始字段拼接，因而保留 c0 的 D15:28 中引号后的内容。旧文件保持不变。

在 `code/` 目录执行以下命令启动、查看进度或查看日志。

```bash
tmux new-session -d -s lico445446_windows 'bash scripts/run445_446_windows.sh run'
bash scripts/run445_446_windows.sh status
tail -n 20 results/locomo445-446-windows/queue.log
```

`run` 核对 120 个组合，写入缺少的块，生成抽取和建图清单。已完成的关系和图跳过计算。已有清单且队列意外中断时，使用相同命令将 `run` 改为 `resume`。每次运行先检查当前版本的原始消息、日期、模型和参数。两个版本在相同对话内共用 v4.4.6 的原始回复缓存。缓存键含完整提示词和模型配置，包含已耗尽的 3 次尝试记录。解析时会重新绑定块编号，关系文件和图仍按版本、方案、对话分别保存。

- `artifacts/v4.4.5/post-messages-<组名>/locomo10/message/em_llm/c*/llama3_8b_inst/licomemory/` 保存 4.4.5 结果。4.4.6 沿用上文的路径。
- `results/locomo445-446-windows/` 中的 `plan.json` 保存切块和补跑清单，`current.json` 指明当前阶段，`timings/` 按阶段和对话保存计时与用卡信息。进度中的 `skipped` 是处理数中达到尝试上限的块数。
- 抽取后两个进程退出，随后用相同的两张卡建图。最后复查所有 12 组的图、摘要、关系来源和向量维度，结果写入 `audit.json`。队列结束后 `exit_status` 为 0 表示整轮正常退出。任务不执行问答或判分。
