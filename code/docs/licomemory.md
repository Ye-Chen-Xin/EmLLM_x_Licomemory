# LiCoMemory 下游说明

这里区分三份依据。[ACL 论文](https://aclanthology.org/2026.findings-acl.1835.pdf)说明作者采用的方法，[开源代码](../../documents/LiCoMemory-main)说明公开程序怎么执行，[项目配置](../configs/server.yaml)决定本项目怎么跑。论文和开源代码有几处差异。

## 事件摘要和原始 Session 切块

1. 只读取原始消息、说话人、日期和消息编号，保留 Session 硬边界。
2. EM-LLM 找候选边界。默认 Llama 3 8B Instruct 判断消息归属，形成最终事件。
3. [LiCoMemory 入口](../scripts/downstream.sh)在基线中按原始 Session 写摘要，在事件组中按最终事件写摘要。摘要和关键词 `keys` 一起生成，查询时用这些关键词计算摘要相关性。
4. 从每个原始 Session 的第一条消息开始，按 LiCoMemory 的 LoCoMo 规则将连续两条发言配成一块，末尾落单的发言自成一块。
5. 两组都执行实体关系抽取步骤。每次先检查该对话的抽取结果，已完成且匹配就直接读取。
6. 两组分别建图。块里的实体和关系跟随块的归属，连接到全部对应的 Session 或事件。

[LiCoMemory 批量入口](../../documents/LiCoMemory-main/coregraph/graph_rag_core.py#L89)分别用原始对话生成摘要和切块。[抽取函数](../../documents/LiCoMemory-main/coregraph/dialogue_extractor.py#L127)读取块原文、日期和 Session ID。[论文 §3.1](https://aclanthology.org/2026.findings-acl.1835.pdf#page=4)也说明了三元组与原始对话块的关联。

### 六条消息的例子

假设同一场对话中消息 1–3 讨论大阪，4–6 讨论养猫。后处理将它们分成两个事件。

| 摘要单元 | 写摘要用的消息 | 可索引的原文块 |
|---|---|---|
| 基线，原始 Session | 1–6 | [1, 2]、[3, 4]、[5, 6] |
| 事件 A | 1–3 | [1, 2]、[3, 4] |
| 事件 B | 4–6 | [3, 4]、[5, 6] |

[3, 4] 只有一个块编号，A 和 B 都能索引。抽取出的同一条事实可以分别使用 A 和 B 的摘要分进行重排，取最高分，送给回答模型的原文按块编号去重。这种关联只说明事件和块之间有共同消息，无法确定块中每条事实具体来自哪一句。

[切块代码](../lico_events/memory.py#L70)将结构化消息交给 [LiCoMemory 的 LoCoMo 配对函数](../../documents/LiCoMemory-main/chunking/dialog_chunk_processor.py#L112)，避免再次解析双引号时截断末条消息。同一人连续发言也配对。块编号从 0 开始。块的 `session_id` 保存原始 Session 编号，`event_ids` 列出所有相关事件。图中的 `memberships` 保存事件到块的对应关系。若后处理把消息同时分给相邻事件，一个块可能关联三个事件。

旧缓存里的固定块、交集和片段仅供历史记录。当前下游通过原始消息、事件范围和 dia_id 恢复内容，不再使用这些旧字段。对在消息内部切断的原始切点，应先运行归属判断再进入下游。

### 共享抽取结果，分别建立关联

同一段对话共用一份实体关系抽取结果。默认配置下第一段对话写到 `artifacts/v-default/c0/facts/manifest.json`。先运行哪组都可以。

| 执行到抽取步骤时 | 程序的处理 |
|---|---|
| 已有 `facts/_SUCCESS` | 校验文件内容、原始消息与块顺序、抽取模型及配置和每块的结果。全部匹配就复用 |
| 缺少完成标记 | 执行抽取，已有的有效模型响应可复用。全体块校验通过后才写完成标记 |
| 两组同时运行 | 先到的一组执行抽取，另一组等待，拿到文件锁后再次检查 |
| 已标记完成但文件损坏，或原文、配置不匹配 | 报错并保留旧结果，避免把其他输入的事实写入图中 |

例如块 [3, 4] 来自原始 Session D1，同时涉及事件 A、B。假设抽出“小林去过大阪”，共享文件记录来源 D1 和块编号。基线图把这条关系连到 D1，事件图把它连到 A 和 B。两边都能从各自的摘要追溯到同一条关系和同一个原文块。

[建图代码](../lico_events/memory.py#L371)在实体和关系的 `session_ids` 中保留全部归属。`paths` 逐条记录每个来源块和它实际关联的摘要编号。若一个事实属于多个事件，建图时单值 `session_id` 留空，[重排](../lico_events/qa.py#L12)时填入最高分事件，并保留完整列表。关键词只用于匹配摘要，连接依据是块编号和事件归属。

### 重复事实与多个出处

- **关系阈值没有区别。** 两边都配 1.0，调用[同一个函数](../../documents/LiCoMemory-main/coregraph/dialogue_extractor.py#L276)。实体先按类型和名称相似度合并，阈值为 0.85。随后把起点、终点、关系名转小写，三项完全相同才合并。关系阈值参数没有参与判断，降到 0.8 也不会自动合并“任职”和“工作”。
- **两种关系保留两条。** 原版 [DiGraph](../../documents/LiCoMemory-main/coregraph/graph_builder.py#L15) 在同一方向只存一条边。本项目另存完整关系列表，[查询时](../lico_events/qa.py)用 MultiDiGraph，允许同一起终点之间有多条关系。
- **一种关系可有多个出处。** 若块 0 和块 7 都提到在大阪工作，该事实可找到两个出处。原代码单独判断块编号时，整数 0 会被当作假值。本项目把 0 放在来源列表中，因此第一块也能返回。最后仍受 15 块上限约束。

## 模型和召回参数

| 工作 | 现在使用的配置 | 依据 |
|---|---|---|
| 写记忆，含事实抽取和摘要 | 本地 Meta-Llama-3-8B-Instruct | [论文 §4.1](https://aclanthology.org/2026.findings-acl.1835.pdf#page=6) |
| 计算相似度 | BAAI/bge-m3 | HF 代表 Hugging Face 加载方式。[上游代码](../../documents/LiCoMemory-main/base/embeddings.py#L45)用 SentenceTransformer 加载权重，真正把文本变成数字向量的是 BGE-M3 |
| 解析问题、生成回答 | 默认 GPT-4o-mini。另一套可将 qa.query 与 qa.answer 同时改为 llama_turbo | 论文分别用 GPT-4o-mini 和 Llama-3.1-70B-Instruct-Turbo 做实验。[原版调用](../../documents/LiCoMemory-main/init/graph_rag.py#L49)两步共用查询模型 |
| 判分 | Llama-3.1-70B-Instruct-Turbo，温度 0，最多输出 10 个 token | [论文表 4](https://aclanthology.org/2026.findings-acl.1835.pdf#page=14)及[开源判分代码](../../documents/LiCoMemory-main/evaluation/llm_evaluator.py#L59) |
| 生成参数 | 普通生成温度 0.1，输出上限 1000 token。云端 timeout=600 秒 | [Memory.yaml](../../documents/LiCoMemory-main/config/Memory.yaml)写的是 0.0 / 0.2 与 131072，但[实际请求函数](../../documents/LiCoMemory-main/base/llm.py#L67)在调用方未传参数时另取 0.1 和 1000。这里按实际请求设置。论文没有报告温度 |
| 召回参数 | 实体 5，最多 40 条事实进入重排，选 20 条事实，最多 15 个原块、1 份摘要 | 沿用原版 top_k、top_k_triples、top_chunks、top_summary。40 来自 max(2×20, 20)，并非另一个手填参数 |

运行时核对模型来源。本机 Meta-Llama-3-8B-Instruct 和 Llama-3.1-8B-Instruct 两个目录指向同一位置，模型卡写 Llama 3，目录名含 3.1。尚未按发布方权重哈希确认身份。Turbo 配置使用论文名称，需与实际服务提供的模型 ID 对齐。未启用联网生成。

## 召回顺序

[问答代码](../lico_events/qa.py#L135)按顺序执行。先从问题抽出实体并匹配图中最多 5 个实体，找出相连的候选事实。再独立计算问题与所有摘要的相关性。两路分数合并重排后，从前 20 条事实的来源取最多 15 个去重原块。回答模型一次看到 1 份摘要、事实和原文。没有先用最相关摘要把其他事件中的候选事实排除，也不会给原文块再做一次独立的向量召回。

## 重排到底做了什么

召回先找一批可能相关的事实。重排再决定哪些事实优先放进回答提示词。假设事实“小林在大阪工作”和问题的相似度为 0.9，所在事件摘要与问题的相似度只有 0.1。

| 实现 | 如何算分 | 例子中无时间惩罚时 |
|---|---|---:|
| [论文 §3.2、表 5–6](https://aclanthology.org/2026.findings-acl.1835.pdf#page=5) | 用调和平均，2 × 事实分 × 摘要分 ÷ (事实分 + 摘要分)，再乘时间权重。任意一项很低都会明显拉低总分 | 0.18 |
| [开源默认 SimpleRank](../../documents/LiCoMemory-main/query/triple_reranker.py#L111) | 有摘要时取 0.8 × 事实分 + 0.2 × 摘要分，不按日期扣分 | 0.74 |
| [开源可选 CogniRank](../../documents/LiCoMemory-main/query/triple_reranker.py#L138) | 仍用上述加权和，摘要零分以 0.01 代入，再乘时间权重 | 0.74 |
| [当前项目](../lico_events/qa.py#L12) | 默认使用开源 CogniRank，也可切换到论文公式。同一事实有多个出处时逐个打分，取最高分排序，保留其他出处 | 单个出处时 0.74 |

论文采用 Weibull 时间权重 exp(−(时间差 / 候选时间差中位数)^0.1)，开源代码给中位数设置至少一天。**有聊天日期不代表有提问日期。** [原版数据转换](../../documents/LiCoMemory-main/dataset/locomo.py#L151)未生成提问日期，[main.py](../../documents/LiCoMemory-main/main.py#L77)默认传空字符串。即使打开时间重排，缺提问日期也按时间差 0 处理，权重为 1。新下载的 1,986 题全部如此。论文没有交待缺失日期的补法，本项目也没有自行补日期。

在 [配置](../configs/server.yaml) 的 memory 下设置 ranking。默认 weighted 保留现有做法。缺提问日期时，时间权重是 1。当摘要分非零、来源相同且没有额外出处竞争时，结果与 SimpleRank 相同。零分填 0.01 和取多来源最高分仍可能改变排名。paper 改用论文的调和平均，保留相同的来源关联和时间计算。因余弦相似度可能为负，若任一相似度非正，项目把论文路线的语义分设为 0。这是实现中的数值保护。

```yaml
memory:
  ranking: weighted  # 可选 paper
  enable_concurrent: true
  max_concurrent: 16
  local_batch_size: 4
```

切换重排不需要重建图。脚本给论文路线的 answers、judge 和报告目录加上 -paper 后缀。基线和后处理组共用一份抽取结果，分别生成摘要和建图，均使用 MultiDiGraph、相同的重排选项和第 5 类规则。若使用旧版逐句引文产物，应重新执行抽取和建图，避免混合两种关联方式。

## Prompt 和程序期待的答案

[六份完整英文模板与示例](licomemory_prompts.md)。以下展示原版与当前共用的格式。输入为 `Lin: I worked in Osaka.`，日期为 2023/05/20，场次为 D1。

**原版**的[提示词](../../documents/LiCoMemory-main/prompt/entity_prompt.py#L140)、示例和[读答案的代码](../../documents/LiCoMemory-main/coregraph/dialogue_extractor.py#L54)一致。输入可以是 JSON，输出要求逐条列出实体和关系，用 ## 分开。

```text
("entity"|Lin|person)##
("entity"|Osaka|location)##
("relationship"|2023/05/20|D1|Lin|Osaka|worked in|9)##
##END##
```

[当前事实抽取](../lico_events/memory.py#L136)直接使用上游 LOCOMO_EXTRACTION_PROMPT 和 _parse_dialogue_response，不再追加 JSON 输出指令。模型只需要列出实体和关系。摘要仍使用自己的 JSON 格式。

### 实体关系抽取与失败记录

[抽取队列](../scripts/extraction_queue.py)只在物理卡 4 加载一份模型，按 c0 到 c9 依次处理 10 段对话，保留对话内部的批处理。每个 Chunk 遇到空回复、截断或解析报错时最多生成 3 次，含首次生成。按原次序复用已保存的尝试，重启不会增加可尝试次数。

如果某块连续 3 次失败，程序会记录它的编号和原因，继续处理同一段对话的后续块。该块在结果中保留原来的位置和 `extraction_error`，实体与关系列表为空。每段对话结束后，`c*/facts/failed_chunks.json` 列出失败块、Session、消息编号、尝试次数和缓存位置。完成标记表示所有块都已处理，检查失败情况请查看该清单。正常抽取后没有事实的块单独统计为 `empty`。

在 `code/` 目录运行 `.envs/lico-core/bin/python -B -m scripts.extraction_queue --status` 可查看已处理数、成功数和跳过的 Chunk ID。运行期间的逐块记录在 `c*/facts/trace.jsonl`，整轮和各段对话的起止时间、耗时与跳过记录存放在 `extraction_queue/timings/<本轮启动时间>/`。

### 摘要解析与重试

基线的每个 Session 和事件组的每个事件都**最多生成 3 次**，包括首次生成和最多 2 次重试。一次生成的回复可以尝试多种解析方式。

1. [摘要生成](../lico_events/memory.py#L290)在填入对话前修正上游示例的两处逗号。优先用 [LiCoMemory 原版解析器](../../documents/LiCoMemory-main/coregraph/session_summarizer.py#L47)读取纯 JSON 或 Markdown 代码块。
2. 若原版只得到通用摘要，或缺少有效的 `keys` 和 `context`，就从同一条回复的说明文字中寻找[完整的摘要 JSON](../lico_events/memory.py#L246)，再交给原版解析器。这一步不调用模型。
3. 前两步都失败时，[用正则逐行提取字段](../lico_events/memory.py#L192)。识别 `session_id`、`session_time`、`keys`、`context` 和各组 `theme_n`、`summary_n`。以字段值最外侧的双引号为界，保留正文中的书名引号，允许行末多写或漏写逗号。对话编号和日期始终取自输入。正则解析要求有完整的外层和内层括号、非空关键词和从 1 起连续配对的主题与正文。出现重复字段、缺项或无法判断边界时放弃本次解析。原始回复保持不变。
4. 回复为空、生成被截断或仍无法取得完整摘要时，才重新生成。连续 3 次失败后采用原版通用摘要，关键词为 `session, conversation`，主题为 `General conversation`，正文取最后一次回复开头最多 200 个字符。归档使用输入的编号和日期。

每组的 `summaries/summary_stats.json` 记录摘要数 `total`、总尝试次数 `attempts`、失败尝试次数 `failed_attempts`、重试次数 `retries`、原版直接解析数 `native`、从说明中提取成功数 `embedded_json`、正则提取成功数 `regex` 和最终回退数 `fallbacks`。在 `records` 里可按 `session_id` 查看每份摘要的次数和处理方式。恢复运行时按顺序读取已保存的尝试，缓存命中不再调用模型。例如，第一次失败、第二次成功记 1 次失败、1 次重试、0 次回退。连续三次失败则记 3 次失败、2 次重试、1 次回退。

### 摘要队列与计时

在 `code/` 目录执行 `.envs/lico-core/bin/python -B -m scripts.summary_queue --status` 可以查看五组任务的进度、解析统计、耗时和本次计时目录。完成计数按整段对话更新。任务运行期间，显示的耗时根据开始时间计算。

每次运行的计时文件分别保存在配置输出目录的 `summary_queue/timings/<本轮启动时间>/` 下。组名分别为 `original`、`v5`、`v6-greedy-w2`、`v5-5way-w2`、`v6.1-w2`。每组启动时写入同名 JSON 的 `started`（UTC）、`gpu`、`pid` 和 `state`，退出时写入 `finished`（UTC）和 `elapsed_seconds`。单组计时从领取任务开始，包含该组处理输入、首次加载模型（若需要）、生成和保存结果的时间，不含排队等待。整轮 `queue.json` 从检查设备前计到两个进程都退出，包含共享准备时间。两组并行时，整轮用时与各组用时之和不同。单次生成及每段对话的耗时可查对应的 `summaries/trace.jsonl` 中的 `elapsed_ms`。

### 其他阶段

| 阶段 | 原版 | 当前项目 |
|---|---|---|
| 摘要 | 批量路径把一场会话一次发给模型 | 将一个完整事件一次发给模型，保留说话人、日期和图片说明，不逐块更新 |
| 找出问题里的实体 | 要求列出人物、地点等，用 ## 分隔 | 模板和分隔符沿用，未改成 JSON |
| 生成回答 | 有摘要和无摘要两种模板。依据给定内容简答，资料不足时说明 | 模板沿用，可能换成事件摘要和新的事实来源 |
| 判分 | 数字题型共用通用模板，回答中含 yes 就判对 | 模板沿用，去掉首尾空白并忽略大小写后只接受 yes 或 no。第 5 类统一按资料不足判分 |

## 第 5 类题为什么缺答案

[固定版本的 LoCoMo10](https://github.com/snap-research/locomo/blob/cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json)中有 446 道对抗题，全部带 adversarial_answer，其中 444 道没有普通 answer，另外两道两种字段都有。对抗答案是干扰项，不能拿来当正确答案。比如原文只提小林去过大阪，问题却问他在东京住了多久，此时应说明资料不足。

| 做法 | 怎样处理 |
|---|---|
| [LoCoMo 官方评测](https://github.com/snap-research/locomo/blob/main/task_eval/evaluation.py) | 第 5 类单独检查是否表示没有信息或没有提到 |
| [LiCoMemory 论文 §4.1](https://aclanthology.org/2026.findings-acl.1835.pdf#page=6) | 对抗题统一按上下文不足评价。开源转换器只给缺失或空的答案补这句话，已有答案则保留 |
| [Mem0 评测脚本](https://github.com/mem0ai/memory-benchmarks/blob/edcd6f1d42400837b1fcb6997716f1769dc51a37/benchmarks/locomo/prompts.py#L30) | 只评第 1–4 类，这个数据版本共 1,540 题 |
| 当前项目 | 保留数据文件原值。判分时将全部 446 道第 5 类的参考答案设为 `Context insufficient to answer`，包括原本有普通答案的两题。由同一裁判比较回答的意思。1,986 题均可判分，证据召回单独统计 |

例如材料只写“小林昨天去了大阪”，第 5 类题却问“小林在东京住了几年？”如果答“材料里没有提到他住过东京”，应该判对。如果答“三年”，应该判错。程序仅改变裁判看到的参考答案，回答模型看不到题型和参考答案。裁判仍有可能误判。

## 旧图加载与动态更新

本项目把节点、关系列表、原文块、摘要及向量写入 graph/manifest.json，并在 graph/_SUCCESS 保存完成标记。[load](../lico_events/common.py#L58) 校验内容哈希和标记。查询阶段核对问题来源和 BGE 权重版本，然后从 nodes 和 rels 在内存重建 MultiDiGraph。直接运行 query 就能换问题集或重排设置，问题文件必须属于同一份 source。下例复用已有图，需已配置生成服务、凭据与预算，运行后可能产生费用。

```bash
R=artifacts/v-default/c0
G=artifacts/v-default/post-messages-v6-greedy-w2/c0/llama3_8b_inst/licomemory
.envs/lico-core/bin/python -m lico_events query --graph "$G/graph" --questions "$R/questions" --out "$G/answers" --resume --allow-paid
```

[论文 §3.3](https://aclanthology.org/2026.findings-acl.1835.pdf#page=5)说明新对话会更新摘要和图。原版[批量入口](../../documents/LiCoMemory-main/coregraph/graph_rag_core.py#L47)默认 force=true、add=false。开启 add 后，[add_single_session](../../documents/LiCoMemory-main/coregraph/dynamic_memory.py#L375)创建或更新摘要，提取关系并合入旧图。当前下游每个事件一次生成摘要，再离线建图，未实现连续追加到已存图。

## 原版功能逐项说明

| 功能 | 用来做什么 | 当前情况 |
|---|---|---|
| LongMemEval | 换用另一套长对话试题，例如测试能否记住用户后来更改的住址 | 目前入口按 LoCoMo 结构读取 |
| main.py | 一条命令串起读取数据、建库、可选问答和评测 | 已有自己的分阶段脚本。之前称为“交互流程”不准确，原版代码检查 -query 参数，并未在此处逐题询问用户 |
| 加载旧图 | 读回昨天建好的知识库，省去重新提取事实 | 原版读 .pkl，当前能重载自己的 graph/manifest.json，未直接导入原版文件 |
| 逐场追加 | 今天又有一场聊天，只把新事实并入昨天的图，旧事实仍可查询 | 当前按对话离线建库。生成一份摘要只更新文字，不会自动把新人物和新关系写进已有图 |
| 并发构图 | 同时向模型发送多个块的抽取请求，减少等待时间。原版并发上限 16 | 默认并行抽取不同块、并行写不同事件的摘要。每个事件仅发起一次摘要生成。云端最多 16 个请求，本地用一份模型每批最多 4 条，结果按输入顺序合并。关掉 enable_concurrent 可串行执行 |
| SimpleRank | 只看内容相关性，不看新旧日期 | 上游有实现，当前下游直接走按出处打分的 CogniRank |
| 字符串回退 | 向量模型失败时，尝试按名字找同名人物或地点 | 已接入[开源回退](../../documents/LiCoMemory-main/query/query_processor.py#L426)。实体向量失败时按名称完全相同或包含关系匹配。三元组向量失败时按实体奖励初排。逐题 fallbacks 记录实际使用的回退。模型文件本身缺失仍会停止 |

## 已完成的离线检查与入口

重新下载并替换了本机 data/locomo10.json。SHA256 与 data/locomo10.source.json 一致，为 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`。数据和本机产物按仓库规则忽略，不随 Git 提交。

本机使用 v3.4.5/locomo10/message/em_llm 的消息级结果。10 段对话共 5,882 条发言，按原始 Session 得到 3,011 个块，其中 140 个块仅含一条发言。909 个最终事件共建立 3,610 条事件与块的对应关系。2,473 个块关联一个事件，477 个块关联两个事件，61 个块关联三个事件。以下命令从 code/ 执行，默认读 configs/server.yaml 的 output。需要先有对应的原始 SM 结果。

```bash
# 离线准备并核对原始块及跨事件索引，跳过摘要和事实生成。没有后处理缓存时会调用本地分割模型
CID=c0 bash scripts/downstream.sh --events-only --offline
# 预览从事件到摘要、建图、回答和判分的命令
CID=c0 bash scripts/downstream.sh --dry-run
# 对照两组流程，查看相同的抽取结果路径和不同的图目录
CID=c0 bash scripts/run_pair.sh --dry-run
```

复用本机这批结果时，将配置副本的 output 设为 `./artifacts/v3.4.5/locomo10/message/em_llm`，通过 CONFIG 指向该副本。事件目录为 `artifacts/v3.4.5/post-messages-v6-greedy-w2/locomo10/message/em_llm/c*/llama3_8b_inst/licomemory/events`。同级 `chunks/manifest.json` 保存原始块及其事件索引。抽取结果按对话保存在配置的 `output/c*/facts/manifest.json`，两组图都用 `parents.facts` 记录同一份文件的 ID。脚本检查原始切点、来源 ID 和后处理配置，拒绝把不匹配的旧结果当新结果。未调用付费服务，未生成真实问答分数。
