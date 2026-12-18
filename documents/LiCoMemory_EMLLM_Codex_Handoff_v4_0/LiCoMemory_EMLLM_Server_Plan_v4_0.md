# LiCoMemory × EM-LLM ｜服务器实现与验收规范 v4.0

**文档性质**　交给服务器 Codex 的实施计划。所有 v4 功能均待服务器实现、测试与测量。v3.2 仅作参考。将此文与两份官方项目源码交给 Codex 即可开工，旧 Starter 可选。若服务器已有项目约束，先读 AGENTS.md，保留用户修改。文中新增命令、字段和路径均为目标接口，不要假称上游已有。

## 0　交付目标和优先级

在 LoCoMo 上验证保留 LiCoMemory Chunk 的条件下，将原 Session 细分为语义事件，能否改善证据召回、问答准确度与成本。分割结果必须独立保存，可从磁盘直接重放。保留各段的时间与说话者来源。优先完成一次真实对话从原文到答案、评价、证据回溯的纵向验证，再跑全量。最终提供可重复执行的代码、环境、日志、实验表、报告素材和现场演示。

1. 用户明确的约束优先。原 Session 间插入不可移动硬边界。原始 Chunk 完全保持，跨事件共享。Evidence-level Association 为主方案。不得将边界吸附到 Chunk、消息或句末。
2. 本地分割和 Refinement 共用同一 Instruct / 指令后训练模型、同一 revision、同一次前向的预测和 Key。Summary、Triple + Evidence 独立路由 GPT / Llama Instruct / Qwen 指令版。Query、Answer、Judge 沿用 GPT 配置。BGE-M3 属于 embedding，保持原用途。所有本地模型允许多 GPU。Conda，优先 8×A800 80GB，兼容 8×4090 48GB 实际可见配置。
3. 使用官方 EM-LLM 的 Surprise、Modularity 和 Conductance。后两者分别运行、分别导出，不把二者相加。主实验以 Modularity 为默认，Conductance 同批保存且可独立评价。默认不要扩展到 EM-LLM 长期 KV 推理、两阶段检索、LongMemEval 全量或训练工作。不建自有研究数据集。
4. 保留 LiCoMemory 原有语义去重、时间融合、检索顺序、Prompt、预算、指标和原始输出。仅改与动态 Session、证据、模型路由、缓存、评测记录直接相关的接口。保留原版可运行对照。上游不可用时保留未完成状态，不得用简化检索冒充原方法。
5. 默认先离线验证。付费 API、长时间批量实验依服务器已有授权、配额与配置执行。未授权时继续做本地、缓存回放、无网集成和 dry-run，列出待执行命令。禁止打印密钥或把对话写进通用性能日志。
6. 期末项目第一轮只做 E0 vs E1-M。其余消融分阶段执行。每个实验保持原始问题、模型版本和预算一致。新增默认值为工程建议，记录配置后可改。

## 1　服务器 Codex 开工流程

### 1.1 识别真实输入

- 读取当前工作目录、上游两个源码树、数据说明、已安装环境和旧版实现。按 Git remote、README、论文标题、包结构识别，用户本地副本优先。不得擅自替换源码或向当前分支强制同步。保留原版只读副本或可重建补丁。
- 记录两仓库 HEAD、工作树状态、被修改文件摘要、子模块、源码包 SHA-256（无 Git 时逐文件哈希），LoCoMo 版本和数据文件哈希。记录模型和 tokenizer 的实际 revision、配置、依赖、GPU 清单和拓扑。读取项目真实入口，区分 README 示例、实际加载 YAML、运行时覆盖、论文算法和本计划的建议。
- 先写 docs/upstream_audit.md 和机器可读 audit.json。每个判断包含 repo、commit、path、symbol、line_range、调用方、实际参数和形状、输入输出、测试证据。找不到的符号标记 unresolved，搜索等价实现并写差异，不根据旧文件名补造接口。
- 可使用 git rev-parse HEAD、git status --short、git diff --stat、nvidia-smi -L、nvidia-smi topo -m、conda info --envs、python -m pip check。不得清理用户目录或上传数据。
- 对每份上游保留一个最小原生样例输出。没有 GPU 或模型权限时先完成无需模型的部分。区分通过单测、通过官方函数差分、真实推理、完整基准四个状态。

### 1.2 首轮源码检索表

以下路径来自当前公开仓库核对或 v3.2 线索，服务器实际 checkout 为准。特别检查所有批量与增量入口，避免只改一个分支。

| 仓库 | 检索入口 | 必须查清 |
|---|---|---|
| EM-LLM | config/llama31.yaml、config/mistral.yaml、加载配置的 benchmark 入口 | 是否真正启用 refinement、chunk_size、exc_block_size、n_local、n_init、min/max_block_size、gamma、buffer 和层号 |
| EM-LLM | em_llm/attention/em_llm.py、context_manager.py | surprisal 与 token 的一位因果移位、首块和后续阈值、global_remainder 写入前后、K 是否旋转、KV heads 重复、分块与末尾 flush |
| EM-LLM | em_llm/attention/similarity_refinement/segmentation.py、similarity.py | events_with_similarity_adjustment、calc_adjacent_similarity_with_offset、modularity、conductance、索引与并列行为 |
| EM-LLM | 搜索 compute_ppl、return_block_size、logging、result、benchmark | 实际输出字段、聚合、PPL 分母、事件长度和性能数据 |
| LiCoMemory | chunking/dialog_chunk_processor.py、调用它的 chunk processor | parse_dialog_turns、create_dialog_chunks、数据清洗、实际 ID 生成、时间戳、LoCoMo 转换 |
| LiCoMemory | 搜索 summary、keywords、extract、merge、similarity、graph_builder、dynamic_memory | 原批处理与增量 Prompt、schema、类型和相似度阈值、全局 Triple 与来源、持久化和重载 |
| LiCoMemory | query/triple_reranker.py、query/query_processor.py | _apply_cognirank、summary_rankings、时间差中位数、top_k、chunk_ids、seen_chunk_ids、_get_chunk_content 和 Prompt 截断顺序 |
| LiCoMemory | 搜索 LLMEvaluator、get_anscheck_prompt、recall、token_counter、latency、cost | 原始指标定义、类别、分母、数据过滤、时间测量区间、是否多次调用模型 |

提交 docs/metric_inventory.tsv。每行写论文表/图、指标、上游字段/表达式、单位、样本范围、当前输出路径、可比性、状态、缺失原因。既检查论文报告，也检查代码记录但未发表的字段。若论文和代码不同，两个口径分列。未核实的结论不得写成官方默认。

### 1.3 环境和项目布局

Conda 隔离 lico-core、em-ref 和可选 segmenter 环境。官方优先按各自 requirements/lock 安装。v3.2 候选为 Python 3.10、PyTorch 2.6.0 cu124、Transformers 4.51.3、Accelerate 1.6.0、NumPy 1.26.4。逐一验证 SDK、模型架构、Flash/SDPA、驱动和依赖兼容性。不要把 nvidia-smi 的 CUDA 上限视作已安装工具链。旧 SDK 版本仅作线索。用 conda list --explicit、pip freeze 与 smoke test 输出记录实际锁定环境，去掉带凭据 URL。跨环境只交付已版本化数据，不传依赖特定库的 Python pickle。

建议新增项目包名 lico_events，避免覆盖上游的 init、utils、config 等通用模块。分割与记忆写入分进程。旧版如存在，保留 score_token_sessions.py、score_sessions.py、token_refinement.py 作 legacy_v32_adapted 参考。移除主路径的 qwen2-only、Base、单卡和整 Session 4096 上限，不复用 legacy_v2 单归属入口。旧版 evidence_graph.py、memory_generation.py、memory_stage.py、judge_results.py 可复用经验证的部分。不要直接沿用旧的简化抽取或纯文本摘要做正式实验。

## 2　输入和不可变坐标

1. 每个 conversation 单独建图。数据准备阶段将历史与 QA、答案、gold evidence 分开。分割、构图和检索都不得看到标准答案或 gold evidence。保留原始数据时间顺序、缺失信息和图片文字描述的处理方式，并与原生转换核对。
2. 调用官方 parser 和 Chunk 构建入口，逐个对比文本、数量、顺序、原 Session ID、时间、turn 原文和 dia_id。当前公开 LoCoMo 分支依次取 2 个 turn，奇数尾部取 1 个，不能将“不同说话者”的注释当作额外筛选逻辑。若真实 checkout 有变化，按实测记录。Chunk 与新分割无关，生成一次，所有组共享。
3. 为每个原 Session 产生 canonical_text。以实际官方 Chunk 文本按顺序拼接，Chunk 之间使用一个换行，严禁 strip、二次归一化和事后修改。保存 chunk_spans、turn_spans、speaker_spans、content_spans、dia_id、分隔符位置、原文与规范化文本双向映射。原始标识用 (conversation_id, original_session_id, original_chunk_id) 命名空间。原生 chunk_id 和稳定逻辑 ID 建映射，不用动态 event_id 重算 chunk_id。
4. 统一坐标为 Python Unicode code point，[start,end) 半开区间。每个 Session 保存局部坐标，并给出对话级 global_base。对话级文本定义为依次无额外字符拼接各 canonical_text，仅用于定位，不作为跨 Session 模型输入。每个 Session 结束处等于下个 Session 起点。空原 Session 保留元数据并记录 empty，禁止生成空事件。重复 offset 可关联多条原始边界记录。
5. 每个原 Session 独立开始，清空模型上下文、KV、surprise 历史、缓冲和位置状态。开头和结尾为强制锚点，原 Session 间的边界永远存在。该策略与连续前向再强制插入边界的数值结果可能不同，标注 reset_per_original_session=true。禁止移动、删除或用短尾合并越过锚点。
6. 对非空 Session，最终有序切点为 unique({0,L} ∪ 已修正语义点 ∪ 保留的长度强制点)，内部点必须严格在 (0,L)。边界记录 reasons[]，同时记录 locomo_hard、surprise、refined、max_block、末尾 flush、字符投影冲突等。计算窗口接缝不自动成为事件边界。若官方实现本身有执行块强制边界，原样保留并单列原因。对话级另存硬边界表，包含左右原 Session ID、时间、全局位置。K 个非空原 Session、无空段时应有 K−1 个内部硬边界，动态事件数等于 K 加有效内部切点数。
7. 例：两个原 Session 分别长 100 和 80 字符，内部切点为 30、75 和 45。全局边界为 [0,30,75,100,145,180]，100 为硬边界。即使后一个模型没有任何语义切点，仍保存 [0,100,180]。
8. 每个 tokenizer 独立建 token→字符表，记录 token_id、offset、special/BOS、是否有效、是否归入原文、Unicode 重叠。索引 t 表示在 token t 之前切。对重叠字节 token 投影到下一个合法字符边界，记录原坐标、投影原因和合并结果。对中英文、emoji、换行、重复文本、不可见符号做覆盖测试。只有模型自己的 token 坐标可用于本模型诊断，跨模型和后续写入统一依赖原文字符坐标。

## 3　分割器、Refinement 与长输入

### 3.1 模型与输入约定

| 家族 | 首选测试 ID | 用法 |
|---|---|---|
| Qwen2.5 | Qwen/Qwen2.5-0.5B-Instruct、Qwen/Qwen2.5-7B-Instruct | 小模型与主实验候选，另支持 1.5B、3B、14B、32B 等实际可用指令版 |
| Qwen3 | Qwen/Qwen3-0.6B、Qwen/Qwen3-8B | 原始 Qwen3 指令后训练版本无 Instruct 后缀。检查 model card、chat template、revision，禁用思考生成。若严格要求名称含 Instruct，则只运行验证过有该后缀的指令版 |
| Llama | meta-llama/Llama-3.1-8B-Instruct、meta-llama/Llama-3.2-1B-Instruct、meta-llama/Llama-3.2-3B-Instruct | 优先以官方支持的 Llama 架构对齐，再迁移 Qwen。允许 Llama-3.1-70B-Instruct 多卡，不能称为相同的托管 Turbo 端点 |

以上为候选，不要求所有规模都跑。模型配置支持本地目录/HF ID、revision、tokenizer revision、dtype、实际 config、后端和设备映射。检查指令权重来源，拒绝意外 Base 回退。分割默认用规范化原文 causal forward，不生成文本，不添加回答前缀。若官方参考启用模板，另跑同模板的差分组，剔除虚拟 token 坐标并证明映射。生成任务采用模型真实 chat template。不要把 Summary 的模板直接用于分割。固定模型和输入以单独衡量 M/C。

### 3.2 官方实现优先与对齐

- 建立 em_native_probe，在支持架构上拦截官方函数实际输入输出，保留小样本对齐数据。建立 em_offline_adapter，复用官方分割和 refinement 函数，导出边界。可在无长期检索的普通 causal forward 上收集 logits/K，必须记录 attention_context_mode。上游完整 EM 的 KV 检索能改变后续预测，离线模式不可宣称完整 EM 推理等价。报告固定 logits/K 的算法差分和完整前向差分两层结果。
- s[t] = −log p(x[t] | x[:t])。用 logits[t−1] 预测目标 token t，交叉熵以自然对数计。分块保留上块末尾预测，防止重叠重复计分或漏算首 token。无有效前驱的 token 标 null，非有限值显式报错。保存每个 token 的实际 threshold、有效样本数、surprise、触发原因。
- 官方公开 em_llm.py 的 refinement 分支首执行块用当前块均值与 torch.std，后续按 global_remainder、n_local、n_init 等索引取历史。关闭 refinement 的分支也要单独检查。保留标准差 correction、比较符、执行块大小和掩码，逐项对照当前 checkout。v3.2 的前 256 token 滚动 z 分数、warmup 16、gamma 2 属于旧适配，不能替代官方阈值。S、SM、SC 的受控比较从同一已存初始候选出发；若原生 S 分支不同，另存 S-native。
- 公开 config/llama31.yaml 样例中 chunk_size=512、exc_block_size=512、n_init=128、n_local=4096、min_block_size=8、max_block_size=128、gamma=1.0、refine_from_layer=20、refine_with_buffer=true，文件中 similarity_refinement 默认 false。SM/SC 必须显式开启并断言真实调用。不要混淆 512 个执行 token、事件上限、原始 Chunk 和 Session 长度。冻结实际配置，额外对比匹配分割数或长度的方案。
- 官方路径核对 h_k → global_k → global_remainder[0]。所查实现使用投影后、RoPE 前的 global K，局部旋转另算。对 Qwen3 在原生 K normalization 后、RoPE 前抓取，与其原生注意力数学一致，标记移植选择。不要直接把 HF post-RoPE past_key_values 当作相同输入。用小样本 hook 比对数值和形状，核对 GQA repeat、模型设备和层顺序。
- 官方 A[b,i,j] 等于 K[b,l,h,i,d] 与 K[b,l,h,j,d] 逐元素乘积在 l,h,d 上求和，即 einsum('blhtd,blhTd->btT', K, K)。保持官方 dtype、对角和负权处理，无依据不得裁负、清零或进行余弦归一。若多卡按层算局部 Gram 再求和，需与直接 einsum 比较误差、并列情况和最终切点。性能优化与参考路径分开。
- 已查 Llama31/Mistral 配置从零基第 20 层到最后一层。32 层即 20–31 共 12 层，28 层即 20–27 共 8 层。v3.2 从 floor(0.75L) 开始，分别 8 和 7 层。对层数不够或需比例对照，显式选 profile=relative_20_of_32，从 floor(20L/32) 开始并记录具体索引。另设 native_abs20，当 L≤20 明确不适用，不得默默截成最后一层。比例方案为本项目扩展。

### 3.3 两种优化目标与搜索

- 从同一初始候选、同一 Key 图、同一 buffer 和长度策略分别运行 S（不修正）、SM（Modularity 最大化）、SC（Conductance 最小化）。分别保存 initial、refined、postprocess-final，不把 SM 的结果喂给 SC。上游若依赖上一个已修正边界决定 buffer，SM/SC 需分别维护状态，复用前向时仅共享可证明相同的底层 K/分数，按分支切对应子图。若状态反馈改变前向结果，按分支独立运行并记录差异。
- 先直接调用 similarity.py 及 segmentation.py。已查实现 Modularity 使用 4m 分母，Conductance 调用 conductance(A, communities)[0] 取两社区中较小者，再对候选位置取 argmin。其 vol_S 用子矩阵内部权重和，补量按总量减 vol_S。不要私自用 NetworkX 教科书版本或 mean 替换。分别记录论文公式、源码公式与数值差异，必要时另开 paper_formula 对照，不混入主组。论文讨论 Conductance 越小越好，算法 1 的统一 argmax 要结合目标方向理解。
- 公开 segmentation.py 按事件前一已调整点与当前 Surprise 点确定长度，在前后加入约半个事件长的上下文评估两社区。上下文可含未来 token，候选位置仍主要从前一已调整点向当前初始点枚举，range 右开，受 min_size、offset 和特殊分支约束。论文算法 1 右端可含原点。分别核对候选集合、最小间距过滤、等分并列、首末块、上块尾事件 buffer 与最终 block 构造。v3.2 的 ±32 双向扫描和全 Session 模块度不作为主方案。
- 对零权重、非有限值、空候选、长度小于 min、尾部不足、offset 边界和异常返回做明确处理。原生参考异常原样登记。工程恢复只在显式配置下保留原切点并记录 fallback_reason；出现非预期回退的结果不得贴上已对齐标签。每个切点存修正前后位置、候选范围、有效数量、目标值、位移、最终原因。目标前后比较必须同图同域，原位置未参与候选时另行诊断，不要求所有样本都改善。

### 3.4 取消 4,096-token 整段限制

用有界执行块、位置连续的上下文和官方 buffer。将原 Session 总长度、前向上下文、执行块、局部相似度图、事件长度设为不同参数。禁止仅删除旧异常、把图上限改成大整数或生成整段 N² 矩阵。按块读取，缓存未决末尾，局部图用完释放。K/V 和 GPU 工作集受窗口约束；token 记录、分割点和摘要元数据可流式落盘。Attention 内核的工作空间也要验证。长输入超出实际模型上下文时选定滑窗重算或经过验证的缓存策略，记录位置处理、有效历史长度与上下文重置。不能保证无限长语义记忆。
- 接缝前后同一 token 只计一次。不可把计算边界误当 LoCoMo 硬边界。检查原始 Session 最后余块全部 flush 后再重置。长输入长度测试至少涵盖 4095、4096、4097、8193、16384 和非整块尾巴，记录局部图最大边长及峰值，检验不截断、无重复、无漏分、输出可重放。单元测试可使用合成 token，不计入研究数据。
- 短样本下使用相同分块的官方路径差分。超长路径公开其与全上下文的差异。在相同 forward 下可一次导出 SM/SC；若希望未来无需模型重调参数，可选保存局部 K 或局部 A、上下文和索引，记录磁盘量与隐私。仅切点足以重放写入，无法由切点还原 K 或任意重算 refinement。
- 该变更只取消分割总长上限。E0 的完整摘要和最终 QA 仍受各自模型上下文限制。优先沿用官方增量摘要机制。需另加分段摘要时，在对照组使用同一预先定义策略，记录子段及提示，绝不静默截断。

## 4　持久化、解耦和恢复

### 4.1 建议数据目录

```text
artifacts/<dataset_hash>/<conversation_id>/
  source/<source_id>/sessions.jsonl  chunks.jsonl  turn_map.jsonl  hard_boundaries.jsonl
  segments/<segment_id>/manifest.json  boundaries.jsonl  tokens/  events.jsonl  metrics.jsonl  _SUCCESS
  extractions/<extract_id>/occurrences.jsonl  validation.jsonl  manifest.json
  summaries/<summary_id>/sessions.jsonl  manifest.json
  graphs/<graph_id>/native/  memberships.jsonl  evidence_edges.jsonl  manifest.json
  runs/<run_id>/resolved_config.json  upstream/  trace.jsonl  retrieval.jsonl
                 answers.jsonl  judges.jsonl  metrics.json  errors.jsonl  checksums.json
```

源数据不得写入仓库。每个目录有独立版本、父哈希、输入与输出摘要、行数、schema_version、code_sha、config_hash、创建时间、状态、覆盖清单。使用规范 JSON 排序与 SHA-256。分割身份包含 source_id、模型与 tokenizer 精确 revision、序列化模板、上下文/位置策略、层与 K 位置、dtype/数值策略、完整阈值与分块、指标和搜索实现、官方版本。human alias 只供阅读，例如 q25-05b-sm、q3-06b-sc、ll31-8b-sm，严禁仅凭文件名读缓存。每个 conversation 可以保留任意多个模型结果。每次重跑分配 run_id，结果哈希与运行记录分离，记录真实输入产物 ID。

每个 Session 的 boundaries.jsonl 一条，以下是结构示意，示意哈希和数字不得当真值。序列化时保留实际完整哈希、全部位置和原因。

```json
{"schema_version":1,"conversation_id":"c0","original_session_id":"s1","source_hash":"<sha256>","text_hash":"<sha256>","segment_id":"<hash>","mode":"SM","global_base":0,"char_length":100,"token_count":52,"initial_token_cuts":[17,40],"refined_token_cuts":[16,38],"initial_char_cuts":[33,79],"refined_char_cuts":[30,75],"final_char_bounds":[0,30,75,100],"hard_char_bounds":[0,100],"token_trace":"tokens/s1.jsonl.gz","boundary_trace":"debug/s1.jsonl.gz"}
```

- 每个 event 存 event_id、父 Session ID 与时间、local/global span、text_hash、相关 turn/dia_id 和 chunk_id。event_id 绑定 source_id、有效分区和区间。动态 Session 的时间沿用原时间，不伪造新的时间间隔。分割文件完全不依赖 summary、triple、GPT、QA 模型。
- tokens 明细保存原始 token index/id、offset、effective_history、NLL、surprise threshold、valid mask、候选标记、chunk/block 索引、窗口去重掩码；边界调试文件保存每种原因为何保留或拒绝。允许压缩，默认不保存全模型 KV。长日志分片，保存校验和。
- 重放端只有 source 和 segment 两套数据就能生成写入用 events。纯 CPU 回放不导入 torch/transformers，不联网、不加载分割模型。重新校验 source、文本、原 Session 名单与顺序、完整硬边界、严格递增以及拼接逐字符相同；错误即拒绝。加载已存字符边界时不得用写入模型重新 tokenize 来改变分割点。
- 原始 E0 直接使用硬边界，独立形成 original 产物。E1 等直接指定某次 segment_id。每份产物按会话/原 Session 原子提交，临时文件、进程锁、校验和、完成标记和失败清单，断点续跑仅算未完成记录。中断长 Session 可从该 Session 开头重算并记浪费耗时。不得混用部分 pilot、残留旧输出或两个模型的切点。禁止多个 rank 重复写同一行。
- 复用规则：换分割模型仅重算切点、受影响的事件摘要、关联和下游结果。换 Summary 只重算受影响摘要和相应索引及下游。换抽取模型重算原 Chunk 事实和依赖它的图；若上游摘要使用事实，摘要依赖须反映真实调用链。换 Judge 仅重评答案。换查询不重建图。相同原始 Chunk 的抽取键包含原始 ID/时间/正文与实际 Prompt、模型 revision、模型参数、schema、解析版本，不含动态 Session。已验证来源不变时可复用其 embedding。以真实调用图做失效测试。

## 5　记忆构建和检索

### 5.1 恢复原生行为

- 保留 E-native 原版无 evidence 的构建检索入口和日志，作可选端到端差异检查。E0 和 E1 采用同一份扩展抽取结果。先固定一个 profile，默认 GPT/GPT，允许两者独立选模型。Summary 只使用所在事件精确区间，原生关键词、时间、更新逻辑、实体属性一并保留。原版按 Chunk 更新时按事件内 Chunk 交集片段顺序增量更新，不能把跨界 Chunk 两侧正文同时写给两个摘要。保留来源说话者作显式元数据，缺失时不猜。记录更新次数与实际输入摘要。分割器与生成模型可完全不同。
- 真实抽取 Prompt/schema 在原字段上扩展 evidence[]，保留原实体类型、关系描述、权重、时间、原文来源及解析器实际字段。若上游格式不是 JSON，设计无损适配和回写测试。不能用 v3.2 简化 schema 替代正式检索。原 Chunk 一次抽取，重复候选先保留 occurrence，再按原版语义/类型规则合并。若上游抽取依赖动态摘要，改用相同冻结的原始上下文并记入方法差异，或另设非共享对照。
- 每条事实返回最短充分逐字引文和重复文本出现序号 occurrence（从 0 起）。允许多引文。程序精确匹配原 Chunk 字符串，转为 Chunk 局部、原 Session 和全局区间。无引文、重复不消歧、越界、非逐字、非法 JSON 或截断应记录失败；保留合法缓存，按统一重试策略处理，禁止自动整 Chunk 归属或换模型。允许合法空事实列表，统计空抽取率。存在引文不保证支持事实，另行抽查语义、指代和否定。
- 构建顺序为不可变原 Chunk → 抽取 occurrence → 证据定位 → 每种分割独立关联 → 上游语义去重并保留来源。合并顺序可按官方实现适配，但必须证明来源映射未丢失。避免生成逐次“新的事实”来解释同一份抽取。

### 5.2 四种不同的去重与关联

1. Chunk 只有一份原文和稳定 ID。Session–Chunk 按正长度交集建多对多 membership，保留交集区间和比例。一个 Chunk 可横跨任意多个事件，不能只设左右两个字段。
2. 每次抽取产生唯一 occurrence_id，保存 triple_id、chunk_id、原时间和 evidence_id[]。同义 Triple 节点可合并，同一事实不同时间/说话者/否定状态不能仅靠文本相似度误合。保留所有来源。相同 (triple_id,session_id) 用一条逻辑边索引所有 occurrence 与引文。不同 Session 的边不能合并成一条。
3. occurrence–Session 按每段 evidence 与事件正交集连接。若一个事实需两侧共同支持，记录 partial_support、各段覆盖、必要证据集合；不能断言两侧各自独立蕴含整条事实。节点到多个 Session 的关系可由 occurrence 投影。不得用全局 session_ids × chunk_ids 笛卡尔积。保留原 Chunk ID 以恢复完整正文。
4. 检索时只允许存在证据的 (session, triple, occurrence, chunk) 直接路径。跨 Session 扩展若由上游明确允许，另标扩展来源。上游已有 seen_chunk_ids，沿用它。新增工作是校验路径和避免重复计分。保留所有可审计路径，但同一条路径重现不改变分数或 Top-K。

例：C7 前半提到 Osaka，后半讨论工作。S1、S2 均关联 C7。旅游事实只连 S1，工作事实只连 S2。若相同旅游事实又来自 S3 的 C19，则合法来源是 (S1,C7)、(S3,C19)，禁止生成 (S1,C19)、(S3,C7)。若两个有效路径对 C7 得分 0.82、0.74，建议取 0.82，Prompt 只含一次 C7。保存两个路径及对应证据以供 Demo。此规则不等同于删掉低分事实。

### 5.3 CogniRank 接入验收

- 先保存原生候选与分数。检查原版如何取 summary、triple、time 和中位时间差。不能假设它严格逐层剪枝。将临时的单 session_id 替换为合法来源上下文，保留单路径计算公式、权重与候选生成。归一化和时间尺度在原版候选粒度统计，防止展开路径人为改变中位数。尤其注意去重事实的多源时间。
- 建议同一 Triple 候选按合法来源最高分排序，保留其来源表，再对 (triple,chunk) 仅使用通往该 Chunk 的有效分数，不把最佳 Session 的分数广播给其他来源。若原版按排好序的 Triple 首次命中依次发出 Chunk，优先保留该顺序与原 tie-break。显式 max 聚合若改变原顺序，独立标注为 rank_variant，E0/E1 同用并另做原生顺序回归。不要让重复路径占满 Top-K 再去重。上游若无 Chunk 分数，不要编造“原版 Chunk 分数”。
- 原样保留 BGE-M3、原索引与召回形态、Prompt 排版与预算。v3.2 的候选 top_k=5、top_k_triples=20、top_chunks=15、top_summary=1、summary_weight=0.2、max_token_for_local_context=4800 须以实际配置和调用方为准。保存截断前候选与最终进入回答 Prompt 的原始 dia_id/片段。合并前后、重载前后来源一致。只有独立 JSON 图不能算已完成。

## 6　模型部署和 GPU 调度

- 所有四个本地环节均支持 Instruct 和多卡。配置 model_id、resolved_revision、dtype、device_ids、parallelism、replicas、devices_per_replica、max_memory、backend、batch、offload、seed、模板和 decoding 参数。允许已有本地权重，按目录和配置校验指令模型身份。支持自动检测资源并输出实际 hf_device_map 或 TP 拓扑。不得把单卡作为功能限制。多卡不保证更快。
- 首选独立副本并行。7B/8B 可每卡一份，按 (conversation,original_session) 或预计 token 量分片，严禁拆开单个有状态原 Session 在不同 worker 无状态重置。10 组对话可动态负载均衡。摘要按事件独立并行，事件内增量更新顺序固定。抽取按原 Chunk 分片。可顺序复用同一批 GPU，不必让所有模型同时常驻。
- 大模型支持跨卡分层（Accelerate device_map、显式 max_memory）或验证过的 tensor parallel。70B BF16 仅权重约 140 GB，额外预留 KV、工作区、缓存与通信，按实际拓扑和 pilot 选择，例如 4×80GB 分层起测，允许两组副本。不能对分片模型再调用整体 .to('cuda')。注意 input embedding、lm_head 和各层 K 可在不同设备。分割后端必须能正确导出原始 logits 与 K；仅文本生成 API 不可冒充支持该接口。TP 要验证 head 分片、重复 KV 和求和是否正确。Summary/Extraction 可用 HF 或另行验证的本地服务。多卡日志记录各 rank、每卡峰值与全任务墙钟。
- 默认 GPT 沿用 gpt-6.2-sol 配置占位，先核实账号可调用模型 ID、SDK 参数和实际定价。不可用时报告并使用用户明确选定的替代，在两组一致执行。Query、Answer、Judge 独立路由，Summary、Extraction 分别支持 GPT/本地，禁止隐式回退。保持 Judge 原 rubric、盲评、low、max_completion_tokens=128，无 512 下限，截断计失败，只有明确改为 256 才重评并单列。只接受规范 yes/no，不能把空响应、截断和异常当 no。禁用重复内置 Judge。对付费全量单设显式开关，校验预计请求数与费用上限。
- 本地生成在模型实际模板下验证 EOS、padding、JSON、空输出和长度。记录输入及输出 token、实际停止原因。模型默认生成参数按模型卡与 pilot 固定，不强制不同模型使用互不兼容的参数。同一实验对内必须相同。原生成接口的 4096 预算与分割长度无关。

## 7　逐步性能、原论文指标和可复现数据

### 7.1 性能记录协议

每次运行保留原始上游文件及其校验和，在新目录写标准化指标，保留原字段映射。禁止直接覆盖上游结果。运行清单记录时区、UTC 时间、硬件/CPU/RAM、可见 GPU UUID/互联、驱动、实际 CUDA、精度、Attention backend、并发、模型加载和预热、配置与所有父产物。每个 stage/子步骤/单条 API 请求及失败尝试有可串联的 trace_id、span_id、parent_id。表中步骤应可单独汇总，融合 kernel 无法拆分时记录 composite 与 unavailable_reason，禁止编造细分耗时。

| 阶段 | 必存子步骤与专有字段 |
|---|---|
| 数据 | 下载或读取、转换、parse、原生 Chunk、dia_id 对齐、序列化、hash、校验、读写 bytes |
| 模型准备 | 权重获取、加载、跨卡放置、预热分开计时，首次和稳定态分列 |
| 分割 | tokenize、拷贝、forward、lm_head/NLL、threshold、K 抓取、跨卡聚合、建图、M 和 C 搜索分别计时、约束后处理、Unicode 投影、写盘 |
| 分割重放 | 读盘、校验、事件物化、硬边界数、有效边界数、重复合并数，分割 forward 次数必须为 0 |
| 记忆写入 | 摘要初建/更新、Prompt、推理、解析、抽取、引文定位、失败修复、membership、证据边、类型/语义去重、embedding 分类型、索引、建图、持久化、重载 |
| 检索与回答 | Query 解析、实体、embedding、各层候选、时间与语义打分、重排、路径过滤、Chunk 去重、Prompt 拼装和截断、Answer 请求/生成 |
| Judge 与评测 | rubric 构建、Judge 调用、格式判断、重试、F1、Recall、分组汇总、写入和报告 |

每条 trace 至少记录 run_id、group、stage、operation、conversation_id、原 Session/事件/Chunk/QA ID（按适用）、model_id/revision、worker/rank、batch_id、attempt、status、error_type、cache_hit、start_utc、end_utc、elapsed_ms、queue_ms、retry_wait_ms、gpu_ms、cpu_ms、各设备 peak_allocated/reserved、主机峰值、input_tokens、output_tokens、reasoning_tokens、cached_input_tokens、processed_tokens、unique_tokens、tokenizer_id、bytes_read/written、请求 ID、finish_reason、费用及来源。费用单价可配置，未核实时填 null。API 推理 token 若含在 completion 中不得重复加。不可得字段填 null 及原因，不能用 0 冒充。对话、答案、证据保存在受控研究产物，性能日志只写 ID/哈希。

测量口径：
- 同机墙钟用 perf_counter_ns，CUDA 采用各卡正确 stream 的 events 与阶段边界同步。异步 API 分离排队、网络调用、重试退避。聚合以最早开始到最后完成计真实墙钟，另报任务秒数之和、有效并发、GPU-hours 与吞吐。父区间与重叠子区间不可直接相加。分批推理保留 batch 时间，摊销值明确标 estimated。跨设备时钟不得直接相减。记录 profiler 开销，正式计时避免每个 token 都同步。
- 每步汇总 count、成功/失败、缓存命中、总计、均值、中位、P95、最大、tokens/s、items/s、GPU 峰值、冷启动和稳态。中断重跑记录失败工作量。端到端分别给出不使用现有缓存的独立构建、跨组共享后的实际新增耗时和纯回放耗时。共享 forward 只记一次，SM 和 SC 各自增量另列。计费分真实与假设，未发请求的缓存命中费用为 0。
- 同时保留模型自有 tokenizer 的 token 数、统一参考 tokenizer、字符数、窗口重叠重复 token 数、有效预测 token 数。分割是 forward，生成输出 token 为 0，不把输入 NLL 误记为 decode。QA 与 Judge 独立计量，不能混入记忆构建成本。

### 7.2 原论文与扩展指标

**LiCoMemory**　核对实际服务器论文版本的主表、消融与效率表。保留原版 Accuracy、Recall、分类表现、查询时延和检索量，原评测脚本原样跑一份。保留 K_G（每 Session 构建 token）、T_G（每 Session 处理时延）、K_R（回答所用检索 Prompt 输入 token）、T_R（查询延迟）。核对原统计是否含 generation 和增量更新，原口径原名保留。此次为批量 LoCoMo，另报按原始 Session 分母、动态事件分母、全对话及全量绝对总数、包含/不含分割、纯检索与含回答端到端时延。不同测量方式不得冒充论文实时更新实验。完整保留原版可用检索量字段和 token 明细。

**EM-LLM**　保留可观察的 token NLL、surprisal、阈值、初始及修正后块长度、PPL=exp(有效 NLL 总和/有效预测 token 数)、分割数量、Modularity、Conductance、I/IS（同口径的社区内外相似度比）、计算耗时及显存。区分每步局部优化分数和共同评价窗口上跨方法可比的分数。I/IS 按所用论文公式和官方实现分别标记求和/均值、head、层和聚合方式，零分母记录 undefined。若对照原论文相对随机分割结果，固定随机种子、重复次数、相同块数与长度分布，分别报告绝对值和相对差。不同前向条件下 PPL 和分割质量不可等同。相同前向的 SM/SC 应共享 NLL，不能据此宣称优化改变 PPL。原版检索缓存命中、长上下文生成、LongBench、∞-Bench、人工事件边界距离等在本任务未启用时，在 inventory 标 N/A 并写原因。不得从 LoCoMo 原 Session 锚点伪造人工边界 F1。

**本项目新增**　硬边界保持率、事件长度分位数、语义/强制切点比例、接缝切点、边界位移、跨 Chunk/跨 turn 比例、Shared Chunk 比例、每 Chunk 事件数、Triple 多归属率、无效 quote 和空事实率、去重前后节点/边数、合法与拒绝路径数、去重节省 token、按最终 Prompt 计算的 gold dia_id Recall、F1、QA 类别、检索命中但回答错误率。一个 turn 仅部分进入 Prompt 时另报部分与完整覆盖。无 gold evidence 的题目单列，报告分母、限制与缺失，不能以 Session 命中代替。逐题保留问题 ID、原生类别、候选路径、各分项分数、最终证据、回答、Judge 原始结果和解析状态。QA 标准答案仅在评价阶段关联。空答案不得当作成功。逐题配对并按 conversation 做 bootstrap，记录种子、有效样本数与置信区间，说明对话数量限制。

## 8　实验与命令契约

| 组 | 边界 | 关联与控制 |
|---|---|---|
| E-native 可选 | 原始 | 未改 LiCoMemory，核对原始输出，不与 E0 混名 |
| E0 必跑 | 仅原始硬边界 | 同一份扩展事实与证据、相同摘要策略及检索 |
| E1-M 必跑 | 硬边界 + SM | 证据级关联，主模型建议 Qwen2.5-7B-Instruct |
| E1-C | 硬边界 + SC | 仅换优化目标，保存独立切点，E0/E1-M 后评价 |
| E2 | 同 E1-M | 继承全 Chunk 归属，仅作证据机制消融 |
| E3 | 强制对齐 Chunk | 记录边界移动、碰撞和数量变化 |
| E4 | 硬边界 + S | 共用初始候选，隔离 Refinement |
| E5 | 每原 Session 同数量均匀切分 | 按 E1-M 实际投影后事件数，固定参考 tokenizer 和 Unicode 规则 |
| E6 | 换 Instruct 分割器 | 同一写入和 QA 模型，比较 Qwen2.5、Qwen3、Llama 及规模 |

在本地分割阶段可先批量保存所有指定模型 S/SM/SC，首轮全量写入和付费问答只做 E0/E1-M。不同后端 Summary/Extraction 另设 profile，先单独更改一个环节。E0 对 E1-M 估计动态组织整套方法的影响，E2、E4、E5 分别检验证据关联、边界修正、数量效应。保留官方原始题目和可比过滤规则，尤其记录 adversarial 类别是否纳入。禁止用测试 QA 标签调 gamma 或层数。

以下为服务器需要实现的目标 CLI，参数可按现有仓库命名映射，最终 README 必须给出实际执行过的命令。所有阶段允许 --config、--conversation、--resume、--dry-run 和独立输出目录。segment 只能读取 source，replay 不依赖分割模型。输出 manifest 给下游，不能靠“最近一次运行”猜路径。

```bash
python -m lico_events audit --config configs/server.yaml
python -m lico_events prepare --config configs/server.yaml --conversation c0
python -m lico_events segment --config configs/server.yaml --conversation c0 --profile q25_7b_inst --modes S SM SC --resume
python -m lico_events segment --config configs/server.yaml --conversation c0 --profile llama31_8b_inst --modes S SM SC --resume
python -m lico_events replay --source "$SOURCE" --segments "$SM_MANIFEST" --out "$E1_EVENTS"
python -m lico_events replay --source "$SOURCE" --mode original --out "$E0_EVENTS"
python -m lico_events extract --source "$SOURCE" --profile "$EXTRACT_PROFILE" --out "$FACTS"
python -m lico_events summarize --events "$E1_EVENTS" --profile "$SUMMARY_PROFILE" --out "$E1_SUM"
python -m lico_events build --source "$SOURCE" --events "$E1_EVENTS" --facts "$FACTS" --summaries "$E1_SUM" --out "$GRAPH1"
python -m lico_events query --graph "$GRAPH1" --questions "$QUESTIONS" --out "$QA1"
python -m lico_events judge --answers "$QA1" --gold "$GOLD" --out "$JUDGE1"
python -m lico_events report --runs "$RUN0" "$RUN1" --out "$REPORT"
python -m lico_events demo --runs "$RUN0" "$RUN1" --offline
```

命令中的变量由实际 manifest 明确解析。另提供 scripts/pilot.sh、scripts/segment_all.sh、scripts/run_pair.sh、scripts/replay_only.sh、scripts/report.sh，支持环境切换、失败即停、记录实际命令和运行环境。run_pair 对 E0/E1 各执行 summarize/build/query/judge，复用 FACTS。默认不付费，付费选项写在运行说明并显式传给涉及 API 的命令。

## 9　逐步验收与停止条件

| 里程碑 | 最小证据 | 失败处理 |
|---|---|---|
| A 源码审计 | 两仓版本、真实调用图、指标清单、原生样例 | 标差异，不虚构 API |
| B 数据 | 官方逐 Chunk 对齐，原文无损，dia_id 映射审计 | 列出首个差异，修 parser |
| C 分割 | 官方支持模型同输入差分 + 目标 Instruct 真实前向 + SM/SC 结果 | 逐层定位 logits、K、图、候选、目标、切点。未通过不得标复现 |
| D 重放 | 关闭网络且禁止加载模型，重放三个模型产物，逐字符、ID、硬边界和哈希一致 | 拒绝错误缓存并指出父依赖 |
| E 构图 | 同一真实跨界 Chunk、多个引文、重复事实、跨事件支持和持久化重载 | 不得退回整块归属 |
| F 检索 | 实际上游索引和 CogniRank 产生回答 Prompt，原序去重和多路径过滤测试通过 | 逐项对照 E-native 和 E0 差异 |
| G 评测 | 同一真实 conversation 的 E0/E1 全 QA、逐题证据、有效评价数和成本 | 修复失败并恢复，不跳过失败题 |
| H 全量与 Demo | 10 组各自独立、聚合可回溯、清洁环境重放和现场样例 | 区分已跑与未跑，不填模拟分 |

专项测试至少包括：
- 使用官方函数在相同 float32 小图上核对两目标的每个候选分数、选择方向、端点和 tie；先给出数值容差，例如 atol=1e-6、rtol=1e-5。真实 BF16 另行记录误差，不能靠放宽容差隐藏切点偏差。对全零、负权、非对称、单 token、全同分、短尾、缓冲跨块和多层 GQA 分别测试。验证固定 K 时拼接点积等价于逐 head 求和。
- 逐字符映射、原 Session 边界不可移动、同一位置多原因、极长 Session、连续重复引文、证据刚好贴边、两个不连续证据、一个 Chunk 横跨三个事件、同 Triple 跨不同原时刻、非法笛卡尔积拒绝、重复路径对唯一结果无影响。保留原始 QA 顺序和问题 ID。
- 在可用设备上分别跑单卡、双卡分片、双副本和一个超过单卡显存的模型（资源允许时）。验证不同分片不丢任务、不重复请求，捕捉浮点差异，人工核对失败原因。模拟进程中断、缓存损坏、模型更换、Prompt 变更、source 改一字符、API 截断、错误引文、Judge 无效响应和恢复。
- 测试切换模型后仍可读取旧切点，并将同一个 SM 产物分别接 GPT 或本地写入；固定抽取 profile 的 E0/E1 新增抽取调用为 0（已有完整共享缓存后），核对调用日志。未产生的性能字段标原因。输出每组完整性检查与缺失列表。
- Demo 从实际保存结果中选择成功与失败案例。可切换模型、S/SM/SC、原始硬边界；展示相同原文的惊奇度曲线与阈值、移动前后位置、共享 Chunk 与引文、原始/动态摘要关键词、点击 Query 查看候选分数、去重、最终证据和逐步耗时。使用预计算缓存做现场交互，明确标注回放；另提供可真实运行的小样本路径。不能只放总分。

## 10　交给用户的产物与证据标准

提交源码和上游补丁、README、真实环境锁、示例配置、测试脚本与日志、审计矩阵、不可变切点包、调用与性能明细、逐题结果、图与索引重载说明、对照表、失败案例、Demo、论文写作素材。每次报告按“已实现、已运行、已验证、未完成”分别列出，附实际路径和命令。引用固定版本源码行号，不以 README 示例推断真实实验。所有未跑结果留空。论文将新增规则标为项目方法，避免将借鉴方法或原有去重声明为原创。

### 一手资料与代码核对入口

- LiCoMemory 论文 https://arxiv.org/abs/2511.01448 和仓库 https://github.com/EverM0re/LiCoMemory ，方法 §3、实验 §4，重点核对实际版本的效率与评价表。
- EM-LLM 论文 https://arxiv.org/abs/2407.09450 和仓库 https://github.com/em-llm/EM-LLM-model ，方法 §3.2–3.4、算法 1、实验 §4.2–4.3。仓库同名配置与论文表格分别核查。
- LoCoMo https://github.com/snap-research/locomo ，核对原数据版本、dia_id 和评测过滤。
- 模型 ID 参考 https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct 、https://huggingface.co/Qwen/Qwen3-0.6B 、https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct 。配置锁定到服务器实际下载版本。
