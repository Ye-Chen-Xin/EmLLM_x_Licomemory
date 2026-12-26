# LiCoMemory × EM-LLM

在本目录执行命令。上游只读使用 ../documents/LiCoMemory-main 和 ../documents/EM-LLM-model-main。实现范围是离线分割、消息级后处理与 E0/E1-M 实验链路。[本地分割示例](../README.md#查看本地示例)可通过 `python3 -m scripts.segment_viewer --root examples` 查看。仓库只保留目录结构，示例和实验数据由本地提供。

[功能索引](../README.md#功能索引) · [参数建议](../README.md#参数建议) · [消息级后处理对比报告](docs/message_parameters.md) · [按参数运行](docs/message_postprocess.md#按参数运行)

## 环境与检查

```bash
cd code  # 从仓库根目录进入
conda activate "$PWD/.envs/lico-core"
bash scripts/check_env.sh
python -m lico_events audit
python -m pytest -q
python -m scripts.probe
bash scripts/pilot.sh --dry-run
bash scripts/run_pair.sh --dry-run
```

两个前缀均为 Python 3.10.19、torch 2.6.0+cu124、NumPy 1.26.4、Accelerate 1.6.0。主环境 Transformers 4.51.3。原版 EM 对照用 .envs/em-ref 和 Transformers 4.41.0。因磁盘空间紧张，主环境复制本机既有 PyTorch/CUDA 运行库，em-ref 通过项目内软链接共用这些库。不要单独移动前缀或在 em-ref 原地升级 torch。只安装了上游分割、记忆和验证所需依赖，未安装 LongBench 等评测栈与 spaCy 模型。locks/ 有实际 conda explicit 和 pip freeze。另建环境可用以下命令，需足够空间和软件包网络。

```bash
e=lico-core  # 或 em-ref
conda create -p "$PWD/.envs/$e-new" --file "locks/$e.conda"
.envs/"$e-new"/bin/python -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
.envs/"$e-new"/bin/python -m pip install -r "locks/$e.txt"
```

**主机跨卡告警**。主机看到八张 A800 80GB。docs/peers_repeat.tsv 按源、目标、驱动报告可访问、实际错误整数数目排列。三组不同输入下，0–3 内部以及 4–7 内部合计 24 个方向发生错误。先前单一重复序列检查可能漏检。原因尚未定位，建议管理员复查平台配置。当前默认只用首张可见卡，单进程跨卡会先验证所有指定方向，失败即停止。多卡可让各进程独占一张卡处理不同对话。只有在确认模型能放下时才用分层，设置 profile 的 parallelism 为 layer_shard、max_memory 为逻辑卡号到显存上限的映射。优先用 CUDA_VISIBLE_DEVICES 限制可见设备。0 和 4 的小模型通过不等于大模型已验收。

```bash
OMP_NUM_THREADS=1 python -m scripts.check_peers
CUDA_VISIBLE_DEVICES=0,4 python -m scripts.probe cuda
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 .envs/em-ref/bin/python -m scripts.em_native_probe
```

## 接入本地文件

默认配置 configs/server.yaml。模型路径为 models/ 下的完整仓库 ID，支持将目录软链到其他卷，或用 profiles 中的 path 覆盖。数据路径为 data/locomo10.json，要求原始 JSON 数组。当前卷只剩约 6 GiB，建议权重和大型产物放另一卷。下面仅为示例，项目不会自动下载文件。

```bash
mkdir -p models/{Qwen,BAAI,meta-llama}
ln -s /实际路径/locomo10.json data/locomo10.json
ln -s /实际路径/Meta-Llama-3-8B-Instruct models/meta-llama/Meta-Llama-3-8B-Instruct
ln -s /实际路径/bge-m3 models/BAAI/bge-m3
```

本地权重需要完整 Hugging Face 配置、分词器、聊天模板和权重分片。加载仅允许本地文件。请核对指令权重来源，程序检查名称、模板、架构及文件哈希，无法凭目录证明训练来源。revision 默认记录整个目录的摘要，可填首次 manifest 里的 resolved_revision 强制锁定。Qwen3 生成关闭 thinking。默认零基层 20 起，较浅模型可以显式选择 segment.layer_policy 为 relative_20_of_32。

## 首轮运行

```bash
CUDA_VISIBLE_DEVICES=0 CID=c0 bash scripts/pilot.sh
CUDA_VISIBLE_DEVICES=0 python -m scripts.postprocess_messages
python -m scripts.view_segments --compare --session D1
# 需要另一个分割器时，先接入对应目录
CUDA_VISIBLE_DEVICES=0 PROFILE=llama31_8b_inst bash scripts/pilot.sh
# 多副本示例，每卡一个独立进程，共两组对话
GPUS=0,1 COUNT=2 bash scripts/segment_all.sh
```

c0 为数组下标 0。pilot 依次准备 source、questions、gold，按配置的 `segment.modes` 分割（默认 SM）。此时没有切 LiCoMemory 文本块。单独运行 `scripts.postprocess_messages` 按 `postprocess` 设置做单次 Greedy 评分，默认每侧 2 条。更换 YAML 时，给后处理传入同一个 `--config`。每个阶段接受 --config、--conversation、--out、--resume、--dry-run。脚本用 CONFIG、CID、PROFILE 选择输入。dry-run 只打印调用路径。以下为已有 Qwen 固定块 SC 结果的回放示例。

```bash
R=artifacts/v3.0.0/c0
python -m lico_events replay --source "$R/source" --segments "$R/segment/q25_7b_inst/SC" --out "$R/q25_7b_inst/E1-C/events" --resume
```

路径可指目录或 manifest.json。每份 manifest 内含版本、父 ID、配置、内容及 SHA256。分割分 Session 原子保存，重启时只计算未完成 Session。重放无需模型或 torch。结果目录不匹配时拒绝覆盖，可切换 --out 或配置 output。抽取、摘要及问答使用响应缓存。并发按目录加锁。图在 graph/manifest.json 内保存节点、关系向量、来源、摘要和块，query 在新进程重载。trace.jsonl 只记步骤与性能，响应缓存、报告和其他产物含对话，需限制访问。

## 记忆和评测

[下游参数与原版对照](docs/licomemory.md) · [Prompt 全文](docs/licomemory_prompts.md)

有 SM 分割结果后，在 code/ 下运行。下游会执行消息后处理或校验已有缓存，按完整消息生成事件，保留共享消息。每个最终事件生成一份摘要。LiCoMemory 在原始 Session 内按顺序每两条发言切成一块，每块抽取一次实体和关系。两组在抽取前检查同一份 `output/<对话编号>/facts/manifest.json`，完整且匹配时直接复用。跨事件块中的实体和关系同时关联这些事件，各组单独建图。已有原始 SM 回放不会被覆盖。

```bash
CID=c0 bash scripts/downstream.sh --events-only --offline
CID=c0 bash scripts/downstream.sh --dry-run
```

默认抽取和摘要采用本地 Llama 3 8B Instruct，向量采用 BGE-M3，查询和回答使用 GPT-4o-mini，判分使用 Llama-3.1-70B-Instruct-Turbo。云端会发送原文或评价内容，默认关闭。启用前需核实服务端模型 ID，配置 OPENAI_API_KEY、LLAMA_API_KEY、LLAMA_BASE_URL、各云端 profile 的 verified 和 usd_per_million、runtime.allow_paid_api、max_requests 和 max_usd，并显式传 --allow-paid。脚本按 output/billing 预留请求和估算费用。判分只接受 yes 或 no。metrics.json 和 index.html 记录按类别及逐题结果。

## 验证边界

* docs/audit.json、upstream_audit.md、metric_inventory.tsv 记录上游审计与方法差异。docs/environment.log 和 locks/ 记录实际环境。
* docs/tests.log 覆盖官方 Chunk、Unicode、空会话、损坏缓存、合成 4095/4096/4097/8193/16384/16601 token、固定图、证据与多路径、严格 Judge、报告。在临时目录用随机小模型执行完整分割 CLI，移走权重后重放三个模式。构图检索回归使用固定模型响应和测试向量。
* docs/cpu.log、gpu.log 对比三种随机模型的整段与分块 NLL。docs/em_native.log 记录原版 patch_hf 随机 Llama 两层、两个 64 token 块的 K、图和 M/C 搜索对照。未覆盖真实指令权重、长期 KV 或完整性能基准。
* 尚未实跑真实 LoCoMo、BGE 检索、付费接口、70B、全量及跨对话置信区间。现有报告为离线 HTML，部分细粒度 CUDA、I/IS、论文原版评测及次级消融仍待补齐。不得将测试夹具作为论文分数。

## 分割实验 v3.0.0

历史 Qwen 固定块队列使用 `configs/q25_fixed.yaml`，输出到 `artifacts/v3.0.0`。当前主配置输出到 `artifacts/v-default`。旧结果位于 artifacts/v1.0.0 和 artifacts/v2.0.0，各版本直接存放 c0 至 c9 和 q25_logs。已完成的 v1.0.0 和 v2.0.0 根目录包含 version.json、原始配置 original_config.yaml 和更新路径后的 server.yaml。查看实际模型请使用 manifest.json 中 config.profiles.segment.id。旧缓存保留原代码哈希，读取请使用 replay，避免原地续写。

gamma=3.0，min_block_size=8，max_block_size=512，first_event_min_tokens=16。每个原始 Session 的前 16 个 token 参与 NLL 统计，禁止在 t<16 处切分。双向搜索会在候选范围内应用首段保护。t 为右侧第一个 token，字符切点取它的起始 offset。执行块接缝不重复保护。设置 first_event_min_tokens=0 可关闭。该规则没有增加词内切点过滤。

用 bash scripts/q25_queue.sh 启动新配置队列，使用 python3 scripts/q25_progress.py artifacts/v3.0.0 查看进度。无参数进度脚本仍指向旧队列。

v3.0.0 的 exc_block_size 为 2048，n_local 为 4096。S 直接保留初始点，SM 和 SC 分别用上游 Modularity 和 Conductance 评分。search_policy 为 bidirectional，search_radius 为 16，包含原点。子图沿用上游公式，按前一个修正点与当前原始候选的间距向两端各扩半个间距，截在母图内。候选受子图边缘、执行块边缘、首段保护、前一修正点和下一保留候选的最小间距约束。并列时优先位移小的位置，再取靠左的位置。debug.search 中的位置相对执行块起点，first 包含、last 不包含。search_policy 设为 native 可使用原单向搜索。修改实验配置后使用新的输出目录。

查看示例用 python -m scripts.view_segments --version v3.0.0 --model 7b --session D1 --inline，也可以用 --compare --baseline v2.0.0 比较。v2.1.0 保留参数快照，未进行全量分割。

## SMC 联合边界优化

独立配置、算法和回放示例见 [SMC 使用说明](docs/smc.md)。

## 对话切点可视化

在本目录运行 `python3 -m scripts.segment_viewer`，浏览器打开 http://127.0.0.1:8765/ 。
远程运行时可在 VS Code 转发端口 8765，或使用 SSH 本地端口转发。
可用 `--root artifacts --port 8765` 指定结果根目录和端口。服务只监听本机，
切点查看和关键词检索只需 Python 标准库及本项目。新增实验后刷新浏览器即可。

- 默认对比 v3.3.1 和 v3.3.2 的 message_C / SMC_RATIO / c0 / D13。
  取消同步可独立选择两组对话和 Session。选择“全部”可浏览整段对话。
- 相同对话、Session 和原文可叠加或并排查看。叠加时蓝色 A、橙色 B 为独有切点，
  紫色 AB 为共同切点。轨道按字符位置排列，点击跳转，悬停查看从 0 开始的偏移。
- 统计默认针对所选范围，可勾选整段对话单独扩大统计范围。沿用
  `scripts/report_v331.py` 的文本边界口径，排除 Session 首尾，按总切点数计算占比。
  差值为 B 减 A，占比差用百分点。PPL 按有效 token 加权汇总 NLL 后取指数。
  高亮仅表示句末、换行、轮次对齐率较高或不良切分占比较低，无法判定语义质量。
  比较不同原文时，指标也受文本差异影响。
- 版本总览从各组首份结果提取分割参数，按版本合并各参数的取值集合，与上一可用版本比较。
  实验组、模型、方法与方法覆盖项不计入主表。展开版本后可选方法，点击 A 或 B 载入样本。
  当前参数表取自所选 manifest 的分割、模型、运行配置和当前方法覆盖项。
  载入详情时校验 manifest、原文及边界。每次加载页面时重新扫描结果目录，浏览器缓存最近访问的结果。
- 原文切点区可按左偏移、右偏移、未偏移和无偏移记录筛选。方向按各组搜索记录中
  selected − initial 的 token 差判定，悬停查看偏移量。强制分块及缺少对应搜索记录的
  旧结果归入无偏移记录。筛选仅改变原文标记、位置轨道和切点图例，统计表范围不变。
- 在版本中选择 `context_pilot`，即可切换 local、recall、full 和 reset。
  reset 复用同对话、模型和方法的 `v3.4.2/message_C`，不重复计入结果总数。
  统计表额外显示召回更新数、超出预算需要排序的更新数以及发生 RoPE 外推的 Session 数。
  总览单列这组实验，不参与相邻版本差异计算。
- 同步对话与 Session 且原文一致时，切换到并排显示即可双向同步滚动和指针。
  为保持换行一致，另一侧独有切点的位置会留出等宽空白。取消同步后可独立滚动。
- 数据统计可在当前 Session、整段对话和完整数据集之间切换。完整数据集按当前版本、
  实验组、模型和方法汇总已完成的对话，覆盖分母为当前目录中全部不同的对话 ID 数。
  两组对话 ID 集合不同时仅展示各自结果。占比按总命中次数除以总切点数计算。
  切换为按次数后，带箭头指标的判优和差值按次数计算。括号内的辅助值不参与判优。

### 独立切换 A/B 视图

两侧可分别选「切点」或「分割事件」，例如左侧查看原文切点，右侧逐事件阅读。
同一原文的双切点模式可恢复叠加。勾选同步后，两栏均为切点时使用相同字符位置，
存在事件栏时按滚动进度联动。事件使用原始分割区间，已保存消息后处理范围的结果
按该范围回放。「按完整消息回放」可将其他分割结果也展开为完整消息。

### 图谱检索

使用 `.envs/lico-core/bin/python -m scripts.segment_viewer` 启动可同时启用本机语义模型。
在「图谱检索」中选择已建图的实验组和对话，每次检索在一张图内执行。
输入实体名、短语、消息 ID（如 `D1:1`）或 `Chunk 12`，选择节点类型、Top K（1–100）。
留空按连接数浏览。图谱读取时校验 graph、events、source 的完成标记和来源 ID。

- 关键词模式使用 BM25 和名称、短语匹配加分，消息 ID 精确匹配关联的 Chunk 和事件。
- 语义模式按需用 CPU 加载本地 BGE-M3，对问题向量和图内实体、关系向量计算余弦相似度。
  全部类型仅返回有向量的实体及关系。单选 Chunk 或事件时按关联实体或关系的最高分排序。
  该分数用于浏览图谱，未经过问答流程中的候选生成和 CogniRank 重排。
- 点击 Top K 条目默认展示三层图，上层为 Session 或事件摘要，中层为实体和三元组，
  下层为来源 Chunk。悬停三元组可高亮关联摘要及原文块，点击右侧的 # 编号查看对应原文。
  可按单个来源 Chunk 筛选。同一个 Chunk 可能属于多个事件，图中按存档路径配对，
  不代表块内每条事实都出自共享的那一句消息。
- 切换至「一跳图」可查看直接连接，按上游、下游关系类型筛选、翻页或继续点击邻居。
  图中用独立节点展示关系以保留同一对实体间的多条关系。事件和 Chunk 的前后顺序按
  对话内的存储顺序展示。来源路径保持原有的 Chunk 与事件配对。
- 点选 Chunk 或事件可查看相邻消息。「跳转到原文」在完整对话中定位并高亮对应消息 ID。
  原文按源消息重建，若与已存事件的文本不同，详情同时提供存档文本供对照。

### 按完整消息回放

在原文切点区勾选「按完整消息回放」（默认关闭）。按 Session 内原始 turn 的字符区间读取，
保留说话人和消息全文。A、B、C 三条消息中，B 内有一个或多个切点均得到 AB 和 BC。
切点位于 A、B 之间（包括换行符两侧）时得到 A 和 BC。没有切点则只得到 ABC。
共享消息用黄色标注，两个事件都包含它。回放不跨 Session，也不更改原始分割文件或模型 KV。

开启后，事件数和平均事件字符数按回放结果统计，共享文本分别计入所属事件。
原始切点、切点质量、原文字符数、Token 和 PPL 维持原口径。偏移筛选只影响原文标记。
该开关作用于当前查看的两组和全部统计范围。

需要将回放结果交给后续流程时，使用独立输出目录。例如在 code 目录运行

```bash
python3 -m lico_events replay --whole-messages \
  --source artifacts/v3.3.1/message_C/c0/source \
  --segments artifacts/v3.3.1/message_C/c0/segment/llama3_8b_inst/SMC_RATIO \
  --out results/message_replay/v3.3.1/message_C/c0/SMC_RATIO
```

也可调用 `replay(source, segments, whole_messages=True)`。省略该参数保留原始字符切分。
