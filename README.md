# LiCoMemory × EM-LLM

本项目研究长对话如何分割为事件，以及历史事件的检索如何影响后续分割。输入为 LoCoMo 对话，输出包括事件边界、逐 token 惊奇值和检索记录。通过对齐原文字符位置，可以比较不同模型和策略在同一段对话中的切点。

## EM-LLM 走哪条路线

**按上游 Llama 3 配置直接运行，分割走 S，历史上下文走事件 KV 检索，邻接检索关闭。** 用本项目的术语表达，最接近的是 `S + Recall/em_llm`。上游还提供可选的边界精修和邻接检索，两者可独立开关。

| 入口 | 每次输入 | 边界方法 | 上下文与检索 |
|---|---|---|---|
| 官方 [llama3.yaml](documents/EM-LLM-model-main/config/llama3.yaml) / [llama31.yaml](documents/EM-LLM-model-main/config/llama31.yaml) | 连续序列，每块 512 token | S，γ=1，事件长度参数 8 / 128 | 局部 4096、开头 128、历史检索 4096，邻接关闭 |
| 本项目 [pilot.sh](code/scripts/pilot.sh) + [server.yaml](code/configs/server.yaml) | 每块 2048 token，含说话人 | 跑 S、SM、SC，γ=3，双向精修半径 16，首段保护 16 | 每个 Session 重置，重算局部窗口，未开 KV 缓存和事件检索 |
| [v3.4.4 全量实验](code/docs/locomo344_SM.md) | message 和 round，去掉说话人 | 五种方法，γ=3，原生左搜，长度参数 8 / 512 | Reset、Local、Full、Recall 两种策略，均关闭邻接 |
| [v3.4.5 对照实验](code/docs/v345.md) | 同 v3.4.4 | 同 v3.4.4 | 仅重跑两种 Recall，均开启 30% 邻接预算 |

上游 [run.sh](documents/EM-LLM-model-main/scripts/run.sh) 缺省选 [Mistral](documents/EM-LLM-model-main/config/mistral.yaml)，其 `n_mem` 为 2048。表中 4096 对应 Llama 配置。上游 YAML 虽写了 `similarity_metric: modularity`，但要先打开 `similarity_refinement` 才会走 SM。打开后改为 `conductance` 则走 SC。上游实验表的 [SM+C](documents/EM-LLM-model-main/benchmark/further_results.md) 中，`+C` 指邻接缓冲区，本项目 `SC` 和 `SMC` 中的 C 指 Conductance。

**看配置时要分清三个开关。** `search_policy: native` 决定在哪里找切点，`event_finalization: em_llm` 决定短段如何合并和长段如何截断，`event_kv.policy: em_llm` 决定历史 KV 如何参与前向。只设置其中一项不会自动打开另外两项。项目还保留 LoCoMo 的 Session 硬边界，因此与官方连续序列运行有差异。

例如，要在项目里对照官方 Llama 的默认算法组合，可选 `--modes S`、`context_scope: conversation`、`kv_cache: true`、`event_kv.enabled: true`、`event_kv.policy: em_llm` 并关闭 `use_contiguity_buffer`。使用固定块时移除 `update_unit`，按上表设置块长、γ 和长度参数。若要比较上游 SM，再切换到 `--modes SM` 并启用原生搜索与短段累积。下方的单对话示例展示项目 v3.4.5 的另一组选择。

## 项目结构

| 路径 | 用途 |
|---|---|
| [code/lico_events](code/lico_events) | 分割、事件回放、记忆构建、检索与评价 |
| [code/configs](code/configs) | 模型、路径、运行和分割配置 |
| [code/scripts](code/scripts) | 实验启动、结果校验、统计与切点查看 |
| [code/tests](code/tests) | 算法、缓存、模型前向与命令行测试 |
| [code/locks](code/locks) | 环境依赖和历史缓存兼容性记录 |
| [documents](documents) | 项目构建指南与运行所需的上游参考源码 |

## 快速开始

以下命令均在仓库的 `code/` 目录执行。上游路径按这个工作目录解析。已有本地环境时可直接激活。

```bash
cd code
conda activate "$PWD/.envs/lico-core"
```

在新的 Linux x86-64 环境中，可按以下步骤创建脚本使用的 Conda 前缀。安装依赖需要访问软件包源。

```bash
conda create -p "$PWD/.envs/lico-core" --file locks/lico-core.conda
conda activate "$PWD/.envs/lico-core"
python -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r locks/lico-core.txt
```

先运行离线测试，无需接入真实权重或 LoCoMo 数据。

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m pytest -q
```

### 接入本地资源

仓库不包含模型权重、数据集、Conda 环境或实验输出。默认配置见 [server.yaml](code/configs/server.yaml)。以 Qwen2.5-7B-Instruct 为例，将下方两个源路径换成本机实际位置，仅在目标尚不存在时创建链接。

```bash
mkdir -p data models/Qwen
ln -s /path/to/locomo10.json data/locomo10.json
ln -s /path/to/Qwen2.5-7B-Instruct models/Qwen/Qwen2.5-7B-Instruct
```

LoCoMo 文件应为原始 JSON 数组。模型目录应包含配置、分词器、聊天模板和完整权重。也可在独立配置中指定 `dataset.root` 和模型 profile 的 `path`。分割实验无需 BGE-M3，后续记忆构建和检索所需的模型见[运行指南](code/README.md)。

### 运行单段对话

```bash
bash scripts/pilot.sh --dry-run
CUDA_VISIBLE_DEVICES=0 CID=c0 PROFILE=q25_7b_inst bash scripts/pilot.sh
python -m scripts.view_segments --version v3.0.0 --model 7b --mode SM \
  --conversation c0 --session D1 --inline
```

`c0` 对应数组中的第一段对话。试跑依次准备输入、执行 S / SM / SC 分割并回放原始 Session 与 SM 事件。默认输出在 `code/artifacts/v3.0.0/c0/`。更换参数时使用新的输出目录，以免与历史实验混用。

## 如何选择实验路线

| 想回答的问题 | 建议固定的条件 | 改动的选项 |
|---|---|---|
| 图精修是否改善切点 | 同一模型、输入和 Reset | 比较 S、SM、SC、SMC、SMC_RATIO |
| 上一段会话是否有帮助 | 同一分割方法和增长方式 | 比较 Reset、Local、Full |
| 远处事件被召回后会不会改变分割 | 固定模型和输入，开启 KV | 比较 Local 与 Recall，分别报告 first_token 和 em_llm |
| 补充前后事件有何影响 | 同一 Recall 策略、同一 `n_mem` | 配对比较 v3.4.4 与 v3.4.5，观察相似度预算重新分配后的整体效果 |
| 事件分割能否改善问答 | 共享事实抽取、原始 Chunk 和问答配置 | 比较 E0 与 E1-M，再用 E1-C 对照 |

### 从输入到切点

```text
原始 Session → 分块或逐消息输入 → 模型前向 ┬→ 预测损失 → Surprise 候选
                                         └→ 各层 Key → 相似度图
Surprise 候选 → S 直接保留，或用图精修 → 长度处理 → 投影回原文字符位置
开启 Recall 时，已闭合且离开局部窗口的事件 KV 可被后续执行块检索
```

1. **输入。** 固定块使用 `exc_block_size`。设 `update_unit: message` 时每条消息更新一次，`round` 每两条更新一次，末尾单条也处理。更新一次可以产生零个或多个切点。`include_role: false` 只向模型传正文和换行，展示时恢复原文中的姓名与冒号。
2. **惊奇点。** 用前一个位置的 logits 计算当前 token 的负对数概率。超过 `均值 + γ × 标准差` 且通过首段保护的位置成为候选。首块用本块有效值，后续块用 Session 内历史值。每个 Session 首 token 没有预测损失。候选位置表示新事件的起点。
3. **母图和子图。** `native_abs20` 从第 20 层开始取 Key（从 0 编号），有 Key 归一化时在归一化后取值，均在 RoPE 旋转前取。对当前执行块与精修 Buffer 的 Key 求跨层、跨头内积，形成 token 邻接矩阵。每个候选截取动态子图，按上一切点到当前候选的距离向两侧各扩约半段，并受母图边界限制。
4. **搜索。** `native` 沿用上游的左向搜索。实际搜索时原候选为右开端点，未进入搜索的候选也可能直接保留。`bidirectional` 可以保留原位，左右上限分别由 `search_radius` 和 `search_radius_right` 决定，实际范围还受最小间隔、相邻候选及子图限制。把右半径设为 0 仍允许原位，和原生搜索有区别。
5. **收尾。** v3.4.x 的 `event_finalization: em_llm` 要求 `native`、`tie_break: first` 和首段保护 0。距离上一有效边界不足 8 个 token 时继续累积，满 512 时强制切分，Session 结束时保留短尾。输出的 `initial`、`refined`、`final_cuts` 是 token 位置，`bounds` 是原文字符位置。跨模型比较应使用字符位置。

源码见 [segment.py](code/lico_events/segment.py)、[上游边界搜索](documents/EM-LLM-model-main/em_llm/attention/similarity_refinement/segmentation.py) 和 [指标实现](documents/EM-LLM-model-main/em_llm/attention/similarity_refinement/similarity.py)。

### 五种分割方法

| `--modes` | 对同一个初始候选的处理 |
|---|---|
| S | 直接使用 Surprise 候选，跳过图精修，仍执行配置的长度处理 |
| SM | 选择 Modularity 最大的位置 |
| SC | 最小化上游 `conductance(...)[0]`，即两个社区的最小 Conductance |
| SMC | 最大化 `α log(1 + M_norm) − (1 − α) log(1 + C_norm)`，默认 α=0.5 |
| SMC_RATIO | 最大化 `M_norm / (C_norm + ε)`，默认 ε=1e-8 |

后两种是[本项目扩展](code/lico_events/smc.py)。两项指标在同一子图、同一组合法位置上计算，仅在该候选窗口内分别做 Min-Max 归一化。`--alpha 0` 和 `--alpha 1` 在相同候选和并列规则下分别复现 SC 和 SM 的局部选择。详见 [SMC 实验说明](code/docs/smc.md)。

### 四种上下文策略与两种 Recall

下表对应 v3.4.4 的 `segment` 配置，均使用内存 KV、`n_local: 4096`、`n_init: 128`。所有路线都在原始 Session 结束时关闭事件并重置惊奇统计和精修 Buffer。跨 Session 延续的前向状态只在同一段 Conversation 内共享。

| 路线 | `context_scope` | `event_kv.enabled` | 模型能看到的历史 |
|---|---|---|---|
| Reset | `session` | false | 当前 Session 的开头和局部窗口，下一 Session 清空 |
| Local | `conversation` | false | 对话开头的 Attention Sink 和最近窗口，可跨 Session |
| Full | `full_conversation` | false | 保留此前全部 KV，显存随对话增长 |
| Recall | `conversation` | true | 开头、局部窗口，加上按层选出的历史事件 KV |

Recall 把已归档事件的完整 KV 留在内存中。代表 Key 用于排序，`repr_topk: 4` 是每个事件每头选取的代表 token 数上限。实际选入多少个事件由其长度和 `n_mem` 共同决定。

| `event_kv.policy` | 检索 Query | 事件代表 Key | 位置处理 |
|---|---|---|---|
| [first_token](code/lico_events/event_kv.py) | 本次更新首 token 的 Query | 事件全部旋转后 Key 的均值 | 沿用对话绝对位置。即使只保留局部 KV，位置也会继续增长 |
| [em_llm](code/lico_events/em_attention.py) | 本次更新所有 Query 的均值 | 每头按累计局部注意力选至多 4 个 token，平均旋转前 Key | 局部窗口内旋转，全局 Query 用固定角度，全局 Key 不旋转 |

`em_llm` 对应上游 [ContextManager](documents/EM-LLM-model-main/em_llm/attention/context_manager.py) 的检索思路。整块均值会让块后面的内容参与历史事件选择，比较预测损失时应将其作为诊断指标。未开 Recall 时，多种边界方法可以共享一次前向。开启后，各方法的历史事件不同，会反过来改变后续 logits 和 Key，因此各自独立前向。

**执行块、局部窗口和两类 Buffer**

- `exc_block_size` 管一次输入多少新 token，`n_local` 管前向的局部窗口。逐消息或逐轮更新时，实际消息边界决定执行块长度。
- `buffer_max_tokens` 管精修母图的历史 Key。v3.4.4/5 从本 Session 上一精修切点起最多回看 512 个 token，尚无切点时历史部分为空。详见 [v3.4.2 的跨消息 Buffer](code/docs/v342.md)。
- `n_mem` 管本次前向能取回多少归档事件 token。v3.4.4 全部 4096 用于相似度。v3.4.5 分配 2867 给相似度、1229 给邻接，按命中顺序先找后一事件，再找前一事件，去重后有余量才保留旧邻居。相似度可以跨 Session，邻接扩展限于命中所在 Session。上游按动态容量分配，项目对两部分分别使用硬上限。

### 两种检索分别发生在哪里

**分割时**，Recall 以当前消息或执行块为输入，把历史事件 KV 引入注意力。无需用户提问就能发生。官方 [EM-LLM 前向](documents/EM-LLM-model-main/em_llm/attention/em_llm.py) 在读取上下文和生成答案时都可以调用这套检索。

**问答时**，本项目的 [run_pair.sh](code/scripts/run_pair.sh) 走 LiCoMemory 流程。先从原始 Chunk 抽取一次事实与证据，再按两套事件分别摘要、建图、查询和评价。[证据级关联](code/lico_events/memory.py) 通过原文字符区间的交集把事实证据连到事件，跨边界的证据可关联多个事件。BGE-M3 用于向量表示，和分割前向中的 Attention Key 用途不同。

| 组别 | 事件来源 | 入口 |
|---|---|---|
| E0 | 只用原始 Session 硬边界 | `replay --mode original` |
| E1-M | 硬边界加 SM 切点 | `replay --segments <SM 目录>` |
| E1-C | 硬边界加 SC 切点 | 单独回放 SC，默认配对脚本只跑 E0 与 E1-M |

`pilot.sh` 停在事件回放。后续写入和问答需要另外配置模型或 API 与预算，详见[运行指南](code/README.md)。分割对齐率只衡量切点的文本位置，不能代替问答评价。

### 试跑一条接近官方检索方式的路线

在 `code/` 下激活环境并接入 Qwen 和 LoCoMo 后，下面的例子从默认配置生成独立的单对话配置。它选择 **message + SM + Recall/em_llm**，沿用 v3.4.5 的长度与邻接策略，不依赖历史实验目录。若想单独测试关闭邻接时的差异，将 `use_contiguity_buffer` 改为 `False`，同时更换输出目录和查看命令中的版本名。

```bash
mkdir -p artifacts/demo-recall
python - <<'PY'
from pathlib import Path
import yaml

cfg = yaml.safe_load(Path("configs/server.yaml").read_text())
cfg["output"] = "artifacts/demo-recall"
cfg["segment"].pop("search_radius", None)  # 原生左搜不使用固定半径
cfg["segment"].update(
    profile="q25_7b_inst", modes=["SM"], update_unit="message",
    exc_block_size=None, include_role=False, context_scope="conversation",
    kv_cache=True, kv_offload=False, attention_sink=True, n_init=128, n_local=4096,
    allow_rope_extrapolation=False,
    surprisal_threshold_gamma=3.0, min_block_size=8, max_block_size=512,
    search_policy="native", tie_break="first", first_event_min_tokens=0,
    event_finalization="em_llm", buffer_max_tokens=512, graph_precision="C",
    event_kv=dict(enabled=True, policy="em_llm", repr_topk=4, n_mem=4096,
                  use_contiguity_buffer=True, contiguity_buffer_size=0.3),
)
Path(cfg["output"], "server.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
cfg=artifacts/demo-recall/server.yaml
python -m lico_events prepare --config "$cfg" --conversation c0 --offline
CUDA_VISIBLE_DEVICES=0 python -m lico_events segment --config "$cfg" --conversation c0 --offline
python -m scripts.view_segments --version demo-recall --model 7b --mode SM --session D1 --inline
```

已挂载历史实验时，可直接比较同一对话的两个版本。Llama 的目录名为 `locomo10`，模型参数为 `llama3-8b`。Qwen 使用 `locomo10_qwen` 和 `7b`。

```bash
python -m scripts.view_segments \
  --baseline v3.4.4/locomo10_qwen/round/em_llm \
  --version v3.4.5/locomo10_qwen/round/em_llm \
  --model 7b --mode SM --conversation c0 --session D18 --compare
```

版本实验脚本依赖已有的基线清单、输入快照和模型指纹。新克隆的仓库可先运行上面的单段试验。历史结果需另行挂载到 `code/artifacts` 后才能查看或复核。

## 版本管理

本地资源可用目录或软链接接入。`code/models`、`code/data`、`code/artifacts`、`code/results` 和 `code/.envs` 已由 Git 忽略。上游目录中的 Python 数据加载器随源码保留。发布前请核对上游项目的许可及数据使用条件。
