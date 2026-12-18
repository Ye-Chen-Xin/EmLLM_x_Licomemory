# 功能与配置指南

先按[项目首页](../../README.md)准备环境和本地资源。本文的命令从 `code/` 执行，配置项均位于 [configs/server.yaml](../configs/server.yaml) 的 `segment` 下，除非特别注明。文中的实验编号是本地输出目录的标识。仓库包含源码、配置和实验说明，原始数据和运行产物需在本地准备。

## 默认配置对照

**按上游 Llama 3 配置直接运行，分割走 S，历史上下文走事件 KV 检索，邻接检索关闭。** 用本项目的术语表达，最接近的是 `S + Recall/em_llm`。上游还提供可选的边界精修和邻接检索，两者可独立开关。

| 入口 | 每次输入 | 边界方法 | 上下文与检索 |
|---|---|---|---|
| 官方 [llama3.yaml](../../documents/EM-LLM-model-main/config/llama3.yaml) / [llama31.yaml](../../documents/EM-LLM-model-main/config/llama31.yaml) | 连续序列，每块 512 token | S，γ=1，事件长度参数 8 / 128 | 局部 4096、开头 128、历史检索 4096，邻接关闭 |
| 本项目 [pilot.sh](../scripts/pilot.sh) + [server.yaml](../configs/server.yaml) | 每块 2048 token，含说话人 | 跑 S、SM、SC，γ=3，双向精修半径 16，首段保护 16 | 每个 Session 重置，重算局部窗口，未开 KV 缓存和事件检索 |

上游 [run.sh](../../documents/EM-LLM-model-main/scripts/run.sh) 缺省选 [Mistral](../../documents/EM-LLM-model-main/config/mistral.yaml)，其 `n_mem` 为 2048。表中 4096 对应 Llama 配置。上游 YAML 虽写了 `similarity_metric: modularity`，但要先打开 `similarity_refinement` 才会走 SM。打开后改为 `conductance` 则走 SC。上游实验表的 [SM+C](../../documents/EM-LLM-model-main/benchmark/further_results.md) 中，`+C` 指邻接缓冲区，本项目 `SC` 和 `SMC` 中的 C 指 Conductance。

**看配置时要分清三个开关。** `search_policy: native` 决定在哪里找切点，`event_finalization: em_llm` 决定短段如何合并和长段如何截断，`event_kv.policy: em_llm` 决定历史 KV 如何参与前向。只设置其中一项不会自动打开另外两项。项目还保留 LoCoMo 的 Session 硬边界，因此与官方连续序列运行有差异。

例如，要在项目里对照官方 Llama 的默认算法组合，可选 `--modes S`、`context_scope: conversation`、`kv_cache: true`、`event_kv.enabled: true`、`event_kv.policy: em_llm` 并关闭 `use_contiguity_buffer`。使用固定块时移除 `update_unit`，按上表设置块长、γ 和长度参数。若要比较上游 SM，再切换到 `--modes SM` 并启用原生搜索与短段累积。下方的单对话示例会同时开启 SM 和邻接检索。

## 如何选择实验路线

| 想回答的问题 | 建议固定的条件 | 改动的选项 |
|---|---|---|
| 图精修是否改善切点 | 同一模型、输入和 Reset | 比较 S、SM、SC、SMC、SMC_RATIO |
| 上一段会话是否有帮助 | 同一分割方法和增长方式 | 比较 Reset、Local、Full |
| 远处事件被召回后会不会改变分割 | 固定模型和输入，开启 KV | 比较 Local 与 Recall，分别报告 first_token 和 em_llm |
| 补充前后事件有何影响 | 同一 Recall 策略、同一 `n_mem` | 切换 `event_kv.use_contiguity_buffer`，观察相似度预算重新分配后的整体效果 |
| 事件分割能否改善问答 | 共享事实抽取、原始 Chunk 和问答配置 | 比较 E0 与 E1-M，再用 E1-C 对照 |

## 执行块与增长方式

执行块是一次前向新增的输入。事件由分割算法决定，一个执行块可以没有切点，也可以有多个切点。例如依次读入五条消息 M1 到 M5 时，三种更新方式如下。

| 方式 | 配置 | 每次读入 |
|---|---|---|
| 固定 token 数 | 省略 `update_unit`，设 `exc_block_size: 512` | 将 Session 的 token 串按 512 个一组读入，末块可更短，一条消息可能跨块 |
| 逐消息 | `update_unit: message`，`exc_block_size: null` | M1、M2、M3、M4、M5，共五次 |
| 逐轮 | `update_unit: round`，`exc_block_size: null` | M1+M2、M3+M4、M5，共三次，按顺序两两配对 |

`n_local` 控制局部注意力窗口。每次更新的 token 数必须小于有效窗口（`n_local` 和模型位置上限的较小值）。例如每次输入 512 个新 token，局部窗口仍可设为 4096。使用 `message` 或 `round` 时，一次更新的实际长度由消息决定。

`include_role: true` 保留每条消息的姓名、冒号和空格。设为 `false` 时只向模型传正文和换行，展示时映射回带姓名的原文。改变输入会影响分词及预测，因此跨设置比较切点要用原文字符位置。

## 硬边界与事件长度

LoCoMo 每个原始 Session 都有硬边界。例如 D1 结束时即使最后只剩 3 个 token，也会单独收尾，不能与 D2 的开头拼成一个事件。D2 可以通过前向上下文看到 D1 的信息。保留 `reset_per_original_session: true` 和 `hard_boundaries: locomo`，通过下文的 `context_scope` 决定是否延续 KV。

| 设置 | 在哪里生效 |
|---|---|
| `first_event_min_tokens` | 每个 Session 开头的保护长度。设为 6 时排除位置 0–5 的初始候选，0 关闭保护 |
| `min_block_size` | 精修时约束候选距离。开启原生短段累积后，还会跳过距上一个有效边界过近的切点 |
| `max_block_size` | 输出事件的长度上限。即使没有惊奇点也会按上限补切 |
| `event_finalization: em_llm` | 开启短段累积，需要 `search_policy: native`、`tie_break: first` 和首段保护 0。默认试跑省略此项 |

例如最小长度 8、最大长度 512 时，原生累积会跳过仅相隔 5 个 token 的切点，继续等待后续切点。Session 末尾仍允许短尾。这里的 512 控制事件长度，和一次前向输入多少 token 分开设置。

## 五种分割方法

```text
原始 Session → 分块或逐消息输入 → 模型前向 ┬→ 预测损失 → Surprise 候选
                                         └→ 各层 Key → 相似度图
Surprise 候选 → S 直接保留，或用图精修 → 长度处理 → 投影回原文字符位置
开启 Recall 时，已闭合且离开局部窗口的事件 KV 可被后续执行块检索
```

候选由 Surprise 产生。用前一个位置的 logits 计算当前 token 的负对数概率，超过 `均值 + γ × 标准差` 且通过首段保护时，当前位置成为候选新事件的起点。首块用本块有效值，后续块用 Session 内历史值。每个 Session 首 token 没有预测损失。固定统计窗口时，提高 `surprisal_threshold_gamma` 会提高阈值。

| `--modes` | 对同一个初始候选的处理 |
|---|---|
| S | 直接使用 Surprise 候选，跳过图精修，仍执行配置的长度处理 |
| SM | 选择 Modularity 最大的位置 |
| SC | 最小化上游 `conductance(...)[0]`，即两个社区的最小 Conductance |
| SMC | 最大化 `α log(1 + M_norm) − (1 − α) log(1 + C_norm)`，默认 α=0.5 |
| SMC_RATIO | 最大化 `M_norm / (C_norm + ε)`，默认 ε=1e-8 |

后两种是[本项目扩展](../lico_events/smc.py)。两项指标在同一子图、同一组合法位置上计算，仅在该候选窗口内分别做 Min-Max 归一化。`--alpha 0` 和 `--alpha 1` 在相同候选和并列规则下分别复现 SC 和 SM 的局部选择。详见 [SMC 实验说明](../docs/smc.md)。

## 原生与双向边界搜索

边界搜索沿 token 位置找更合适的切点。历史检索则在归档事件里找要读回的 KV。二者可分别设置，S 跳过边界搜索。

### 母图与子图

`native_abs20` 从第 20 层开始取 Key（从 0 编号），有 Key 归一化时在归一化后取值，均在 RoPE 旋转前取。对当前执行块与精修 Buffer 的 Key 求跨层、跨头内积，形成 token 邻接矩阵。每个候选截取动态子图，按上一切点到当前候选的距离向两侧各扩约半段，并受母图边界限制。

### 搜索范围

`native` 沿用上游的左向搜索。实际搜索时原候选为右开端点，未进入搜索的候选也可能直接保留。`bidirectional` 可以保留原位，左右上限分别由 `search_radius` 和 `search_radius_right` 决定，实际范围还受最小间隔、相邻候选及子图限制。把右半径设为 0 仍允许原位，和原生搜索有区别。

以候选位于当前块的第 100 号 token 为例，假定子图、间隔、块边界等约束没有进一步缩小范围。

| `search_policy` | `search_radius` | `search_radius_right` | 可选位置 |
|---|---:|---:|---|
| `bidirectional` | 32 | 省略 | 68–132，右侧默认与左侧相同 |
| `bidirectional` | 32 | 8 | 68–108 |
| `bidirectional` | 32 | 0 | 68–100，可留在原位 |
| `native` | 无需设置 | 必须省略 | 动态左界至 99，仅指实际执行搜索的窗口 |

双向搜索的 `tie_break: nearest` 在并列最优时优先靠近原位，距离仍相同取较左者。`first` 取升序中的第一个最优位置。切换到双向搜索时需移除 `event_finalization: em_llm`。

逐消息或逐轮时，可设 `buffer: true` 和 `buffer_max_tokens: 512`。每种方法从本 Session 上一个精修切点起最多回看 512 个历史 Key，尚无切点时不补历史。比如未闭合部分横跨三条消息，第四条到来时母图可以同时覆盖历史尾部和第四条。历史 Key 提供计算上下文，搜索仍受当前执行块限制。

源码见 [segment.py](../lico_events/segment.py)、[上游边界搜索](../../documents/EM-LLM-model-main/em_llm/attention/similarity_refinement/segmentation.py) 和 [指标实现](../../documents/EM-LLM-model-main/em_llm/attention/similarity_refinement/similarity.py)。

## 上下文策略

下表四种配置都使用 `kv_cache: true`、`attention_sink: true`、`kv_offload: false`、`persist_local_keys: false`、`n_local: 4096` 和 `n_init: 128`。开头保留的 128 个 token 称为 Attention Sink。每个 Session 结束时重置惊奇统计、未闭合事件和精修 Buffer，不同 Conversation 始终隔离。

| 路线 | `context_scope` | `event_kv.enabled` | 模型能看到的历史 |
|---|---|---|---|
| Reset | `session` | false | 当前 Session 的开头和局部窗口，下一 Session 清空 |
| Local | `conversation` | false | 对话开头的 Attention Sink 和最近窗口，可跨 Session |
| Full | `full_conversation` | false | 保留此前全部 KV，显存随对话增长 |
| Recall | `conversation` | true | 开头、局部窗口，加上按层选出的历史事件 KV |

跨 Session 使用绝对位置时，累计位置可能超过模型原生长度。项目要求显式允许 `allow_rope_extrapolation: true` 才能在这类配置下超出上限。缩小局部窗口只减少缓存的 KV 数量。

## 历史事件检索

Recall 把已归档事件的完整 KV 留在内存中。代表 Key 用于排序，`repr_topk: 4` 是每个事件每头选取的代表 token 数上限。实际选入多少个事件由其长度和 `n_mem` 共同决定。

| `event_kv.policy` | 检索 Query | 事件代表 Key | 位置处理 |
|---|---|---|---|
| [first_token](../lico_events/event_kv.py) | 本次更新首 token 的 Query | 事件全部旋转后 Key 的均值 | 沿用对话绝对位置。即使只保留局部 KV，位置也会继续增长 |
| [em_llm](../lico_events/em_attention.py) | 本次更新所有 Query 的均值 | 每头按累计局部注意力选至多 4 个 token，平均旋转前 Key | 局部窗口内旋转，全局 Query 用固定角度，全局 Key 不旋转 |

`em_llm` 对应上游 [ContextManager](../../documents/EM-LLM-model-main/em_llm/attention/context_manager.py) 的检索思路。整块均值会让块后面的内容参与历史事件选择，比较预测损失时应将其作为诊断指标。未开 Recall 时，多种边界方法可以共享一次前向。开启后，各方法的历史事件不同，会反过来改变后续 logits 和 Key，因此各自独立前向。

### 相似度检索与前后邻接检索

`event_kv.use_contiguity_buffer` 控制是否为命中事件补充前后邻居。两条 Recall 路径都支持此开关。

- **关闭**时，`event_kv.n_mem: 4096` 全部用于相似度检索。
- **开启**并设 `event_kv.contiguity_buffer_size: 0.3` 时，分配 2867 个 token 给相似度，1229 个给邻接。每层独立维护缓冲区。先尝试后一事件，再尝试前一事件，跳过重复、越界或放不下的事件，有余量时保留旧邻居。

例如 E4 是 D1 的最后一段，E5 是 D2 的第一段。命中 E4 时可以向前补 E3，但不会跨 Session 补 E5。E5 仍可单独被相似度检索命中。上游按动态容量分配，本项目对两部分分别使用硬上限。精修 Buffer 存放用于构图的 Key，邻接 Buffer 保存参与前向的历史事件索引。

## 分割与问答

**分割时**，Recall 以当前消息或执行块为输入，把历史事件 KV 引入注意力。无需用户提问就能发生。官方 [EM-LLM 前向](../../documents/EM-LLM-model-main/em_llm/attention/em_llm.py) 在读取上下文和生成答案时都可以调用这套检索。

**问答时**，本项目的 [run_pair.sh](../scripts/run_pair.sh) 走 LiCoMemory 流程。先从原始 Chunk 抽取一次事实与证据，再按两套事件分别摘要、建图、查询和评价。[证据级关联](../lico_events/memory.py) 通过原文字符区间的交集把事实证据连到事件，跨边界的证据可关联多个事件。BGE-M3 用于向量表示，和分割前向中的 Attention Key 用途不同。

| 组别 | 事件来源 | 入口 |
|---|---|---|
| E0 | 只用原始 Session 硬边界 | `replay --mode original` |
| E1-M | 硬边界加 SM 切点 | `replay --segments <SM 目录>` |
| E1-C | 硬边界加 SC 切点 | 单独回放 SC，默认配对脚本只跑 E0 与 E1-M |

`pilot.sh` 停在事件回放。后续写入和问答需要另外配置模型或 API 与预算，详见[运行指南](../README.md)。分割对齐率只衡量切点的文本位置，不能代替问答评价。

## 单对话对照示例

在 `code/` 下激活环境并接入 Qwen 和 LoCoMo 后，下面的例子从默认配置生成独立的单对话配置。它选择 **message + SM + Recall/em_llm**，开启前后邻接检索，不依赖历史实验目录。若想单独测试关闭邻接时的差异，可用下方第二段命令运行对照。

```bash
mkdir -p artifacts/v-demo-recall
python - <<'PY'
from pathlib import Path
import yaml

cfg = yaml.safe_load(Path("configs/server.yaml").read_text())
cfg["output"] = "artifacts/v-demo-recall"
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
cfg=artifacts/v-demo-recall/server.yaml
python -m lico_events prepare --config "$cfg" --conversation c0 --offline
CUDA_VISIBLE_DEVICES=0 python -m lico_events segment --config "$cfg" --conversation c0 --offline
python -m scripts.view_segments --version v-demo-recall --model 7b --mode SM --session D1 --inline
```


保留同一输入、模型和分割方法，只关闭邻接检索。以下命令将对照写入另一个目录，再把两次结果投影到同一段原文上。

```bash
python - <<'PY'
from pathlib import Path
import yaml

cfg = yaml.safe_load(Path("artifacts/v-demo-recall/server.yaml").read_text())
cfg["output"] = "artifacts/v-demo-similarity"
cfg["segment"]["event_kv"]["use_contiguity_buffer"] = False
out = Path(cfg["output"])
out.mkdir(parents=True, exist_ok=True)
(out / "server.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
cfg=artifacts/v-demo-similarity/server.yaml
python -m lico_events prepare --config "$cfg" --conversation c0 --offline
CUDA_VISIBLE_DEVICES=0 python -m lico_events segment --config "$cfg" --conversation c0 --offline
python -m scripts.view_segments --baseline v-demo-similarity --version v-demo-recall \
  --model 7b --mode SM --conversation c0 --session D18 --compare
```

也可以[启动浏览器查看器](../../README.md#用浏览器查看分割结果)，在“双组对比”中分别选择 `v-demo-similarity` 和 `v-demo-recall`。

D18 是 c0 的后期 Session，历史事件较多。初期历史较短，两个设置可能得到完全相同的结果。`--version` 和 `--baseline` 填写相对于 `artifacts/` 的输出目录名。清单的 `initial`、`refined`、`final_cuts` 使用 token 位置，`bounds` 使用原文字符位置。开启邻接时，`event_kv.updates` 中的 `selected`、`adjacent` 和 `retained` 可用来核查合并后的事件、邻接事件及保留数量。

### 在示例上切换其他功能

从第一段 Python 示例的 `cfg["segment"].update(...)` 之后开始改，每次选择一个对照，并为新实验设置独立的 `output`。命令中的配置路径和 `--version` 也要同步修改。

| 目标 | 修改方式 |
|---|---|
| 逐轮输入 | 将 `update_unit` 改为 `"round"` |
| 固定每次 256 个 token | 删除 `update_unit`，将 `exc_block_size` 改为 `256` |
| 双向精修，左 32、右 8 | 删除 `event_finalization`，设置 `search_policy="bidirectional"`、`search_radius=32`、`search_radius_right=8` |
| 改用首 token 检索策略 | 将 `event_kv.policy` 改为 `"first_token"`，同时会切换事件代表 Key 和位置处理 |
| 只保留局部历史 | 保留 `context_scope="conversation"`，将整个 `event_kv` 替换为 `{"enabled": False}` |
| 分别试跑五种分割方法 | 在 `segment` 命令后加 `--modes S SM SC SMC SMC_RATIO`，查看时用 `--mode` 选一种 |

## 历史实验说明

[说话人和首段保护](v335.md)、[右侧搜索范围](v337.md)、[跨消息精修 Buffer](v342.md)、[上下文对照](locomo344_SM.md) 和 [邻接检索](v345.md) 都随源码保留。这些记录可直接阅读。重放记录中的历史命令或运行依赖基线的批量脚本，需要另行接入对应的实验目录。
