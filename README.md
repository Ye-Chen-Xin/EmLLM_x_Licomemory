# LiCoMemory × EM-LLM

本项目研究长对话如何分割为事件，以及历史事件的检索如何影响后续分割。输入为 LoCoMo 对话，输出包括事件边界、逐 token 惊奇值和检索记录。通过对齐原文字符位置，可以比较不同模型和策略在同一段对话中的切点。

## 目录

| 板块 | 快速跳转 |
|---|---|
| [项目结构](#项目结构) | 源码、配置、示例数据与测试目录 |
| [功能索引](#功能索引) | [事件分割与历史检索](#事件分割与历史检索) · [消息级后处理](#消息级后处理) · [结果查看与记忆问答](#结果查看与记忆问答) |
| [参数建议](#参数建议) | [推荐分割参数](#推荐分割参数) · [消息级后处理参数](#消息级后处理参数) · [默认配置文件](code/configs/server.yaml) |
| [快速开始](#快速开始) | [接入本地资源](#接入本地资源) · [运行单段对话](#运行单段对话) |
| [用浏览器查看分割结果](#用浏览器查看分割结果) | **[查看仓库自带的结果](#查看仓库自带的结果)** · [查看本地实验结果](#查看本地实验结果) · [本机与远程访问](#本机与远程访问) |
| [分割与上下文实验](#分割与上下文实验) | 分割方法与上下文策略对照 |
| [版本管理](#版本管理) | 本地资源与 Git 忽略规则 |

## 项目结构

| 路径 | 用途 |
|---|---|
| [code/lico_events](code/lico_events) | 分割、事件回放、记忆构建、检索与评价 |
| [code/configs](code/configs) | 模型、路径、运行和分割配置 |
| [code/scripts](code/scripts) | 实验启动、结果校验、统计与切点查看 |
| [code/examples](code/examples) | [直接在浏览器查看](#查看仓库自带的结果)完整 LoCoMo10 单次评分结果，每侧 2 条消息 |
| [code/tests](code/tests) | 算法、缓存、模型前向与命令行测试 |
| [code/locks](code/locks) | 环境依赖和历史缓存兼容性记录 |
| [documents](documents) | 项目构建指南与运行所需的上游参考源码 |

## 功能索引

[功能与配置指南](code/docs/features.md) 按实验问题介绍实现和参数。示例从默认配置生成，接入本地模型和数据后即可试跑，无需历史实验目录。

[事件分割与历史检索](#事件分割与历史检索) · [消息级后处理](#消息级后处理) · [结果查看与记忆问答](#结果查看与记忆问答)

### 事件分割与历史检索

| 功能 | 介绍内容 |
|---|---|
| [官方路线](code/docs/features.md#默认配置对照) | EM-LLM 官方配置与本项目的区别 |
| [执行块](code/docs/features.md#执行块与增长方式) | `exc_block_size`、`n_local` |
| [增长方式](code/docs/features.md#执行块与增长方式) | Fixed、Message(建议)、Round |
| [硬边界](code/docs/features.md#硬边界与事件长度) | Session 隔离、跨 Session 上下文 |
| [分割方法](code/docs/features.md#五种分割方法) | S、SM(建议)、SC、SMC(用户提出)、SMC_RATIO(用户提出) |
| [边界搜索](code/docs/features.md#原生与双向边界搜索) | 原生左搜(建议)、双向搜索、非对称搜索 |
| [图构建](code/docs/features.md#母图与子图) | 母图、子图、Buffer |
| [上下文策略](code/docs/features.md#上下文策略) | Reset、Local、Full、Recall(建议) |
| [检索策略](code/docs/features.md#历史事件检索) | `first_token`、`em_llm`(建议) |
| [邻接检索](code/docs/features.md#相似度检索与前后邻接检索) | Contiguity Buffer、前后事件、预算分配 |
| [分割参数建议](#推荐分割参数) | 逐消息增长、SM 原生左搜、Recall 与 EM-LLM 邻接检索 |

[单对话对照示例](code/docs/features.md#单对话对照示例) · [在示例上切换其他功能](code/docs/features.md#在示例上切换其他功能)

### 消息级后处理

后处理以完整消息为单位，重新判断它和前后文是否属于同一话题。默认采用 **一阶判断 · 打分式 Prompt · 单次 Greedy · 每侧 2 条消息**。

| 功能 | 可选方式 |
|---|---|
| [判断流程](code/docs/features.md#判断流程) | 一阶直接判断归属；二阶先识别话题转折，再判断两侧是否连贯 |
| [Prompt 类型](code/docs/features.md#prompt-类型) | [打分式](code/docs/message_postprocess.md#打分式-prompt)（0、5、10 分）、[选择式](code/docs/message_postprocess.md#选择式-prompt)（四选、五选）、[是非式](code/docs/message_postprocess.md#是非式-prompt)（yes / no） |
| [决策与采样](code/docs/features.md#决策与采样) | 单次 Greedy、正倒序两次投票、三次随机采样与可选的零分配对 |
| [候选与窗口(防止无关上下文影响判断)](code/docs/features.md#候选与窗口) | 共享候选、单消息事件、每侧消息数上限、固定边界 |
| [结果处理](code/docs/features.md#单侧判断与相邻冲突) | 单侧判断、相邻候选冲突、[独立输出与复核](code/docs/features.md#独立输出与复核) |

[后处理参数建议](#消息级后处理参数) · [五种配置实测对比](code/docs/message_parameters.md) · [预览与运行](code/docs/message_postprocess.md#预览与执行)

### 结果查看与记忆问答

| 功能 | 介绍内容 |
|---|---|
| [完整消息回放](code/README.md#按完整消息回放) | 在相邻事件中展示完整共享消息，仅改变显示方式 |
| [浏览器查看分割结果](#用浏览器查看分割结果) | 单组查看、双组对比、版本总览、远程访问 |
| [记忆与问答](code/docs/features.md#分割与问答) · [下游参数、Prompt 与原版差异](code/docs/licomemory.md) | 跨事件原文索引、并发抽取、两种重排与第 5 类评价 |

## 参数建议

**默认配置文件** [code/configs/server.yaml](code/configs/server.yaml) · [分割参数 `segment`](code/configs/server.yaml#L29-L71) · [消息级后处理参数 `postprocess`](code/configs/server.yaml#L72-L74)

### 推荐分割参数

推荐使用 **逐消息增长（`message`）+ SM 原生左搜（`native`）+ 历史事件检索（`em_llm`）**。下方五组后处理共用这份 LoCoMo10 分割结果。首次运行可按[准备原始分割](code/docs/message_postprocess.md#准备原始分割)生成独立配置。

| 环节 | 推荐设置 | 作用 |
|---|---|---|
| 分割模型与输入 | Llama 3 8B Instruct，`dtype=bfloat16`，`include_role=false` | 分割模型只读取消息内容，省略说话人前缀 |
| 增长方式 | `update_unit=message`，`exc_block_size=null` | 每次输入一条新消息，执行块长度随消息变化 |
| 分割方法 | `SM`，`surprisal_threshold_gamma=3.0` | 用惊奇值提出候选，再用 Modularity 精修 |
| 边界搜索 | `search_policy=native`，`tie_break=first` | 动态向左搜索，并列取最左的最优位置。省略左右搜索半径 |
| 事件长度 | `min_block_size=8`，`max_block_size=512`，`first_event_min_tokens=0`，`event_finalization=em_llm` | 按 token 累积短段，首段无额外保护，Session 末尾允许短尾 |
| 精修图 | `layer_policy=native_abs20`，`graph_precision=C`，`buffer=true`，`buffer_max_tokens=512` | 从层索引 20 起提取 Pre-RoPE Key，精修时最多回看 512 个历史 token |
| Session 边界 | `hard_boundaries=locomo`，`reset_per_original_session=true`，`context_scope=conversation` | 事件不跨 Session。切换时重置惊奇统计、精修 Buffer 和未闭合事件，同一对话内保留模型上下文 |
| 局部上下文 | `kv_cache=true`，`n_local=4096`，`attention_sink=true`，`n_init=128`，`kv_offload=false`，`persist_local_keys=false` | 保留开头 128 个 token 和局部上下文，KV 不写入硬盘 |
| 历史事件检索 | `event_kv.enabled=true`，`event_kv.policy=em_llm`，`repr_topk=4`，`allow_rope_extrapolation=false` | 使用 Recall。对当前消息的 Query 求均值，每个历史事件每头最多取 4 个代表 token，全局 Query 使用固定旋转角度 |
| 邻接检索 | `n_mem=4096`，`use_contiguity_buffer=true`，`contiguity_buffer_size=0.3` | 相似度检索预算 2867 个 token（70%），前后邻接事件预算 1229 个 token（30%） |

`repr_topk`、`n_mem`、`use_contiguity_buffer` 和 `contiguity_buffer_size` 均放在 `segment.event_kv` 下。原生左搜决定当前切点的位置，邻接检索则为后续模型前向补充历史事件，两者可同时开启。

### 消息级后处理参数

以下五种配置都采用一阶判断，各自读取同一份原始分割。开窗 `2` 表示前后各取最多 2 条消息，关窗 `0` 表示使用原候选的全部上下文。中心消息始终完整保留。

| 组别 | Prompt 类型 | 决策方式 | 每侧窗口 | 选择依据 |
|---|---|---|---|---|
| 第一组（默认） | 打分式 | 单次 Greedy，无温度 | 开窗 `2` | 识别话题转折，同时减少单消息事件 |
| 第一组 | 选择式 · 四选 | 单次 Greedy | 关窗 `0` | 保留问答，减少连续共享 |
| 第一组 | 选择式 · 五选 | 单次 Greedy | 开窗 `2` | 允许中心消息独立，减少整段合并 |
| 第二组(粒度太细) | 选择式 · 四选 | 单次 Greedy | 开窗 `2` | 优先将相关证据放在同一事件中，可接受较长事件 |
| 第二组(粒度太粗) | 打分式 | 三次采样，零分配对加分 | 开窗 `2` | 需要较短事件时，观察采样对共享判断的影响 |

[查看五种配置的核心数据、代表案例与优劣分析](code/docs/message_parameters.md) · [按参数运行](code/docs/message_postprocess.md#按参数运行)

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

只查看[仓库自带的结果](#查看仓库自带的结果)可跳过这一步。重新分割需要自行准备原始 `locomo10.json` 和模型权重。[默认配置](code/configs/server.yaml)使用 Llama 3 8B Instruct，将下方两个源路径换成本机实际位置，仅在目标尚不存在时创建链接。

```bash
mkdir -p data models/meta-llama
ln -s /path/to/locomo10.json data/locomo10.json
ln -s /path/to/Meta-Llama-3-8B-Instruct models/meta-llama/Meta-Llama-3-8B-Instruct
```

LoCoMo 文件应为原始 JSON 数组。模型目录应包含配置、分词器、聊天模板和完整权重。也可在独立配置中指定 `dataset.root` 和模型 profile 的 `path`。分割实验无需 BGE-M3，后续记忆构建和检索所需的模型见[运行指南](code/README.md)。

### 运行单段对话

```bash
bash scripts/pilot.sh --dry-run
CUDA_VISIBLE_DEVICES=0 CID=c0 bash scripts/pilot.sh
python -m scripts.postprocess_messages --preview 2
CUDA_VISIBLE_DEVICES=0 python -m scripts.postprocess_messages
python -m scripts.view_segments --compare --session D1
```

`pilot.sh` 默认对第一段对话 `c0` 执行逐消息 SM 分割，此时不做 LiCoMemory 切块。分割结果保存在 `artifacts/v-default/c0/`。后处理独立执行，按 [server.yaml](code/configs/server.yaml) 的 `postprocess` 配置做单次连续性评分，每侧最多 2 条消息，不使用温度。结果另存到 `artifacts/v-default/post-messages-v6-greedy-w2/c0/`，不会覆盖原始分割。下游使用 [downstream.sh](code/scripts/downstream.sh) 自动生成或复用后处理结果，详见[下游说明](code/docs/licomemory.md)。重复实验可指定新的 `--name`，详见[按参数运行](code/docs/message_postprocess.md#按参数运行)。

## 用浏览器查看分割结果

### 查看仓库自带的结果

从仓库根目录运行以下命令。只需 Python 3.10 或更高版本的标准库，无需原始 `locomo10.json`、模型、GPU 或 Conda 环境。

```bash
cd code
python3 -m scripts.segment_viewer --root examples --port 8765
```

打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)，选择“单组查看”，勾选“按完整消息回放”。[随仓库保存的结果](code/examples/v3.4.5/post-messages-v6-greedy-w2/locomo10/message/em_llm)使用 Llama 3 8B Instruct、逐消息 SM 分割、EM-LLM 检索和单次 Greedy 评分，每侧最多 2 条消息。共 10 个对话、272 个 Session、1,990 次判断、909 个事件。

**分享仓库时请注意**，`source` 清单含全部对话原文，`segment` 清单含切点、模型分数和判断记录。仓库未附原始问答文件或其他实验组。

### 查看本地实验结果

完成上面的单段试跑，或将已有结果挂载到 `code/artifacts/`。在 `code/` 目录启动[只读查看器](code/scripts/segment_viewer.py)，无需加载模型或占用 GPU。

```bash
python3 -m scripts.segment_viewer --root artifacts --port 8765
```

### 本机与远程访问

**本机运行**时，保持终端开启，在浏览器打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。按 `Ctrl+C` 停止服务。

**远程服务器运行**时，先在服务器上启动查看器。服务只监听服务器本机，可在 VS Code 的“端口”面板转发 `8765`，或在自己电脑的终端执行以下命令，将 `user@server` 换成实际 SSH 登录地址。保持连接，再打开上面的本机网址。

```bash
ssh -N -L 8765:127.0.0.1:8765 user@server
```

| 页面 | 如何使用 |
|---|---|
| 单组查看 | 试跑后选择 `v-default` → 默认 → `llama3_8b_inst` → `SM` → `c0` → `D1`，或选“全部”查看整段对话 |
| 双组对比 | 保持对话和 Session 同步，A 选“默认”组，B 选 `post-messages-v6-greedy-w2` 组，两边都选 SM。叠加视图中蓝色和橙色分别表示 A、B 独有切点，紫色表示共同切点。点击位置轨道可跳转到原文 |
| 版本总览 | 展开版本查看参数差异，点击 A 或 B 载入对应结果 |

**找不到结果时**，检查 `--root` 是否指向包含 `v*` 版本目录的上级目录。查看器需要同一对话下的 `source/` 和 `segment/<模型>/<方法>/` 都有完整的 `manifest.json` 与 `_SUCCESS`。只有原始 `locomo10.json` 时，请先运行分割。新增结果后刷新页面即可。

## 分割与上下文实验

| 方法 | 边界选择 |
|---|---|
| S | 根据 Surprise 产生候选切点 |
| SM | 用 Modularity 精修 |
| SC | 用 Conductance 精修 |
| SMC(用户已弃用) | 在候选窗口内归一化两项指标，平移后计算加权比值 |
| SMC_RATIO(用户已弃用) | 在候选窗口内归一化后直接求比，分母加 ε |

后两种为本项目扩展，详见 [SMC 说明](code/docs/smc.md)。对话按消息或轮次增长，原始 Session 之间保留硬边界。Reset、Local、Full 和 Recall 控制前向可用的历史上下文。

## 版本管理

本地资源可用目录或软链接接入。`code/models`、`code/data`、`code/artifacts`、`code/results` 和 `code/.envs` 已由 Git 忽略。上游目录中的 Python 数据加载器随源码保留。发布前请核对上游项目的许可及数据使用条件。
