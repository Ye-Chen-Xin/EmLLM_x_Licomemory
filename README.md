# LiCoMemory × EM-LLM

本项目研究长对话如何分割为事件，以及历史事件的检索如何影响后续分割。输入为 LoCoMo 对话，输出包括事件边界、逐 token 惊奇值和检索记录。通过对齐原文字符位置，可以比较不同模型和策略在同一段对话中的切点。

## 项目结构

| 路径 | 用途 |
|---|---|
| [code/lico_events](code/lico_events) | 分割、事件回放、记忆构建、检索与评价 |
| [code/configs](code/configs) | 模型、路径、运行和分割配置 |
| [code/scripts](code/scripts) | 实验启动、结果校验、统计与切点查看 |
| [code/tests](code/tests) | 算法、缓存、模型前向与命令行测试 |
| [code/locks](code/locks) | 环境依赖和历史缓存兼容性记录 |
| [documents](documents) | 项目构建指南与运行所需的上游参考源码 |

## 功能索引

[功能与配置指南](code/docs/features.md) 按实验问题介绍实现和参数。示例从默认配置生成，接入本地模型和数据后即可试跑，无需历史实验目录。

| 功能 | 介绍内容 |
|---|---|
| [官方路线](code/docs/features.md#默认配置对照) | EM-LLM 官方配置与本项目的区别 |
| [执行块](code/docs/features.md#执行块与增长方式) | `exc_block_size`、`n_local` |
| [增长方式](code/docs/features.md#执行块与增长方式) | Fixed、Message、Round |
| [硬边界](code/docs/features.md#硬边界与事件长度) | Session 隔离、跨 Session 上下文 |
| [分割方法](code/docs/features.md#五种分割方法) | S、SM、SC、SMC、SMC_RATIO |
| [边界搜索](code/docs/features.md#原生与双向边界搜索) | 原生左搜、双向搜索、非对称搜索 |
| [图构建](code/docs/features.md#母图与子图) | 母图、子图、Buffer |
| [上下文策略](code/docs/features.md#上下文策略) | Reset、Local、Full、Recall |
| [检索策略](code/docs/features.md#历史事件检索) | `first_token`、`em_llm` |
| [邻接检索](code/docs/features.md#相似度检索与前后邻接检索) | Contiguity Buffer、前后事件、预算分配 |
| [浏览器查看分割结果](#用浏览器查看分割结果) | 单组查看、双组对比、版本总览、远程访问 |
| [记忆与问答](code/docs/features.md#分割与问答) | Evidence-level Association、E0、E1-M、E1-C |

[单对话对照示例](code/docs/features.md#单对话对照示例) · [在示例上切换其他功能](code/docs/features.md#在示例上切换其他功能)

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

`c0` 对应数组中的第一段对话。试跑依次准备输入、执行 S / SM / SC 分割并回放原始 Session 与 SM 事件。默认输出在 `code/artifacts/v3.0.0/c0/`。这里的 `v3.0.0` 是默认输出目录名，运行后在本地生成。更换参数时使用新的输出目录。

## 用浏览器查看分割结果

完成上面的单段试跑，或将已有结果挂载到 `code/artifacts/`。在 `code/` 目录启动[只读查看器](code/scripts/segment_viewer.py)，无需加载模型或占用 GPU。

```bash
python3 -m scripts.segment_viewer --root artifacts --port 8765
```

**本机运行**时，保持终端开启，在浏览器打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。按 `Ctrl+C` 停止服务。

**远程服务器运行**时，先在服务器上启动查看器。服务只监听服务器本机，可在 VS Code 的“端口”面板转发 `8765`，或在自己电脑的终端执行以下命令，将 `user@server` 换成实际 SSH 登录地址。保持连接，再打开上面的本机网址。

```bash
ssh -N -L 8765:127.0.0.1:8765 user@server
```

| 页面 | 如何使用 |
|---|---|
| 单组查看 | 试跑后选择 `v3.0.0` → 默认 → `q25_7b_inst` → `SM` → `c0` → `D1`，或选“全部”查看整段对话 |
| 双组对比 | 保持对话和 Session 同步，A 选 S、B 选 SM。叠加视图中蓝色和橙色分别表示 A、B 独有切点，紫色表示共同切点。点击位置轨道可跳转到原文 |
| 版本总览 | 展开版本查看参数差异，点击 A 或 B 载入对应结果 |

**找不到结果时**，检查 `--root` 是否指向包含 `v*` 版本目录的上级目录。查看器需要同一对话下的 `source/` 和 `segment/<模型>/<方法>/` 都有完整的 `manifest.json` 与 `_SUCCESS`。只有原始 `locomo10.json` 时，请先运行分割。新增结果后刷新页面即可。

## 分割与上下文实验

| 方法 | 边界选择 |
|---|---|
| S | 根据 Surprise 产生候选切点 |
| SM | 用 Modularity 精修 |
| SC | 用 Conductance 精修 |
| SMC | 在候选窗口内归一化两项指标，平移后计算加权比值 |
| SMC_RATIO | 在候选窗口内归一化后直接求比，分母加 ε |

后两种为本项目扩展，详见 [SMC 说明](code/docs/smc.md)。对话按消息或轮次增长，原始 Session 之间保留硬边界。Reset、Local、Full 和 Recall 控制前向可用的历史上下文。

## 版本管理

本地资源可用目录或软链接接入。`code/models`、`code/data`、`code/artifacts`、`code/results` 和 `code/.envs` 已由 Git 忽略。上游目录中的 Python 数据加载器随源码保留。发布前请核对上游项目的许可及数据使用条件。
