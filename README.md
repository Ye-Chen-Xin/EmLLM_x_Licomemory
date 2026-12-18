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

## 分割与上下文实验

| 方法 | 边界选择 |
|---|---|
| S | 根据 Surprise 产生候选切点 |
| SM | 用 Modularity 精修 |
| SC | 用 Conductance 精修 |
| SMC | 在候选窗口内归一化两项指标，平移后计算加权比值 |
| SMC_RATIO | 在候选窗口内归一化后直接求比，分母加 ε |

后两种为本项目扩展，详见 [SMC 说明](code/docs/smc.md)。对话按消息或轮次增长，原始 Session 之间保留硬边界。Reset、Local、Full 和 Recall 控制前向可用的历史上下文。

- [v3.4.4](code/docs/locomo344_SM.md) 比较上下文策略与 Recall 的 first_token、em_llm 两种检索方式。
- [v3.4.5](code/docs/v345.md) 在分割前向中加入邻接事件检索，4096 个历史 token 中为邻居预留 1229 个。KV 仅保存在内存中。

版本实验脚本依赖已有的基线清单、输入快照和模型指纹。新克隆的仓库可先运行上面的单段试验。历史结果需另行挂载到 `code/artifacts` 后才能查看或复核。

## 版本管理

本地资源可用目录或软链接接入。`code/models`、`code/data`、`code/artifacts`、`code/results` 和 `code/.envs` 已由 Git 忽略。上游目录中的 Python 数据加载器随源码保留。发布前请核对上游项目的许可及数据使用条件。
