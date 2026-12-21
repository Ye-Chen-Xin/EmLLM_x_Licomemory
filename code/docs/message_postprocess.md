# 完整消息事件后处理

从已有的 `source` 和 `segments` 清单生成另一组标准分割结果。该模块复用 [message_ranges](../lico_events/source.py) 的完整消息回放逻辑，用清单中记录的本地分割模型判断候选片段。代码入口为 [postprocess_messages.py](../scripts/postprocess_messages.py)，判定逻辑及英文提示词见 [message_postprocess.py](../lico_events/message_postprocess.py)。

[按参数运行](#按参数运行) · [打分式 Prompt](#打分式-prompt) · [选择式 Prompt](#选择式-prompt) · [是非式 Prompt](#是非式-prompt)

## 按参数运行

[参数建议](../../README.md#参数建议) · [实测数据与案例](message_parameters.md) · [判断规则](features.md#完整消息事件后处理)

在 `code/` 下操作。输入为已完成的原始 SM 分割。下表的 `--method` 值是程序接受的命令行标识，五种配置都可独立运行。用 `--name` 为浏览器中的实验组指定有意义的名称。

| 组别 | 配置 | 命令行参数 |
|---|---|---|
| 第一组 | 单次评分 | `--method v6-greedy --window-size 2 --name score-greedy-w2` |
| 第一组 | 四选关窗 | `--method v5 --window-size 0 --name group-four-full` |
| 第一组 | 五选开窗 | `--method v5-5way --window-size 2 --name group-five-w2` |
| 第二组 | 四选开窗 | `--method v5 --window-size 2 --name group-four-w2` |
| 第二组 | 采样评分 | `--method v6.1 --window-size 2 --v6-temperature 1.0 --v6-seed 42 --name score-paired-w2` |

### 准备原始分割

已有分割可直接跳到下方预览。首次运行按[快速开始](../../README.md#快速开始)准备本地 Llama 3 8B Instruct 和 LoCoMo，再执行 `bash scripts/pilot.sh`。默认输入是 `artifacts/v-default/c0/` 的 SM 分割。完整实验可先用 `GPUS=0 COUNT=10 bash scripts/segment_all.sh` 生成 c0 至 c9。

### 预览与执行

后处理读取 [server.yaml](../configs/server.yaml) 的 `output`、`segment.profile` 和 `postprocess`。默认使用单次 Greedy 评分，每侧 2 条消息。预览不会加载模型或写文件。

```bash
python -m scripts.postprocess_messages --preview 2
CUDA_VISIBLE_DEVICES=0 python -m scripts.postprocess_messages
python -m scripts.view_segments --compare --session D1
```

默认结果写入 `artifacts/v-default/post-messages-v6-greedy-w2/c0/`。使用独立配置时给后处理传入 `--config 路径`。命令行的 `--version`、`--model`、`--method`、`--window-size` 可分别覆盖输入组、模型、判断方式和窗口。切换到其他方法时，省略窗口参数沿用该方法原有的完整窗口。已有全部十个对话时可加 `--conversation all`。若已处理过单个对话，请用新的 `--name` 避免输出路径冲突。

## 打分式 Prompt

**一阶判断。** 询问语义内容或话题是否连续。10 分合并，5 分共享，0 分指定 B 归 A 或 C。只有一侧时改问 yes / no。三种决策方式使用相同的[英文提示词](../lico_events/message_postprocess.py)。

### 单次 Greedy（默认）

`--method v6-greedy` 与 V6 的模型、提示词、窗口、候选和冲突处理相同。每个候选仅作一次判断，不使用温度、随机种子或零分配对加分。不能同时指定 `--v6-temperature`、`--v6-seed` 或 `--reuse-v6`。

双侧候选先取 0、5、10 中原始 logit 最大的分数。10 合并，5 共享，0 才在追加 0 后的 A、C 两个 logit 中取较大者决定归属。单侧候选直接比较 yes/no，yes 合并。并列按 10、5、0 的顺序优先保留上下文，归属并列取 A，单侧并列取 yes。每条判断保留原始 `logits`、`prompt_hash`、单项 `samples` 和最终选择，配置中 `samples=1`，`temperature`、`seed` 均为 null。

在 code 目录执行，已有输出可通过 `--name` 另存。

```bash
for w in 2 0; do
  python -m scripts.postprocess_messages \
    --version v3.4.5/locomo10/message/em_llm \
    --model llama3-8b --mode SM --conversation all \
    --method v6-greedy --window-size "$w"
done
```

开窗实验组为 `post-messages-v6-greedy-w2`，关窗实验组为 `post-messages-v6-greedy`。

### 三次采样取均值

`--method v6` 直接读取原始分割，沿用 V5 的候选、窗口、固定消息边界与 Session 隔离。每个候选独立抽样三次，不轮换选项。完整英文提示词位于 [V6_SYSTEM 和 V6_EDGE_SYSTEM](../lico_events/message_postprocess.py)。

#### 双侧评分

模型可以回答 `10`、`5`、`0 A` 或 `0 C`。先从 0、5、10 的受限概率分布中抽取三个分数，只有抽到 0 的样本才从条件分布中抽取归属。记录原始三次采样和未四舍五入的均值，再将均值映射到距离最近的 0、5、10。三次评分的平均值不可能等于 2.5 或 7.5。

| 三次总分 | 最终分数 | 处理 |
|---|---|---|
| 0、5 | 0 | 只统计零分样本的归属。A 得票多得到 AB｜C，C 得票多得到 A｜BC |
| 10、15、20 | 5 | 保留 AB 与 BC，两边共享完整 B |
| 25、30 | 10 | 合并为 ABC |

0 分归属票数相同时选条件概率较高的一侧，条件概率相等时优先 A。例如 0、0、10 的均值为 3.33，最近档位为 5，因此保留共享。相邻候选对同一间隙有不同意见时保留连接。正式共享保留一处原始内部标记。若两侧都有邻居的原始单消息事件被判为共享，使用消息内第一个可用 token 起点作为回放标记并记录 `added_replay_marker`。没有可用标记时报告错误。

#### 单侧判断

若 B 仅有一侧上下文，另用英文问题询问 B 与该侧是否延续同一话题或语义。只采样 yes 和 no，三票中至少两票 yes 则合并，否则保留边界。不会产生共享。无邻居时跳过。

#### 采样和复现

默认 `--v6-temperature 1.0` 和 `--v6-seed 42`。采用有放回抽样，温度必须为正。每个候选根据种子、Session 文本哈希、Session ID 和中心下标生成随机数种子。开关窗口时同一候选的随机数配对。模型使用因果掩码，在一次前向中取得提示词末尾的分数分布与追加 0 后的归属分布。三个样本共享相同的分布，每次独立抽取。分词器需能以单 token 表示分数、带前导空格的归属标签及 yes/no。已用本地 Llama 3 8B Instruct 验证。

从 `code/` 下预览可运行

```bash
python -m scripts.postprocess_messages \
  --version v3.4.5/locomo10/message/em_llm \
  --model llama3-8b --mode SM --conversation c3 \
  --method v6 --window-size 2 --preview 2
```

去掉 `--preview 2` 并指定 `--conversation all` 可运行完整 LoCoMo10。开窗和关窗的实验组前缀分别为 `post-messages-v6-w2` 和 `post-messages-v6`。重跑可以通过 `--name` 指定新名字。每个候选的 `samples`、`seed`、概率、`prompt_hash` 和最终选择保存在 `message_postprocess.decisions`。评分候选还记录 `scores`、`mean`、`level`、`affiliation` 和 `side_tie`。最终选择编号兼容 V5，1 表示合并，2 表示共享，3 表示 B 后切分，4 表示 B 前切分。

### 零分配对

用 `--method v6.1` 启用。提示词、采样方式和单侧 yes/no 判断沿用 V6。对同一双侧候选的三次采样，按下式汇总，每张零分票最多参与一次配对。

```text
zero_pairs = min(count_0A, count_0C)
total = sum(scores) + 5 * zero_pairs
mean = total / 3
```

配对后保留 A、C 的全部票数。均值取最近的 0、5、10。取 0 时按原始零分票多数决定 B 归属，取 5 时共享 B，取 10 时合并。每个双侧候选额外记录 `side_counts`、`zero_pairs`、`raw_total`、`pair_bonus` 和 `total`。

| 三次采样 | A 票 | C 票 | 加分后均值 | 离散分 | 候选判断 |
|---|---:|---:|---:|---:|---|
| 0A、0A、0C | 2 | 1 | 5/3 | 0 | AB｜C |
| 0A、0C、0C | 1 | 2 | 5/3 | 0 | A｜BC |
| 0A、0C、5 | 1 | 1 | 10/3 | 5 | AB 与 BC 共享 B |
| 0A、0C、10 | 1 | 1 | 15/3 | 5 | AB 与 BC 共享 B |

同一消息间隙有多个判断时，仍需全部同意切分才会断开。用 `conflict_gaps` 核查冲突，用 `event_ranges` 查看最终事件。

在 `code/` 下可使用已有 V6 样本复算。命令会检查原分割、窗口、种子、温度和候选提示词，记录原 V6 结果 ID 为 `sample_source`。去掉 `--reuse-v6` 则调用模型重新采样。已有输出不会被覆盖，可用 `--name` 指定新组名。

```bash
for w in 2 0; do
  python -m scripts.postprocess_messages \
    --version v3.4.5/locomo10/message/em_llm \
    --model llama3-8b --mode SM --conversation all \
    --method v6.1 --window-size "$w" --reuse-v6
done
```

浏览器中开窗和关窗对应 `post-messages-v6.1-w2` 和 `post-messages-v6.1`。

## 选择式 Prompt

**一阶判断。** 模型直接选择分组编号。四选覆盖合并、共享、归前、归后。五选额外允许 B 独立。下表按判断次数列出实现，具体参数可通过 `--method` 指定。

| 选项与决策 | 命令行标识 | 主要区别 |
|---|---|---|
| 四选或五选，单次 Greedy | `v5`、`v5-5way` | 是否允许直接选择 A｜B｜C |
| 四选，单次 Greedy | `v5.1` | 按边界位置描述分组 |
| 四选，正倒序两次投票 | `v5.1.1`、`v5.1.2`、`v5.1.3` | 分别比较话题、语义关系、语义或话题关系 |

### 四选与五选

在 `code/` 下运行以下命令可以预览正式版的两个真实输入。去掉 `--preview 2` 执行后处理。

```bash
python -m scripts.postprocess_messages \
  --version v3.4.5/locomo10/message/em_llm \
  --model llama3-8b --mode SM --conversation all \
  --method v5 --window-size 2 --preview 2
```

对于原始候选 AB 和 BC，A 是前一事件去掉 B 后的消息，B 是一条完整的共享候选，C 是后一事件去掉 B 后的消息。每个候选只做一次模型前向，输入为英文指令和按时间排列的 JSON。A、C 为数组，B 为对象，每条消息都包含 speaker 和 text。模型只在本次列出的数字中选择下一 token 分数最高的一项，同分时选序号较小的一项。没有第二次 AB 或 BC 提问。

| 选项 | 分组 | 判断依据 |
|---|---|---|
| 1 | ABC | 三者延续同一话题或事件。直接回复、解释、反应和追问可以属于同一次交流 |
| 2 | AB 与 BC | B 前半段收束 A，后半段引入 C 接续的另一个话题。两个部分之间的语义转折必须发生在 B 内 |
| 3 | AB｜C | B 延续 A，C 开启新事件 |
| 4 | A｜BC | A 已结束，B 开启 C 延续的新事件 |

正式版的英文指令和选项见 [V5_SYSTEM 与 V5_OPTIONS](../lico_events/message_postprocess.py)。只对有明确证据的转折切分，拿不准时尽量保持事件完整。原始单消息事件 B 没有内部切点时只列 1、3、4。仅有 B、C 时只列 1、3，仅有 A、B 时只列 1、4。没有邻居时不调用模型。两侧都为多消息事件的普通消息间边界保持固定。

#### 窗口和连续候选

- `--window-size N` 取 A 最后 N 条和 C 最前 N 条，B 始终完整且只出现一次。N 为正整数时上限为 2N+1 条。单写 `--window-size` 取 2，省略选项或传 0 使用完整的原候选。任何窗口都不跨 Session，不从别的事件借消息。超出模型上下文时会报错。
- 例如原始事件为 1234、4567。N=2 时输入 23 / 4 / 56，关闭时输入 123 / 4 / 567。即使限窗，选择 3 得到的也是 1234｜567。窗口只改变模型看到的上下文。
- 连续候选 AB、BC、CD 分别用 A / B / C 和 B / C / D。每个判断只决定中心消息紧邻的间隙。若 B 选 3，C 选 4，两边都要求切开 B 和 C，得到 AB｜CD。若 B 选 3，C 选 1，两边意见不一致，保留连接并记录冲突。两者都选 2 则保留 AB、BC、CD。所有判断均使用原始窗口，合并后不追加提问。
- 正式版不会直接选择 A｜B｜C。不同候选的独立切点仍可能留下单消息事件，例如 AB、BCD、DE 中 B 选 3，D 选 4，结果为 AB｜C｜DE。

#### 对照实验与输出

仅在显式指定 `--method v5-5way` 时，双侧候选额外提供选项 5，表示 B 单独成事件，结果为 A｜B｜C。两个方法使用相同的窗口、冲突处理和边界规则。改变选项列表会改变模型输入，比较时应分别运行。

| 参数 | 同版本下的实验组前缀 |
|---|---|
| `--method v5 --window-size 2` | `post-messages-v5-w2` |
| `--method v5 --window-size 0` | `post-messages-v5` |
| `--method v5-5way --window-size 2` | `post-messages-v5-5way-w2` |
| `--method v5-5way --window-size 0` | `post-messages-v5-5way` |

浏览器中选择对应前缀下的原实验组。输出记录 `config.segment.message_postprocess` 下的英文指令、选项、窗口和冲突策略。每个 Session 的 `message_postprocess.decisions` 记录实际输入区间 `turns`、中心消息下标 `pivot`、所涉及的间隙 `gaps`、本次可用选项的原始 `logits`、选择 `answer` 和 `prompt_hash`。下标从 0 开始，区间左闭右开。最终分组以 `event_ranges` 为准，`conflict_gaps` 标记因意见不一致保留连接的位置，`shared_turns` 记录正式共享消息。

### 按边界位置选择

`--method v5.1` 仍用一次前向完成四分类。提示词把话题定义为谈话的主题，把事件定义为围绕一个具体问题、情境或经历的交流。即使主题不变，另一次独立经历也可能构成新事件。提示词删除了不确定时优先合并的指令。选项统一描述边界的位置。

| 选项 | 英文标签 | 结果 |
|---|---|---|
| 1 | No boundary | ABC |
| 2 | Boundary inside B | AB、BC，共享 B |
| 3 | Boundary after B | AB｜C |
| 4 | Boundary before B | A｜BC |

完整英文指令见 [V51_SYSTEM、V51_OPTIONS 和 V51_EDGE_OPTIONS](../lico_events/message_postprocess.py)。窗口大小、允许选择的标签、分数并列和连续候选冲突的处理都沿用正式 V5。两侧意见冲突时仍保留连接。对照时可用以下命令核对相同输入下的两条指令。

```bash
for method in v5 v5.1; do
  python -m scripts.postprocess_messages \
    --version v3.4.5/locomo10/message/em_llm \
    --model llama3-8b --mode SM --conversation c3 \
    --method "$method" --window-size 2 --preview 1
done
```

删除 `--preview 1` 可生成新结果。默认关窗时输出到 `post-messages-v5.1`，两侧各限两条时输出到 `post-messages-v5.1-w2`。用 `--name messages-v5.1-w2-pilot` 可以为小样本单独命名。

### 按话题选择

`--method v5.1.1` 使用 [V511_SYSTEM、V511_OPTIONS 和 V511_EDGE_OPTIONS](../lico_events/message_postprocess.py)。英文指令保留 A、B、C 的位置说明、比较范围和单个数字的输出要求。删除 V5.1 的开场任务句、话题与事件的定义、场景解释和每个选项开头的位置标签。完整窗口和单侧窗口都用 topic 描述关系。

| 选项 | 话题关系 | 分组 |
|---|---|---|
| 1 | B 延续 A 的话题，C 继续同一话题 | ABC |
| 2 | B 的前半部分结束 A 的话题，后半部分引出 C 接续的新话题 | AB、BC |
| 3 | B 延续 A 的话题，C 开始新话题 | AB｜C |
| 4 | A 的话题结束，B 引出 C 接续的新话题 | A｜BC |

候选、窗口和相邻候选的冲突处理沿用 V5.1。每个候选按下文的正倒序规则判断两次。可以在 `code/` 目录下预览实际输入。

```bash
python -m scripts.postprocess_messages \
  --version v3.4.5/locomo10/message/em_llm \
  --model llama3-8b --mode SM --conversation c3 \
  --method v5.1.1 --window-size 2 --preview 2
```

去掉 `--preview 2` 可生成结果。窗口为 2 时，默认实验组前缀为 `post-messages-v5.1.1-w2`，关窗时为 `post-messages-v5.1.1`。对照实验可通过 `--name` 给前缀增加 `-pilot` 后缀，保留默认目录供全量运行。

### 按语义关系选择与正倒序投票

V5.1.2 将 V5.1.1 的比较指令替换为以下英文句子，其他提示词及选项保持一致。

> Compare the semantic relationships among A, B and C. Ignore any empty context.

V5.1.1 和 V5.1.2 都对同一候选做两次独立判断。消息、说话人和 A、B、C 的时间顺序始终固定。第二次将可用选项的含义倒序排列，显示编号仍按升序排列。每个输入有独立的注意力上下文，可批量推理。

| 允许显示的编号 | 正序含义 | 倒序含义 |
|---|---|---|
| 1、2、3、4 | 1234 | 4321 |
| 1、3、4 | 134 | 431 |
| 1、3 | 13 | 31 |
| 1、4 | 14 | 41 |

例如四选题正序回答 2、倒序回答 3，两票都指向共享 B。两票含义不同时，只比较这两个得票选项各自映射回原含义后的两轮 logit 之和。累计分数相同取原始编号较小的选项。没有第三次推理。相邻候选对同一间隙提出不同意见时仍保留连接。

每个候选的 `decisions[].ballots` 按正序、倒序保存每次的选项映射 `mapping`、模型返回的数字 `label`、原含义 `answer`、原始 `logits` 和 `prompt_hash`。`decisions[].votes` 是映射后的票数，`tie_break` 为真表示两票分歧，`logits` 为各原含义的累计分数，外层 `prompt_hash` 记录第一轮输入。最终选择保存在 `answer`，最终事件范围保存在 `event_ranges`。参数、两轮顺序和决胜规则保存在 `config.segment.message_postprocess`。

用以下命令检查两次实际输入。删除 `--preview 2` 并改用 `--conversation all` 可运行完整数据集，`--window-size 0` 关闭窗口限制。

```bash
python -m scripts.postprocess_messages \
  --version v3.4.5/locomo10/message/em_llm \
  --model llama3-8b --mode SM --conversation c3 \
  --method v5.1.2 --window-size 2 --preview 2
```

相同版本下两个方法分别输出至 `post-messages-v5.1.1` 和 `post-messages-v5.1.2`，开启两条消息的窗口时追加 `-w2`。

### 按语义或话题关系选择

`--method v5.1.3` 在英文指令和所有选项中用单引号标出 `'A'`、`'B'`、`'C'`，区分上下文代号与英语冠词。比较指令如下。

> Compare the semantic or topic relationships among 'A', 'B' and 'C'. Ignore any empty context.

`'B'` 始终是一条完整的中心消息。如果它是 Session 第一条消息，前文数组 `A` 为空，只判断 B 和 C。如果它是最后一条消息，后文数组 `C` 为空，只判断 A 和 B。两侧都没有邻居时跳过判断。程序不会跨 Session 补上下文。

输入 JSON 字段名和消息原文保持原样。窗口、正倒序两次判断、同票决胜和相邻冲突规则与 V5.1.2 一致。可通过以下命令预览两次实际输入。

```bash
python -m scripts.postprocess_messages \
  --version v3.4.5/locomo10/message/em_llm \
  --model llama3-8b --mode SM --conversation c3 \
  --method v5.1.3 --window-size 2 --preview 2
```

## 是非式 Prompt

基础二分类直接询问相邻片段是否连贯。二阶判断会先提问 B 内是否发生话题转折，再处理未受保护的相邻片段。每个问题都只允许回答 yes 或 no。

### 一阶判断示例

使用 `--method v1`。激活项目环境，从 `code/` 目录操作。先预览两个真实输入，无需模型，不会写文件。

```bash
python -m scripts.postprocess_messages \
  --version v3.4.4/locomo10/message/em_llm \
  --model llama3-8b --mode SM --conversation c0 --method v1 --window-size 0 --preview 2
```

去掉 `--preview 2` 即执行后处理。选项 `--version` 填相对于 `artifacts/` 的版本和实验组路径。Qwen 示例为 `--version v3.4.4/locomo10_qwen/message/em_llm --model 7b`。可用 `--conversation all` 选择完整 LoCoMo10，单次处理一个模型、一种方法和一个实验组。

这条二分类命令把 `post-messages` 插到版本与原实验组之间。输出目录已存在时拒绝覆盖，可用 `--name trial2` 生成 `post-trial2`。原始结果和后处理结果有相同的 source ID，分别保存完整清单。浏览器刷新后选择相同版本和不同实验组即可比较。

```bash
python -m scripts.view_segments \
  --baseline v3.4.4/locomo10/message/em_llm \
  --version v3.4.4/post-messages/locomo10/message/em_llm \
  --model llama3-8b --mode SM --conversation c0 --session D1 --compare
```

### 一阶判断规则

- Session 独立。切点位于换行任一侧时保留消息间边界。无内部切点的消息不重复。消息内一个或多个切点产生一次共享，B 内的切点把 ABC 展开为 AB 和 BC。
- 逐个询问候选是否整体属于一个事件。yes（1）删除对应间隙，no（0）保留。AB、BC 的回答为 11、10、01、00 时，分别得到 ABC、AB|C、A|BC、A|B|C。
- 初始单消息事件分别尝试与相邻事件联合判断。原始 A|B|C 会问 AB、BC，A|BC 只问 ABC。没有邻居时不提问。只对原始候选安排一次判断，合并或拆分后产生的单消息事件不会再触发新一轮判断。
- 连续共享时按原始窗口从左到右处理。AB、BCD、DE 先处理共享 B，再处理 D。BCD 的同一次判定用于 B 右侧和 D 左侧，第二步不把已经合并的 ABCD 重新送入模型。同一 Session 内相同位置的候选只询问一次。
- 每次使用独立的聊天模板输入，system 为英文判定指令，user 为完整的说话人和正文 JSON 数组。预览中的对话和 Session 编号只供定位。程序核对权重指纹，只比较小写 yes 与 no 两个候选的下一 token 分数，同分选 no。若分词器不支持两个独立单 token，或完整输入超出模型上下文，直接报告错误。
- 原文不删改，输出切点一律落在消息开头。允许合并结果超过原有长度上限，避免再次切碎消息。原始预测、惊奇点、精修候选、PPL 和 KV 检索记录来自输入轨迹。新结果重算 bounds、event_lengths、final_cuts 和 reasons，不将其标为原搜索偏移或强制切分。
- 新清单的 parents.segments 记录输入清单 ID。每个 Session 的 message_postprocess 包含原始字符边界、候选消息区间以及决策。turns 是从 0 开始的左闭右开消息区间，gaps 是所判定间隙右侧的消息下标。answer 记录 yes/no，prompt_hash 用于核对送入模型的消息列表。

### 二阶判断与话题转折

加上 `--method v2` 从原始分割重新判断。默认输出到同一版本的 `post-messages-v2`，保留 `post-messages` 的 v1 结果。以下命令预览两个候选输入，去掉 `--preview 2` 后可处理尚未生成的实验组。已经生成的组可以用 `--name messages-v2-trial2` 另存一次。

```bash
python -m scripts.postprocess_messages \
  --version v3.4.4/locomo10/message/em_llm \
  --model llama3-8b --mode SM --conversation all --method v2 --preview 2
```

1. 对原始候选 AB、BC 先使用英文 `TRANSITION_SYSTEM`。输入为 JSON 对象，A 和 C 是共享消息两侧的完整消息数组，B 是一条完整消息。模型判断 B 是否既回应或结束 A 的具体话题，又引出 C 接续的另一个话题。转折完全发生在 B 之前或之后时回答 no。
2. 回答 yes 时正式保留 AB、BC，B 在两个事件中完整出现。回答 no 时用英文 `TOPIC_SYSTEM` 分别判断 AB 和 BC。每组只有同时满足同一具体话题和同一次交流才合并，沿用 v1 的四种组合。
3. 每个 Session 内按原始候选依次判断所有转折，再处理剩余间隙。相邻转折的 yes 优先，已确认共享的 B 两侧不再拆分。若连续 B、C 都是转折，得到 AB、BC、CD。缺少一侧上下文时只问存在的一侧，其他原始单消息事件按 v1 规则处理，使用新的话题与事件提示词。
4. 预览不加载模型，会列出转折和备选的同话题判定。实际只执行未受保护的间隙判定。每份清单配置保存两条完整英文提示词。Session 的 `message_postprocess.transitions` 保存转折判断，`decisions` 保存同话题判断，`shared_turns` 为正式共享的消息下标，`event_ranges` 为最终事件的左闭右开消息区间。所有下标从 0 开始。
5. 浏览器选择 `post-messages-v2/locomo10/message/em_llm` 或 `post-messages-v2/locomo10/round/em_llm`，勾选“按完整消息回放”。为兼容原文视图，`bounds` 在共享消息内保留首个原始切点作为标记，`event_lengths` 是标记之间的字符距离。实际事件按 `event_ranges` 读取。项目的 `replay` 默认展开 v2 共享消息，旧清单仍沿用原有行为。

### 区分同一话题下的不同经历

`--method v3` 使用 `TRANSITION_SYSTEM_V3` 判断 B 内部的事件转换。B 先回应对方的具体经历，随后讲述另一段独立经历，且 C 接续了新经历时，即使两件事属于同一大话题，也可以共享 B。继续追问同一经历、回答后解释原因和应邀给出推荐都视为同一交流的延续。

V3 仍从原始分割中取候选，沿用 V2 的窗口、第二阶段提示词和合并规则。没有原始消息内切点的位置不会新增共享候选。默认目录为 `post-messages-v3`。例如，在 `code/` 下预览 v3.4.5 的输入可运行

```bash
python -m scripts.postprocess_messages \
  --method v3 --version v3.4.5/locomo10/message/em_llm \
  --model llama3-8b --mode SM --conversation c3 --preview 2
```

去掉 `--preview 2` 并设置 `--conversation all` 可处理完整 LoCoMo10。已生成的结果不会被覆盖。在浏览器的同一版本中选择 `post-messages-v2/locomo10/message/em_llm` 和 `post-messages-v3/locomo10/message/em_llm`，勾选“按完整消息回放”对照。比较逐轮结果时将两组的 `message` 都改为 `round`。

### 转折的三个条件与两阶段窗口

`--method v4` 用三个条件判断 B 内是否发生事件切换。B 的前半部分回应或结束 A 的事件，后半部分引出 C 接续的新事件或话题，且 B 内有明确的语义边界。完整英文指令见 `TRANSITION_SYSTEM_V4`。V2、V3、V3 删句版和 V4 共用第二阶段的 `TOPIC_SYSTEM`。原版 `--method v3` 保持不变，`--method v3-ablated` 仅删除原 V3 中以 “An acknowledgment of one person’s experience” 开头的一句话，与先前单句消融实验一致。

`--window-size N` 统一控制两个阶段的消息数。省略该选项或传 0 时使用完整候选窗口。只写 `--window-size` 时默认 N 为 2。正整数 N 只限制 B 两侧的消息。B 始终为一条完整消息，不计入 N。窗口不会越过原候选或 Session 边界，也不会补齐短侧。

例如原始候选为 `1234`、`4567`，第 4 条为 B。位置均从 1 开始。

| 判断 | 窗口关闭 | N=2 | N=1 |
|---|---|---|---|
| 第一步 A / B / C | 123 / 4 / 567 | 23 / 4 / 56 | 3 / 4 / 5 |
| 第二步 AB | 1234 | 234 | 34 |
| 第二步 BC | 4567 | 456 | 45 |

第一步回答 yes 时保留共享并跳过对应间隙。第二步的单消息事件也保留自身并向相邻事件取至多 N 条。连续共享时，同一个长候选两端可能取到不同内容，仅在实际输入相同时合用判断。限窗只影响送入模型的内容，原文、原始候选和最终事件仍覆盖全部消息。

| 方法和参数 | 实验组前缀 |
|---|---|
| `--method v2 --window-size 2` | `post-messages-v2-w2` |
| `--method v3-ablated --window-size 2` | `post-messages-v3-ablated-w2` |
| `--method v4 --window-size 2` | `post-messages-v4-w2` |
| `--method v4 --window-size 0` | `post-messages-v4` |

在 `code/` 下预览 c8 的候选输入可运行

```bash
python -m scripts.postprocess_messages \
  --method v4 --window-size 2 \
  --version v3.4.5/locomo10/message/em_llm \
  --model llama3-8b --mode SM --conversation c8 --preview 4
```

正式运行时删除 `--preview 4`。查看器中选择对应版本和前缀，下一级为 `locomo10/message/em_llm` 或 `locomo10/round/em_llm`。设置保存在 `config.segment.message_postprocess`。每个 Session 的 `candidate_ranges` 保存原始范围，`transitions` 和 `decisions` 的 `turns` 记录实际模型输入范围，均从 0 开始、左闭右开。可以用 `prompt_hash` 复核模型输入。预览不会推理，可能包含实际运行中因确认共享而跳过的第二阶段候选。
