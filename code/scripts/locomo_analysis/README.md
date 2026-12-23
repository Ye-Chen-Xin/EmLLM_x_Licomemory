# LoCoMo 五组问答的离线复核

在 `code/` 下执行。输入为本地 LoCoMo10 数据集、原始 Session 和四个事件组的完整 ecnu-max 问答、判分、事件及 Chunk 清单。分析只读这些文件，不启动推理，也不需要 API 密钥。

```bash
python -m scripts.judge_queue --status --config results/licomemory-1835.yaml
python -m scripts.locomo_analysis --config results/licomemory-1835.yaml
```

如使用其他本地配置，将 `--config` 指向该 YAML。配置中的 `dataset.root` 应指向生成清单时使用的原始文件，`output` 指向包含各段对话和 `judge_queue_ecnu/` 的目录。分析默认读取当前判分批次的汇总表，也可用 `--run` 指定对应的计时子目录名。该选项只选择校验用的汇总表。逐题结果仍读取各组已保存的清单。

## 查看结果

默认输出目录是 `results/locomo-judge-analysis/`，可用 `--out` 指定其他本地目录。重复执行会覆盖该目录中的同名分析文件。生成的报告和逐题表包含本地数据和模型回复，保留在忽略目录中。

| 文件 | 内容 |
|---|---|
| `report.html` | 在浏览器中按题型、正确性变化、召回变化查看原文和答案 |
| `scores.csv`、`pairs.csv` | 各组得分、按题及按整段对话的双侧配对检验 |
| `questions.csv`、`audit.json` | 逐题回答、命中证据和复核记录 |
| `speakers.csv` | 同段对话中交换人物姓名后唯一匹配且证据相同的题对 |
| `retrieval.csv`、`chunk_overlap.csv` | 标注证据召回变化和两两检索重合度 |

## 解释口径

- 每份摘要由对应 Session 或事件的完整消息生成。关系抽取使用原始 Session 中每两条消息组成的 Chunk。一个 Chunk 跨多个事件时，关联的实体和关系可通过该 Chunk 连到每个事件。
- 脚本针对共享原始 Chunk、共享候选关系的五组加权重排实验。它复核每条路径的关系与摘要分数权重、前 20 条关系以及最多 15 个去重后的原文块。其他排名配置应单独分析。
- 原文召回指每题命中的标注消息占该题标注消息的比例，再对有标注的题取平均。Chunk 重合率按每题两组返回块编号的交集大小求和，除以参照组返回块数之和。重合率有方向，交换参照组后分母可能不同。
- 对话级置换检验在同一段对话内整体交换两组结果，以保留同段问题之间的关联。各子组的 p 值未做多重比较校正。固定切块下的重合率不能单独说明改变切块规则的因果效果。
