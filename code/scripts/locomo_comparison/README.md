# LoCoMo10 下游对比

在项目的 code 目录使用已有的本地数据、实验产物和 trace 运行。整个过程离线，不读取密钥。保留 Python 的断言检查。

```bash
.envs/lico-core/bin/python -B -m scripts.locomo_comparison
.envs/lico-core/bin/python -B -m pytest -q tests/test_locomo_comparison.py
```

- `extract.py` 定义要读取的组别，检查题目、参考答案、图谱、作答、判分、分割边界、检索消息与 token 用量。缓存命中的用量按相同模型配置和提示词的哈希查找。
- `analysis.py` 写入逐题、分题型、分对话、配对和证据变化 CSV。判分差值为 B 减 A。多组均值比较时，每段对话内所有配置共用一个符号。
- `__main__.py` 生成离线 HTML、Markdown 和压缩包。结果写在 `results/locomo-comparison-20261226/`。CSV 用 UTF-8 BOM 编码。分发包不含原始对话、回答或提示词。
- 只修改呈现时可在第一条命令后加 `--reuse` 复用本地 verified.json。默认模板根据本次数据生成表格。需要保留本地解读时，可将自定义的 `tables.md.in` 和 `template.html` 一同放入输出目录下的 `local-templates/`，并在实验结果变化后复核文字。

建库统计由 build_stats.py 读取所有选定组的图谱，使用原提示词模板匹配本地模型的生成日志。只重建该统计可用下列命令。

```bash
.envs/lico-core/bin/python -B -m scripts.locomo_comparison.build_stats
.envs/lico-core/bin/python -B -m scripts.locomo_comparison --reuse
```

build.csv 和 build-by-dialogue.csv 含独立建库用量、直接复用基线的单元数、缓存调用、本组实际生成、去重前后实体和关系、来源路径以及图文件大小。445 与 446 共用事件抽取响应缓存。可能从历史组读取同一提示的计数，分析范围仍以指定组别为准。
