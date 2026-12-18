# SMC 联合边界优化

SMC 是本项目新增的实验方法。原有配置和默认 S、SM、SC 保留。独立配置 `configs/smc.yaml` 使用 Qwen2.5-7B、256 C、gamma 2、双向半径 32、首段保护 16、最小间距 8、最长事件 512。默认只运行 SMC，alpha 为 0.5，epsilon 为 1e-8。可通过 segment.smc.alpha 和 segment.smc.epsilon 修改，或使用 CLI 的 --alpha 和 --epsilon。支持 [0,1] 内的任意有限 alpha，epsilon 必须为正且有限。

## 在 code 目录操作

已有 c0 样例沿用 v3.1.0/b256_C 的 source，保留同一来源 ID，方便逐字对照。运行其他会话时可先用新的空输出目录执行 prepare，或复制需要对照的相同 source 目录。不同 alpha、更新模式和配置请分别指定独立的 output 或 --out。已有结果按哈希校验，参数冲突会报错。

```bash
python -m lico_events segment --config configs/smc.yaml --conversation c0 --offline --resume
python -m scripts.view_segments --version v3.2.0/b256_C --mode SMC --session D1 --inline
python -m scripts.view_segments --version v3.2.0/b256_C --mode SMC --baseline v3.1.0/b256_C --baseline-mode SM --compare --session D1
python -m lico_events replay --config configs/smc.yaml --segments artifacts/v3.2.0/b256_C/c0/segment/q25_7b_inst/SMC --offline --resume
```

单独选择另一个 alpha 的示例，需在已有 source 的情况下执行。

```bash
python -m lico_events segment --config configs/smc.yaml --conversation c0 --modes SMC --alpha 0.25 --epsilon 1e-8 --out artifacts/v3.2.0/b256_C/c0/segment/alpha025 --offline --resume
```

增长试验可在独立配置中设 `segment.update_unit: message` 或 `round`。沿用项目的前缀重算、消息间换行和两条消息一轮的处理方式。若要同一次前向运行四种方法，请在新的输出目录使用 `--modes S SM SC SMC`。

## 实现核对

- 上游代码位于 `../documents/EM-LLM-model-main/em_llm/attention`。em_llm.py 从 refine_from_layer 到最后一层拼接 Key，按层、头和通道求内积。项目沿用 segment.forward 的 pre-RoPE Key 捕获，有原生 k_norm 时取其输出。7B 使用第 20 至 27 层。精度 A 使用原精度，B 将评分子图提升至 FP32，C 在母图点积前将 Key 提升至 FP32。
- similarity_refinement/similarity.py 的 modularity 用邻接矩阵总和的一半作为 m，按行列强度外积除以 2m 得到期望边权，将两个社区内部的实际与期望边权之差累加后除以 4m。conductance 将跨社区边权除以内部权重和剩余权重中的较小者，按上游实现处理零分母。segmentation.py 使用返回元组第 0 项即最小导通率。SMC 直接调用这两个函数。
- 默认走项目的 bidirectional。搜索受前后切点间距、首段保护、块起点、动态子图和半径共同限制。Buffer 提供之前的 Key，不能把切点移回已完成的块。固定块和增长模式沿用各自的缓存逻辑。每个方法按本方法前一个选中位置决定后续子图。显式 native 兼容配置沿用单向左搜与首个最优位置规则。
- debug.search 中 first 含、last 不含。位置相对当前块，绝对 token 位置等于 debug.start 加该位置。局部划分下标等于位置减去 subgraph 左端，社区为 [0,t) 和 [t,T)。没有额外 +1。精修后 project 处理最长事件、字符映射及 Session 收尾。当前项目只记录 speaker_span 和 content_span，未执行角色与正文之间的边界纠正。
- 每个合法位置在同一局部图和同一划分上各算一次 M、C。仅使用该窗口两项均有效的位置，分别在 FP64 做 min-max。极差小于 epsilon 时该列记为零。最大化 alpha log1p(M_norm) − (1−alpha) log1p(C_norm)。端点按原始指标排序，alpha=0 最小化 C，alpha=1 最大化 M。双向并列先选距原位最近者，再选靠左者。中间权重遇双列平坦、或全部位置无效时保留原位。异常记录候选位置、指标和原因，无法序列化的数值存 null。每个窗口独立归一化。
- 与原方法共享 token 轨迹、边界、PPL、层号、阈值、模型修订、运行环境、来源和上游哈希。额外保存 config.segment.smc、smc_code、每个窗口的原始及归一化分数、scores 对数得分、ties、invalid 和 fallback。trace.jsonl 记录前向、母图、smc、smc_window、缓存命中等。smc_sessions 保存参数快照及逐 Session 校验缓存。locks/pre_smc.json 仅对已存在且代码指纹匹配的旧版 manifest 提供恢复兼容。未完成且缺少 manifest 的历史缓存仍受原有校验限制。

## SMC_RATIO 归一化直接求比

本项目的独立扩展。使用同一窗口、同一子图和同一组有效候选，分别对 Modularity 和 Conductance 的第一个返回值做 FP64 Min-Max 归一化，最大化 `M_norm / (C_norm + epsilon)`。无 alpha、幂或加一平移。配置 `segment.smc_ratio.epsilon` 或 `--epsilon`，默认 1e-8。epsilon 同时作为判定极差过小的阈值，极差低于阈值的指标归零。两个指标均无区分度或无有效候选时保留原切点。并列规则沿用当前搜索策略。

当 C_norm 为 0 时，该位置仍参与比较。若 M_norm 也为 0，得分为 0，否则得分为 M_norm / epsilon。因此较小的 epsilon 可能让结果接近 SC。原始值、归一化值、得分、并列位置和回退原因保存在各次更新的 debug.search 中。

独立配置 `configs/smc_ratio.yaml` 使用 7B、message_C、gamma 2.5、双向半径 32。运行前准备同版本的 source，使用空输出目录。已有同配置结果可加 --resume。混跑可指定 `--modes S SM SC SMC SMC_RATIO`，其中 --alpha 仅用于 SMC，--epsilon 同时用于两个联合方法。

```bash
CUDA_VISIBLE_DEVICES=0 python -m lico_events segment --config configs/smc_ratio.yaml --conversation c0 --offline --resume
python -m scripts.view_segments --version v3.2.4/g25/message_C --mode SMC_RATIO --baseline v3.2.3/g25/message_C --baseline-mode SMC --session D1 --compare
```
