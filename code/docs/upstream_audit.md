# 本地快照审计

两树均无 Git 元数据。audit.json 按相对路径记录 SHA256、函数范围、形参和静态调用，不能推断未运行的参数。原版入口保留在 ../documents 下。

* LiCoMemory dataset/locomo.py:90–154 按连续编号转换 D1 起的会话，附加 caption，日期降到天。extract_evidence_prefix 只保留两字符，会混淆 D10 和 D1。评价保留完整 dia_id。chunking/chunk_processor.py:57–97 需要 dialogue_input，编号从整数 0 开始。dialog_chunk_processor.py:25–142 清理空白，末 turn 在首个双引号处截断，连续两条同一说话人也配对。保留原始 turn，无法对齐时停止。
* coregraph/dynamic_memory.py:167–245 批量调用 dialogue_extractor.py:232–309。实体按类型和名字相似度合并，关系仅比较小写三元组，threshold 参数未参与判断。graph_builder.py:35–65 的 DiGraph 同向边覆盖且未传 chunk_ids。扩展保留 occurrence 并独立恢复边来源。增量入口 dynamic_memory.py:375、486 与批量不同。摘要采用 session_summarizer.py:217–275 的增量模板。
* query/query_processor.py:91–160、456–618 先实体再关联边，余弦加 0.2 实体奖励，候选 max(2k,20)，摘要另算。triple_reranker.py:138–201 的时间尺度至少一天，无问题时间时权重为 1。按三元组顺序首次取块，整数 0 必须进入 chunk_ids。215–253 按 top_chunks 排版，没有 4800 token 截断。Memory.yaml 取 5/20/15/1 和 0.2。
* EM config/llama31.yaml 默认关闭 refinement。em_llm/attention/em_llm.py:199–268 使用目标标签概率、首块样本标准差、后续 remainder 历史、上一块最后切点和 [B,L,H,T,D] 点积。similarity_refinement/segmentation.py:4–52 右端开区间，M 最大、C 最小。similarity.py:3–59 分母 4m，C 取较小社区值。离线移植用目标 token 坐标和有界滑窗，未模拟长期缓存、原生 S 或完整 KV 淘汰。论文全文、真实运行参数、原版基准与 GPU 对齐未核实。

## 运行选择与差异

* EM em_llm/utils/greedy_search.py:100–113 用下一个 token 作标签，em_llm.py:65–100 捕获旋转前 K。context_manager.py:794–808 仅 perhead 时展开 GQA；907–923 非 refinement 分支先写入再取统计，首块不同。主线使用目标 token 的坐标、第一位 null、float32 NLL 与共享 refinement 阈值。官方在预测位置保存 divide，移植在目标位置切分，存在一位坐标区别。窗口位置从零重算，保留上一执行块末尾预测，超长区间按 128 token 强制切分。该后处理没有复现原生缓存淘汰。固定图对照见 em_native.log。
* LiCoMemory config/Memory.yaml:67 的 enable_CogniRank 为 false。当前可选加权重排或论文调和平均。批量模式每个最终事件独立生成一次摘要。每个原始 Session 内用 LiCoMemory 的 LoCoMo 规则切块，再按原版元组格式抽取实体关系。同一对话两组共用已校验的抽取结果。含有该块任一消息的事件均可索引该块以及其中的实体和关系。实体、关系走原版去重，关系保留每次出现的实际 Session 日期。按关系名扩展 MultiDiGraph 并沿用上游候选计算，见 native_candidates.py。CogniRank 保留候选粒度中位数，最高合法路径决定事实顺序，块按来源先后列出，保留首次命中去重。
* dataset/locomo.py:151–181 对缺失答案补 Context insufficient to answer。项目保留原始数据，仅在判分阶段统一替换第 5 类参考答案。原 Judge 采用子串判断，扩展严格校验。当前未证实与论文表格同口径。
