# 增量前向与 Attention Sink

在分割配置的 segment 下启用。完整示例见 configs/llama_kv.yaml。

```yaml
segment:
  kv_cache: true
  attention_sink: true
  n_init: 128
  n_local: 4096
  kv_offload: false
  persist_local_keys: false
```

每个原始 Session 建立独立的 Transformers DynamicCache。单卡实验中各层的 K/V 均驻留在该 GPU 上，Session 结束后释放引用。分割过程中不会将 KV 序列化、卸载到磁盘或保存到断点。正常保存的 row.json、manifest.json 和 trace.jsonl 包含分割结果、候选分数和运行记录。恢复时读取完整 Session 的结果，未完成的 Session 从头再算。

每次更新只向模型提交新增 Token。沿用原有的跨更新首 Token NLL 对齐，以及用于分割图的 Pre-RoPE Key Hook。模型内部的 KV 供因果注意力复用，边界精修的 Key Buffer 用于构图，两者分开管理。SDPA 使用紧凑缓存下标建立因果掩码，RoPE 使用 Session 内绝对位置。未加入 EM-LLM 的历史事件检索。

启用 attention_sink 时，在每次更新前保留开头 n_init 个 Token 和以本次更新末端为准的最近 n_local 个 Token，重叠只保留一次。假设已处理 5000 个 Token，下一次输入 100 个，当前前向使用 [0,128) 和 [1004,5100)，其中 [5000,5100) 是本次新增部分。保留开头的原始 KV，不添加特殊 Token，也不强制注意力权重。该实现按更新块裁剪，使用绝对位置，不保证超出模型训练长度的精度。关闭 attention_sink 时仍能保留增量缓存，n_init 在阈值统计中的作用不变。旧配置缺省 kv_cache 为 false。

v3.3.2/message_C 与 v3.3.1/message_C 共享相同原文、模型和边界参数。运行以下命令核对两版的最终字符切点与初始 Token 切点，并查看具体案例。

```bash
python -m scripts.compare_kv
python -m scripts.view_segments --baseline v3.3.1/message_C --version v3.3.2/message_C --model llama3-8b --mode SM --session D1 --compare
```

本地模型目录名含 3.1，随附说明及配置指向 Meta-Llama-3-8B-Instruct。本次记录的是本地权重目录摘要。key_comparison.json 仅含输入、层号、余弦相似度与距离，不含 Key 或 Value。对照使用同位置、同 ID 的末尾 Token，分块长度为 4，层号从 0 开始。

背景阅读可参见 [StreamingLLM](https://arxiv.org/abs/2309.17453)。

如需重新跑 10 个 Conversation，复制 configs/llama_kv.yaml 并把 output 改到不存在的新目录，然后运行 `CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m scripts.sweep_kv --config 你的配置路径`。脚本会校验模型版本并使用 v3.3.1/message_C 的相同原文。单个 Conversation 可用原 segment 命令及 --source 指定已有原文，恢复时使用相同参数与设备并添加 --resume。
