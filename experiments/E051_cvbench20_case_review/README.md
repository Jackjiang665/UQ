# E051 · 20 例视觉熵与词表分布

从 [E049](../E049_cvbench2d/README.md) 的 100 题中，按计数／空间关系和正确／错误分层。每层选直接读出全图熵最低 2 例、最高 2 例，以及剩余样本中全图与 80% 选区任务内排名差最大的一例。每种任务 10 例，各 5 对 5 错。固定筛选的 20 例用于诊断，原批次正确率仍为 68%。

每例显示原图、问答、原标签、输出熵、双读出视觉熵及注意力。每例的 8 个高注意力 Patch 保存双读出 Top-10，共 3,200 项。原有 6 例的词表读出从 E050 复用，另 14 例用 CPU FP32 补充。图和统计沿用原缓存熵。

- [筛选记录](case_selection.json) · [可移植配置](config.json) · [来源与校验](provenance.json)

入口为 `prepare_cvbench20_review.py` 和 `render_cvbench20_review.py`。案例页为 `artifacts/E051_cvbench20_case_review/source/index.html`，逐题 CSV 和人工观察表也在该目录。
