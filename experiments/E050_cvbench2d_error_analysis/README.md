# E050 · 原 100 题的错误案例诊断

沿用 [E049](../E049_cvbench2d/README.md) 的回答、标签与分数。计数 53 题有 35 对、18 错，空间关系 47 题有 33 对、14 错。直接读出的 80% 选区均值熵在两类任务的 AUROC 分别为 60.95% 和 68.61%，与同读出全图均值的差值区间均跨零。相关性与分布只用于定位差异和选取案例。

按任务和读出方式固定低熵错误、高熵正确、全图与选区排序差异三类规则，共选到 11 个不同案例。统计保留原 GPU FP16 缓存分数。高注意力 Patch 的 Top-10 词表概率由原模型头在 CPU FP32 补充，供案例核查。

- [任务样本数和正确率](results/task_statistics.csv) · [任务 AUROC 与区间](results/task_auroc.csv) · [配对差值](results/paired_auroc_deltas.csv) · [相关性](results/correlations.csv) · [图](results/task_auroc.png)
- [可移植配置](config.json) · [脚本版本来源](provenance.json)

入口为 `analyze_cvbench_error_cases.py` 和 `render_cvbench_error_analysis.py`。迁入的是 E051 复用的共用版本，E050 当时的分析和读出脚本快照随离线资料保留。案例页为 `artifacts/E050_cvbench2d_error_analysis/source/index.html`。
