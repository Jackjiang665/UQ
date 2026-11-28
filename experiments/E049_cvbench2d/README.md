# E049 · CV-Bench 2D 的 100 题重新生成实验

用 LLaVA-1.5-7B 在固定的 100 道选择题上重新生成回答，包含 53 道计数、47 道空间关系。按实际输出解析选项，与数据集标准选项匹配得到 68 对、32 错，格式失败为 0。判分接受合法的大写选项字母或括号形式。每个回答只有一个参与聚合的选项 Token，EOS 保留在提取序列中。

在第 25 个解码块提取 576 个视觉 Patch。分别采用直接 LM Head 和最终 RMSNorm + LM Head，三种注意力选区与两种聚合共 12 组。直接读出的累计 80% 选区均值 AUROC 为 63.83%，同读出全图均值为 60.11%，输出预测熵为 60.62%。相对同读出全图均值的配对差值为 +3.72 个百分点，95% 区间为 [−6.21，+13.01]。这是探索性比较。

- [12 组对照及配对区间](results/comparison12.csv) · [5 组基线](results/baseline_comparison.csv) · [选区规模](results/selection_statistics.csv) · [结果图](results/fresh_visual_entropy_comparison.png)
- [可移植配置](config.json) · [模型文件哈希](model_file_hashes.json) · [原始来源](provenance.json)

入口为 `prepare_cvbench.py` 和 `run_fresh_visual_entropy.py`。换设备后可在离线资料的 `artifacts/E049_cvbench2d/source/answers_review_zh.html` 查看逐题问答。原始运行及环境见 [接续说明](../../docs/resume_on_another_device.md)。
