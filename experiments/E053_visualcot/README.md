# E053 · VisualCoT 30 题探索实验

LLaVA-1.5-7B 在 A100 完成 30 题，GQA、TextCaps、TextVQA 各 10 题。按题号哈希固定选样，沿用 VAUQ 作者发布的回答 Token 和标签，15 对、15 错。每题对固定回答执行原图、VAUQ 遮挡、零遮挡校验三次前向，合计 90 次。两题技术检查通过。生成与判题调用均为 0。

## 方法和结果

读取第 25 个解码块（零基索引 24）的 576 个视觉位置。对每个答案 Token，在预测位置取视觉注意力并选区。同一份隐藏状态分别用直接 LM Head 与最终 RMSNorm + LM Head 计算完整词表熵。响应分数对非特殊答案 Token 求均值。VAUQ 在同一张补边图和同一个固定回答上计算，同时报告原口径与排除 EOS 后的对齐口径。

| 分数 | 错误检测 AUROC |
| --- | ---: |
| 直接 LM Head · 累计 80% 选区均值熵 | 53.78% |
| 直接 LM Head · 全图均值熵 | 53.78% |
| 输出预测熵 | 85.78% |
| VAUQ · 对齐非特殊答案 Token | 90.67% |
| VAUQ · 原口径 | 92.00% |

本方法主设置相对对齐 VAUQ 低 36.89 个百分点，95% 配对区间为 [−61.79，−11.11]。区间使用 2000 次按标签分层的同题 bootstrap。逐 Token 与语义片段分析沿用回答级标签作为代理，独立的局部真伪仍待标注。这批 30 题用于探索和案例核查。

- [全部响应级 AUROC 与区间](results/response_auroc.csv) · [语义片段统计](results/span_auroc.csv) · [首子词敏感性分析](results/first_semantic_subword_auroc.csv)
- [冻结设置](config.json) · [文件与版本来源](provenance.json) · [VAUQ 基线](../../baselines/README.md)

## 本机查看

在 UQ 中打开 `artifacts/E053_visualcot/viewer/index.html`。查看器提供 30 题的原图、问题、两种答案、作者判分、证据框、逐 Token 注意力、双读出词表熵及 Patch Top-10。网页可直接离线打开。逐题和逐 Token 分数、原始统计说明及可读缓存位于 `artifacts/E053_visualcot/source/auroc_analysis/`。

本地已有原始阅读快照时，从 UQ 根目录运行打包脚本可重建页面。

```sh
python experiments/E053_visualcot/viewer/package_data.py --out artifacts/E053_visualcot/viewer_rebuild
```

## 执行入口

- `run_visualcot_patch_pilot.py` 负责准备固定样本、检查输入、执行推理以及证据框统计。
- `analyze_visualcot_auroc.py` 读取原始运行的逐题张量与分数，输出 AUROC 和逐 Token 统计。
- `render_visualcot_patch_pilot.py` 生成静态案例报告。`viewer/package_data.py` 将已导出的数据打包成离线交互页。

完整逐题 `features.npz` 在 A100 原始运行目录。完整推理需要作者代码、固定模型快照和 GPU 环境。复跑使用新运行目录，按原配置放入 `plan.json`、`config_frozen.json`、`bbox_sources.json`、`input_checks.json`、`inputs/` 及 E049 模型校验文件 `e049_runtime_binding.json`。重新准备与核验输入时，可用运行脚本的 `--help` 查看各阶段参数。原始运行目录和迁移验证见 [工作日志](../../worklog.md)。
