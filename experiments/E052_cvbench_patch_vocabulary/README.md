# E052 · 100 题高频 Patch 词表项

复用 [E049](../E049_cvbench2d/README.md) 的 57,600 个视觉 Patch。用原模型 LM Head 与最终 RMSNorm 在 CPU FP32 读取词表概率，熵统计仍用原 GPU FP16 缓存。保持原回答和判分。

直接读出时，`▁kwiet` 和 `▁anch` 在全图成为 Top-1 共 522/57,600 次，在每题注意力 Top-8 中为 511/800 次。部分热点来自补边，0143 和 0313 的命中位置都在真实画面。扣除隐藏维度 1415 和 2533 的读出贡献后，280 个 `kwiet` 的直接 Top-1 全部消失，`anch` 仍有 194/242 保持 Top-1。这个干预只用于检查词表读出。原注意力及回答保持原缓存，生成中的因果贡献仍待验证。

- [全局词频](results/global_summary.csv) · [位置与区域统计](results/region_statistics.csv) · [读出诊断](results/readout_diagnostics.csv) · [位置热力图](results/position_heatmaps.png)
- [可移植配置](config.json) · [来源](provenance.json)

入口为 `read_cvbench_patch_vocabulary.py`、`summarize_cvbench_patch_vocabulary.py` 和 `render_cvbench_patch_vocabulary.py`。100 题网页为 `artifacts/E052_cvbench_patch_vocabulary/source/index.html`。已有词表缓存可直接复算汇总，步骤见 [接续说明](../../docs/resume_on_another_device.md)。
