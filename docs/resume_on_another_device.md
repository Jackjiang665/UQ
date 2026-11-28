# 换设备后继续研究

## 恢复代码与离线资料

1. 克隆仓库并打开 UQ 根目录的 [README.md](../README.md)。
2. 如果要看逐题图像和网页，把私有备份 `UQ-E049-E053-artifacts.zip` 带到新设备。从 UQ 根目录解压，ZIP 内已经含有 `artifacts/` 这一层。随包生成的 `.zip.sha256` 可核对传输完整性。
3. 只有 Git 克隆时，可以读实验方案、源代码和汇总结果。恢复 ZIP 后，可以打开下表对应的离线页面。

```sh
git clone https://github.com/Jackjiang665/UQ.git
cd UQ
```

| 实验 | 相对 UQ 根目录的打开位置 |
| --- | --- |
| E049 · 100 题 | `artifacts/E049_cvbench2d/source/answers_review_zh.html` |
| E050 · 错误分析 | `artifacts/E050_cvbench2d_error_analysis/source/index.html` |
| E051 · 20 例 | `artifacts/E051_cvbench20_case_review/source/index.html` |
| E052 · Patch 词频 | `artifacts/E052_cvbench_patch_vocabulary/source/index.html` |
| E053 · VisualCoT | `artifacts/E053_visualcot/viewer/index.html` |

ZIP 含 1,085 个文件，约 260.5 MiB。迁移时逐文件核对了 ZIP 与本机资料的 SHA-256，以及案例网页的图像路径。模型权重和用于整批复算的原始运行张量可从原服务器访问。

## 接上原服务器

用自己的 SSH 配置访问 `A100` 和 `new4090`。在 A100 上，历史项目根目录为 `/data/user/jhc/projects/VAUQ`，环境入口为该目录下的 `.venv/bin/python`。2026-11-28 实查 Python 3.11.11、Torch 2.6.0+cu124、Transformers 4.57.1、NumPy 1.26.4、SciPy 1.15.3 和 scikit-learn 1.6.1。CV-Bench 全量数据清单和 2,638 张图在 new4090 的 `~/projects/VAUQ/reproduction_audit/assets/cvbench_20261104_v1/`，已核对目录与图像计数。

以下路径相对 A100 上的历史 VAUQ 根目录，均已确认存在。

| 记录 | 目录 |
| --- | --- |
| E049 · 100 份原始特征 | `reproduction_audit/experiments/E049_cvbench2d_fresh_visual_entropy/runs/fresh100_20261115_v1` |
| E050 · 分任务诊断 | `reproduction_audit/experiments/E050_cvbench2d_error_analysis/runs/error_analysis_20261122_v1` |
| E051 · 20 例 | `reproduction_audit/experiments/E051_cvbench20_case_review/runs/review20_20261123_v1` |
| E052 · 词表读出 | `reproduction_audit/experiments/E052_cvbench_patch_vocabulary/runs/cached100_v1` |
| E053 · 30 份原始特征 | `reproduction_audit/experiments/E053_visualcot_patch_pilot/runs/pilot30_v1` |

## 从缓存接续

查看已有网页可直接用浏览器。复算 E052 汇总需要 Python、NumPy 与 Pillow。复制本地 E052 的 `source/` 到一个新目录作为输出，以保留原快照。再从 UQ 根目录运行下面命令，按需替换输出路径。

```sh
python experiments/E052_cvbench_patch_vocabulary/summarize_cvbench_patch_vocabulary.py --output-dir artifacts/E052_reanalysis --inputs artifacts/E049_cvbench2d/source/inputs --scores artifacts/E050_cvbench2d_error_analysis/source/sample_scores_and_flags.json
```

完整推理在服务器上继续使用原环境与 [VAUQ 固定版本](../baselines/README.md)。E049 的 [配置](../experiments/E049_cvbench2d/config.json) 记录数据集及模型 revision。将配置复制到新运行位置，填入该设备实际的权重和数据路径，再对同一份配置执行 `run_fresh_visual_entropy.py --mode prepare` 和 `--mode run`。具体参数见 `--help`。E050–E052 若要重新从隐藏状态分析，按各实验配置或 `--source-run` 指向原 E049 运行。E053 的固定回答重放条件见 [E053 实验页](../experiments/E053_visualcot/README.md)。

本次迁移验证了可用入口、离线资料与统计复算。E049 的 17 个、E050 的 15 个 AUROC 和各自区间与原表一致，E052 的三张汇总 CSV 从缓存复算一致。此次未重新运行模型推理。
