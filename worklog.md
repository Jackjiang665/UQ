# 研究工作日志

## 我的日志要求

- 只有我明确提出要写或更新 `worklog.md` 时，Agent 才写。做完实验、改代码或整理文件时，遇到是否需要记日志的情况，由我决定。
- 动笔前先和我沟通，确认这次要记什么、我怎么理解这件事，以及我希望怎么表达。沟通清楚后，再按我的理解和要求写。
- 有没说清楚的地方先跟我对齐。已完成的事、我的判断和待验证的想法按我们确认的口径记录。写完后，按这次沟通确认的范围提交。

## 2026-11-28 · UQ 研究入口

- 在仓库首页整理视觉 Patch 表示、回答位置视觉注意力和响应级错误检测三条线索，加入已有的 LLaVA-1.5 架构图。
- 整理了建议的仓库布局。下一批先迁 E053 的运行与分析代码、配置、逐题分数和本地交互查看器，再迁 E049–E052。移动前先核对原运行脚本和相对链接。
- 现有 E053 结果仍在原项目的「区域语义分散程度/语义簇/20261127_visualcot_patch_pilot」，当前查看器入口为 `visualcot_viewer/dist/index.html`。历史工作日志与 A100 运行记录可从原项目的「02_projects/VAUQ/worklog.md」接续。

## 2026-11-28 · E053 迁入 UQ

- 迁入 [E053 实验记录](experiments/E053_visualcot/README.md)、配置、响应级和语义片段统计，以及准备、推理、分析和查看器打包代码。仅复用 E053 所需的共享函数。原工作树文件哈希及作者固定版本见 [来源清单](experiments/E053_visualcot/provenance.json)。
- 本机交互页为 `artifacts/E053_visualcot/viewer/index.html`。原阅读快照保存在 `artifacts/E053_visualcot/source/`。文件共 210 份，逐文件 SHA-256 与来源一致。重建的 94 个查看器文件也与原包一致。Chrome 离线检查全部 30 题，图片、Patch 词表、逐 Token 切换和正确性筛选均通过。
- 用已有逐题分数复算全部 19 个响应级 AUROC 与 95% 区间，首语义子词敏感性表也一致。本次未重新做模型推理。完整原始张量在 A100 的原运行目录 `/data/user/jhc/projects/VAUQ/reproduction_audit/experiments/E053_visualcot_patch_pilot/runs/pilot30_v1`。
- 下一批依次整理 E049–E052。E049 的新生成回答与 E053 的作者缓存回答使用各自的标签协议。
