# 发布来源与核验边界

目标是从以下提交整理一个独立的公开代码与技术作品仓：

- 源仓：<https://ai.gitcode.com/ChenZHIHAO_y/h3-image-ascend-submit>
- 已核验提交：`17fb518e5519602763e3a6e0c696c912c06de19b`
- 已核验 Git tree：`9668ec6479a13bfa333ec630c4b08da6d8c79fb1`

对原源仓只读克隆，核对 HEAD 与 tree 均精确匹配后，导出 74 份运行相关文件，包括 `start.sh`、`model-config.yaml`、`configs/`、`examples/`、`patches/`、`scripts/`、`tests/`。最终以 `git cat-file blob` 原始字节校正 Windows 归档的换行转换，并从每份发布文件的实际字节重算 Git blob ID，74/74 与源树一致。所有文件逐份记录 SHA-256、原 Git blob ID 和字节数，见[源文件清单](source-manifest.json)；运行源码字节未改动，无 LFS 指针。仅导出文件，不带原 Git 历史与本地访问配置。

README 为面向公开读者重写的项目说明，四篇笔记与证据摘要为脱敏发布副本；`.gitignore` 与 `.gitattributes` 按发布目录精简。源仓的逐轮 results、提交清单和长篇历史 README 未随发布。原提交没有根 LICENSE，保留原有组件许可与文件内声明，见[许可证说明](licenses.md)。

`tools/bench_concurrent.py` 与 `evidence/symmetric-profiles/flow-limit-lab.patch` 从对称 B-final 原始证据归档提取，属于测量复现材料，未混入 74 份封存源码清单。原归档 SHA-256 为 `7b789bdeb0bb318220d31e9856998a352c9a69ca22e930eeb03610abe0fd557a`。客户端仅改写导览 docstring 中的路径与成绩措辞，数值、请求与计时行为保持不变。

四篇 notes 与 evidence 的发布副本来自已归档技术报告。原件保持不变。发布副本清除了私人绝对路径与访问线索，不包含逐轮 results/exp-*、原始 PNG、私有历史、凭据及大归档。历史实验索引保留实验名称以追查证据，不表示这些原始目录随仓发布。

现有实测证据记录日期为 2026-12-20。#12345/#12346 当前状态由只读 GitHub API 再次核对；其余 GitCode PR head 按既有版本登记，最新状态见对应 PR。性能、质量、官方分数与上游 PR 各自使用独立口径；下一轮实验需要完整保留形状、提示词、种子、版本、设备和资源限制。
