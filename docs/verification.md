# 本地发布核验

本次只整理本地发布目录，没有推送、发 PR 评论或重新运行远端 A3。

| 检查 | 结果 |
|---|---|
| 源提交 / Git tree | 精确匹配 `17fb518e5519602763e3a6e0c696c912c06de19b` / `9668ec6479a13bfa333ec630c4b08da6d8c79fb1` |
| 原样运行源码 | 74 份文件从实际字节重算的 Git blob ID 与源树一致，另记录 SHA-256；无 LFS 指针 |
| Python / JSON / CSV | 55 份 Python AST、8 份 JSON 解析及全部 CSV 行宽检查通过 |
| Shell | `start.sh`、默认配置和两套内核 activate/rebuild 共 6 份 Bash 语法检查通过 |
| 启动器只读 smoke | `bash --noprofile --norc ./start.sh --help` 返回 0，显示参数且不初始化 NPU |
| 客户端入口 | `scripts/smoke.py --help`、`tools/bench_concurrent.py --help` 返回 0 |
| 引擎准备回归 | `test_prepare_release_engine.py` 7 项单测通过 |
| Markdown | 相对文件链接全部可解析 |
| 全文件隐私扫描 | 0 凭据/令牌候选、0 内网 IP、0 私人绝对路径/跳板访问线索；1 个邮件匹配属于测试中的保留示例域名 |
| 发布目录排除项 | 无 `.git`、`local/`、逐轮 `results/exp-*`、图像、大归档、模型权重或本地协作指令 |

现有两个 `.o` 文件是精确源提交包含的运行内核，按原路径保留，合计约 83 KiB，并附原始重建脚本、补丁、指纹与组件许可。它们不是实验输出图片或大归档。

英文质量 CSV 发布副本移除了两列私人图片路径，保留原件前 18 列和全部 10 行指标/哈希，逐字段一致。

测试主机未安装 torch / Ascend 运行栈，本次没有运行依赖 torch 的数值测试或 NPU 端到端重测。历史实测按原条件报告。原 `start.sh` Git mode 为 `100755`；Windows 导出目录在以后初始化发布索引时应为该文件保留 executable bit，README 当前使用 `bash start.sh`。

原源树未包含根 LICENSE；后续作品集补充了作者授权的 Apache-2.0 根 LICENSE，组件许可边界见 [licenses.md](licenses.md)。发布目录只保存必要源码和整理后的文档，私有源克隆与一次性检查工具均位于目录外。

## 组件实验扩展核验

后续本地作品集在独立 `labs/`、`benchmarks/` 增加模块，未修改上述封存启动、配置、补丁、脚本、测试、工具、模型配置和示例。Windows Python 3.14 + 官方 PyTorch 2.10.0+cpu 实跑 CPU tensor 测试，含布局参考、投影目录、输入守卫、设备选择、交替顺序和输出不可覆盖；原引擎准备 7 项单测仍通过。Ruff 只检查新增 labs，JSON/CSV 与相对文件链接检查不访问外链、不验证远端标题锚点。CI 工作流增加上述 CPU 检查，设备实验按其独立结果记录。

历史 A3 AdaLN 及新增 A3-host IPC 数值来自各自实际运行，完整边界与逐样本文件见 [benchmarks](../benchmarks/README.md)。后续功耗与融合实测按同一索引独立添加，不回写封存模型成绩。
