# 第七章历史资源口径核查

A = 24 AIC/48 AIV、8 CPU、无 holder；B = 20/40、8 CPU、64 GiB holder；C = 20/40、2 CPU、80 GiB holder。CPU 指亲和性，容器为 128 GiB、32 CPU 等效配额。不能仅按 CPU/AIC 列把历史值标为 A/B/C。

| 记录（s/图） | 应写资源口径 | 入口与证据 |
|---|---|---|
| exp-070 15.207 / 15.251 | 默认24/48；未绑核 / 8CPU；均80 GiB holder，非A | `results/exp-070-concurrency/summary.md` 明示默认BF16/TE20、run_bench.sh、默认80GiB；64GiB另臂是15.274，不是15.251 |
| exp-075 13.330 / 13.367 | 默认24/48；未绑核 / 8CPU；均80GiB holder，非A | `exp-075-final-candidate/summary.md`，开发仓W8A8候选TE32，非提交入口 |
| exp-080 15.130 / exp-081 15.684 | 默认24/48；未绑核 / 8CPU；均80GiB holder，非A | `exp-078-bf16-cliff/summary.md`及080/081 bench_report；默认BF16入口+TE32 |
| exp-122 14.495 | 24/48、8CPU；holder独立原件本次未定位，未知 | `exp-136-137-service/summary.md`引用其217.422s；不能从后轮64GiB直接倒推 |
| exp-136 14.211 | 24/48、8CPU、64GiB holder，非A | `exp-136-137-service/summary.md`，NZ实验组合、2cf1b23基点、lab.py实验测量 |
| exp-139 16.371 / 17.186 | B / C | 同上；2CPU NZ占位换出0，2CPU ND参照约2.29GiB换出；CPU与holder同时变化 |
| exp-150 14.262 | 24/48、8CPU、64GiB holder，非A | `exp-147-150-nz/summary.md`；a778d66干净导出、start.sh --model-dir，无流限核/计时插桩 |
| exp-147 14.132 / 16.263 / 17.000 | 24/48+8CPU+64GiB / B / 20/40+2CPU+64GiB（非C） | `exp-147-150-nz/summary.md`首段统一64GiB；独立自定义Laser候选 |
| exp-159 14.174 | 24/48、8CPU、64GiB，非A | `exp-159-verified/summary.md`明确独立副本start.sh --model-dir、无cap/插桩，Laser selected |
| exp-204 16.771 / 17.088 | B / 20/40+2CPU+64GiB（非C） | `exp-204-a778-service-baseline/a7788/run.sh`与`a7782/run.sh`实际h3_balloon.py参数均64；脚本头部“80GiB”为过时注释，应依可执行参数。真实a778运行树、实验rank限核 |
| exp-206 15.739 / 16.432 | 20/40、8/2CPU；holder本次所读摘要未明示，暂未知 | `exp-206-sp176-service/summary.md`确认LAB20cap、SP176；不可仅凭CPU标B/C，须补对应运行器holder参数 |
| exp-218 15.159 / 16.115 | 20/40、8/2CPU；holder本次所读摘要未明示，暂未知 | `exp-218-agmm-service/summary.md`确认20cap+B40+AGMM；须补原运行器/holder证据 |
| exp-222 15.054 / 15.802 | B / 20/40+2CPU+64GiB（非C） | `exp-222-agmm-nfs/summary.md`明确两档64GiB；XFS强制分片同序协议、AGMM；客户端省去PNG落盘 |
| 终版clean 15.009 | 20/40、8CPU、64GiB（B） | 第七章当前绑定ready-17fb518的clean-new8报告；正式start.sh，XFS自动关闭NFS协议。64GiB由本章叙述给出；本次未独立定位clean启动脚本，宜保留证据级别说明 |
| XFS原型14.927 / 16.032 | 20/40、8/2CPU；holder原件本次未定位，未知 | 强制XFS协议原型，与clean入口分开；不可把2CPU自动标C |

可直接加表下注：历史同一AIC/CPU列包含不同内存占位与实验入口；资源标签按每轮实录填写。早期070/075/080/081为80GiB占位；136/150/159为24/48、8CPU、64GiB占位，均不属于无占位A。147、204、222的2CPU为64GiB占位，均不属于80GiB占位C。未知项保留未知，待运行器和holder原件补齐后再分类。官方评测单列真实平台档位未知，不归入开发机A/B/C。
