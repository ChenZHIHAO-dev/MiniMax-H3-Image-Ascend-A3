"""H3_NO_PROJ_SYNC=1: 去掉 AdaLN 投影缓存逐层的主机同步（纯 BF16，无损）。

张量并行大于 1 时，ExactProjectionCache.project 在每个 DiT block 里把“本 rank 是否命中缓存”
做成标量，做一次 AllReduce 再 .item() 取回主机。一次去噪有 50 个 block 加最终层，每个都要让
主机等设备把排队的内核全部跑完，之后设备再等主机重新下发。

开关打开后，投影在每一层直接重算：不查缓存、不投票。两个 rank 都无条件执行 compute()，
所以不论 compute 里有没有集合通信，都不会出现一个 rank 进入通信、另一个 rank 直接返回缓存
的情况（H3 的投影是 gather_output=True 的 ColumnParallelLinear，compute 里含 AllGather，
“各 rank 按本地命中各自决定”会挂死）。输出与原路径逐位相同：同一份权重、同一个输入，
重算结果与缓存里保存的值相同（exp-085 实测 6 步输出 6/6 逐位相同）。代价是每步多 51 次
小矩阵乘（exp-085 实测设备时间每步约 17 毫秒）。

张量并行为 1 时原路径没有投票，保持原路径不变（含它的预计算查表）。
"""


def _world_size():
    from vllm.distributed import get_tensor_model_parallel_world_size

    return get_tensor_model_parallel_world_size()


def install(cache, rank):
    """把 cache.project 换成直接重算；返回是否安装成功。"""
    original = getattr(cache, "project", None)
    if not callable(original):
        raise TypeError("projection cache has no callable project()")
    single_rank = _world_size() == 1
    state = {"fallbacks": 0}

    def project(name, module, embedding, compute):
        if single_rank:
            return original(name, module, embedding, compute)
        try:
            return compute()
        except Exception as error:
            # 自动回退: 重算失败时回到出厂路径(它会按原样重做一遍并抛出同样的错误)。
            state["fallbacks"] += 1
            if state["fallbacks"] <= 3:
                print(f"H3_NO_PROJ_SYNC rank={rank} FALLBACK {type(error).__name__}: {error}", flush=True)
            return original(name, module, embedding, compute)

    cache.project = project
    mode = "PASSTHROUGH tp=1" if single_rank else "ENABLED mode=recompute"
    print(f"H3_NO_PROJ_SYNC rank={rank} {mode}", flush=True)
    return True
