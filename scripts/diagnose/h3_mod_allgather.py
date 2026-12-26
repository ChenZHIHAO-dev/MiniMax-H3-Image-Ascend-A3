"""H3_NO_MOD_ALLGATHER=1: 调制投影的 AllGather 由每个 DiT block 一次合并为每步一次(纯 BF16, 逐位无损)。

每个 DiT block 的 AdaLN 调制投影是 gather_output=True 的 ColumnParallelLinear: 本 rank 算出 [M, 48384],
再用一次 AllGather 沿最后一维拼成 [M, 96768]。一次去噪有 50 个 block, 每张图 6 步, 合计约 300 次小张量
AllGather。

开关打开后, 每个 block 的本地投影仍由同一个 linear 的 quant_method.apply 计算(与原路径是同一条 GEMM),
50 个结果沿新的首维堆成 [50, M, 48384], 只做一次 AllGather 得到 [50, M, 96768], 各 block 取自己那一行,
后面的 view/chunk 与原路径相同。权重不多占显存。最终层(final_layer)的投影输出宽度不同, 保持原路径。

安装分三步: 两个 rank 先各自完成本地安装条件检查, 对检查结果做一次 AllReduce; 条件都满足时再各自用随机时间嵌入
把新旧两条路径逐位对比(_verify 在两个 rank 上执行完全相同次数的 AllGather, 不逐块提前返回); 最后对"是否全部一致"
再做一次 AllReduce。任一 rank 条件不满足、不一致或出错, 两个 rank 都不安装(打印 DISABLED)。安装之后两个 rank 执行同一条路径,
运行期出错直接抛出, 不做单边回退(一个 rank 进集合通信、另一个回到逐 block AllGather 会互相等待)。
张量并行为 1 时原路径没有 AllGather, 不做改动。

调制投影的结果缓存严格限定在最外层一次 transformer.forward 内: 第一个 block 调用时计算, 其余 block 取切片,
最外层 forward 结束时由 try/finally 无条件清空 embedding 与 outputs。forward 之外被调用, 或上一次 forward
尚未结束时再次进入, 各 block 走原来的逐块投影与 AllGather 路径, 不读取也不改动暂存的结果。
"""

import functools

import torch

_LOG = "H3_NO_MOD_ALLGATHER"
_BF16_DTYPE = torch.bfloat16


def _world_size():
    from vllm.distributed import get_tensor_model_parallel_world_size

    return get_tensor_model_parallel_world_size()


def _all_gather(local):
    """[L, M, P] -> [L, M, world*P]: 各 rank 的分片沿最后一维依次排列, 与逐 block AllGather 的拼法相同。"""
    from vllm.distributed import tensor_model_parallel_all_gather

    return tensor_model_parallel_all_gather(local, dim=-1)


def _vote(dist, ok, device):
    """两个 rank 对"本 rank 新旧路径是否逐位一致"求和; 结果为 0 表示两边都一致。"""
    vote = torch.tensor([0 if ok else 1], dtype=torch.int64, device=device)
    dist.all_reduce(vote)
    return int(vote.item()) == 0


def _fused(blocks, t_emb):
    x = torch.nn.functional.silu(t_emb).to(_BF16_DTYPE)
    parts = []
    for block in blocks:
        linear = block.adaln_proj.linear
        bias = linear.bias if not linear.skip_bias_add else None
        parts.append(linear.quant_method.apply(linear, x, bias))
    return _all_gather(torch.stack(parts, dim=0))


def _reason(blocks, world_size, dist):
    """两个 rank 上必然相同的安装条件; 返回 None 表示可以安装。"""
    if world_size < 2:
        return "tp=1 (原路径没有 AllGather)"
    if not blocks:
        return "no_transformer_blocks"
    if dist is None or not (dist.is_available() and dist.is_initialized()):
        return "dist_not_initialized"
    if dist.get_world_size() != world_size:
        return f"dist_shape (进程组 world_size={dist.get_world_size()} 与张量并行 {world_size} 不一致)"
    from torch.nn.modules import module as module_hooks

    for index, block in enumerate(blocks):
        proj = getattr(block, "adaln_proj", None)
        linear = getattr(proj, "linear", None)
        if proj is None or linear is None or not callable(getattr(proj, "_project", None)):
            return f"block_contract (blocks[{index}] 没有 adaln_proj.linear / _project)"
        if getattr(proj, "_offload_weights", False):
            return "offload_weights (调制投影权重卸载时每次调用要先搬回权重)"
        if (
            getattr(linear, "gather_output", None) is not True
            or getattr(linear, "return_bias", None) is not True
            or getattr(linear, "skip_bias_add", None) is not False
            or getattr(linear, "bias", None) is None
            or getattr(linear, "tp_size", None) != world_size
            or getattr(linear, "quant_config", None) is not None
        ):
            return f"linear_contract (blocks[{index}].adaln_proj.linear 不是未量化的 gather_output ColumnParallelLinear)"
        if (
            module_hooks._global_forward_pre_hooks
            or module_hooks._global_forward_hooks
            or linear._forward_pre_hooks
            or linear._forward_hooks
        ):
            return "linear_hooks (linear 上有前向钩子, 合并路径不会触发它)"
    return None


def _verify(blocks):
    """用随机时间嵌入(M=1 与 M=3)逐 block 对比新旧路径; 全部逐位相同返回 True。

    两个 rank 必须执行完全相同的集合通信序列(每个 M 各一次合并路径的 AllGather), 所以这里不逐块提前返回:
    发现不一致或出错只记录结论, 仍然把两个探针都跑完, 由 install 在最后统一投票。否则一个 rank 提前进入
    下一次 AllReduce、另一个还在 AllGather 里, 两卡的集合通信会错位。
    """
    weight = blocks[0].adaln_proj.linear.weight
    generator = torch.Generator().manual_seed(0)
    ok = True
    for count in (1, 3):
        try:
            t_emb = torch.randn(count, weight.shape[1], generator=generator, dtype=torch.float32).to(weight.device)
        except Exception as error:
            print(f"{_LOG} VERIFY_ERROR M={count} {type(error).__name__}: {error}", flush=True)
            ok = False
            continue
        try:
            fused = _fused(blocks, t_emb)  # 集合通信: 两个 rank 的调用次数必须相同
        except Exception as error:
            print(f"{_LOG} VERIFY_ERROR M={count} {type(error).__name__}: {error}", flush=True)
            ok = False
            continue
        try:
            for index, block in enumerate(blocks):
                shipped = type(block.adaln_proj)._project(block.adaln_proj, t_emb)
                if not torch.equal(shipped, fused[index]):
                    print(f"{_LOG} MISMATCH M={count} block={index}", flush=True)
                    ok = False
        except Exception as error:
            print(f"{_LOG} VERIFY_ERROR M={count} {type(error).__name__}: {error}", flush=True)
            ok = False
    return ok


def _disabled(rank, reason):
    print(f"{_LOG} rank={rank} DISABLED {reason}", flush=True)
    return False


def _make_projection(state, index, original):
    def project(t_emb):
        # 只有最外层 forward(depth == 1)使用合并结果。forward 之外或嵌套调用走原来的逐块路径,
        # 不读取也不改动最外层暂存的结果。
        if state["depth"] != 1:
            return original(t_emb)
        # 同一次 forward 里各 block 拿到的是同一个 t_emb 对象: 第一个 block 算一次, 其余直接取切片;
        # 对象不同说明走了未知的调用路径, 按新的 t_emb 重算(不复用), 结果仍与原路径相同。
        if state["outputs"] is None or state["embedding"] is not t_emb:
            state["embedding"] = t_emb
            state["outputs"] = _fused(state["blocks"], t_emb)
        return state["outputs"][index]

    project._h3_no_mod_allgather = index
    return project


def _wrap_forward(transformer, state):
    """包住 transformer.forward: 记录嵌套深度, 最外层调用结束时无条件清空缓存(正常返回或抛异常都一样)。"""
    original = transformer.forward
    had_own = "forward" in transformer.__dict__
    previous = transformer.__dict__.get("forward")

    @functools.wraps(original)
    def forward(*args, **kwargs):
        state["depth"] += 1
        try:
            return original(*args, **kwargs)
        finally:
            state["depth"] -= 1
            if state["depth"] == 0:
                state["embedding"] = None
                state["outputs"] = None

    forward._h3_no_mod_allgather = True
    forward._h3_previous = (had_own, previous)
    transformer.forward = forward
    return forward


def _installed(blocks):
    return bool(blocks) and all(
        getattr(getattr(block.adaln_proj, "_project", None), "_h3_no_mod_allgather", None) == index
        for index, block in enumerate(blocks))


def install(transformer, rank, dist=None):
    """安装成功返回 True; 条件不满足或逐位核对未通过时打印 DISABLED 并返回 False(两个 rank 结论一致)。"""
    blocks = list(getattr(transformer, "blocks", None) or [])
    world_size = _world_size()
    if dist is None:
        import torch.distributed as _dist

        dist = _dist
    reason = _reason(blocks, world_size, dist)
    if reason is None and (_installed(blocks) or getattr(transformer.__dict__.get("forward"), "_h3_no_mod_allgather", False)):
        reason = "already_installed"
    if not blocks:
        # 没有 block 时无法在设备上投票; 两个 rank 的模型结构相同, 本 rank 的结论就是对端的结论。
        return _disabled(rank, reason or "no_transformer_blocks")
    if reason is not None and not (dist.is_available() and dist.is_initialized()):
        # 没有进程组时无法投票; 本地检查只看模型结构与进程组形状, 两个 rank 的结论相同, 直接按本 rank 的结论返回。
        return _disabled(rank, reason)
    device = blocks[0].adaln_proj.linear.weight.device
    # 第一步: 双方先各自完成本地安装条件检查(不含集合通信), 再统一投票。任一 rank 不满足, 两个 rank 都不安装,
    # 不会出现一个 rank 已进入 _verify 的 AllGather、另一个已带着 DISABLED 返回的通信错位。
    if not _vote(dist, reason is None, device):
        return _disabled(rank, reason or "peer_guard (对端 rank 的本地安装条件不满足, 两个 rank 都不安装)")
    with torch.inference_mode():
        ok = _verify(blocks)
    if not _vote(dist, ok, device):
        return _disabled(rank, "verify (本 rank 或对端 rank 的新旧路径不逐位一致, 两个 rank 都不安装)")
    state = {"blocks": blocks, "depth": 0, "embedding": None, "outputs": None}
    for index, block in enumerate(blocks):
        block.adaln_proj._project = _make_projection(state, index, block.adaln_proj._project)
    _wrap_forward(transformer, state)
    print(f"{_LOG} rank={rank} ENABLED mode=fused_allgather blocks={len(blocks)} verify=bitwise cache=forward_scoped",
          flush=True)
    return True


def uninstall(transformer):
    """还原各 block 的 _project 与 transformer.forward(测试与排查用); 没有可还原的内容时返回 False。"""
    blocks = [block for block in getattr(transformer, "blocks", None) or []
              if getattr(getattr(getattr(block, "adaln_proj", None), "__dict__", {}).get("_project"),
                         "_h3_no_mod_allgather", None) is not None]
    for block in blocks:
        del block.adaln_proj._project
    forward = transformer.__dict__.get("forward")
    if getattr(forward, "_h3_no_mod_allgather", False):
        # 只有本模块的包装在最外层时才还原; 外面还有别的包装时保留(它只是多一层透传)。
        had_own, previous = forward._h3_previous
        if had_own:
            transformer.forward = previous
        else:
            del transformer.forward
    return bool(blocks)
