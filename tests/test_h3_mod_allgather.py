"""H3_NO_MOD_ALLGATHER(CPU, 不导入引擎与 torch_npu): 合并调制投影 AllGather 的安装守卫、逐位核对与懒计算。

运行: python tests/test_h3_mod_allgather.py  (全部通过退出码 0)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.diagnose import h3_mod_allgather as mod  # noqa: E402

PASS, FAIL = 0, 0


def case(name, ok):
    global PASS, FAIL
    print(f"[{'通过' if ok else '失败'}] {name}")
    PASS, FAIL = PASS + (1 if ok else 0), FAIL + (0 if ok else 1)


DIM, SHARD, LAYERS = 8, 6, 4


def local_part(t_emb, weight, bias):
    """与引擎相同的本地投影: silu -> bf16 -> F.linear。"""
    x = torch.nn.functional.silu(t_emb).to(torch.bfloat16)
    return torch.nn.functional.linear(x, weight, bias)


class FakeLinear:
    def __init__(self, weight, bias, **overrides):
        self.weight, self.bias = weight, bias
        self.quant_method = self
        self.gather_output, self.return_bias, self.skip_bias_add = True, True, False
        self.tp_size, self.quant_config = 2, None
        self._forward_pre_hooks, self._forward_hooks = {}, {}
        for name, value in overrides.items():
            setattr(self, name, value)

    def apply(self, linear, x, bias):  # 与 vLLM 未量化路径相同
        return torch.nn.functional.linear(x, linear.weight, bias)


class FakeProj:
    """引擎的 MiniMaxH3AdalnProj 替身: _project 做本地投影, 再由 world.gather 拼出完整输出。"""

    def __init__(self, linear, world, index):
        self.linear, self._world, self._index = linear, world, index
        self._offload_weights = False
        self.calls = 0

    def _project(self, t_emb):
        self.calls += 1
        return self._world.gather(self._index, local_part(t_emb, self.linear.weight, self.linear.bias))


class FakeBlock:
    def __init__(self, proj):
        self.adaln_proj = proj


class FakeDist:
    """进程组替身: all_reduce 把对端 rank 的投票值(0/1)加进来, 等价于两 rank 求和后的结果。"""

    def __init__(self, peer_vote):
        self.peer_vote = peer_vote

    @staticmethod
    def is_available():
        return True

    @staticmethod
    def is_initialized():
        return True

    @staticmethod
    def get_world_size():
        return 2

    def all_reduce(self, tensor):
        tensor.add_(self.peer_vote)


class World:
    """两 rank 的 CPU 替身。gather(local_index, local) 按秩把本地分片与对端分片沿最后一维拼起来;

    对端分片按调用顺序取自 queue(测试按 _verify 的固定探针顺序与运行期调用预先填好)。
    """

    def __init__(self, rank, weights):
        self.rank, self.weights, self.queue = rank, weights, []
        self.gathers = 0

    def blocks(self):
        return [FakeBlock(FakeProj(FakeLinear(w, b), self, i)) for i, (w, b) in enumerate(self.weights[self.rank])]

    def gather(self, index, local):
        self.gathers += 1
        peer = self.queue.pop(0)
        return torch.cat([local, peer], dim=-1) if self.rank == 0 else torch.cat([peer, local], dim=-1)

    def queue_verify(self):
        """_verify 用 M=1、M=3 两个探针: 每个探针先是合并路径 1 次 gather, 再是原路径每个 block 1 次。"""
        generator = torch.Generator().manual_seed(0)
        for count in (1, 3):
            self.queue_probe(torch.randn(count, DIM, generator=generator, dtype=torch.float32))

    def queue_probe(self, t_emb):
        peer = [local_part(t_emb, w, b) for w, b in self.weights[1 - self.rank]]
        self.queue.append(torch.stack(peer, dim=0))
        self.queue.extend(peer)

    def queue_fused(self, t_emb):
        """运行期: 每次 forward 的合并路径只取 1 个堆叠的对端分片。"""
        peer = [local_part(t_emb, w, b) for w, b in self.weights[1 - self.rank]]
        self.queue.append(torch.stack(peer, dim=0))

    def queue_peers(self, t_emb):
        """原路径或绕过包装时: 每个 block 各取 1 个对端分片。"""
        self.queue.extend(local_part(t_emb, w, b) for w, b in self.weights[1 - self.rank])

    def install(self, peer_vote=0, transformer=None, dist=None):
        use(self)
        return mod.install(transformer if transformer is not None else _Transformer(self.blocks()), self.rank,
                           dist=dist if dist is not None else FakeDist(peer_vote))


def use(world):
    mod._all_gather = lambda local: world.gather(-1, local)


class _Transformer:
    """transformer 替身: forward 把同一个 t_emb 对象依次传给各 block 的 _project(与引擎相同)。"""

    def __init__(self, blocks):
        self.blocks = blocks
        self.forwards = 0

    def forward(self, t_emb, hook=None):
        self.forwards += 1
        if hook is not None:
            hook()
        return [block.adaln_proj._project(t_emb) for block in self.blocks]

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


def weights(seed=100):
    out = {}
    for rank in (0, 1):
        torch.manual_seed(seed + rank)
        out[rank] = [(torch.randn(SHARD, DIM, dtype=torch.bfloat16), torch.randn(SHARD, dtype=torch.bfloat16))
                     for _ in range(LAYERS)]
    return out


def installed(blocks):
    return bool(blocks) and all(
        getattr(getattr(b.adaln_proj, "_project", None), "_h3_no_mod_allgather", None) == i for i, b in enumerate(blocks))


def fresh():
    mod.uninstall()


def main():
    mod._world_size = lambda: 2

    # 1. 正常安装: 两个 rank 逐位核对都通过才都安装
    w = weights()
    worlds = [World(0, w), World(1, w)]
    blocks = [world.blocks() for world in worlds]
    transformers = [_Transformer(blocks[0]), _Transformer(blocks[1])]  # 安装与调用必须是同一个实例
    results = []
    for rank, world in enumerate(worlds):
        world.queue_verify()
        results.append(world.install(peer_vote=0, transformer=transformers[rank]))
    case("两 rank 核对一致 -> 都安装, 输出与原路径逐位相同", results == [True, True] and installed(blocks[0]) and installed(blocks[1]))
    case("核对阶段每个 rank 的 gather 次数 = 2 个探针 x (1 次合并 + 4 次原路径)", all(world.gathers == 10 for world in worlds))

    # 2. 运行期: 每次 forward 里 4 个 block 共用同一个 t_emb 对象, 只做 1 次 gather, 各 block 取自己那一行
    t_emb = torch.randn(2, DIM)
    outs = []
    for rank, world in enumerate(worlds):
        world.queue_fused(t_emb)
        use(world)
        outs.append(transformers[rank](t_emb))
    expected = [torch.cat([local_part(t_emb, *w[0][i]), local_part(t_emb, *w[1][i])], dim=-1) for i in range(LAYERS)]
    case("每次 forward 每个 rank 只 gather 1 次, 各 block 输出 = 两 rank 本地分片按秩拼接",
          all(world.gathers == 11 for world in worlds)
          and all(torch.equal(outs[0][i], expected[i]) and torch.equal(outs[1][i], expected[i]) for i in range(LAYERS))
          and all(t.shape == (2, 2 * SHARD) for t in outs[0]))
    for rank, world in enumerate(worlds):
        world.queue_fused(t_emb)
        use(world)
        again = transformers[rank](t_emb)
    case("下一次 forward 重新计算(不复用上一次的结果): 每个 rank 再 gather 1 次, 结果不变",
          all(world.gathers == 12 for world in worlds)
          and all(torch.equal(again[i], outs[rank][i]) for i in range(LAYERS)))
    use(worlds[0])
    worlds[0].queue_peers(t_emb)  # forward 之外: 走原来的逐块路径, 这个 block 做 1 次 gather
    direct = blocks[0][0].adaln_proj._project(t_emb)
    case("forward 结束后缓存已清空: forward 之外调用走原来的逐块路径, 不读取暂存结果",
          worlds[0].gathers == 13 and torch.equal(direct, outs[0][0]))
    for rank, world in enumerate(worlds):
        mod.uninstall(transformers[rank])

    # 3. 对端 rank 核对不一致 -> 本 rank 也不安装(投票)
    w = weights(300)
    world = World(0, w)
    bl = world.blocks()
    world.queue_verify()
    results = world.install(peer_vote=1, transformer=_Transformer(bl))
    case("对端 rank 核对失败 -> 本 rank 也不安装", results is False and not installed(bl))

    # 4. 本 rank 核对不一致(对端分片故意给错, 使合并路径与原路径的结果不同) -> 不安装
    world = World(0, weights(400))
    bl = world.blocks()
    world.queue_verify()
    world.queue[0] = world.queue[0] + 1  # 第一个探针的合并路径拿到错误的对端分片
    results = world.install(peer_vote=0, transformer=_Transformer(bl))
    case("本 rank 核对失败 -> 不安装", results is False and not installed(bl))

    # 5. 核对阶段抛异常 -> 不安装
    world = World(0, weights(500))
    bl = world.blocks()
    bl[2].adaln_proj.linear.apply = lambda *args: (_ for _ in ()).throw(RuntimeError("boom"))
    world.queue_verify()
    results = world.install(peer_vote=0, transformer=_Transformer(bl))
    case("核对阶段抛异常 -> 不安装", results is False and not installed(bl))

    # 6. 守卫
    def guard(name, mutate, world_size=2):
        mod._world_size = lambda: world_size
        world = World(0, weights(600))
        bl = world.blocks()
        mutate(bl)
        world.queue_verify()
        ok = world.install(peer_vote=0, transformer=_Transformer(bl))
        mod._world_size = lambda: 2
        case(f"守卫 {name} -> 不安装", ok is False and not installed(bl) and world.gathers == 0)

    guard("张量并行=1", lambda bl: None, world_size=1)
    guard("gather_output=False", lambda bl: setattr(bl[1].adaln_proj.linear, "gather_output", False))
    guard("return_bias=False", lambda bl: setattr(bl[1].adaln_proj.linear, "return_bias", False))
    guard("skip_bias_add=True", lambda bl: setattr(bl[1].adaln_proj.linear, "skip_bias_add", True))
    guard("bias=None", lambda bl: setattr(bl[1].adaln_proj.linear, "bias", None))
    guard("tp_size 与进程组不一致", lambda bl: setattr(bl[1].adaln_proj.linear, "tp_size", 1))
    guard("量化 linear", lambda bl: setattr(bl[1].adaln_proj.linear, "quant_config", object()))
    guard("权重卸载", lambda bl: setattr(bl[1].adaln_proj, "_offload_weights", True))
    guard("linear 上有前向钩子", lambda bl: bl[1].adaln_proj.linear._forward_hooks.setdefault(1, lambda *a: None))
    guard("没有 block", lambda bl: bl.clear())
    mod._world_size = lambda: 2
    world = World(0, weights(700))
    bl = world.blocks()
    world.queue_verify()
    dist = FakeDist(0)
    dist.is_initialized = staticmethod(lambda: False)
    votes = []
    dist.all_reduce = lambda tensor: votes.append(1)
    ok = world.install(transformer=_Transformer(bl), dist=dist)
    case("进程组未初始化 -> 不安装, 也不进入投票", ok is False and not installed(bl) and world.gathers == 0 and not votes)

    # 7. 重复安装被拒绝; 卸载还原; 卸载后可以重新安装
    w = weights(800)
    world = World(0, w)
    bl = world.blocks()
    transformer = _Transformer(bl)
    world.queue_verify()
    ok = world.install(peer_vote=0, transformer=transformer)
    again = world.install(peer_vote=0, transformer=transformer)
    case("安装成功; 重复安装被拒绝", ok is True and again is False and installed(bl))
    case("uninstall 还原 _project 与 forward, 再次卸载返回 False", mod.uninstall(transformer) is True
         and all("_project" not in b.adaln_proj.__dict__ for b in bl)
         and "forward" not in transformer.__dict__ and mod.uninstall(transformer) is False)
    world.queue_verify()
    ok = world.install(peer_vote=0, transformer=transformer)
    mod.uninstall(transformer)
    case("卸载后可以重新安装", ok is True)

    # 8. 缓存生命周期: 只在单次 forward 内有效
    w = weights(900)
    world = World(0, w)
    bl = world.blocks()
    transformer = _Transformer(bl)
    world.queue_verify()
    ok = world.install(peer_vote=0, transformer=transformer)
    case("安装后 transformer.forward 由本模块包装", ok is True
         and getattr(transformer.__dict__.get("forward"), "_h3_no_mod_allgather", False))

    inner = torch.randn(2, DIM)
    inner_expected = [torch.cat([local_part(inner, *w[0][i]), local_part(inner, *w[1][i])], dim=-1) for i in range(LAYERS)]
    outer_expected = [torch.cat([local_part(t_emb, *w[0][i]), local_part(t_emb, *w[1][i])], dim=-1) for i in range(LAYERS)]

    def reenter():
        # 嵌套调用: 各 block 走原来的逐块路径(每个 block 1 次 gather), 不动外层暂存的结果
        reenter.out = transformer(inner)

    world.queue_peers(inner)  # 嵌套调用先发生, 它的 4 个对端分片排在外层那 1 个合并分片之前
    world.queue_fused(t_emb)
    out = transformer(t_emb, hook=reenter)
    case("forward 重入 -> 嵌套调用走原来的逐块路径, 结果正确; 外层仍只做 1 次合并 gather, 结果不变",
          world.gathers == 10 + LAYERS + 1
          and all(torch.equal(reenter.out[i], inner_expected[i]) for i in range(LAYERS))
          and all(torch.equal(out[i], outer_expected[i]) for i in range(LAYERS)))

    def boom():
        raise ValueError("boom")

    try:
        transformer(t_emb, hook=boom)
        raised = False
    except ValueError:
        raised = True
    case("forward 抛异常 -> 异常原样抛出(上一步的外层与嵌套调用各进入过一次原 forward)",
          raised and transformer.forwards == 3)

    expected = [torch.cat([local_part(t_emb, *w[0][i]), local_part(t_emb, *w[1][i])], dim=-1) for i in range(LAYERS)]
    world.queue_fused(t_emb)
    out = transformer(t_emb)
    case("异常之后的 forward 正常: gather 1 次, 结果与原路径相同",
          world.gathers == 10 + LAYERS + 2 and all(torch.equal(out[i], expected[i]) for i in range(LAYERS)))

    other = torch.randn(3, DIM)
    other_expected = [torch.cat([local_part(other, *w[0][i]), local_part(other, *w[1][i])], dim=-1) for i in range(LAYERS)]
    world.queue_peers(other)  # 绕过包装: 每个 block 走原来的逐块路径, 各 1 次 gather
    bypassed = _Transformer.forward(transformer, other)  # 直接调用类方法, 不经过实例级包装
    case("包装被绕过(直接调用类方法)时各 block 走原来的逐块路径, 结果仍与原路径相同",
          world.gathers == 10 + 2 * LAYERS + 2
          and all(torch.equal(bypassed[i], other_expected[i]) for i in range(LAYERS)))

    world.queue_peers(other)
    mod.uninstall(transformer)
    restored = transformer(other)
    case("卸载还原 forward 后走原路径", "forward" not in transformer.__dict__
         and all(torch.equal(restored[i], other_expected[i]) for i in range(LAYERS)))

    world = World(0, weights(950))
    bl = world.blocks()
    transformer = _Transformer(bl)
    own = transformer.forward
    transformer.forward = own
    world.queue_verify()
    ok = world.install(peer_vote=0, transformer=transformer)
    mod.uninstall(transformer)
    case("安装前已有实例级 forward -> 卸载后还原为原来的对象", ok is True and transformer.__dict__.get("forward") is own)

    print(f"\n通过 {PASS} 项，失败 {FAIL} 项")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
