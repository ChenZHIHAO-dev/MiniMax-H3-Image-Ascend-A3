"""H3_DIT_PP2=1 的 CPU 回归: 权重切分、启用条件、构造期补丁、凑波等待与批内交错前向。

假模型只保留流水协议需要的形状与算子顺序; 两个线程各扮演一个 rank, 用内存队列代替点对点通信。
不依赖 NPU, 不写 /tmp。
"""
import sys
import threading
import types
from collections import deque
from contextlib import nullcontext

import torch
import pytest

from scripts.diagnose import h3_dit_pp2, h3_dit_pp2_server

LATENT = 96  # latents_dim * patch 体积 = 24 * (1 * 2 * 2)
HIDDEN = 8
SIGMAS = [1.0, 0.5, 0.25, 0.0]


def test_map_weight_name_splits_blocks_and_renumbers():
    half = 25
    keep = "blocks.{}.attn.qkv_proj.weight"
    assert h3_dit_pp2.map_weight_name(keep.format(0), 0, half) == keep.format(0)
    assert h3_dit_pp2.map_weight_name(keep.format(24), 0, half) == keep.format(24)
    assert h3_dit_pp2.map_weight_name(keep.format(25), 0, half) is None
    assert h3_dit_pp2.map_weight_name(keep.format(49), 0, half) is None
    assert h3_dit_pp2.map_weight_name(keep.format(0), 1, half) is None
    assert h3_dit_pp2.map_weight_name(keep.format(24), 1, half) is None
    assert h3_dit_pp2.map_weight_name(keep.format(25), 1, half) == keep.format(0)
    assert h3_dit_pp2.map_weight_name(keep.format(49), 1, half) == keep.format(24)
    # 非块权重与非块名字两个 rank 都原样保留。
    for name in ("final_layer.linear.weight", "video_patch_proj.weight", "blocks", "blocks_extra.x", "blocks.x.y"):
        assert h3_dit_pp2.map_weight_name(name, 0, half) == name
        assert h3_dit_pp2.map_weight_name(name, 1, half) == name


def test_install_before_load_reports_unmet_conditions(monkeypatch):
    monkeypatch.setattr(h3_dit_pp2, "_ARMED", None)
    monkeypatch.setenv("H3_DIT_PP2", "0")
    assert h3_dit_pp2.install_before_load(0) == "H3_DIT_PP2=0"

    monkeypatch.setenv("H3_DIT_PP2", "1")
    monkeypatch.delenv("H3_NO_PROJ_SYNC", raising=False)
    monkeypatch.delenv("H3_DEBUG_BLOCK_TIMING", raising=False)
    monkeypatch.setattr(h3_dit_pp2, "_world_size", lambda: 1)
    reason = h3_dit_pp2.install_before_load(0)
    assert "H3_NO_PROJ_SYNC" in reason and "2 个 rank" in reason
    assert h3_dit_pp2._ARMED is None

    monkeypatch.setenv("H3_NO_PROJ_SYNC", "1")
    monkeypatch.setattr(h3_dit_pp2, "_world_size", lambda: 2)
    monkeypatch.setenv("H3_DEBUG_BLOCK_TIMING", "1")
    assert "H3_DEBUG_BLOCK_TIMING" in h3_dit_pp2.install_before_load(0)


def test_install_before_load_builds_one_stage_per_rank(monkeypatch):
    class FakeDiT:
        """记录构造层数与实际加载的权重名。"""

        def __init__(self, od_config, *args, **kwargs):
            self.layers_built = dict(od_config.tf_model_config)["num_layers"]
            self.loaded = []

        def load_weights(self, weights, *args, **kwargs):
            self.loaded = [name for name, _ in weights]

    class Recorder:
        def __init__(self, log):
            self.log = log

        def __enter__(self):
            self.log.append("enter")

        def __exit__(self, *exc):
            self.log.append("exit")

    monkeypatch.setattr(h3_dit_pp2, "_ARMED", None)
    monkeypatch.setattr(h3_dit_pp2, "_world_size", lambda: 2)
    monkeypatch.setattr(h3_dit_pp2, "_model_class", lambda: FakeDiT)
    switches = []
    monkeypatch.setattr(h3_dit_pp2, "_single_tp", lambda: Recorder(switches))
    monkeypatch.setenv("H3_NO_PROJ_SYNC", "1")
    monkeypatch.delenv("H3_DEBUG_BLOCK_TIMING", raising=False)
    od_config = types.SimpleNamespace(tf_model_config={"num_layers": 4, "hidden_size": HIDDEN}, other=7)
    weights = [("blocks.0.front", 0), ("blocks.1.front", 0), ("blocks.2.tail", 0), ("blocks.3.tail", 0),
               ("final_layer.weight", 0)]

    # 默认关闭: 不改模型类。
    monkeypatch.setenv("H3_DIT_PP2", "0")
    assert h3_dit_pp2.install_before_load(0) is not None
    assert not getattr(FakeDiT.__init__, "_h3_pp2", False)

    monkeypatch.setenv("H3_DIT_PP2", "1")
    assert h3_dit_pp2.install_before_load(0) is None
    front = FakeDiT(od_config)
    assert (front.layers_built, front._h3_pp2.layers) == (2, (0, 2))
    front.load_weights(weights)
    assert front.loaded == ["blocks.0.front", "blocks.1.front", "final_layer.weight"]
    assert front.od_config is od_config and front.od_config.other == 7

    assert h3_dit_pp2.install_before_load(1) is None
    tail = FakeDiT(od_config)
    assert (tail.layers_built, tail._h3_pp2.layers) == (2, (2, 4))
    tail.load_weights(weights)
    assert tail.loaded == ["blocks.0.tail", "blocks.1.tail", "final_layer.weight"]
    # 构造与加载各进入一次单卡并行上下文, 两个 rank 共 4 次, 且每次都退出还原。
    assert switches == ["enter", "exit"] * 4


def test_fill_wait_holds_a_partial_batch(capsys):
    class Scheduler:
        def __init__(self):
            self._waiting = deque()
            self._running = []
            self.max_num_running_reqs = 5

        def get_execution_wait_timeout(self, now):
            return 0.0

        def schedule(self):
            return types.SimpleNamespace(num_running_reqs=3)

    class EventScheduler(Scheduler):
        def get_execution_wait_timeout(self, now):
            return None

    class Pipeline:
        pass

    h3_dit_pp2_server.install_fill_wait(0.6, Scheduler)
    scheduler, now = Scheduler(), 1000.0
    assert scheduler.schedule().num_running_reqs == 3 and scheduler._h3_pp2_prev_wave == 3
    scheduler._h3_pp2_prev_wave = 0  # 下面先看"上一波只有一个请求"的情形
    assert scheduler.get_execution_wait_timeout(now) == 0.0  # 队列空: 不等待
    scheduler._waiting.append("a")
    assert scheduler.get_execution_wait_timeout(now) == 0.005  # 第一个请求: 开始计时
    assert scheduler.get_execution_wait_timeout(now + 0.2) == 0.005
    assert scheduler.get_execution_wait_timeout(now + 0.31) == 0.0  # 单独到达的请求只观察 0.3 秒
    assert scheduler.get_execution_wait_timeout(now + 0.5) == 0.0  # 放行后不重新计时
    # 引擎在没有请求时不调用这个钩子(实测: 上一波的计时残留 27~138 秒, 新请求一到就被放行): 换了队首就重新计时。
    scheduler._waiting.clear()
    scheduler._waiting.append("b")
    assert scheduler.get_execution_wait_timeout(now + 0.6) == 0.005
    assert scheduler._h3_pp2_first_seen == now + 0.6
    scheduler._waiting.append("c")
    assert scheduler.get_execution_wait_timeout(now + 0.8) == 0.005  # 有同伴: 等到凑波上限
    assert scheduler.get_execution_wait_timeout(now + 1.2) == 0.0
    scheduler._waiting.extend(["d", "e", "f"])
    assert scheduler.get_execution_wait_timeout(now + 1.21) == 0.0  # 批满: 不等待
    scheduler._waiting.clear()
    scheduler._waiting.append("g")
    scheduler._running.append("x")
    assert scheduler.get_execution_wait_timeout(now + 1.3) == 0.0  # 有请求在跑: 不等待
    scheduler._running.clear()
    assert scheduler.get_execution_wait_timeout(now + 1.4) == 0.005  # 上一批结束后重新计时
    assert scheduler._h3_pp2_first_seen == now + 1.4
    # 上一波不少于 2 个请求: 即使暂时只有一个请求也等到凑波上限, 打破"1+4"的交替。
    scheduler._waiting.clear()
    scheduler._waiting.append("h")
    scheduler._h3_pp2_prev_wave = 2
    assert scheduler.get_execution_wait_timeout(now + 2.0) == 0.005
    assert scheduler.get_execution_wait_timeout(now + 2.3) == 0.005
    assert scheduler.get_execution_wait_timeout(now + 2.6) == 0.0

    # 调度器子类自己的等待(含 None)原样返回。
    h3_dit_pp2_server.install_fill_wait(0.1, EventScheduler)
    assert EventScheduler().get_execution_wait_timeout(now) is None
    h3_dit_pp2_server.install_request_batch(Pipeline)
    assert Pipeline.supports_request_batch is True
    out = capsys.readouterr().out
    assert "fill_wait_ms=600" in out and "fill_wait_ms=100" in out


# ---- 批内交错前向: 假引擎模块、假 DiT、假流水线与内存点对点通信 ----


def _euler(rows, velocity, n_cond, delta):
    """与引擎 _euler_target_step 相同的合同: 只原地更新目标行。"""
    target = rows[n_cond:]
    target.copy_(target + delta * velocity[n_cond:].float())


def _install_fake_engine(monkeypatch):
    """在 sys.modules 放一个流水线模块替身: 打包、分支、欧拉更新、反 patchify 与输出类型。"""
    module = types.ModuleType("h3_pp2_fake_engine")
    module._LATENT_CHANNELS = LATENT
    module._PATCH = (1, 2, 2)
    module.MINIMAX_H3_IMGVID_COND_TIMESTEP = 43
    module.MINIMAX_H3_AUDIO_ROW_WIDTH = 32

    class Branch:
        def __init__(self, packed, text_embeddings, token_tags, device):
            assert token_tags.shape[0] == packed["token_tags"].shape[0]
            self.text = text_embeddings

        def prepare_rope_table(self, transformer):
            pass

        def forward_kwargs(self, video_rows, audio_rows, t_video, t_audio, imgvid_cond_timestep, audio_ref_cond_timestep):
            assert (imgvid_cond_timestep, audio_ref_cond_timestep) == (43, 1.0)
            assert audio_rows.shape == (0, 32)
            return {"x": torch.cat((self.text, video_rows), dim=0), "t": t_video}

    def packed_sequence(text_len, latent_t, latent_h, latent_w, audio_t, ref_blocks, seq_len):
        rows = latent_h * latent_w // 4
        return {"token_tags": torch.zeros(text_len + rows, dtype=torch.int64), "text_pos": torch.arange(text_len)}

    class DiffusionOutput:
        def __init__(self, output):
            self.output = output

    class OmniClientError(Exception):
        pass

    module.MiniMaxH3DenoiseBranch = Branch
    module.minimax_h3_packed_sequence_ref2va_blocks = packed_sequence
    module._image_packed_seq_len = lambda used: used
    module.minimax_h3_image_run_sigmas = lambda sigmas: list(sigmas)
    module.minimax_h3_unpatchify_video_tokens = lambda rows, latent_shape, patch_size: rows.reshape(latent_shape)
    module.minimax_h3_quantize_image = lambda pixels: pixels
    module.minimax_h3_resize_image_output = lambda pixels, *size: pixels
    module._euler_target_step = _euler
    module.DiffusionOutput = DiffusionOutput
    module.OmniClientError = OmniClientError
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


class _Block(torch.nn.Module):
    """最简 DiT 块: bf16 加一, 便于手写串行参考值。"""

    def forward(self, hidden, **kwargs):
        return hidden + 1


class _FinalLayer(torch.nn.Module):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def forward(self, hidden, **kwargs):
        return hidden.float() @ self.owner.weight, torch.zeros((hidden.shape[0], 32))


class _Transformer(torch.nn.Module):
    """两段共用的假 DiT: _embed 取前 HIDDEN 列, 块栈之后由最终层做一次 fp32 矩阵乘。"""

    def __init__(self, layers, weight, rank):
        super().__init__()
        self._h3_pp2 = h3_dit_pp2._Stage(rank, layers // 2, layers)  # 真实模型在构造期补丁里得到
        self.arch = types.SimpleNamespace(latents_dim=24, patch_size=(1, 2, 2), audio_latents_dim=32, hidden_size=HIDDEN)
        # 每个 rank 只构造自己那一半的块(真实模型由 _StageConfig 把层数减半)。
        self.blocks = torch.nn.ModuleList(_Block() for _ in range(layers // 2))
        self.final_layer = _FinalLayer(self)
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    def forward(self, *, pdd_step=None, x, t, **kwargs):
        hidden = x[:, :HIDDEN].to(torch.bfloat16) * float(pdd_step + 1)
        for block in self.blocks:
            hidden = block(hidden, t_emb=t)
        video, audio = self.final_layer(hidden, t_emb=t, pdd_step=pdd_step)
        return video[2:], audio[2:]  # 去掉 2 行文本


class _Vae:
    def __init__(self, log):
        self.log = log

    def decode_latent(self, latent, group, use_cuda_graph):
        self.log.append((tuple(latent.shape), group, use_cuda_graph))
        return latent.permute(0, 3, 1, 2).contiguous()  # [B, C, H, W], 与真实 VAE 输出同维数


class _Pipeline:
    __module__ = "h3_pp2_fake_engine"

    def __init__(self, weight, vae_log, rank):
        self.device = torch.device("cpu")
        self.pdd_sigmas = SIGMAS
        self.transformer = _Transformer(4, weight, rank)
        self.vae = _Vae(vae_log)
        self._vae_group = "vae-group"
        self._vae_cuda_graph = False

    @staticmethod
    def _parse_request(batch):
        # 与引擎一致: 入参是请求批对象, 参考图取自提示词映射里的 multi_modal_data。
        assert len(batch.prompts) == 1
        request = batch.requests[0]
        prompt = request.prompt
        assert batch.prompts[0] == prompt
        references = list((prompt.get("multi_modal_data") or {}).get("image", ()))
        return dict(prompt=prompt["prompt"], references=references, width=request.width,
                    height=request.height, canvas=(request.width, request.height), seed=request.seed,
                    steps=request.steps, generator_device="cpu", output_type=request.output_type)

    @staticmethod
    def _noise_rows(generator, latent_h, latent_w):
        return torch.randn((latent_h * latent_w // 4, LATENT), generator=generator)

    @staticmethod
    def _encode_text(prompt, references):
        return torch.arange(2 * LATENT, dtype=torch.float32).reshape(2, LATENT) % 7, torch.zeros(2, dtype=torch.int64)

    @staticmethod
    def _resident_dit_layers_on_device():
        return nullcontext()


class _Work:
    def __init__(self, action):
        self.action = action

    def wait(self):
        self.action()


class _Dist:
    """两个线程共用的假点对点通信。

    与真实点对点一致: 接收按 irecv 的发布顺序与对端的发送顺序配对(同一个来源按先后一一对应), 数据在 wait()
    时才拷进各自的缓冲; 等待的先后顺序不影响配对结果。发送立即入队。
    """

    def __init__(self):
        self.cond = threading.Condition()
        self.inboxes = [[], []]
        self.posted = [0, 0]  # 各 rank 已发布的接收个数

    def isend(self, tensor, dst, group):
        with self.cond:
            self.inboxes[dst].append(tensor)
            self.cond.notify_all()
        return _Work(lambda: None)

    def irecv(self, buffer, src, group):
        me = 1 - src
        with self.cond:
            index = self.posted[me]
            self.posted[me] += 1

        def deliver():
            with self.cond:
                assert self.cond.wait_for(lambda: len(self.inboxes[me]) > index, timeout=30), "PP=2 接收超时"
                buffer.copy_(self.inboxes[me][index])

        return _Work(deliver)


class _Request:
    """与引擎请求对象相同的字段: prompt 是映射, 参考图放在 multi_modal_data, is_dummy_run() 标识启动自检。"""

    def __init__(self, seed, width=64, height=64, steps=len(SIGMAS) - 1, output_type="latent", references=(), dummy=False):
        prompt = {"prompt": f"prompt-{seed}"}
        if references:
            prompt["multi_modal_data"] = {"image": list(references)}
        self.prompt = prompt
        self.width, self.height, self.seed, self.steps, self.output_type = width, height, seed, steps, output_type
        self.dummy = dummy

    def is_dummy_run(self):
        return self.dummy


def _request(*args, **kwargs):
    return _Request(*args, **kwargs)


class _Batch:
    """与引擎 DiffusionRequestBatch 相同的构造方式: 只接收 requests, prompts 是派生属性。"""

    def __init__(self, requests):
        self.requests = list(requests)

    @property
    def prompts(self):
        return [request.prompt for request in self.requests]


def _reference(weight, request):
    """与流水切分无关的串行参考: 同样的 bf16 算子顺序, 4 个块一次跑完。"""
    parsed = _Pipeline._parse_request(_Batch([request]))
    latent_h, latent_w = parsed["canvas"][1] // 16, parsed["canvas"][0] // 16
    rows = _Pipeline._noise_rows(torch.Generator().manual_seed(parsed["seed"]), latent_h, latent_w)
    text, _ = _Pipeline._encode_text(parsed["prompt"], [])
    for step in range(parsed["steps"]):
        hidden = torch.cat((text, rows))[:, :HIDDEN].to(torch.bfloat16) * float(step + 1)
        for _ in range(4):
            hidden = hidden + 1
        velocity = (hidden.float() @ weight)[text.shape[0]:]
        rows = rows + (SIGMAS[step] - SIGMAS[step + 1]) * velocity.float()
    return rows.reshape(1, latent_h // 2, latent_w // 2, LATENT)


def _run_both(monkeypatch, requests):
    """两个线程各建一条流水线并扮演一个 rank; 返回各 rank 的输出、线程内异常、VAE 调用、权重与假通信对象。"""
    _install_fake_engine(monkeypatch)
    weight = torch.randn(HIDDEN, LATENT, generator=torch.Generator().manual_seed(7)) / 16
    dist, vae_log, outputs, errors = _Dist(), [], {}, []

    def run(rank):
        try:
            pipeline = _Pipeline(weight, vae_log, rank)
            h3_dit_pp2.install_pipeline(pipeline, rank, dist=dist, group="fake-group")
            # worker 进程里的流水线类: 成批前向的声明与关闭波内取消。
            assert type(pipeline).supports_request_batch is True
            assert type(pipeline).supports_request_cancellation is False
            outputs[rank] = [item.output for item in pipeline.forward(_Batch(requests))]
        except BaseException as error:  # 把线程内异常带回主线程
            errors.append((rank, error))

    threads = [threading.Thread(target=run, args=(rank,), daemon=True) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=180)
    assert not any(thread.is_alive() for thread in threads), "PP=2 批前向挂住"
    return outputs, errors, vae_log, weight, dist


def test_p2p_group_is_the_dit_device_group_or_a_startup_error(monkeypatch):
    name = "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3"
    sentinel = object()
    fake = types.ModuleType(name)
    fake._dit_rank_world = lambda: (sentinel, [0, 1])
    monkeypatch.setitem(sys.modules, name, fake)
    assert h3_dit_pp2._p2p_group() is sentinel
    # 取不到设备组时抛错(两个 rank 同时失败), 不回退到别的通信域。
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    with pytest.raises(RuntimeError, match="设备进程组"):
        h3_dit_pp2._p2p_group()


def test_worker_refuses_to_start_when_pp2_cannot_be_armed(monkeypatch):
    from scripts.diagnose import release_worker

    monkeypatch.setattr(h3_dit_pp2, "_ARMED", None)
    monkeypatch.setenv("H3_DIT_PP2", "1")
    monkeypatch.delenv("H3_NO_PROJ_SYNC", raising=False)
    monkeypatch.delenv("H3_DEBUG_BLOCK_TIMING", raising=False)
    worker = object.__new__(release_worker.ReleaseWorkerExtension)
    worker.rank = 0
    # API 进程已按成批下发: 降级到原路径会让多请求波失败, 所以 worker 必须拒绝启动。
    with pytest.raises(RuntimeError, match="无法启用.*H3_NO_PROJ_SYNC"):
        worker.load_model()
    assert h3_dit_pp2._ARMED is None


def test_batch_forward_matches_serial_reference(monkeypatch, capsys):
    # 单请求; 两个不同尺寸的请求; 三个步数不同的请求。
    cases = [
        [_request(11)],
        [_request(12), _request(13, width=128)],
        [_request(14, width=128, height=128, steps=1), _request(15, steps=len(SIGMAS) - 1), _request(16, steps=2)],
    ]
    for requests in cases:
        outputs, errors, _, weight, _ = _run_both(monkeypatch, requests)
        assert errors == []
        assert len(outputs[0]) == len(requests) == len(outputs[1])
        for request, front, tail in zip(requests, outputs[0], outputs[1]):
            assert torch.equal(front, _reference(weight, request))
            assert torch.equal(front, tail)
    lines = capsys.readouterr().out.splitlines()
    assert sum("rank=0 ENABLED layers=0..1" in line for line in lines) == len(cases)
    assert sum("rank=1 ENABLED layers=2..3" in line for line in lines) == len(cases)
    waves = [line for line in lines if "rank=1 batch=" in line and " done " not in line]
    assert len(waves) == len(cases)
    assert all(f"rank=1 batch={len(requests)} " in line for line, requests in zip(waves, cases))


def test_batch_forward_output_type_pixels(monkeypatch):
    outputs, errors, vae_log, weight, _ = _run_both(monkeypatch, [_request(21, output_type="pixels")])
    assert errors == []
    latent = _reference(weight, _request(21))
    assert vae_log == [((1, 2, 2, LATENT), "vae-group", False)] * 2  # 两个 rank 各解码一次
    # 假 VAE 只换轴, 再按流水线的 permute(0, 2, 3, 1) 变回 [B, H, W, C], 即参考潜变量本身。
    assert all(torch.equal(output, latent) for output in (outputs[0][0], outputs[1][0]))


def test_batch_forward_rejects_reference_requests_before_any_transfer(monkeypatch):
    outputs, errors, _, _, dist = _run_both(monkeypatch, [_request(31), _request(32, references=["ref.png"])])
    assert sorted(rank for rank, _ in errors) == [0, 1] and outputs == {}
    client_error = sys.modules["h3_pp2_fake_engine"].OmniClientError
    assert all(type(error) is client_error for _, error in errors)
    assert all(not inbox for inbox in dist.inboxes)  # 两个 rank 在任何通信之前同样失败


def test_batch_forward_runs_the_dummy_warmup_without_its_placeholder_image(monkeypatch):
    # 引擎启动自检带一张占位参考图且只跑部分步数: 去掉参考图按纯文生图执行, 结果与同参数的无参考图请求逐位相同。
    dummy = _request(41, steps=2, references=["placeholder.png"], dummy=True)
    outputs, errors, _, weight, _ = _run_both(monkeypatch, [dummy])
    assert errors == []
    expected = _reference(weight, _request(41, steps=2))
    assert all(torch.equal(output, expected) for output in (outputs[0][0], outputs[1][0]))
    assert dummy.prompt["multi_modal_data"] == {"image": ["placeholder.png"]}  # 不改引擎传入的请求对象
