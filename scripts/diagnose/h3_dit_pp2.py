"""H3_DIT_PP2=1: DiT 层流水并行原型(PP=2), 默认 0 即原路径。

把 DiT 的 N 层按 rank 切成两个流水级: rank 0 跑第 0..N/2-1 层, rank 1 跑第 N/2..N-1 层, 两边都是满宽
(TP=1)。每一步 rank 0 把前半段输出的隐状态点对点发给 rank 1, rank 1 跑完后半段与最终层, 把目标速度
点对点发回; 两个 rank 用同一份噪声各自做欧拉更新, 潜变量逐位相同, VAE 仍按双卡分块解码。DiT 内部不再
有 AllReduce/AllGather。文本编码(TP=2)与 VAE(双卡分块)保持原样。

单请求时两个 rank 只能轮转(每步 = 前半段 + 后半段), 比原路径慢; 收益来自跨请求交错。一个请求批内按
"步 -> 请求"的顺序推进: rank 0 依次发完批内各请求的前半段, rank 1 同时处理已到达的后半段, 所以引擎
必须成批下发请求(API 进程入口 scripts/diagnose/h3_dit_pp2_server.py)。

失败语义: H3_DIT_PP2=1 时任何一步不满足(前置条件、层数、构造、接线)都让 worker 启动失败, 不做降级: API 进程
已经按成批下发请求, 降级后的原路径会在多请求波上失败。已知限制: 不支持带参考图的编辑请求(与它同一波的
文生图请求也会收到客户端错误); 波内一个 rank 中途异常时, 对端要等到 RPC 超时才返回; 异常之后点对点流
可能失步, 需要重启服务。本模块不写 /tmp; 开关关闭时默认路径只多一次立即返回的判断。
"""
import contextlib
import copy
import math
import os
import sys
import time
import types

import torch
import torch.nn as nn

# 已武装的 rank; None 表示本进程不启用。
_ARMED = None
_LOG = "H3_DIT_PP2 "

# 批前向用到的流水线模块级名字(与原生 forward/_denoise 共用同一批实现)。
_ENGINE_NAMES = (
    "_euler_target_step",
    "_LATENT_CHANNELS",
    "_PATCH",
    "MINIMAX_H3_IMGVID_COND_TIMESTEP",
    "MINIMAX_H3_AUDIO_ROW_WIDTH",
    "MiniMaxH3DenoiseBranch",
    "minimax_h3_packed_sequence_ref2va_blocks",
    "_image_packed_seq_len",
    "minimax_h3_image_run_sigmas",
    "minimax_h3_unpatchify_video_tokens",
    "minimax_h3_quantize_image",
    "minimax_h3_resize_image_output",
    "DiffusionOutput",
    "OmniClientError",
)


def map_weight_name(name, rank, half):
    """权重在本 rank 上的名字; None 表示该权重不属于本 rank(另一个流水级独有)。"""
    prefix = "blocks."
    if not name.startswith(prefix):
        return name
    head, sep, tail = name[len(prefix):].partition(".")
    if not sep or not head.isdigit():
        return name
    index = int(head)
    if rank == 0:
        return name if index < half else None
    return None if index < half else f"{prefix}{index - half}{sep}{tail}"


class _StageConfig:
    """把层数换成流水级层数的配置副本; 其余属性原样委托。"""

    def __init__(self, base, num_layers):
        self._base = base
        config = base.tf_model_config
        config = config.to_dict() if hasattr(config, "to_dict") else dict(config)
        self.tf_model_config = {**config, "num_layers": num_layers}

    def __getattr__(self, item):
        return getattr(self._base, item)


class _SingleTp:
    """构造与加载期间顶替 vllm.distributed.parallel_state._TP 的替身: 并行大小恒为 1。

    其余属性一律抛错: DiT 构造/加载期不应再读取 TP 组的其他信息, 更不应出现集合通信。
    """

    world_size = 1
    rank_in_group = 0

    def __getattr__(self, item):
        raise RuntimeError(f"H3_DIT_PP2: DiT 构造/加载期访问了 TP 组属性 {item!r}")


@contextlib.contextmanager
def _single_tp():
    """让 TP 并行大小的读数暂时为 1(退出时无条件还原)。"""
    import vllm.distributed.parallel_state as parallel_state

    saved = parallel_state._TP
    parallel_state._TP = _SingleTp()
    try:
        yield
    finally:
        parallel_state._TP = saved


def _world_size():
    import torch.distributed as dist

    return dist.get_world_size() if dist.is_initialized() else 0


def _model_class():
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer

    return minimax_h3_transformer.MiniMaxH3DiTModel


def _num_layers(od_config):
    config = od_config.tf_model_config
    mapping = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    layers = mapping.get("num_layers")
    if isinstance(layers, bool) or not isinstance(layers, int) or layers < 2 or layers % 2:
        raise RuntimeError(f"H3_DIT_PP2: DiT 层数必须是不小于 2 的偶数, 得到 {layers!r}")
    return layers


def _p2p_group():
    """点对点通信的进程组: 与引擎广播、VAE 分块共用同一个设备组。

    取不到时直接抛错: 两个 rank 走的是同一段代码, 同时失败好过只有一个 rank 回退到别的通信域。
    """
    try:
        from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import _dit_rank_world

        return _dit_rank_world()[0]
    except Exception as error:
        raise RuntimeError(f"H3_DIT_PP2: 取不到 DiT 的设备进程组 ({type(error).__name__}: {error})") from error


class _Stage:
    """一个 rank 的流水级状态: 层范围、对端以及尚未确认完成的发送。"""

    def __init__(self, rank, half, total):
        self.rank = rank
        self.half = half
        self.total = total
        self.peer = 1 - rank
        self.dist = None
        self.group = None
        self.pending = None  # (work, buffer): 发送完成前缓冲必须保活
        self.incoming = None  # rank 0: (work, buffer) 已挂起的速度接收
        self.rows = 0

    @property
    def layers(self):
        return (0, self.half) if self.rank == 0 else (self.half, self.total)

    def send(self, tensor):
        """非阻塞发送; 上一次发送在此确认完成并释放缓冲。"""
        if self.pending is not None:
            self.pending[0].wait()
        payload = tensor.detach().contiguous()
        self.pending = (self.dist.isend(payload, dst=self.peer, group=self.group), payload)

    def receive(self, buffer):
        """非阻塞接收, 返回 work; 调用方在读缓冲之前必须 wait()。"""
        return self.dist.irecv(buffer, src=self.peer, group=self.group)

    def flush(self):
        if self.pending is not None:
            self.pending[0].wait()
            self.pending = None


class _ReceiveStage(nn.Module):
    """rank 1 的 blocks[0]: 用 rank 0 发来的隐状态替换本地 _embed 的输出。"""

    def __init__(self, stage):
        super().__init__()
        self.stage = stage

    def forward(self, x, **kwargs):
        self.stage.flush()
        buffer = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        self.stage.receive(buffer).wait()
        return buffer


def _engine(pipeline):
    """流水线所在模块里的引擎函数(与原生 forward/_denoise 共用同一批实现)。"""
    module = sys.modules[type(pipeline).__module__]
    return types.SimpleNamespace(**{name: getattr(module, name) for name in _ENGINE_NAMES})


class _Job:
    """批内一个请求的流水状态; 准备与收尾逐行对齐流水线原生的 forward。"""

    def __init__(self, pipeline, stage, engine, parsed, sigmas, deltas):
        self.pipeline = pipeline
        self.stage = stage
        self.engine = engine
        self.parsed = parsed
        self.sigmas = sigmas
        self.deltas = deltas
        self.steps = int(parsed["steps"])
        self.velocity = None
        self.work = None

    def prepare(self):
        parsed, engine = self.parsed, self.engine
        canvas_w, canvas_h = parsed["canvas"]
        self.latent_h, self.latent_w = canvas_h // 16, canvas_w // 16
        generator = torch.Generator(device=parsed["generator_device"]).manual_seed(parsed["seed"])
        target_noise = self.pipeline._noise_rows(generator, self.latent_h, self.latent_w)
        hidden, text_tags = self.pipeline._encode_text(parsed["prompt"], [])
        # 与原生 _denoise 相同的打包(无参考图: n_cond = 0)。
        text_len = int(hidden.shape[0])
        used = text_len + self.latent_h * self.latent_w // 4
        packed = engine.minimax_h3_packed_sequence_ref2va_blocks(
            text_len=text_len,
            latent_t=1,
            latent_h=self.latent_h,
            latent_w=self.latent_w,
            audio_t=0,
            ref_blocks=[],
            seq_len=engine._image_packed_seq_len(used),
        )
        tags = packed["token_tags"].clone()
        tags[packed["text_pos"].view(-1)] = text_tags
        self.branch = engine.MiniMaxH3DenoiseBranch(
            packed=packed, text_embeddings=hidden, token_tags=tags, device=self.pipeline.device
        )
        self.branch.prepare_rope_table(self.pipeline.transformer)
        # 原生路径无参考图时 anchors 为空, video_rows 只含目标噪声。
        self.video_rows = target_noise.to(self.pipeline.device)
        self.audio_rows = torch.empty(
            (0, engine.MINIMAX_H3_AUDIO_ROW_WIDTH), device=self.pipeline.device, dtype=torch.float32
        )

    def front(self, step):
        """本步的 transformer 前向: rank 0 发出前半段输出并挂起速度接收, rank 1 接收并算完后半段。"""
        t = 1.0 - self.sigmas[step]
        self.stage.rows = self.video_rows.shape[0]
        kwargs = self.branch.forward_kwargs(
            video_rows=self.video_rows,
            audio_rows=self.audio_rows,
            t_video=t,
            t_audio=t,
            imgvid_cond_timestep=self.engine.MINIMAX_H3_IMGVID_COND_TIMESTEP,
            audio_ref_cond_timestep=1.0,
        )
        kwargs["skip_mask_out_condition"] = True
        velocity, _ = self.pipeline.transformer(pdd_step=step, **kwargs)
        if self.stage.rank == 0:
            self.work, self.velocity = self.stage.incoming
            self.stage.incoming = None
        else:
            # rank 1 的 transformer 原样返回算完的速度(发送只是附带动作)。
            self.velocity = velocity

    def apply(self, delta):
        """用上一步的速度做欧拉更新; rank 0 在此等待 rank 1 的回送。"""
        if self.stage.rank == 0:
            self.work.wait()
            self.work = None
        self.engine._euler_target_step(self.video_rows, self.velocity, 0, delta)

    def finish(self):
        parsed, engine = self.parsed, self.engine
        latent = engine.minimax_h3_unpatchify_video_tokens(
            self.video_rows.float(),
            latent_shape=(1, self.latent_h // 2, self.latent_w // 2, engine._LATENT_CHANNELS),
            patch_size=engine._PATCH,
        )
        if parsed["output_type"] == "latent":
            return engine.DiffusionOutput(output=latent)
        pixels = self.pipeline.vae.decode_latent(latent, group=self.pipeline._vae_group, use_cuda_graph=self.pipeline._vae_cuda_graph)
        pixels = engine.minimax_h3_quantize_image(pixels)
        if parsed["canvas"] != (parsed["width"], parsed["height"]):
            pixels = engine.minimax_h3_resize_image_output(pixels, parsed["width"], parsed["height"])
        pixels = pixels.permute(0, 2, 3, 1).contiguous().cpu()
        return engine.DiffusionOutput(output=pixels)


def _text_only_copy(request):
    """去掉启动自检请求里的占位参考图: 浅拷贝请求对象, 只换提示词映射, 采样参数(含种子)原样共用。"""
    prompt = dict(request.prompt)
    prompt.pop("multi_modal_data", None)
    clone = copy.copy(request)
    clone.prompt = prompt
    return clone


@torch.no_grad()
def batch_forward(self, batch):
    """替换 pipeline.forward: 一个请求批按"步 -> 请求"交错推进, 返回与请求等长的输出列表。"""
    stage = self.transformer._h3_pp2
    engine = _engine(self)
    # 引擎的启动自检请求带一张占位参考图。原型不支持编辑请求, 也没有整模型路径可退, 所以自检请求去掉参考图按纯文生图
    # 执行(它的输出会被丢弃)。真实请求带参考图时在下面整波报错。
    requests = [_text_only_copy(request) if request.is_dummy_run() else request for request in batch.requests]
    # 引擎的 _parse_request 接收的是请求批(读 batch.prompts / sampling_params / is_dummy_run), 每个请求各包一个单请求批。
    parsed = [self._parse_request(type(batch)(requests=[request])) for request in requests]
    if any(item["references"] for item in parsed):
        # 两个 rank 在任何点对点通信之前以相同方式失败。
        raise engine.OmniClientError("H3_DIT_PP2=1 原型不支持带参考图的编辑请求")
    sigmas = engine.minimax_h3_image_run_sigmas(self.pdd_sigmas)
    sigma_values = torch.tensor(sigmas, dtype=torch.float32, device=self.device)
    deltas = sigma_values[:-1] - sigma_values[1:]
    jobs = [_Job(self, stage, engine, item, sigmas, deltas) for item in parsed]
    for job in jobs:
        job.prepare()
    print(f"{_LOG}rank={stage.rank} batch={len(jobs)} t={time.time():.3f}", flush=True)
    with self._resident_dit_layers_on_device():
        for step in range(max(job.steps for job in jobs)):
            for job in jobs:
                if step >= job.steps:
                    continue
                if step:
                    job.apply(job.deltas[step - 1])
                job.front(step)
        for job in jobs:
            job.apply(job.deltas[job.steps - 1])
    stage.flush()  # 确认本波最后一次发送完成, 缓冲在下一波之前释放
    outputs = [job.finish() for job in jobs]
    print(f"{_LOG}rank={stage.rank} batch={len(jobs)} done t={time.time():.3f}", flush=True)
    return outputs


def _front_final(stage, width, audio_width):
    """rank 0 最终层的替身: 发送隐状态, 返回一个随后被丢弃的占位输出。"""

    def forward(hidden, **kwargs):
        if hidden.dtype != torch.bfloat16:
            raise RuntimeError(f"H3_DIT_PP2: 前半段输出 dtype={hidden.dtype}, 需要 bfloat16")
        stage.send(hidden)
        velocity = torch.empty((stage.rows, width), dtype=torch.float32, device=hidden.device)
        stage.incoming = (stage.receive(velocity), velocity)
        return (
            torch.empty((hidden.shape[0], width), dtype=torch.float32, device=hidden.device),
            torch.empty((hidden.shape[0], audio_width), dtype=torch.float32, device=hidden.device),
        )

    return forward


def _tail_forward(stage, original):
    """rank 1 的 transformer 前向包装: 真实最终层算完后把目标速度发回 rank 0。"""

    def forward(*args, **kwargs):
        video, audio = original(*args, **kwargs)
        if video.shape[0] != stage.rows:
            raise RuntimeError(f"H3_DIT_PP2: 速度行数 {video.shape[0]} 与目标行数 {stage.rows} 不一致")
        stage.send(video)
        return video, audio

    return forward


def install_before_load(rank):
    """模型构造之前调用。返回 None 表示已武装; 否则返回不能启用的原因(调用方据此让启动失败)。"""
    global _ARMED
    if os.environ.get("H3_DIT_PP2", "0") != "1":
        return "H3_DIT_PP2=0"
    problems = []
    if os.environ.get("H3_NO_PROJ_SYNC", "0") != "1":
        problems.append("需要 H3_NO_PROJ_SYNC=1(去掉 DiT 内投影缓存的集合通信)")
    if os.environ.get("H3_DEBUG_BLOCK_TIMING", "0") == "1":
        problems.append("与 H3_DEBUG_BLOCK_TIMING 不兼容")
    if _world_size() != 2:
        problems.append(f"需要恰好 2 个 rank(当前 {_world_size()})")
    if problems:
        return "; ".join(problems)
    model_class = _model_class()
    if not getattr(model_class.__init__, "_h3_pp2", False):
        original_init, original_load = model_class.__init__, model_class.load_weights

        def init(self, od_config, *args, **kwargs):
            total = _num_layers(od_config)
            half = total // 2
            with _single_tp():
                original_init(self, _StageConfig(od_config, half), *args, **kwargs)
            self.od_config = od_config
            self._h3_pp2 = _Stage(_ARMED, half, total)

        def load(self, weights, *args, **kwargs):
            stage = getattr(self, "_h3_pp2", None)
            if stage is None:
                return original_load(self, weights, *args, **kwargs)

            def mapped():
                for name, tensor in weights:
                    target = map_weight_name(name, stage.rank, stage.half)
                    if target is not None:
                        yield target, tensor

            with _single_tp():
                return original_load(self, mapped(), *args, **kwargs)

        init._h3_pp2 = True
        model_class.__init__ = init
        model_class.load_weights = load
    _ARMED = rank
    return None


def install_pipeline(pipeline, rank, dist=None, group=None):
    """模型加载完成后接线: 点对点收发与批内交错前向; 任何失败直接抛错(服务启动失败)。"""
    transformer = getattr(pipeline, "transformer", None)
    stage = getattr(transformer, "_h3_pp2", None)
    if stage is None:
        raise RuntimeError("H3_DIT_PP2: DiT 未按流水级构造(加载前未成功调用 install_before_load)")
    if stage.rank != rank:
        raise RuntimeError(f"H3_DIT_PP2: 流水级 rank {stage.rank} 与 worker rank {rank} 不一致")
    stage.dist = torch.distributed if dist is None else dist
    stage.group = _p2p_group() if group is None else group
    if rank == 0:
        arch = transformer.arch
        transformer.final_layer.forward = _front_final(
            stage,
            int(arch.latents_dim * math.prod(arch.patch_size)),
            int(arch.audio_latents_dim),
        )
    else:
        for offset, block in enumerate(transformer.blocks):
            block.layer_index = offset + stage.half
        transformer.blocks.insert(0, _ReceiveStage(stage))
        transformer.forward = _tail_forward(stage, transformer.forward)
    pipeline.forward = types.MethodType(batch_forward, pipeline)
    # 取消标志是跨进程共享内存, 两个 rank 在同一逻辑点可能读到不同状态; PP=2 下关闭波内取消。
    type(pipeline).supports_request_cancellation = False
    # worker 进程里的流水线类是另一份类对象, 成批前向前会单独检查这个声明(API 进程已各自声明)。
    type(pipeline).supports_request_batch = True
    print(
        f"{_LOG}rank={rank} ENABLED layers={stage.layers[0]}..{stage.layers[1] - 1} peer={stage.peer} "
        f"hidden={transformer.arch.hidden_size} tp=1",
        flush=True,
    )
    return stage
