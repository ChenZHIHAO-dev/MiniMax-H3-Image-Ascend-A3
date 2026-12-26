"""成批下发的 API 进程入口(H3_DIT_PP2=1 或 H3_STAGE_OVERLAP=1): 改动引擎的批处理声明后, 启动未改动的 vllm CLI。

只在 H3_DIT_PP2=1 或 H3_STAGE_OVERLAP=1 时由 start.sh 选用本入口:
1. 流水线声明 supports_request_batch: 引擎把同一个请求批发给每个 rank, worker 侧的批内前向
   (scripts/diagnose/h3_dit_pp2.py 的流水级交错, 或 scripts/diagnose/h3_stage_overlap.py 的阶段重叠)才会被调用。
2. 凑波等待(仅 H3_DIT_PP2=1): 调度器取到第一个请求就立刻下发(不等队列)。PP=2 下单请求批意味着两个 rank 串行轮转,
   所以在"有请求排队、没有请求在跑、批未满"时最多再等 H3_PP2_FILL_MS 毫秒(默认 2000), 让后续请求进入同一批。
   单独到达的请求(上一波只有一个请求, 且 0.3 秒内没有同伴)只多等 0.3 秒。
用法: python scripts/diagnose/h3_dit_pp2_server.py <vllm console script> serve ...
"""
import os
import sys
from pathlib import Path

LOG = "[H3_DIT_PP2_SERVER] "


def install_request_batch(pipeline_class=None):
    if pipeline_class is None:
        from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline

        pipeline_class = MiniMaxH3ImagePipeline
    pipeline_class.supports_request_batch = True


def install_fill_wait(fill_seconds, scheduler_class=None):
    if scheduler_class is None:
        from vllm_omni.diffusion.sched.base_scheduler import BaseScheduler

        scheduler_class = BaseScheduler
    original = scheduler_class.get_execution_wait_timeout
    original_schedule = scheduler_class.schedule

    def schedule(self):
        output = original_schedule(self)
        self._h3_pp2_prev_wave = output.num_running_reqs
        return output

    def get_execution_wait_timeout(self, now):
        timeout = original(self, now)
        if timeout != 0.0:
            # None 表示等到事件为止; 其余非零值是调度器子类自己的等待, 原样返回。
            return timeout
        waiting, running = self._waiting, self._running
        if running or not waiting:
            return 0.0
        # 计时跟着队首请求走: 引擎在没有请求时不经过这里(直接等事件), 不能靠"空闲时被调用"清掉上一波的计时。
        head = waiting[0]
        if head != getattr(self, "_h3_pp2_head", None):
            self._h3_pp2_head = head
            self._h3_pp2_first_seen = now
        first_seen = self._h3_pp2_first_seen
        if len(waiting) >= self.max_num_running_reqs:
            return 0.0
        # 上一波不少于 2 个请求, 或观察期内又来了同伴: 说明有并发, 等到批满(上限 fill_seconds)。
        # 否则只做 0.3 秒观察: c=1 的延迟测量与精度套每个请求最多多等这么久。
        if getattr(self, "_h3_pp2_prev_wave", 0) >= 2 or len(waiting) >= 2:
            limit = fill_seconds
        else:
            limit = min(fill_seconds, 0.3)
        if now - first_seen >= limit:
            return 0.0
        return 0.005

    scheduler_class.get_execution_wait_timeout = get_execution_wait_timeout
    scheduler_class.schedule = schedule
    print(f"{LOG}fill_wait_ms={fill_seconds * 1e3:.0f}", flush=True)


def main():
    enabled = [name for name in ("H3_DIT_PP2", "H3_STAGE_OVERLAP") if os.environ.get(name) == "1"]
    if not enabled:
        raise SystemExit(f"{LOG}H3_DIT_PP2 与 H3_STAGE_OVERLAP 都不是 1: 请通过 ./start.sh 启动并打开其中一个开关")
    vllm_cli = sys.argv[1]
    sys.argv = [vllm_cli] + sys.argv[2:]
    root = Path(__file__).resolve().parents[2]
    for path in (root, root / "scripts"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from vllm.entrypoints.cli.main import main as vllm_main

    install_request_batch()
    if os.environ.get("H3_DIT_PP2", "0") == "1":
        install_fill_wait(float(os.environ.get("H3_PP2_FILL_MS", "2000")) / 1000.0)
    # 模型名多别名与 vllm 入口同一开关(H3_SERVED_ALIASES=0 关闭); 安装失败时保持出厂行为。
    if os.environ.get("H3_SERVED_ALIASES", "1") == "1":
        from served_model_aliases import install as install_aliases

        try:
            install_aliases(sys.argv)
        except Exception as error:
            print(f"{LOG}served aliases DISABLED {type(error).__name__}: {error}", flush=True)
    sys.exit(vllm_main())


if __name__ == "__main__":
    main()
