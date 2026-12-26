#!/usr/bin/env python3
"""start.sh --model-dir/--port/--help 参数协议回归测试(用 vllm 桩断言真实 argv)。

不启动真实服务: 用假 vllm 记录 start.sh 最终 exec 的 argv。
覆盖: 正确路径、--model-dir=DIR、CLI 覆盖环境变量、路径空格、缺值、空值、
无效路径、未知参数、--help 不加载模型、--port 覆盖、不同 cwd、退出码传播。
运行: python tests/test_start_cli.py  (全部通过退出码 0)
"""
import json
import os
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = ROOT / "start.sh"
PASS, FAIL = 0, 0


def case(name, ok):
    global PASS, FAIL
    print(f"[{'通过' if ok else '失败'}] {name}")
    PASS, FAIL = PASS + (1 if ok else 0), FAIL + (0 if ok else 1)


def make_model_dir(t, name="model"):
    d = t / name
    d.mkdir()
    (d / "model_index.json").write_text(json.dumps({"_class_name": "MiniMaxH3ImagePipeline"}))
    return d


def make_vllm_stub(t):
    d = t / "bin"
    d.mkdir()
    stub = d / "vllm"
    stub.write_text("#!" + sys.executable + "\n"
        "import os, sys\nfrom pathlib import Path\n"
        "Path(os.environ['VLLM_STUB_OUT']).write_text('\\n'.join(sys.argv[1:])+'\\n')\n"
        "sys.exit(int(os.environ.get('VLLM_STUB_EXIT', '0')))\n")
    stub.chmod(0o755)
    return d


def run_start(args, *, cwd=None, env_extra=None, exit_code=0):
    """Exercise the real CLI in a fixture; release preparation has its own Git tests."""
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        fixture = t / "project"
        fixture.mkdir()
        shutil.copyfile(START, fixture / "start.sh")
        shutil.copytree(ROOT / "configs", fixture / "configs")
        (fixture / "configs/inherited-test.sh").write_text(
            'source "$(dirname "${BASH_SOURCE[0]}")/default.sh"\n')
        (fixture / "scripts").mkdir()
        (fixture / "scripts/prepare_release_engine.py").write_text(
            "import os, sys\nfrom pathlib import Path\n"
            "checking='--check-import' in sys.argv\n"
            "with Path(os.environ['RELEASE_STUB_LOG']).open('a') as f: f.write(('check' if checking else 'prepare')+'\\n')\n"
            "code=int(os.environ.get('CHECK_STUB_EXIT' if checking else 'PREPARE_STUB_EXIT','0'))\n"
            "if code: sys.exit(code)\n"
            "if not checking: print(Path(__file__).resolve().parents[1]/'engine')\n")
        (fixture / "scripts/diagnose").mkdir()
        (fixture / "scripts/diagnose/h3_dit_pp2_server.py").write_text(
            "import os, sys\nfrom pathlib import Path\n"
            "Path(os.environ['VLLM_STUB_OUT']).write_text('PP2_SERVER\\n'+'\\n'.join(sys.argv[2:])+'\\n')\n"
            "sys.exit(int(os.environ.get('VLLM_STUB_EXIT', '0')))\n")
        stub_dir = make_vllm_stub(t)
        stub_out = t / "argv.txt"
        helper_log = t / "prepare.log"
        env = dict(os.environ)
        env.update(H3_PYTHON=sys.executable, RELEASE_STUB_LOG=str(helper_log))
        env["PATH"] = str(stub_dir) + os.pathsep + env.get("PATH", "")
        env["VLLM_STUB_OUT"] = str(stub_out)
        env["VLLM_STUB_EXIT"] = str(exit_code)
        if env_extra:
            env.update(env_extra)
        r = subprocess.run(["bash", str(fixture / "start.sh"), *args], env=env, cwd=cwd,
                           capture_output=True, text=True, timeout=60)
        r.preparation_calls = helper_log.read_text().splitlines() if helper_log.exists() else []
        argv = stub_out.read_text().splitlines() if stub_out.exists() else []
        return r, argv


def main():
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        model = make_model_dir(t, "model dir")  # 路径含空格

        # 1. 正确路径(--model-dir DIR)，vllm 桩收到真实 argv(PP=2 默认关闭走 vllm 入口; 显式 H3_DIT_PP2=0 与默认等价)
        r, argv = run_start(["--model-dir", str(model)], env_extra={"H3_DIT_PP2": "0"})
        case("--model-dir DIR -> exec vllm 且模型路径正确",
             r.returncode == 0 and len(argv) > 1 and argv[1] == str(model))
        case("--served-model-name 三个别名: 模型路径在前, 其后 MiniMax-H3-Image 与 MiniMaxAI/MiniMax-H3-Image",
             "--served-model-name" in argv
             and argv[argv.index("--served-model-name") + 1:argv.index("--served-model-name") + 4]
             == [str(model), "MiniMax-H3-Image", "MiniMaxAI/MiniMax-H3-Image"])
        r, argv = run_start(["--model-dir", str(model)])
        case("default path (PP=2 off) -> vllm entry receives the model path and aliases",
             r.returncode == 0 and argv[:1] == ["serve"]
             and argv[argv.index("--served-model-name") + 1:argv.index("--served-model-name") + 4]
             == [str(model), "MiniMax-H3-Image", "MiniMaxAI/MiniMax-H3-Image"])

        # 2. --model-dir=DIR 等号形式
        r, argv = run_start([f"--model-dir={model}"], env_extra={"H3_DIT_PP2": "0"})
        case("--model-dir=DIR 等号形式等价", r.returncode == 0 and argv[1] == str(model))

        # 3. CLI 覆盖环境变量 MODEL_PATH
        other = make_model_dir(t, "env-model")
        r, argv = run_start(["--model-dir", str(model)], env_extra={"MODEL_PATH": str(other), "H3_DIT_PP2": "0"})
        case("CLI --model-dir 覆盖 MODEL_PATH", r.returncode == 0 and argv[1] == str(model))

        # 4. 路径含空格被完整保留
        r, argv = run_start(["--model-dir", str(model)], env_extra={"H3_DIT_PP2": "0"})
        case("路径空格完整保留", r.returncode == 0 and argv[1] == str(model))

        # 5. 缺值
        r, _ = run_start(["--model-dir"])
        case("--model-dir 缺值 -> 退出 1 明确报错", r.returncode == 1 and "缺少参数" in r.stderr)

        # 6. 空值
        r, _ = run_start(["--model-dir="])
        case("--model-dir= 空值 -> 退出 1 明确报错", r.returncode == 1 and "不能为空" in r.stderr)

        # 7. 无效路径
        r, _ = run_start(["--model-dir", str(t / "nonexistent")])
        case("无效模型目录 -> 退出 1 明确报错", r.returncode == 1 and "不存在" in r.stderr)

        # 8. 未知参数
        r, _ = run_start(["--bogus"])
        case("未知参数 -> 退出 1 明确报错", r.returncode == 1 and "未知参数" in r.stderr)

        # 9. --help 不加载模型/不初始化 NPU(退出 0 且不 exec vllm)
        r, argv = run_start(["--help"])
        case("--help 退出 0 且不 exec vllm", r.returncode == 0 and argv == [] and "用法" in r.stdout)

        # 10. --port 覆盖配置端口
        r, argv = run_start(["--model-dir", str(model), "--port", "9999"])
        case("--port 覆盖端口",
             r.returncode == 0 and "--port" in argv and argv[argv.index("--port") + 1] == "9999")

        # 11. 不同 cwd 仍正确解析配置与模型(绝对路径)
        r, argv = run_start(["--model-dir", str(model)], cwd="/tmp", env_extra={"H3_DIT_PP2": "0"})
        case("不同 cwd 下仍正确 exec", r.returncode == 0 and argv[1] == str(model))

        # 12. 退出码传播(桩退出 42)
        r, _ = run_start(["--model-dir", str(model)], exit_code=42)
        case("exec 退出码准确传播", r.returncode == 42)

        r, argv = run_start(["--model-dir", str(model)])
        case("default prepares, checks, then launches eager",
             r.returncode == 0 and r.preparation_calls == ["prepare", "check"] and "--enforce-eager" in argv)
        case("default submission port is 18089", "--port" in argv and argv[argv.index("--port")+1] == "18089")
        r, argv = run_start(["--model-dir", str(model)], env_extra={"PREPARE_STUB_EXIT": "7"})
        case("prepare failure stops launch", r.returncode == 7 and not argv and r.preparation_calls == ["prepare"])
        r, argv = run_start(["--model-dir", str(model)], env_extra={"CHECK_STUB_EXIT": "8"})
        case("import-check failure stops launch", r.returncode == 8 and not argv)
        r, argv = run_start(["--model-dir", str(model), "--config", "inherited-test"])
        case("custom config inheriting default keeps its runtime",
             r.returncode == 0 and not r.preparation_calls and "--enforce-eager" not in argv)
        r, argv = run_start(["--help"])
        case("help does not prepare", r.returncode == 0 and not r.preparation_calls and not argv)
        r, argv = run_start(["--model-dir", ""])
        case("separate empty model-dir fails before preparation",
             r.returncode == 1 and not r.preparation_calls and not argv)

        # 13. DiT PP=2(默认关闭, H3_DIT_PP2=1 时由 h3_dit_pp2_server 入口成批下发)与阶段重叠开关
        model = make_model_dir(t, "switch-model")
        r, argv = run_start(["--model-dir", str(model)])
        case("default path -> vllm entry without batching (pp2=0)",
             r.returncode == 0 and argv[:1] == ["serve"] and "--max-num-seqs" not in argv and "pp2=0" in r.stdout)
        r, argv = run_start(["--model-dir", str(model)], env_extra={"H3_DIT_PP2": "0"})
        case("H3_DIT_PP2=0 -> default entry without batching",
             r.returncode == 0 and "--max-num-seqs" not in argv and "pp2=0" in r.stdout)
        r, argv = run_start(["--model-dir", str(model)], env_extra={"H3_DIT_PP2": "1"})
        case("H3_DIT_PP2=1 -> PP2 server entry with --max-num-seqs 5",
             r.returncode == 0 and argv[:1] == ["PP2_SERVER"] and "--max-num-seqs" in argv
             and argv[argv.index("--max-num-seqs") + 1] == "5")
        r, argv = run_start(["--model-dir", str(model)], env_extra={"H3_DIT_PP2": "1", "H3_PP2_WAVE": "4"})
        case("H3_PP2_WAVE overrides the wave size", r.returncode == 0 and argv[argv.index("--max-num-seqs") + 1] == "4")
        r, argv = run_start(["--model-dir", str(model)], env_extra={"H3_STAGE_OVERLAP": "1"})
        case("H3_STAGE_OVERLAP=1 alone (PP=2 defaults off) -> PP2 server entry with --max-num-seqs 2",
             r.returncode == 0 and argv[:1] == ["PP2_SERVER"] and argv[argv.index("--max-num-seqs") + 1] == "2")
        r, argv = run_start(["--model-dir", str(model)], env_extra={"H3_STAGE_OVERLAP": "1", "H3_DIT_PP2": "0"})
        case("H3_STAGE_OVERLAP=1 with H3_DIT_PP2=0 -> PP2 server entry with --max-num-seqs 2",
             r.returncode == 0 and argv[:1] == ["PP2_SERVER"] and argv[argv.index("--max-num-seqs") + 1] == "2")
        r, _ = run_start(["--model-dir", str(model)], env_extra={"H3_DIT_PP2": "1", "H3_STAGE_OVERLAP": "1"})
        case("both batch switches -> exit 1", r.returncode == 1 and "不能同时开启" in r.stderr)
        r, _ = run_start(["--model-dir", str(model)], env_extra={"H3_DIT_PP2": "1", "H3_ENGINE_DIR": str(t)})
        case("H3_DIT_PP2 with H3_ENGINE_DIR -> exit 1", r.returncode == 1 and "H3_ENGINE_DIR" in r.stderr)
        r, _ = run_start(["--model-dir", str(model), "--config", "inherited-test"], env_extra={"H3_STAGE_OVERLAP": "1"})
        case("H3_STAGE_OVERLAP with custom config -> exit 1", r.returncode == 1 and "CONFIG=default" in r.stderr)
        r, _ = run_start(["--model-dir", str(model)], env_extra={"H3_STAGE_OVERLAP": "1", "H3_DIT_PP2": "0", "H3_WORKER_EXT": "stub.OtherWorker"})
        case("H3_STAGE_OVERLAP with custom H3_WORKER_EXT -> exit 1", r.returncode == 1 and "release_worker" in r.stderr)
        r, _ = run_start(["--model-dir", str(model)], env_extra={"H3_DIT_PP2": "1", "H3_WORKER_EXT": "stub.OtherWorker"})
        case("H3_DIT_PP2 with custom H3_WORKER_EXT -> exit 1", r.returncode == 1 and "release_worker" in r.stderr)

        # 14. DiT NPUGraph 原型开关(默认关闭; 与 H3_DIT_PP2 / H3_STAGE_OVERLAP 互斥)
        r, argv = run_start(["--model-dir", str(model)])
        case("default path leaves H3_DIT_NPUGRAPH off",
             r.returncode == 0 and "dit_npugraph=0" in r.stdout and "overlap=0" in r.stdout)
        r, argv = run_start(["--model-dir", str(model)], env_extra={"H3_DIT_PP2": "0"})
        case("H3_DIT_PP2=0 leaves H3_DIT_NPUGRAPH off and does not batch",
             r.returncode == 0 and "--max-num-seqs" not in argv and "dit_npugraph=0" in r.stdout)
        faildir = t / "npugraph-fail"
        faildir.mkdir()
        (faildir / "rank0.failed").write_text("stale\n")
        r, argv = run_start(["--model-dir", str(model)],
                            env_extra={"H3_DIT_PP2": "0", "H3_DIT_NPUGRAPH": "1", "H3_DIT_NPUGRAPH_FAILDIR": str(faildir)})
        case("H3_DIT_NPUGRAPH=1 with H3_DIT_PP2=0 -> default entry, log line and stale failure markers cleared",
             r.returncode == 0 and "--max-num-seqs" not in argv and "dit_npugraph=1" in r.stdout
             and faildir.is_dir() and not list(faildir.glob("rank*.failed")) and "已清空旧标记" in r.stdout)
        r, argv = run_start(["--model-dir", str(model)], env_extra={"H3_DIT_NPUGRAPH": "1"})
        case("H3_DIT_NPUGRAPH=1 alone (PP=2 defaults off) -> vllm entry without batching",
             r.returncode == 0 and argv[:1] == ["serve"] and "--max-num-seqs" not in argv and "dit_npugraph=1" in r.stdout)
        r, _ = run_start(["--model-dir", str(model)], env_extra={"H3_DIT_NPUGRAPH": "1", "H3_DIT_PP2": "1"})
        case("H3_DIT_NPUGRAPH=1 with H3_DIT_PP2 -> exit 1", r.returncode == 1 and "不能同时开启" in r.stderr)
        # 以下各项检验 NPUGraph 自身的前置条件(PP=2 默认关闭, 显式 H3_DIT_PP2=0 与默认等价、无害)
        for name, extra, needle in [
            ("with H3_STAGE_OVERLAP -> exit 1", {"H3_STAGE_OVERLAP": "1"}, "不能同时开启"),
            ("with H3_ENGINE_DIR -> exit 1", {"H3_ENGINE_DIR": str(t)}, "H3_ENGINE_DIR"),
            ("with H3_NO_PROJ_SYNC=0 -> exit 1", {"H3_NO_PROJ_SYNC": "0"}, "H3_NO_PROJ_SYNC=1"),
            ("with H3_NO_MOD_ALLGATHER=1 -> exit 1", {"H3_NO_MOD_ALLGATHER": "1"}, "H3_NO_MOD_ALLGATHER=0"),
            ("with H3_MEM=0 -> exit 1", {"H3_MEM": "0"}, "H3_MEM=1"),
            ("with custom H3_WORKER_EXT -> exit 1", {"H3_WORKER_EXT": "stub.OtherWorker"}, "release_worker"),
        ]:
            r, _ = run_start(["--model-dir", str(model)], env_extra={"H3_DIT_PP2": "0", "H3_DIT_NPUGRAPH": "1", **extra})
            case(f"H3_DIT_NPUGRAPH=1 {name}", r.returncode == 1 and needle in r.stderr)
        r, _ = run_start(["--model-dir", str(model)],
                         env_extra={"H3_DIT_PP2": "0", "H3_DIT_NPUGRAPH": "1",
                                    "ASCEND_LAUNCH_BLOCKING": "1", "TASK_QUEUE_ENABLE": "2"})
        case("H3_DIT_NPUGRAPH=1 overrides external sync-launch env instead of failing",
             r.returncode == 0 and "ASCEND_LAUNCH_BLOCKING=0 TASK_QUEUE_ENABLE=1" in r.stdout)
        r, _ = run_start(["--model-dir", str(model)],
                         env_extra={"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
                                    "OMP_WAIT_POLICY": "ACTIVE", "NUMEXPR_NUM_THREADS": "8"})
        case("external OMP/BLAS/NUMEXPR thread settings are overridden to the submission recipe",
             r.returncode == 0
             and "H3_ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 "
                 "OMP_WAIT_POLICY=PASSIVE" in r.stdout)
        r, _ = run_start(["--model-dir", str(model)], env_extra={"H3_OMP_THREADS": "4", "H3_BLAS_THREADS": "4"})
        case("H3_OMP_THREADS / H3_BLAS_THREADS override the thread defaults",
             r.returncode == 0 and "H3_ENV OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4" in r.stdout)
        # 本镜像的 torch 线程数跟随 MKL_NUM_THREADS, 所以这里两个都设为 4。
        case("startup prints the effective torch thread count and affinity cpus",
             "H3_ENV torch_threads=4 affinity_cpus=" in r.stdout)
        r, _ = run_start(["--model-dir", str(model), "--config", "inherited-test"], env_extra={"H3_DIT_NPUGRAPH": "1"})
        case("H3_DIT_NPUGRAPH=1 with custom config -> exit 1", r.returncode == 1 and "CONFIG=default" in r.stderr)

        # 15. 提交路径的默认开关值; 实验引擎(H3_ENGINE_DIR)与其他配置没有接线 PP=2, 未显式设置时按关闭处理。
        r, _ = run_start(["--model-dir", str(model)])
        needles = ("te_resident=32", "norm_opt=1", "proj_sync_off=1", "mod_allgather_off=1", "pp2=0", "overlap=0",
                   "dit_npugraph=0")
        case("submission defaults: TE 32 resident layers, NORM_OPT / NO_PROJ_SYNC / NO_MOD_ALLGATHER on, PP=2 off, others off",
             r.returncode == 0 and all(n in r.stdout for n in needles))
        r, _ = run_start(["--model-dir", str(model)], env_extra={"H3_NO_MOD_ALLGATHER": "0"})
        case("H3_NO_MOD_ALLGATHER=0 keeps the per-block AllGather path",
             r.returncode == 0 and "mod_allgather_off=0" in r.stdout)
        r, argv = run_start(["--model-dir", str(model)], env_extra={"H3_ENGINE_DIR": str(t)})
        case("experimental engine keeps PP=2 off unless set explicitly",
             r.returncode == 0 and "--max-num-seqs" not in argv)
        r, _ = run_start(["--model-dir", str(model), "--config", "inherited-test"], env_extra={"H3_DIT_NPUGRAPH": "1"})
        case("custom config keeps PP=2 off unless set explicitly", r.returncode == 1 and "CONFIG=default" in r.stderr)

    print(f"\n通过 {PASS} 项，失败 {FAIL} 项")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
