#!/usr/bin/env python3
"""scripts/served_model_aliases.py 的 CPU 回归(不启动服务、不加载引擎)。

覆盖: --served-model-name 多值解析、放宽后的比较语义(三个别名相等, 其他名字与 None 不等)、
没有别名时保持出厂行为、经 start.sh 的接线(默认接入, H3_SERVED_ALIASES=0 关闭, vllm CLI 不可导入时回退)。
运行: python tests/test_served_model_aliases.py  (全部通过退出码 0)
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PASS, FAIL = 0, 0


def case(name, ok):
    global PASS, FAIL
    print(f"[{'通过' if ok else '失败'}] {name}")
    PASS, FAIL = PASS + (1 if ok else 0), FAIL + (0 if ok else 1)


def load_launcher():
    spec = importlib.util.spec_from_file_location("served_model_aliases", ROOT / "scripts/served_model_aliases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STUB_PYTHON = """#!/bin/sh
printf '%s\\n' "$@" > "$STUB_PY_OUT"
case "$1" in
  *--check-import) exit 0 ;;
  *prepare_release_engine.py) echo engine ;;
esac
"""


def run_start(t, launcher, env_extra=None):
    """Run the real start.sh with a stub interpreter that records the final argv (no server is started)."""
    import shutil
    fixture = t / "project"
    (fixture / "scripts").mkdir(parents=True)
    shutil.copyfile(ROOT / "start.sh", fixture / "start.sh")
    shutil.copytree(ROOT / "configs", fixture / "configs")
    (fixture / "scripts/prepare_release_engine.py").write_text("print('engine')\n")
    if launcher:
        shutil.copyfile(ROOT / "scripts/served_model_aliases.py", fixture / "scripts/served_model_aliases.py")
    model = fixture / "model"
    model.mkdir()
    (model / "model_index.json").write_text("{}")
    stub_dir = t / "bin"
    stub_dir.mkdir()
    for name in ("vllm", "python3"):
        path = stub_dir / name
        path.write_text(STUB_PYTHON)
        path.chmod(0o755)
    out = t / "argv.txt"
    env = dict(os.environ, H3_PYTHON=str(stub_dir / "python3"), STUB_PY_OUT=str(out))
    env["PATH"] = str(stub_dir) + os.pathsep + env.get("PATH", "")
    env.update(env_extra or {})
    r = subprocess.run(["bash", str(fixture / "start.sh"), "--model-dir", str(model)], env=env,
                       capture_output=True, text=True, timeout=60)
    return r, out.read_text().splitlines() if out.exists() else []


def main():
    mod = load_launcher()
    argv = ["serve", "/m", "--served-model-name", "/m", "MiniMax-H3-Image", "MiniMaxAI/MiniMax-H3-Image", "--port", "1"]
    names = mod.served_names(argv)
    case("served_names: 三个别名按顺序解析, 遇到下一个选项停止", names == ["/m", "MiniMax-H3-Image", "MiniMaxAI/MiniMax-H3-Image"])
    case("served_names: --served-model-name=NAME 形式", mod.served_names(["--served-model-name=/m"]) == ["/m"])
    case("served_names: 没有该选项时为空", mod.served_names(["serve", "/m"]) == [])

    # 用假模块替换引擎的 api_server, 只验证补丁行为。
    api = types.ModuleType("vllm_omni.entrypoints.openai.api_server")
    calls = []
    api._get_engine_and_model = lambda request: (calls.append(request) or "engine", "/m", ["cfg"])
    package = types.ModuleType("vllm_omni.entrypoints.openai")
    package.api_server = api
    saved = {k: sys.modules.get(k) for k in ("vllm_omni", "vllm_omni.entrypoints", "vllm_omni.entrypoints.openai", "vllm_omni.entrypoints.openai.api_server")}
    sys.modules.update({"vllm_omni": types.ModuleType("vllm_omni"), "vllm_omni.entrypoints": types.ModuleType("vllm_omni.entrypoints"),
                        "vllm_omni.entrypoints.openai": package, "vllm_omni.entrypoints.openai.api_server": api})
    try:
        case("install: 有别名时安装成功", mod.install(argv) is True)
        engine, name, configs = api._get_engine_and_model("req")
        case("install: 引擎与 stage 配置原样返回, 请求对象透传", (engine, configs, calls) == ("engine", ["cfg"], ["req"]))
        case("比较: 第一个别名(模型路径)相等", name == "/m")
        case("比较: 第二个别名 MiniMax-H3-Image 相等", name == "MiniMax-H3-Image")
        case("比较: 第三个别名 MiniMaxAI/MiniMax-H3-Image 相等(含 != 写法)", name == "MiniMaxAI/MiniMax-H3-Image" and not (name != "MiniMaxAI/MiniMax-H3-Image"))
        case("比较: 接口里 'request.model != model_name' 的判断对第二个别名不成立", not ("MiniMax-H3-Image" != name))
        case("比较: 对第三个别名同样不成立", not ("MiniMaxAI/MiniMax-H3-Image" != name))
        case("比较: 未登记的名字与 None 仍然不等", name != "other" and name != None and not (name == None) and "other" != name)
        case("序列化: 仍是第一个别名的文本", str(name) == "/m" and json.dumps({"model": name}) == '{"model": "/m"}' and hash(name) == hash("/m"))
        case("install: 没有别名时保持出厂行为", mod.install(["serve", "/m"]) is False)
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value

    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        model = str(t / "project/model")
        vllm_stub = str(t / "bin/vllm")
        launcher = str(t / "project/scripts/served_model_aliases.py")
        # 以下三项检查 vllm 入口的接线(PP=2 默认关闭, 默认入口不走 PP2 服务脚本); H3_DIT_PP2=1 的 PP2 服务入口单独在后面检查。
        r, recorded = run_start(t, launcher=True)
        flag = recorded.index("--served-model-name") if "--served-model-name" in recorded else -1
        case("接线: 默认经启动器启动, 启动器之后是原样的 vllm 与 serve 参数",
             r.returncode == 0 and recorded[:3] == [launcher, vllm_stub, "serve"]
             and recorded[flag + 1:flag + 4] == [model, "MiniMax-H3-Image", "MiniMaxAI/MiniMax-H3-Image"])
        def norm(argv, root):
            return [arg.replace(str(root), "<root>") for arg in argv]

        r2, recorded2 = run_start(t / "off", launcher=True, env_extra={"H3_SERVED_ALIASES": "0", "H3_DIT_PP2": "0"})
        case("接线: H3_SERVED_ALIASES=0 时不经启动器, 直接执行 vllm, 其余参数不变",
             r2.returncode == 0 and recorded2[:2] == [str(t / "off/bin/vllm"), "serve"]
             and norm(recorded2, t / "off")[1:] == norm(recorded, t)[2:])
        r3, recorded3 = run_start(t / "bare", launcher=False, env_extra={"H3_DIT_PP2": "0"})
        case("接线: 启动器文件缺失时直接执行 vllm, 服务照常启动",
             r3.returncode == 0 and recorded3[:2] == [str(t / "bare/bin/vllm"), "serve"]
             and norm(recorded3, t / "bare")[1:] == norm(recorded, t)[2:])
        r4, recorded4 = run_start(t / "pp2", launcher=True, env_extra={"H3_DIT_PP2": "1"})
        flag4 = recorded4.index("--served-model-name") if "--served-model-name" in recorded4 else -1
        wave4 = recorded4.index("--max-num-seqs") if "--max-num-seqs" in recorded4 else -1
        rest4 = recorded4[:wave4] + recorded4[wave4 + 2:] if wave4 >= 0 else recorded4
        case("接线: H3_DIT_PP2=1 时入口走 DiT PP=2 服务脚本, 其后是 vllm、serve 与三个别名, 只多出 --max-num-seqs 5",
             r4.returncode == 0 and wave4 >= 0
             and recorded4[:3] == [str(t / "pp2/project/scripts/diagnose/h3_dit_pp2_server.py"), str(t / "pp2/bin/vllm"), "serve"]
             and recorded4[flag4 + 1:flag4 + 4] == [str(t / "pp2/project/model"), "MiniMax-H3-Image", "MiniMaxAI/MiniMax-H3-Image"]
             and recorded4[wave4 + 1] == "5"
             and norm(rest4, t / "pp2")[3:] == norm(recorded, t)[3:])
    print(f"通过 {PASS}, 失败 {FAIL}")
    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
