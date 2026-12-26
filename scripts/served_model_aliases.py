"""Run the unchanged vllm CLI while accepting every --served-model-name alias in generation requests.

vllm-omni lists all served names in ``GET /v1/models`` but its generation endpoints compare the request's
``model`` with the first served name only. This launcher relaxes that comparison to the full alias list.
It does not modify the engine installation. Any failure here only prints a log line and leaves the stock
behavior (first name only). Usage: ``python served_model_aliases.py <vllm console script> serve ...``.
"""
import runpy
import sys

LOG = "[H3_SERVED_ALIASES] "
_ALIASES = frozenset()


def served_names(argv):
    """Return every value following --served-model-name (the flag takes one or more names)."""
    names = []
    for i, arg in enumerate(argv):
        if arg.startswith("--served-model-name="):
            names.append(arg.split("=", 1)[1])
        elif arg == "--served-model-name":
            for value in argv[i + 1:]:
                if value.startswith("--"):
                    break
                names.append(value)
    return [name for name in names if name]


class AnyServedName(str):
    """The first served name as text; compares equal to every alias the server was started with."""

    def __eq__(self, other):
        return (isinstance(other, str) and other in _ALIASES) or str.__eq__(self, other)

    def __ne__(self, other):
        equal = self.__eq__(other)
        return NotImplemented if equal is NotImplemented else not equal

    def __hash__(self):
        return str.__hash__(self)


def install(argv):
    """Patch the API-server module in this process. Returns True when the patch is active."""
    global _ALIASES
    _ALIASES = frozenset(served_names(argv))
    if not _ALIASES:
        print(LOG + "no --served-model-name in argv; stock behavior", flush=True)
        return False
    from vllm_omni.entrypoints.openai import api_server

    original = api_server._get_engine_and_model

    def get_engine_and_any_model(raw_request):
        engine_client, model_name, stage_configs = original(raw_request)
        return engine_client, AnyServedName(model_name), stage_configs

    api_server._get_engine_and_model = get_engine_and_any_model
    print(f"{LOG}INSTALLED aliases={sorted(_ALIASES)}", flush=True)
    return True


def main():
    vllm_cli = sys.argv[1]
    sys.argv = [vllm_cli] + sys.argv[2:]
    try:
        from vllm.entrypoints.cli.main import main as vllm_main
    except Exception as error:  # keep the stock console script path
        print(f"{LOG}vllm CLI import failed ({type(error).__name__}: {error}); running {vllm_cli}", flush=True)
        runpy.run_path(vllm_cli, run_name="__main__")
        return
    try:
        install(sys.argv)
    except Exception as error:
        print(f"{LOG}DISABLED {type(error).__name__}: {error}", flush=True)
    sys.exit(vllm_main())


if __name__ == "__main__":
    main()
