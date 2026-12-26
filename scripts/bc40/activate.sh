# Source only before MindIE-SD import. Failure preserves original environment.
if [[ "${H3_BC40:-0}" = 1 ]]; then
    if h3_bc40_dir=$("$H3_PYTHON" -B "$H3_BC40_HOME/select_bc40.py" "$H3_BC40_HOME/bundle" "${TMPDIR:-/tmp}") &&
       [[ -n "$h3_bc40_dir" && -d "$h3_bc40_dir/mindiesd/ops/vendors/aie_ascendc" ]]; then
        export PYTHONPATH="$h3_bc40_dir${PYTHONPATH:+:$PYTHONPATH}"
        export ASCEND_CUSTOM_OPP_PATH="$h3_bc40_dir/mindiesd/ops/vendors/aie_ascendc${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        echo 'H3_BC40 selected' >&2
    else
        echo 'H3_BC40 factory fallback' >&2
    fi
fi
