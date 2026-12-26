# Source only before importing MindIE-SD. The caller supplies a private temp directory.
if [[ "${H3_LASER_DIAG:-0}" = 1 ]]; then
    if h3_dir=$("$H3_PYTHON" -B "$H3_LASER_HOME/select_laser.py" "$H3_LASER_HOME/bundle" "$H3_LASER_TMP") &&
       [[ -n "$h3_dir" && -d "$h3_dir/mindiesd/ops/vendors/aie_ascendc" ]]; then
        export PYTHONPATH="$h3_dir${PYTHONPATH:+:$PYTHONPATH}"
        export ASCEND_CUSTOM_OPP_PATH="$h3_dir/mindiesd/ops/vendors/aie_ascendc${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        echo 'H3_LASER_DIAG selected' >&2
    else
        echo 'H3_LASER_DIAG factory fallback' >&2
    fi
fi
