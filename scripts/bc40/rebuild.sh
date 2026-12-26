#!/bin/bash
# Offline verification only. Target a new output directory. No installation.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?provide a new output directory}
mkdir -- "$out"
out=$(cd "$out" && pwd)
vendor=$(python3 -B -c 'import importlib.util,pathlib;print(pathlib.Path(importlib.util.find_spec("mindiesd").origin).parent/"ops/vendors/aie_ascendc")')
src="$vendor/op_impl/ai_core/tbe/aie_ascendc_impl"
mkdir "$out/src"
cp -r "$src/ascendc" "$src/dynamic" "$out/src/"
(
  cd "$out/src/ascendc/laser_attention"
  echo '89ca6e6886b1354cd47e67081b72d7aa2d9eed3882e5ddefc30ba10b5924f5c8  CubeForward.h' | sha256sum -c -
  echo 'da6d68346275a061111be7c2122db8c6e711d047d7744165a3a4130fcc0d9627  VectorForward.h' | sha256sum -c -
  echo '889587d5f1dd2ecd27b0f903e7c6ae33a7b26b7989c717b555d530257ae457e5  laser_attention.cpp' | sha256sum -c -
  patch --batch --fuzz=0 -p1 < "$here/laser-bc40-from-factory.patch"
  echo '509a437231fbe2ef843cab3c91cc07216b1beac023ffa4dec575ae1935d75846  CubeForward.h' | sha256sum -c -
  echo '6c2968320c5de970fb6db893e61485e64294516318ad1c9862c349e177a111ad  VectorForward.h' | sha256sum -c -
  echo '37934e9e0e6b469311cbf33193b679472bdbe4a55475f3b7d92cd0a31f2210e7  laser_attention.cpp' | sha256sum -c -
)
export ASCEND_CUSTOM_OPP_PATH="$vendor" TE_PARALLEL_COMPILER=1 OMP_NUM_THREADS=1
for soc in 9362 9382;do
  mkdir "$out/$soc"
  cd "$out/$soc"
  export ASCEND_CACHE_PATH="$PWD/cache"
  opc "$out/src/dynamic/laser_attention.py" --main_func=laser_attention \
    --input_param="$here/stock.json" --soc_version="Ascend910_$soc" \
    --impl_mode=high_performance --output="$PWD" --op_mode=dynamic --simplified_key_mode=0
  sha256sum LaserAttention_*.o
done
cmp "$out"/9362/LaserAttention_*.o "$out"/9382/LaserAttention_*.o
cmp "$out"/9362/LaserAttention_*.o "$here"/bundle/LaserAttention_*.o
echo 'Both targets match the bundled BF16 object.'
