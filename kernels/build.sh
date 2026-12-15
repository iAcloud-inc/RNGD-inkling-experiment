#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FURIOSA_OPT_ROOT:?Set the absolute path to the Furiosa Opt source tree}"
sdk=${1:?Pass the Furiosa SDK virtual environment}
py="$sdk/bin/python"
test -f "$FURIOSA_OPT_ROOT/furiosa-opt-std/Cargo.toml"
if [[ ! -e kernels/visa/furiosa-opt ]]; then
    ln -s "$(realpath "$FURIOSA_OPT_ROOT")" kernels/visa/furiosa-opt
fi
[[ kernels/visa/furiosa-opt -ef "$FURIOSA_OPT_ROOT" ]] || { echo 'Furiosa Opt source mismatch' >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
export CARGO_TARGET_DIR="$PWD/build/cargo"
export RUST_MIN_STACK=${RUST_MIN_STACK:-33554432}
if [[ ! -d build/sdk6-vendor-kernels ]]; then
    "$py" kernels/sdk/prepare_sdk.py
fi
export PYTHONPATH="$PWD/serving/runtime/rngd/runtime:$PWD/build/sdk6-vendor-kernels${PYTHONPATH:+:$PYTHONPATH}"
"$py" kernels/build.py --all --resume
"$py" kernels/sdk/build_scale.py
"$py" kernels/sdk/build_runtime.py
"$py" kernels/sdk/build_contracts.py
aot=build/serving/runtime/native-build/sdk6-aot/aot
if [[ ! -f "$aot/sdk6-manifest.json" ]]; then
    "$py" kernels/sdk/build_aot.py "$aot"
fi
if [[ ! -f "$aot/b1_w2/finish.sha256" ]]; then
    "$py" kernels/sdk/build_b1_w2.py "$aot/b1_w2"
fi
