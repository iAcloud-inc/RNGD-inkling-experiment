export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/serving/runtime/rngd/runtime:$PWD/worker/sdk6-vendor-kernels"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=6
export PYTHONWARNINGS=ignore
export CROSS_PREFIX="${CROSS_PREFIX:-aarch64-linux-gnu-}"
if [[ -x "$PWD/cross/usr/bin/aarch64-linux-gnu-gcc" ]]; then
    export PATH="$PWD/cross/usr/bin:$PATH"
    export LD_LIBRARY_PATH="$PWD/cross/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-/usr/lib/x86_64-linux-gnu}"
    export C_INCLUDE_PATH="$PWD/cross/usr/aarch64-linux-gnu/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
fi
