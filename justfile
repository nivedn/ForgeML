llvm_prefix := env("LLVM_PREFIX", `brew --prefix llvm`)

# list recipes
default:
    @just --list

# one-time (or after editing a CMakeLists.txt): configure the C++ build
configure:
    cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DMLIR_DIR="{{llvm_prefix}}/lib/cmake/mlir" -DLLVM_DIR="{{llvm_prefix}}/lib/cmake/llvm" -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache

# build forge-opt
build:
    cmake --build build

# ruff + format check + mypy
lint:
    cd python && uv run ruff check src tests && uv run ruff format --check src tests && uv run mypy src

# importer unit tests
pytest:
    cd python && uv run pytest -q

# dialect tests (rebuilds first so the binary is never stale)
lit: build
    uv run --project python lit test

# standalone memory planner and tiling library: build and run its tests
planner:
    cmake -S standalone/memory_planner -B build/planner
    cmake --build build/planner
    ctest --test-dir build/planner --output-on-failure

# the whole pipeline on a small model, one stage at a time (try: just demo --model convnet)
demo *args: build
    cd python && uv run forge-demo {{args}}

# the logging header: build and run its test (docs/logging.md)
logtest:
    cmake -S standalone/log -B build/log
    cmake --build build/log
    ctest --test-dir build/log --output-on-failure

# the NPU simulator core: build and run its tests (the compiled tool, forge-npu-sim, is built by `just build`)
npusim:
    cmake -S standalone/npu_sim -B build/npu_sim
    cmake --build build/npu_sim
    ctest --test-dir build/npu_sim --output-on-failure

# the simulated NPU, measured: roofline and PyTorch models on the simulator; rewrites docs/data and docs/img (about 15 seconds)
npubench: build
    cd python && uv run forge-npu-benchmark

# int8 against f32 on the simulated NPU: cycles, DMA bytes, accuracy; rewrites docs/data and docs/img (about 20 seconds)
npuint8: build
    cd python && uv run forge-npu-int8

# KV-cache block allocator: build, run its tests, and leave kv_trace for the Python comparison with the reference model
kvcache:
    cmake -S standalone/kv_cache -B build/kv_cache
    cmake --build build/kv_cache
    ctest --test-dir build/kv_cache --output-on-failure

# the KV-cache benchmark: paged against contiguous allocation (about 10 seconds); rewrites docs/data and docs/img
kvbench: kvcache
    cd python && uv run forge-kv-benchmark

# correctness harness: compiled code vs PyTorch on every model, front end, configuration and input
verify: build
    cd python && uv run forge-verify

# kernel latency on the CPU (a few minutes: LLVM takes ~15 s on each vectorized kernel)
bench: build
    cd python && uv run forge-benchmark

# peak memory: the planner's numbers and the program's measured heap, with and without fusion
memory: build
    cd python && uv run forge-memory

# Triton kernels: tests (needs gpu/.venv, see gpu/README.md)
gpu-test:
    cd gpu && .venv/bin/python -m pytest -q

# Triton kernels: eager PyTorch against the fused kernel on this GPU (try: just gpu-bench --quick)
gpu-bench *args:
    cd gpu && .venv/bin/python -m bench.run_linear {{args}}

# Triton source from tiled forge IR: text tests are in `just lit`; this runs the generated kernels against torch (CPU interpreter without a GPU)
gpu-codegen: build
    cd gpu && .venv/bin/python -m pytest -q tests/test_codegen.py

# everything
check: build kvcache lint pytest lit planner npusim logtest

