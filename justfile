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

# correctness harness: compiled code vs PyTorch on every model, front end, configuration and input
verify: build
    cd python && uv run forge-verify

# kernel latency on the CPU (a few minutes: LLVM takes ~15 s on each vectorized kernel)
bench: build
    cd python && uv run forge-benchmark

# peak memory: the planner's numbers and the program's measured heap, with and without fusion
memory: build
    cd python && uv run forge-memory

# everything
check: build lint pytest lit planner