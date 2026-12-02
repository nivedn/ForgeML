# forge-importer

Turns a PyTorch model into ForgeML's own IR, written as `forge`-dialect MLIR text.

It traces the model with `torch.export`, walks the resulting ATen graph one node at a time, and emits one or more `forge.*` lines per node. Anything it does not recognise raises an error instead of being guessed at.

**Status: built for the v1 operator set** (PyTorch and ONNX front ends, real weights, a runner, T33). The IR has the right structure, types and shapes, and carries the model's real weights. Its output parses in `forge-opt`, which also verifies shapes. See [Weights](#weights) and [Known limits](#known-limits).

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
cd python
uv sync
```

```python
import torch
from torch import nn
from forge_importer import import_module

model = nn.Sequential(nn.Linear(10, 32), nn.ReLU())
print(import_module(model, torch.randn(8, 10)))
```

```mlir
func.func @main(%arg0: tensor<8x10xf32>) -> tensor<8x32xf32> {
  %0 = forge.const dense<0.0> : tensor<32x10xf32>
  %1 = forge.const dense<0.0> : tensor<32xf32>
  %2 = forge.transpose %0 : (tensor<32x10xf32>) -> tensor<10x32xf32>
  %3 = forge.matmul %arg0, %2 : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %4 = forge.add %3, %1 : (tensor<8x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  %5 = forge.relu %4 : tensor<8x32xf32>
  return %5 : tensor<8x32xf32>
}
```

The public API is three names:

| Name | What it is |
|---|---|
| `import_module(model, example_input) -> str` | Returns the MLIR text for a PyTorch model. The example input is run through the model once to trace it; only its shape and dtype matter, not its values. |
| `import_onnx(model) -> str` | Returns the MLIR text for an ONNX model, given as a `ModelProto` or the path of a `.onnx` file. See [ONNX](#onnx). |
| `UnsupportedOpError` | A `NotImplementedError` raised for anything outside the supported subset, by either importer. |

### Running an example file

From the repository root:

```bash
uv run --project python python examples/run_importer.py examples/toy_mlp.py
```

The runner loads the `.py` file, instantiates the first `nn.Module` class defined in it, feeds it a fixed `torch.zeros(8, 10)` input, and prints the model, its output shapes, and the MLIR. The examples are `toy_mlp.py` (Linear + ReLU), `linear.py` (Linear without bias) and `mlp_two_output.py` (two outputs).

### Compiling and running: `forge-run`

`uv sync` installs a `forge-run` command. It imports a model, compiles it with `forge-opt`, lowers it to LLVM and runs it on the CPU, in one step. It needs the built compiler (`just build`) and LLVM's `mlir-opt` and `mlir-runner` (`LLVM_PREFIX`, default `/opt/homebrew/opt/llvm`).

```bash
cd python
uv run forge-run ../examples/toy_mlp.py --input-shape 8,10 --check
uv run forge-run model.onnx                    # the input shape comes from the file
uv run forge-run model.onnx --emit linalg      # print the IR of a stage instead of running it
```

| Option | Meaning |
|---|---|
| `MODEL` | a `.onnx` file, or a `.py` file whose first `nn.Module` class is used (its constructor must need no arguments) |
| `--input-shape 1,40` | required for `.py`; for `.onnx` it defaults to the file's own input shape |
| `--seed N` | seed of the random input (default 0) |
| `--opt-level` | how much of the compiler runs: `lower` (only the lowering to linalg), `pipeline` (fusion, tile choice, memory plan), `tile` (the tiles as `scf.for` loops), `vectorize` (the default: the tiles as vector ops) |
| `--budget`, `--acc-budget` | the tile budgets in bytes, as for `--forge-pipeline`; small ones give several tiles |
| `--emit forge\|linalg\|llvm` | print the IR at that stage and stop |
| `--check` | `.py` only: also run the model in PyTorch and compare (`rtol = atol = 1e-4`); exit code 1 if it differs |

The default level `vectorize` is slow for a model whose tiles are large and partial (about 20 seconds for a 40 x 48 x 20 MLP; see "How slow, measured" in `docs/tiling-design.md`). A small `--budget` or `--opt-level tile` avoids it.

The output is printed by `printMemrefF32`, which keeps about seven significant digits, so that is the precision of what you see (and of `--check`). The same pieces are available from Python in `forge_importer.execute` (`lower`, `to_llvm`, `execute`, `compile_and_run`). Every error the user can cause (missing file, unsupported op, bad shape, a tool that is not installed) prints one line starting `forge-run:` and exits with code 1.

### Peak memory: `forge-memory`

```bash
just memory                   # or: cd python && uv run forge-memory [--case mlp-4]
```

For four models, the three numbers the planner reports (`no reuse`: every intermediate in its own buffer; `lower bound`: the most bytes alive at once; `arena`: what the planner's offsets need) with and without fusion, and **`CPU peak`**: the peak heap of the program that really runs, counted by `forge-bench --memory`. The planner's offsets are not used by the CPU path (the lowering bufferizes on its own), so `arena` is what a plan-using allocator could reach and `CPU peak` is what the program uses. The numbers, and what they say, are in [docs/writeup.md](../docs/writeup.md).

The command exits 1 if any program leaks (frees less than it allocates).

### The tour: `forge-demo`

```bash
just demo                     # or: cd python && uv run forge-demo [--model convnet] [--out DIR] [--full]
```

Takes a small seeded model through every stage and prints each one with the `forge-opt` command that does it, an op summary, and an excerpt of the IR; then runs the compiled model and compares it with PyTorch. The tile budget defaults to 4096 bytes (16 x 16 x 16 tiles), so the loops are visible and no tile is partial. `--out DIR` writes the IR of every stage to files you can feed back to `forge-opt`. The top-level [README](../README.md) shows its output.

### The correctness harness: `forge-verify`

```bash
just verify                   # or: cd python && uv run forge-verify [--quick] [--case NAME]
```

```
toy-mlp                   48/ 48 ok   worst error uses 4.1% of the tolerance
two-layer-mlp             48/ 48 ok   ...
tolerance: rtol=0.0001, atol=0.0001
```

It runs four fixed models (a Linear + ReLU, a two-layer MLP, a small convolution net, and the same convnet with a batch of two, which the im2col rewrite leaves alone) through **both front ends** (PyTorch, and ONNX exported with the legacy exporter), **six compiler configurations** (`lower`, `pipeline`, `tile` and `vectorize`, the last two both with the default tile budget and with a 4096-byte one that cuts these small problems into tiles with partial edges), and **four inputs** (random, all zero, large, all negative). Each result is compared with PyTorch eager for the same input. 

A result passes when `|got - want| <= atol + rtol * |want|` for every element, with `rtol = atol = 1e-4`. The table shows how much of that the worst element used (1.0 is the limit); today it is about 4%. The remaining difference is f32 arithmetic done in another order (tiles sum in tile order, PyTorch in its own) plus the seven digits the runner prints. `--quick` uses two inputs and three configurations (a fifth of the work) and is what the test suite runs. Exit code 1 if anything is outside the tolerance.

What it does not cover: the models are small and fixed (no random model generation), only the operators the importers support, f32 only, and each input is a single value of the family (no sweep over shapes).

### Kernel latency: `forge-benchmark`

```bash
just bench                    # or: cd python && uv run forge-benchmark [--quick] [--kernel conv2d] [--ablation]
```

GFLOP/s of a matmul, a fused linear (bias and ReLU) and a convolution, **untiled**, **tiled**, **vectorized** at the tile size the compiler picks, and **vectorized with the smallest tiles**, next to PyTorch's own CPU kernel on one thread. The results, and what they say, are in [docs/benchmark.md](../docs/benchmark.md).

`--ablation` crosses fusion with tiling and vectorization on the kernels fusion applies to, all at one tile size.

Only the kernel is timed. `forge-bench` (C++, `tools/forge-bench`) JIT-compiles the program with LLVM's `ExecutionEngine` at -O3 and calls it in a loop; the import, the passes, the lowering and the JIT are outside the clock. Before a time is reported, the result of the code that was timed is compared with PyTorch's (a sum of its elements and a sum weighted by position, which catches a permuted result), so a fast wrong kernel is an error, not a row. `forge-bench` needs `just build`.

### Checking the output with `forge-opt`

Build the C++ side once (see `docs/toolchain.md`), save the printed MLIR to a file, and run it through the driver:

```bash
build/bin/forge-opt model.mlir
```

It prints the module back and exits 0 when the dialect accepts every op and type.

## What it supports

**Model shape:** one tensor input, one or more tensor outputs, `float32` only, static shapes (the example input's shape is fixed into the IR).

**Operators:**

| PyTorch | ATen op | Emitted as |
|---|---|---|
| `nn.Linear`, `F.linear` | `aten.linear` | `forge.transpose` of the weight, `forge.matmul`, then `forge.add` for the bias if there is one |
| `torch.mm` | `aten.mm` | `forge.matmul` (no transpose) |
| `a + b`, two tensors | `aten.add.Tensor` | `forge.add` (functional type, so a broadcast bias is visible: `(tensor<8x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>`) |
| `nn.ReLU`, `F.relu` | `aten.relu` | `forge.relu` |
| `nn.Conv2d`, `F.conv2d` | `aten.conv2d` | `forge.conv2d` with `strides` and `padding` attributes (see below) |
| any parameter or buffer | graph input | `forge.const dense<0.0>` with the parameter's own shape |

A convolution is `forge.conv2d %input, %weight[, %bias] {padding = ..., strides = ...}` on an NCHW input and an OIHW weight, with one `[height, width]` pair each for stride and padding. Only the plain case is supported: no dilation, no groups, and the same padding on both sides of an axis. `padding='same'` is a different PyTorch op (`aten.conv2d.padding`) and is rejected by name.

`aten.linear` always transposes its weight, because PyTorch stores a Linear weight as `[out, in]` and computes `x @ W^T`. This is why a square weight still gets a `forge.transpose`.

**Output format:**

- The function is `@main`. The model input is always `%arg0`.
- One result is declared bare (`-> T`). Several are parenthesised (`-> (T1, T2)`).
- `return` lists the SSA values in the order the model returns them, so output 0 of the model is result 0 of the function.

```mlir
func.func @main(%arg0: tensor<8x10xf32>) -> (tensor<8x4xf32>, tensor<8x4xf32>) {
  ...
  return %5, %4 : tensor<8x4xf32>, tensor<8x4xf32>
}
```

## ONNX

```python
from forge_importer import import_onnx

print(import_onnx("model.onnx"))
```

`import_onnx` produces the **same text** as `import_module` for the same model, weights included: the tests check that a hand-built ONNX two-layer MLP gives byte-for-byte the text of the PyTorch one.

The tests also export the models in `examples/` with PyTorch's legacy exporter (`torch.onnx.export(..., dynamo=False, opset_version=17)`) and import them both ways:

- **Linear with a bias** (`toy_mlp.py`, `mlp_two_output.py`) exports as `Gemm(transB=1)` and gives the same IR as the PyTorch importer. Only the resource names differ (`p_fc1_weight` against `fc1_weight`), and they are labels.
- **Linear without a bias** (`linear.py`) exports as `MatMul` with the weight already transposed. The IR then has no `forge.transpose`, and its constant holds Wᵀ. That is exactly what folding the transpose at compile time would produce, so the model plans with a 1024-byte arena through ONNX against 2304 through PyTorch.

The legacy exporter is the one in use. PyTorch's newer `torch.export`-based exporter (the default from 2.9) is not tested yet, and may name or arrange nodes differently. A test pins the op pattern the legacy exporter gives, so an upgrade that changes it fails there first.

| ONNX op | Emitted as |
|---|---|
| `Gemm` with `transB=1` | `forge.transpose` of `B`, `forge.matmul`, then `forge.add` for `C` if there is one: the linear layer |
| `Gemm` with `transB=0` | `forge.matmul`, then `forge.add` for `C` if there is one |
| `MatMul` | `forge.matmul`; the right-hand side must be rank 2 |
| `Add` | `forge.add` |
| `Relu` | `forge.relu` |
| `Conv` | `forge.conv2d`; 2-D only, no `dilations`, no `group`, no `auto_pad`, and `pads` equal on both sides of each axis |
| `Identity` | nothing: the output is another name for the input. PyTorch writes one when two weights are equal and keeps a single initializer |
| `Transpose` | `forge.transpose`; only a 2-D matrix with `perm=[1, 0]` (the default) |
| initializers | `forge.const` with their real values, in the same three forms as [Weights](#weights) |

It needs opset 11 or later, one graph input (initializers listed as inputs, as older files do, are not counted), `float32`, and static shapes: a dynamic dimension such as a `batch` parameter is an error. `Gemm` with `transA`, `alpha` or (with a bias) `beta` other than the defaults is an error, and so is any node from another domain. Initializer names such as `fc1.weight` are turned into valid, unique resource names (`fc1_weight`).

## Errors

Both importers never approximate. It raises `UnsupportedOpError`, with a message that names the problem:

| Cause | Message |
|---|---|
| An op not in the table above | `aten.sigmoid.default` |
| A dtype other than `float32` | `unsupported dtype: torch.float64` |
| A scalar where a tensor is expected, e.g. `x + 5` | `expected a tensor operand, got 5` |
| A returned value that is not a tensor | `non-tensor output: None` |
| An ONNX op not in the ONNX table | `onnx op Sigmoid` |
| A dynamic dimension in an ONNX model | `'x' has a dynamic dimension; static shapes only` |
| An ONNX model with an old opset | `opset 10 is older than 11` |

## Weights

Every parameter, buffer and constant of the model becomes a `forge.const` with its real values, in one of three forms:

| when | form | example |
|---|---|---|
| all elements are the same (a zero bias, say), any size | a splat | `dense<0.0>` |
| 16 elements or fewer | the values, written out | `dense<[[-0.375, -0.25, -0.125], [0.0, 0.125, 0.25]]>` |
| more than 16 elements | a named resource | `dense_resource<p_0_weight>` |

A resource keeps its bytes out of the function, in a trailer at the end of the text: a 4-byte alignment header, then the raw little-endian `f32` data in hex.

```mlir
%0 = forge.const dense_resource<p_0_weight> : tensor<4x5xf32>
...

{-#
  dialect_resources: {
    builtin: {
      p_0_weight: "0x040000000000a0bf000090bf...",
      p_2_weight: "0x04000000..."
    }
  }
#-}
```

This is MLIR's own format for large constants, so `forge-opt` reads it and prints it back unchanged. A 4096 x 4096 layer (64 MiB of weights, a 134 MB text) imports in about two seconds and `forge-opt` reads it in under one.

The weights stay in PyTorch's layout. A linear layer still emits `forge.transpose` on its weight; folding that away at compile time is a job for a compiler pass, not for the importer. `NaN`, infinity and empty tensors are rejected with `UnsupportedOpError`.

## Known limits

- **Weights are not transformed.** They keep PyTorch's layout (see [Weights](#weights)), and nothing yet folds the weight transposes at compile time.
- **Text only.** The `forge` dialect is defined in C++ (`include/Forge/ForgeOps.td`), and the output of every supported model parses with `build/bin/forge-opt`, which also checks shapes through the op verifiers. The tests keep a small structural checker for shapes as a second opinion.
- **Narrow scope:** `float32`, a single input, static shapes, no control flow, and only the operators in the table.
- **Dict and nested outputs are flattened** into a positional tuple, so key names are lost.
- **Inputs with more than two dimensions** are emitted as written. For `aten.linear` with a 3-D input the matmul line is well-formed, but whether `forge.matmul` means a batched matmul is undecided until the dialect is defined.

## Development

```bash
cd python
uv run pytest
uv run ruff check src tests
uv run mypy src
```

The code is in `src/forge_importer/importer.py`: a dispatch table maps each ATen op to a small `emit_*` function that appends IR lines and records the SSA name of its result. Adding an operator means adding one emitter and one table entry.

Tests live in `tests/test_importer.py`: exact-text goldens for the canonical models, a structural validity check for everything else, and failure-path tests for each error above.

`tests/test_numerics.py` checks numbers instead of text. `tests/forge_eval.py` is a small numpy interpreter for forge text; the tests import a model, run `build/bin/forge-opt` on the result (im2col, or the whole pipeline) and compare what the interpreter computes with what PyTorch computes. They are skipped until the compiler is built (`just build`), and `just check` builds first.

`tests/test_tiling_coverage.py` reads the loops that `--forge-apply-tiling` emits back out of the IR and checks that they cover the iteration space exactly, for random sizes and tiles.

`tests/test_bench.py` tests the benchmark: that only the kernel is timed, that time grows with the work (so the optimizer has not removed it), that LLVM's optimization level reaches the JIT, that a wrong or permuted result is an error, and that the FLOP counts are right.

`tests/test_verify.py` tests the harness (`forge_importer/verify.py`) itself, mostly by feeding it wrong results: a damaged weight, an offset output, NaN, a wrong shape.

`tests/test_lowering.py` goes one step further and runs the code. It lowers the result to linalg (`--convert-forge-to-linalg`), bufferizes it and lowers it to LLVM with LLVM's `mlir-opt`, runs it on the CPU with `mlir-runner` (`forge_importer/execute.py` does this), and compares the output with PyTorch's. It also runs the tiled code (`--forge-apply-tiling`) with tiles that leave partial last tiles, non-square tiles and a three-dimensional input, with and without `--forge-vectorize` (vector contractions, masks for the partial tiles). It needs those two tools from the LLVM install (`LLVM_PREFIX`, default `/opt/homebrew/opt/llvm`) and is skipped without them.
