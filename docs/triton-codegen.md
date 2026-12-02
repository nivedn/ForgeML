# Triton source from tiled forge IR (T47)

`forge-triton` reads forge IR that has been fused and tiled and prints a Python module of [Triton](https://github.com/triton-lang/triton) kernels. It is the step the tiling pass was written for: `--forge-tile` picks `[Tm, Tn, Tk]` for each `forge.linear` and `forge.matmul`; this tool turns the choice into a kernel.

```bash
build/bin/forge-opt model.mlir --forge-fuse --forge-tile | build/bin/forge-triton - > model_gen.py
```

Source: [`tools/forge-triton/forge-triton.cpp`](../tools/forge-triton/forge-triton.cpp). The kernels of [`gpu/`](../gpu/README.md) were written by hand; these are generated, and the two are separate (the generated ones do not reuse the hand-written, autotuned `fused_linear`).

## What comes out

For each function of the module, a Python function of the same name that runs its ops in order, and for each tiled `forge.linear` or `forge.matmul` a `@triton.jit` kernel and a launcher. The other ops become torch calls (`transpose`, `add`, `relu`, `reshape`). A `forge.const` becomes a parameter after the function's own arguments, in order, so the weights are the caller's and the module does not hold them. For the two-layer example of the tests:

```python
@triton.jit
def forge_linear_0(x_ptr, w_ptr, b_ptr, y_ptr, sxm, sxk, swk, swn, sb):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * 16 + tl.arange(0, 16)
    ...
    acc = tl.dot(a, b, acc, input_precision="ieee")
    bias = tl.load(b_ptr + rn * sb)
    acc = acc + bias[None, :].to(tl.float32)
    acc = tl.maximum(acc, 0.0)
    tl.store(y_ptr + rm[:, None] * 16 + rn[None, :], acc.to(tl.float32), mask=(rm < 8)[:, None])

def main(arg0, c0, c1, c2, c3):
    v0 = torch.transpose(c0, 0, 1)
    v1 = forge_linear_0_run(arg0, v0, c1)
    ...
```

## What is decided when the source is written

Each kernel is specialised to its static shapes and tile, so these choices are made by the generator and not left to the kernel at run time:

| decision | rule |
|---|---|
| block sizes | the pass's tile; a side below 16 is raised to 16 (see limits) |
| grid | `ceil(M / BM) x ceil(N / BN)`, written as numbers |
| masks | only on an axis the block does not divide: the ragged edge of design decision D4. A tile that divides everything gets no masks at all |
| K loop | a `for` only if there is more than one step |
| bias and relu | after the K loop: relu of a partial sum would be wrong (D5) |
| precision | f32 passes `input_precision="ieee"` to `tl.dot`; Triton's default is TF32 on Ampere and newer, which is what made the hand-written matmul 0.016 off torch in M7. f16 and bf16 take the default. The accumulator is f32 |
| layout | operands are read through their strides, so a transposed weight is not copied; a rank > 2 input folds its leading dimensions into M |

## How it is checked

- **Text** ([`test/Forge/triton_codegen.mlir`](../test/Forge/triton_codegen.mlir), lit): which masks, whether there is a K loop, where bias and relu sit, the grid, the unfused (bias-less) form, and the errors: an op with no tile says to run `--forge-tile`, conv2d is not supported, and nothing is printed on error.
- **Numbers** ([`gpu/tests/test_codegen.py`](../gpu/tests/test_codegen.py)): the generated module runs against torch on seven shapes: the whole problem in one tile, ragged edges with two and four K steps, one row, f16, a rank-3 input, and the unfused matmul. Without a GPU it runs in Triton's interpreter on the CPU; on CUDA, for real. The importer's own `examples/toy_mlp.py` also goes through the whole chain (importer, `--forge-fuse --forge-tile`, `forge-triton`) and matches the `nn.Module` to 2.4e-7 (checked once by hand, not a test).
- **On a GPU (2026-12-02):** the nine generated modules (the seven shapes, a linear without relu and the unfused matmul) were committed as [`gpu/tests/generated/`](../gpu/tests/generated) and run by `test_fixture_on_gpu` on a rented RTX 4090 with torch 2.8 and Triton 3.4, the stack of the M7 numbers: all nine pass against torch (f32 to 1e-4, f16 to 2e-2). A test fails if a committed module differs from what `forge-triton` emits now (`python -m tests.test_codegen` rewrites them). The tool itself was not built on the GPU machine, which has no MLIR; it only ran the committed output.
- **Compiles for an NVIDIA GPU**: the same cases are lowered to PTX for sm_89 by Triton's NVIDIA compiler (no GPU needed; ptxas, a Linux binary, is skipped). The interpreter does not check types, `tl.dot` shapes or layouts; the compiler does.
- **Mutation check:** I broke the generator four ways (no K mask, no M mask, relu before the bias, one K step too few) and each was caught by the numbers. A fifth, not raising a tile side to 16, is caught by the text test only: the PTX compile accepts a smaller block in this Triton.

## What it does not show

1. **Correct on a GPU, only at small sizes.** The nine cases are small (at most 100 x 70 x 50 and 64 x 80 x 96), chosen to cover ragged edges and K steps, not to be realistic layers. Nothing has been run at a size where shared memory, register pressure or the number of K steps could matter, and nothing was timed.
2. **No speed claim, and no timing.** The generated kernels have a fixed tile and one pipeline stage setting (Triton's default), no autotune, no split-K. The M7 result was that the tile and the stage count decide the speed at decode shapes, and the tiling pass's tile is a heuristic from shared-memory arithmetic, not tuned. Expect the hand-written `fused_linear` to be faster; how much is unmeasured.
3. **A side below 16 is raised to 16.** The Triton used locally (3.7) compiles a smaller block for `tl.dot`; the documentation of older releases says 16 is the minimum. The GPU run was on 3.4 with the raised block, so whether 3.4 would take the smaller one is untested. The raised block does wasted work on masked rows (an `M = 1` row costs a 16-row tile).
4. **Only `forge.linear` and `forge.matmul`**, static shapes, f32, f16 and bf16. `forge.conv2d` (and the im2col and int8 ops) are an error; there is no elementwise kernel, so `add` and `relu` that were not fused are torch calls.
5. **Row-major output, any input strides.** The output is always a fresh contiguous tensor; the bias is read with its stride.
6. **Nothing is read back from the IR beyond the tile.** The pass's staged-bytes number (`forge.tile_bytes`) is not used; the kernel does not check it against the real shared-memory use.
