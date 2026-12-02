# gpu/: Triton kernels (M7)

The kernels of ForgeML that run on a GPU, written in [Triton](https://github.com/triton-lang/triton)
(T45 to T49). They live in their own folder with their own Python environment, not in `python/`:
Triton and its Metal backend are heavy, and Metal's is an alpha.

| file | what |
|---|---|
| `kernels/basics.py` | T45: vector add, softmax, tiled matmul |
| `kernels/fused_linear.py` | T46: `relu(x @ w.T + b)` in one kernel, with autotune configs; `FusedLinear` for M8 |
| `bench/` | T49: eager PyTorch against the fused kernel, a measured roofline, tables and charts |
| `tests/` | against torch; `test_bench_model.py` needs no GPU; `test_codegen.py` checks the source `forge-triton` generates (T47, [docs/triton-codegen.md](../docs/triton-codegen.md)) and runs in Triton's CPU interpreter |

**Status:** run on an NVIDIA RTX 4090 (tests: 94 pass; benchmark: [docs/gpu-benchmark.md](../docs/gpu-benchmark.md)).
**Metal: blocked.** Not run on Metal. With Xcode 27.2 and its Metal Toolchain installed, triton-msl 0.3.0
refuses to compile: its toolchain fingerprint rejects the `metal` binary's load command `0x27`
(`LC_DYLD_ENVIRONMENT`), and, past that, an "ambiguous native rpath dependency provider"
(`CoreAIDelegatesXcode`). I did not weaken either check. Tried 2026-12-02 on macOS 26.7.3; an Xcode that
triton-msl 0.3.0 supports, or a newer triton-msl, would unblock it.

## Environment

On an Apple Silicon Mac (Metal through [triton-msl](https://github.com/bledden/triton-msl), a
third-party alpha) or on a machine with an NVIDIA GPU. The Mac recipe that was tried:

```bash
cd gpu
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python torch triton-msl numpy pytest
# there is no official macOS wheel of Triton: build the revision triton-msl documents (an hour:
# it downloads about 2 GB of LLVM, then compiles)
uv pip install --python .venv/bin/python \
  "triton @ git+https://github.com/triton-lang/triton.git@4da2e268dcccf090370e7bb7b59940e7567bf0ce"
```

On a CUDA machine, `pip install torch triton` is enough. On the Mac, Xcode with its Metal
Toolchain is needed (`xcodebuild -runFirstLaunch`, then `xcodebuild -downloadComponent MetalToolchain`):
without it Triton finds "0 active drivers". Even with it, see the Metal note under Status.

## Run

```bash
just gpu-test                       # the tests (those needing a GPU skip without one)
just gpu-bench --quick              # eager against fused on five shapes: a minute
just gpu-bench                      # the layers of a 7B-class model at five batch sizes
just gpu-bench --profile            # also a CUDA profile (CUDA only)
```

The benchmark writes `docs/data/gpu-<device>.json` and `docs/img/gpu-roofline-<device>.svg`, and
prints a markdown table. Its ceilings are measured on the device (a copy for bandwidth, the vendor
matmul for compute), not taken from a datasheet. Its byte counts are a model (`bench/model.py`), and
every claim in a write-up must say so.

## On a rented GPU (T44, T48, T49)

The runs of this milestone were done on rented RTX 4090s (RunPod, secure cloud, about $0.89 an hour),
and not with the scripts in `remote/`: those (`sync.sh`, `setup.sh`) were written first and **never
run**. What was done instead: create the pod from the provider's PyTorch image, `git clone` this
repository on it, run the tests and the benchmark over the provider's command channel, and copy the
results back as small checksummed JSON, verified before they were written to `docs/data`. Two lessons:
copy text through git or a checksum, never by pasting encoded data, and a stopped pod often cannot be
restarted (its host may have no free GPU), so make a new one. `remote/` may still work; it is untested.

Stop or delete the machine when the session ends: it bills while it exists. Keep the account on
prepaid credit, so the balance is the cap. Nothing in this repo holds a key or a password.
