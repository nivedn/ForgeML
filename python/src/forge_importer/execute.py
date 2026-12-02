"""Compiles forge-dialect text and runs it on the CPU.

The compiler is `forge-opt` (built from this repository). The last steps, bufferization and the
lowering to LLVM, are LLVM's own passes in `mlir-opt`, and the program is run with `mlir-runner`
(a JIT); both come from the LLVM install the project builds against.

    text = import_module(model, example_input)        # forge-dialect text
    (result,) = compile_and_run(text, x, level="vectorize")

How far the compiler goes is a `level`: LEVELS, from the plain lowering to the full pipeline.
"""

import os
import re
import tempfile
from pathlib import Path

import numpy as np

from . import log

# How much of the compiler runs before the code is lowered to LLVM.
LEVELS = ("lower", "pipeline", "tile", "vectorize")

LLVM = Path(os.environ.get("LLVM_PREFIX", "/opt/homebrew/opt/llvm"))
MLIR_OPT = LLVM / "bin" / "mlir-opt"
MLIR_RUNNER = LLVM / "bin" / "mlir-runner"
RUNNER_LIBS_C = str(LLVM / "lib" / "libmlir_c_runner_utils.dylib")
RUNNER_LIBS = ",".join(
    str(LLVM / "lib" / f"libmlir_{n}runner_utils.dylib") for n in ("", "c_")
)


class ToolError(RuntimeError):
    """A tool the compiler needs is missing, or it failed. The message says which and why."""


def find_tool(name: str, variable: str) -> Path | None:
    """`variable` from the environment, else build/bin/<name> above this file or the working
    directory, else the PATH."""
    if os.environ.get(variable):
        return Path(os.environ[variable])
    for start in (Path(__file__).resolve(), Path.cwd().resolve()):
        for parent in start.parents:
            candidate = parent / "build" / "bin" / name
            if candidate.exists():
                return candidate
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if directory and (Path(directory) / name).exists():
            return Path(directory) / name
    return None


FORGE_OPT = find_tool("forge-opt", "FORGE_OPT")
FORGE_BENCH = find_tool("forge-bench", "FORGE_BENCH")
FORGE_NPU_SIM = find_tool("forge-npu-sim", "FORGE_NPU_SIM")
AVAILABLE = bool(
    FORGE_OPT and FORGE_OPT.exists() and MLIR_OPT.exists() and MLIR_RUNNER.exists()
)


def check_tools() -> None:
    """Raises ToolError, naming what is missing and how to get it."""
    if FORGE_OPT is None or not FORGE_OPT.exists():
        raise ToolError(
            "forge-opt not found: run `just build`, or set FORGE_OPT to its path"
        )
    for tool in (MLIR_OPT, MLIR_RUNNER):
        if not tool.exists():
            raise ToolError(
                f"{tool.name} not found at {tool}: set LLVM_PREFIX to the LLVM install"
            )


def _run(command: list, stdin: str | None = None) -> str:
    """Runs a tool and returns its output, or raises with the tool's own error message."""
    done = log.run(command, stdin=stdin)
    if done.returncode != 0:
        raise ToolError(f"{Path(command[0]).name} failed:\n{done.stderr[:2000]}")
    return done.stdout


def forge_opt(text: str, *flags: str) -> str:
    """Runs forge-opt on `text` with `flags` and returns its output."""
    check_tools()
    return _run([FORGE_OPT, "-", *flags], stdin=text)


def pipeline_flags(
    budget: int | None = None, acc_budget: int | None = None, fuse: bool = True
) -> list[str]:
    """The forge-opt flags of the forge-level passes: `--forge-pipeline` (one flag), or, without
    fusion, the same passes one by one with `--forge-fuse` left out. The tile budgets go to the
    tile pass either way."""
    options = [
        f"{k}={v}" for k, v in (("budget", budget), ("acc-budget", acc_budget)) if v
    ]
    value = "=" + " ".join(options) if options else ""
    if fuse:
        return ["--forge-pipeline" + value]
    return ["--forge-im2col", "--forge-tile" + value, "--forge-memory-plan"]


def flags_for(
    level: str,
    budget: int | None = None,
    acc_budget: int | None = None,
    fuse: bool = True,
) -> list[str]:
    """The forge-opt flags of an optimization level.

    lower      the importer's output, lowered to linalg: no fusion, no tiles
    pipeline   fusion, tile choice and memory planning, then the lowering (no loops yet)
    tile       ... and the tiles as scf.for loops
    vectorize  ... and the ops of each tile as vector ops

    `fuse=False` leaves fusion out of the pipeline (the level `lower` has none anyway).
    """
    if level not in LEVELS:
        raise ValueError(
            f"unknown level {level!r}, expected one of {', '.join(LEVELS)}"
        )
    flags: list[str] = []
    if level != "lower":
        flags += pipeline_flags(budget, acc_budget, fuse)
    flags.append("--convert-forge-to-linalg")
    if level in ("tile", "vectorize"):
        flags.append("--forge-apply-tiling")
    if level == "vectorize":
        flags.append("--forge-vectorize")
    return flags


def lower(
    text: str,
    level: str = "vectorize",
    budget: int | None = None,
    acc_budget: int | None = None,
    fuse: bool = True,
) -> str:
    """forge-dialect text to linalg/tensor/arith/scf/vector text, as far as `level` goes."""
    return forge_opt(text, *flags_for(level, budget, acc_budget, fuse))


# Bufferize, then lower everything to the LLVM dialect. The order matters:
#  - masks (the partial tiles of vectorized code) go first, then the reductions, then the
#    transfers, or LLVM cannot take them;
#  - the buffers bufferization allocated are freed right after the masks are gone. Without
#    --buffer-deallocation-pipeline every call leaks all its intermediates. Tried elsewhere it
#    fails: before the masks are lowered its canonicalizer breaks the vector.mask regions
#    ("expects only one operation to mask"); after --convert-linalg-to-loops it reports "ops with
#    unknown memory side effects are not supported", and after --convert-scf-to-cf "only
#    structured control-flow loops are supported";
#    (--convert-bufferization-to-memref lowers the bufferization.clone it can leave behind);
#  - structured ops become loops after the vector ops are gone.
LOWER_TO_LLVM = [
    "--one-shot-bufferize=bufferize-function-boundaries",
    "--lower-vector-mask",
    "--buffer-deallocation-pipeline",
    "--convert-bufferization-to-memref",
    "--lower-vector-multi-reduction",
    "--convert-vector-to-scf=full-unroll=true",
    "--convert-vector-to-llvm=vector-contract-lowering=outerproduct",
    "--convert-linalg-to-loops",
    "--convert-scf-to-cf",
    "--expand-strided-metadata",
    "--lower-affine",
    "--convert-arith-to-llvm",
    "--convert-ub-to-llvm",
    "--convert-cf-to-llvm",
    "--convert-func-to-llvm",
    "--finalize-memref-to-llvm",
    "--reconcile-unrealized-casts",
]


def to_llvm(text: str) -> str:
    """linalg-level text to the LLVM dialect."""
    check_tools()
    return _run([MLIR_OPT, "-", *LOWER_TO_LLVM], stdin=text)


def _add_resource(text: str, name: str, blob: str) -> str:
    """Adds a dense_resource entry to the text's resource trailer, creating the trailer if needed."""
    entry = f'      {name}: "{blob}"'
    if "dialect_resources" in text:
        head, marker, tail = text.partition("    builtin: {\n")
        return head + marker + entry + ",\n" + tail
    return (
        text.rstrip("\n")
        + f"\n\n{{-#\n  dialect_resources: {{\n    builtin: {{\n{entry}\n    }}\n  }}\n#-}}\n"
    )


def _driver(
    text: str, x: np.ndarray, entry: str = "main", sink: str = "printMemrefF32"
) -> str:
    """The module with `@main` renamed and a new function `@entry` that runs it on `x` and hands
    every result to `sink` (a function of one unranked memref: the printer, or forge-bench's). `text` is a module as forge-opt prints it. The input goes in as a resource, which
    stays fast for large inputs, and the driver sits inside the module next to the function."""
    header = re.search(
        r"func\.func @main\(%arg0: (tensor<[^>]*>)\) -> (.*?)(?: attributes \{.*\})? \{\n",
        text,
    )
    if not header:
        raise ToolError("the text has no `func.func @main(%arg0: tensor<...>)` to run")
    in_type, out = header.group(1), header.group(2)
    out_types = re.findall(r"tensor<[^>]*>", out)
    text = text.replace("func.func @main(", "func.func @forge_main(", 1)

    lines = [f"  %x = arith.constant dense_resource<forge_input> : {in_type}"]
    names = ", ".join(f"%r{i}" for i in range(len(out_types)))
    call = f"  {names} = func.call @forge_main(%x) : ({in_type}) -> "
    lines.append(
        call + (f"({', '.join(out_types)})" if len(out_types) > 1 else out_types[0])
    )
    for i, t in enumerate(out_types):
        memref = t.replace("tensor<", "memref<")
        lines += [
            f"  %m{i} = bufferization.to_buffer %r{i} : {t} to {memref}",
            f"  %u{i} = memref.cast %m{i} : {memref} to memref<*xf32>",
            f"  call @{sink}(%u{i}) : (memref<*xf32>) -> ()",
        ]
    driver = (
        f"func.func private @{sink}(memref<*xf32>)\n\n"
        f"func.func @{entry}() {{\n" + "\n".join(lines) + "\n  return\n}\n"
    )

    module, trailer_start, trailer = text.partition("\n{-#")
    if not module.rstrip().endswith("}"):
        raise ToolError("expected a module")
    blob = "0x04000000" + np.ascontiguousarray(x, dtype="<f4").tobytes().hex()
    return _add_resource(
        module.rstrip().removesuffix("}")
        + "\n"
        + driver
        + "}\n"
        + trailer_start
        + trailer,
        "forge_input",
        blob,
    )


def _parse(output: str) -> list[np.ndarray]:
    """The memrefs printed by printMemrefF32, as arrays."""
    results = []
    for block in output.split("Unranked Memref")[1:]:
        shape = re.search(r"sizes = \[(.*?)\]", block)
        if shape is None:
            raise ToolError(f"cannot read the program's output:\n{block[:500]}")
        sizes = [int(s) for s in shape.group(1).split(",") if s.strip()]
        numbers = re.findall(
            r"-?(?:inf|nan|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)", block.split("data =", 1)[1]
        )
        results.append(
            np.array([float(n) for n in numbers], dtype=np.float32).reshape(sizes)
        )
    return results


def execute(text: str, x: np.ndarray) -> list[np.ndarray]:
    """Runs `@main` of `text` (linalg-level: tensors, linalg, arith, scf, vector) on `x`."""
    check_tools()
    with tempfile.TemporaryDirectory() as tmp:
        lowered = Path(tmp) / "llvm.mlir"
        _run([MLIR_OPT, "-", *LOWER_TO_LLVM, "-o", lowered], stdin=_driver(text, x))
        output = _run(
            [MLIR_RUNNER, lowered, "-e", "main", "--entry-point-result=void"]
            + [f"--shared-libs={RUNNER_LIBS}"]
        )
    return _parse(output)


def compile_and_run(
    text: str,
    x: np.ndarray,
    level: str = "vectorize",
    budget: int | None = None,
    acc_budget: int | None = None,
) -> list[np.ndarray]:
    """forge-dialect text from an importer to the results of running it on `x`."""
    log.get("execute").info(
        "compile_and_run level=%s budget=%s acc_budget=%s input=%s",
        level,
        budget,
        acc_budget,
        x.shape,
    )
    return execute(lower(text, level, budget, acc_budget), x)
