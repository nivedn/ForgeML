"""Runs lowered forge IR (linalg, tensor, arith) on the CPU and returns its results.

The text goes through `mlir-opt` (bufferize, lower to LLVM) and `mlir-runner` (JIT), both from the
LLVM install the project builds against. A small driver function is added that feeds the input in
as a constant and prints every result, which is read back from the runner's output. This is the
first piece of the execution path that T33 will turn into a proper tool.
"""

import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

LLVM = Path(os.environ.get("LLVM_PREFIX", "/opt/homebrew/opt/llvm"))
MLIR_OPT = LLVM / "bin" / "mlir-opt"
MLIR_RUNNER = LLVM / "bin" / "mlir-runner"
RUNNER_LIBS = ",".join(
    str(LLVM / "lib" / f"libmlir_{n}runner_utils.dylib") for n in ("", "c_")
)

AVAILABLE = MLIR_OPT.exists() and MLIR_RUNNER.exists()

LOWER_TO_LLVM = [
    "--one-shot-bufferize=bufferize-function-boundaries",
    # vector code: masks first (partial tiles), then the reductions, then the transfers
    "--lower-vector-mask",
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


def _float(value: float) -> str:
    return f"{value:.9e}"  # always has a decimal point, which MLIR requires


def _nested(array: np.ndarray) -> str:
    if array.ndim == 0:
        return _float(float(array))
    return "[" + ", ".join(_nested(a) for a in array) + "]"


def _driver(text: str, x: np.ndarray) -> tuple[str, str]:
    """The text with `@main` renamed, and a new `@main` that runs it on `x` and prints.
    `text` is a module as forge-opt prints it."""
    header = re.search(
        r"func\.func @main\(%arg0: (tensor<[^>]*>)\) -> (.*?)(?: attributes \{.*\})? \{\n",
        text,
    )
    assert header, "no @main function in the text"
    in_type, out = header.group(1), header.group(2)
    out_types = re.findall(r"tensor<[^>]*>", out)
    text = text.replace("func.func @main(", "func.func @forge_main(", 1)

    lines = [
        f"  %x = arith.constant dense<{_nested(x.astype(np.float32))}> : {in_type}"
    ]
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
            f"  call @printMemrefF32(%u{i}) : (memref<*xf32>) -> ()",
        ]
    driver = (
        "func.func private @printMemrefF32(memref<*xf32>)\n\n"
        "func.func @main() {\n" + "\n".join(lines) + "\n  return\n}\n"
    )
    return text, driver


def _parse(output: str) -> list[np.ndarray]:
    results = []
    for block in output.split("Unranked Memref")[1:]:
        sizes = [
            int(s)
            for s in re.search(r"sizes = \[(.*?)\]", block).group(1).split(",")
            if s.strip()
        ]
        numbers = re.findall(
            r"-?(?:inf|nan|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)", block.split("data =", 1)[1]
        )
        results.append(
            np.array([float(n) for n in numbers], dtype=np.float32).reshape(sizes)
        )
    return results


def _run(command: list) -> str:
    """Runs a tool and returns its output, or raises with the tool's own error message."""
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{Path(command[0]).name} failed:\n{done.stderr[:2000]}")
    return done.stdout


def execute(text: str, x: np.ndarray) -> list[np.ndarray]:
    """Runs the function `@main` of `text` (tensors, linalg/tensor/arith only) on `x`."""
    text, driver = _driver(text, x)
    with tempfile.TemporaryDirectory() as tmp:
        source, lowered = Path(tmp) / "in.mlir", Path(tmp) / "llvm.mlir"
        # The driver goes inside the module, next to the function it calls. Large constants are
        # in a resource trailer after the module, which stays where it is.
        module, trailer_start, trailer = text.partition("\n{-#")
        assert module.rstrip().endswith("}"), "expected a module"
        source.write_text(
            module.rstrip().removesuffix("}")
            + "\n"
            + driver
            + "}\n"
            + trailer_start
            + trailer
        )
        _run([MLIR_OPT, source, *LOWER_TO_LLVM, "-o", lowered])
        output = _run(
            [
                MLIR_RUNNER,
                lowered,
                "-e",
                "main",
                "--entry-point-result=void",
                f"--shared-libs={RUNNER_LIBS}",
            ]
        )
    return _parse(output)
