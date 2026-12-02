"""`forge-run MODEL`: imports a model, compiles it with forge-opt and runs it on the CPU.

forge-run model.onnx                       run on random input, print the output
forge-run model.py --input-shape 1,40      the first nn.Module class of the file
forge-run model.py --input-shape 1,40 --check     also compare with PyTorch's own result
forge-run model.onnx --emit linalg         print the IR instead of running it
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import onnx
import torch

from . import log
from .execute import LEVELS, ToolError, compile_and_run, lower, to_llvm
from .importer import UnsupportedOpError, import_module
from .onnx_importer import dims_of, import_onnx

RTOL = ATOL = 1e-4


class UsageError(Exception):
    """A bad argument or model file; the message is printed and the exit code is 1."""


def parse_shape(text: str) -> tuple[int, ...]:
    try:
        shape = tuple(int(d) for d in text.replace("x", ",").split(","))
    except ValueError:
        shape = ()
    if not shape or min(shape) < 1:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a shape like 1,40 or 1x3x8x8"
        )
    return shape


def load_torch_model(path: Path) -> torch.nn.Module:
    """An instance of the first nn.Module class defined in the file (no constructor arguments)."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise UsageError(f"cannot load {path} as Python")
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    for value in vars(module).values():
        if (
            isinstance(value, type)
            and issubclass(value, torch.nn.Module)
            and value.__module__ == module.__name__
        ):
            return value().eval()
    raise UsageError(f"{path} defines no nn.Module class")


def onnx_input_shape(path: Path) -> tuple[int, ...]:
    graph = onnx.load(path).graph
    weights = {i.name for i in graph.initializer}
    inputs = [i for i in graph.input if i.name not in weights]
    if len(inputs) != 1:
        raise UnsupportedOpError(f"expected one model input, found {len(inputs)}")
    return tuple(dims_of(inputs[0]))


def main(argv: list[str] | None = None) -> int:
    log.start("forge-run", argv)
    parser = argparse.ArgumentParser(
        prog="forge-run", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "model", type=Path, help="a .onnx file, or a .py file defining an nn.Module"
    )
    parser.add_argument(
        "--input-shape", type=parse_shape, help="e.g. 1,40 (needed for .py)"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the random input")
    parser.add_argument("--opt-level", choices=LEVELS, default="vectorize")
    parser.add_argument("--budget", type=int, help="tile working-set budget in bytes")
    parser.add_argument(
        "--acc-budget", type=int, help="tile accumulator budget in bytes"
    )
    parser.add_argument(
        "--emit", choices=("forge", "linalg", "llvm"), help="print IR, do not run"
    )
    parser.add_argument(
        "--check", action="store_true", help="compare with PyTorch (.py only)"
    )
    args = parser.parse_args(argv)

    try:
        return run(args)
    except (
        UsageError,
        UnsupportedOpError,
        ToolError,
        FileNotFoundError,
        onnx.checker.ValidationError,
    ) as e:
        print(f"forge-run: {e}", file=sys.stderr)
        return 1


def run(args: argparse.Namespace) -> int:
    path: Path = args.model
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    if path.suffix not in (".onnx", ".py"):
        raise UsageError(f"{path.name}: expected a .onnx or .py file")
    if args.check and path.suffix != ".py":
        raise UsageError("--check compares with PyTorch, so it needs a .py model")
    if args.check and args.emit:
        raise UsageError("--check runs the model; it cannot be combined with --emit")

    torch.manual_seed(args.seed)
    if path.suffix == ".onnx":
        shape = args.input_shape or onnx_input_shape(path)
        x = torch.randn(*shape)
        text = import_onnx(path)
        model = None
    else:
        if args.input_shape is None:
            raise UsageError("--input-shape is required for a .py model")
        x = torch.randn(*args.input_shape)
        model = load_torch_model(path)
        text = import_module(model, x)

    if args.emit == "forge":
        print(text, end="")
        return 0
    linalg = lower(text, args.opt_level, args.budget, args.acc_budget)
    if args.emit:
        print(linalg if args.emit == "linalg" else to_llvm(linalg), end="")
        return 0

    results = compile_and_run(
        text, x.numpy(), args.opt_level, args.budget, args.acc_budget
    )
    for i, result in enumerate(results):
        print(f"output {i}: shape {list(result.shape)}")
        print(np.array2string(result, threshold=20, edgeitems=3, precision=5))
    if args.check:
        assert model is not None
        with torch.no_grad():
            expected = model(x)
        expected = [expected] if isinstance(expected, torch.Tensor) else list(expected)
        for i, (got, want) in enumerate(zip(results, expected, strict=True)):
            if not np.allclose(got, want.numpy(), rtol=RTOL, atol=ATOL):
                error = np.abs(got - want.numpy()).max()
                print(
                    f"forge-run: output {i} differs from PyTorch (max error {error:.3g})",
                    file=sys.stderr,
                )
                return 1
        print(f"check: matches PyTorch (rtol={RTOL}, atol={ATOL})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
