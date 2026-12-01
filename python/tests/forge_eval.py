"""A small numpy interpreter for forge-dialect text.

It lets tests check numbers, not just text: import a model, run a pass over it, evaluate the
result here, and compare with PyTorch. The semantics of every op follow the descriptions in
include/Forge/ForgeOps.td and are written independently of the passes under test.
"""

import ast
import re

import numpy as np


def _dims(tensor_type: str) -> list[int]:
    return [int(d) for d in re.findall(r"(\d+)x", tensor_type)]


def _pair(attr_text: str, key: str) -> tuple[int, int]:
    """The two numbers of `key = array<i64: a, b>` in an attribute dictionary."""
    match = re.search(rf"{key} = array<i64: (-?\d+), (-?\d+)>", attr_text)
    assert match, f"no {key} attribute in {{{attr_text}}}"
    return int(match.group(1)), int(match.group(2))


def _conv2d(x, w, bias, strides, padding):
    (sh, sw), (ph, pw) = strides, padding
    n, _, h, wd = x.shape
    o, _, kh, kw = w.shape
    oh, ow = (h + 2 * ph - kh) // sh + 1, (wd + 2 * pw - kw) // sw + 1
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    y = np.zeros((n, o, oh, ow), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            window = xp[:, :, i : i + oh * sh : sh, j : j + ow * sw : sw]
            y += np.einsum("nchw,oc->nohw", window, w[:, :, i, j])
    if bias is not None:
        y += bias.reshape(1, o, 1, 1)
    return y.astype(np.float32)


def _im2col(x, kernel, strides, padding):
    (kh, kw), (sh, sw), (ph, pw) = kernel, strides, padding
    n, c, h, wd = x.shape
    oh, ow = (h + 2 * ph - kh) // sh + 1, (wd + 2 * pw - kw) // sw + 1
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    rows = np.zeros((n * oh * ow, c * kh * kw), dtype=x.dtype)
    for b in range(n):
        for i in range(oh):
            for j in range(ow):
                rows[(b * oh + i) * ow + j] = xp[
                    b, :, i * sh : i * sh + kh, j * sw : j * sw + kw
                ].reshape(-1)
    return rows


def evaluate(
    text: str, x: np.ndarray, arena: bytearray | None = None
) -> list[np.ndarray]:
    """Runs the function in `text` on the input `x` and returns its results.

    With an `arena`, every result that has a memory-plan placement (`forge.offset`, `forge.size`)
    is written into the arena at that offset and later reads see the arena, not a private copy. A
    plan that lets two live values share bytes then corrupts one of them, and the numbers come
    out wrong. Filling the arena with NaNs first also catches a read of bytes never written."""
    body, _, trailer = text.partition("\n{-#")
    resources = {
        name: bytes.fromhex(blob[2:])[4:]  # skip the 4-byte alignment header
        for name, blob in re.findall(r'(\w+): "(0x[0-9a-fA-F]+)"', trailer)
    }
    values: dict[str, np.ndarray] = {"%arg0": x.astype(np.float32)}

    for raw in body.splitlines():
        line = raw.strip()
        if line.startswith("return "):
            names = line.removeprefix("return ").split(" : ")[0].split(", ")
            return [np.array(values[n]) for n in names]
        m = re.fullmatch(r"(%\w+) = forge\.(\w+) (.*)", line)
        if not m:
            continue
        name, op, rest = m.groups()
        attrs = re.search(r"\{(.*)\}", rest)
        attr_text = attrs.group(1) if attrs else ""
        rest = re.sub(r"\s*\{.*\}", "", rest)
        operands_text, _, signature = rest.rpartition(" : ")
        result_dims = _dims(signature.split("->")[-1])

        if op == "const":
            if operands_text.startswith("dense_resource<"):
                key = re.fullmatch(r"dense_resource<(\w+)>", operands_text).group(1)
                values[name] = np.frombuffer(resources[key], dtype="<f4").reshape(
                    result_dims
                )
            else:
                data = operands_text.removeprefix("dense<").removesuffix(">")
                array = np.array(ast.literal_eval(data), dtype=np.float32)
                values[name] = np.broadcast_to(array, result_dims).copy()
            continue

        args = [values[v] for v in operands_text.split(", ")]
        if op == "transpose":
            result = args[0].T
        elif op == "matmul":
            result = args[0] @ args[1]
        elif op == "add":
            result = args[0] + args[1]
        elif op == "relu":
            result = np.maximum(args[0], 0)
        elif op == "reshape":
            result = args[0].reshape(result_dims)
        elif op == "linear":
            result = args[0] @ args[1] + args[2]
            if re.search(r"\brelu\b", attr_text):
                result = np.maximum(result, 0)
        elif op == "conv2d":
            bias = args[2] if len(args) > 2 else None
            result = _conv2d(
                args[0],
                args[1],
                bias,
                _pair(attr_text, "strides"),
                _pair(attr_text, "padding"),
            )
        elif op == "im2col":
            result = _im2col(
                args[0],
                _pair(attr_text, "kernel"),
                _pair(attr_text, "strides"),
                _pair(attr_text, "padding"),
            )
        else:
            raise NotImplementedError(f"forge.{op}")
        assert list(result.shape) == result_dims, f"{line}: computed {result.shape}"
        result = np.asarray(result, dtype=np.float32)
        placed = re.search(
            r"forge\.offset = (\d+) : i64, forge\.size = (\d+)", attr_text
        )
        if arena is not None and placed:
            offset, size = int(placed.group(1)), int(placed.group(2))
            assert result.nbytes <= size and offset + size <= len(arena), line
            view = np.frombuffer(
                arena, dtype=np.float32, count=result.size, offset=offset
            ).reshape(result.shape)
            view[...] = result
            result = view
        values[name] = result
    raise AssertionError("function has no return")
