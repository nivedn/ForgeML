"""A small interpreter for the text forge-opt prints for an npu program (T70), until T72's C++
simulator exists and replaces it.

`parse` reads the module; `execute` runs it on numpy arrays, in program order, in one 3 MiB byte
array so that the offsets of the SRAM plan are really used (a plan that put two live buffers on
the same bytes gives wrong numbers here), and times the same program on npu_reference.

It reads exactly the output of this compiler (one function, one op per line), not MLIR in general.
"""

import ast
import re
from dataclasses import dataclass, field

import numpy as np
from npu_reference import NpuConfig, eltwise, host, load, matmul, run, store, vpu

from forge_importer.quantize import quantize_np

SHAPE = r"memref<((?:\d+x)+)(f32|i8|i32)(?:, (\d+))?>"
DTYPES = {"f32": np.float32, "i8": np.int8, "i32": np.int32}


def _shape(text: str) -> tuple[int, ...]:
    m = re.search(SHAPE, text)
    assert m, text
    return tuple(int(d) for d in m.group(1).rstrip("x").split("x"))


@dataclass
class Program:
    args: list[tuple[str, tuple[int, ...]]] = field(default_factory=list)
    globals: dict[str, np.ndarray] = field(default_factory=dict)
    ops: list[tuple] = field(default_factory=list)


def _dtype(text: str):
    m = re.search(SHAPE, text)
    assert m, text
    return DTYPES[m.group(2)]


def _dense(text: str, shape: tuple[int, ...], dtype=np.float32) -> np.ndarray:
    body = re.search(r"dense<(.*)>\s*$", text).group(1)
    if body.startswith(
        '"0x'
    ):  # large constants are printed as the raw little-endian bytes
        return (
            np.frombuffer(
                bytes.fromhex(body[3:-1]), dtype=np.dtype(dtype).newbyteorder("<")
            )
            .reshape(shape)
            .copy()
        )
    return np.broadcast_to(np.array(ast.literal_eval(body), dtype=dtype), shape).copy()


def parse(text: str) -> Program:
    prog = Program()
    for raw in text.splitlines():
        line = raw.strip()
        if m := re.match(
            r'memref\.global "private" constant @(\w+) : (memref<[^>]*>) = (dense<.*>)$',
            line,
        ):
            prog.globals[m.group(1)] = _dense(
                m.group(3), _shape(m.group(2)), _dtype(m.group(2))
            )
        elif m := re.match(
            r"func\.func @\w+\((.*?)\)(?: attributes \{.*\})? \{$", line
        ):
            prog.args = [
                (a.split(":")[0].strip(), _shape(a))
                for a in re.findall(r"%\w+: memref<[^>]*>", m.group(1))
            ]
        elif m := re.match(r"(%\w+) = memref\.get_global @(\w+)", line):
            prog.ops.append(("global", m.group(1), m.group(2)))
        elif m := re.match(r"(%\w+) = memref\.alloc\(\) : (memref<[^>]*>)", line):
            prog.ops.append(
                ("dalloc", m.group(1), _shape(m.group(2)), _dtype(m.group(2)))
            )
        elif m := re.match(
            r"(%\w+) = npu\.sram\.alloc(?: \{offset = (\d+) : i64\})? : (memref<[^>]*>)",
            line,
        ):
            prog.ops.append(
                (
                    "alloc",
                    m.group(1),
                    _shape(m.group(3)),
                    int(m.group(2)) if m.group(2) else None,
                    _dtype(m.group(3)),
                )
            )
        elif m := re.match(
            r"npu\.host\.(im2col|to_nchw) (%\w+) to (%\w+) \{(.*)\} :", line
        ):
            attrs = {
                k: tuple(int(x) for x in v.split(","))
                for k, v in re.findall(r"(\w+) = array<i64: ([^>]*)>", m.group(4))
            }
            layout = re.search(r'layout = "(\w+)"', m.group(4))
            prog.ops.append(
                (
                    "host",
                    m.group(1),
                    m.group(2),
                    m.group(3),
                    attrs,
                    layout.group(1) if layout else "",
                )
            )
        elif m := re.match(
            r"npu\.dequantize (%\w+), (%\w+), (%\w+)(?: \{[^}]*\})? :", line
        ):
            prog.ops.append(("dequant", m.group(1), m.group(2), m.group(3)))
        elif m := re.match(
            r"npu\.quantize (%\w+) to (%\w+) \{[^}]*scale = ([-+.\deE]+) : f32[^}]*\} :",
            line,
        ):
            prog.ops.append(("quant", m.group(1), m.group(2), np.float32(m.group(3))))
        elif m := re.match(r"(%\w+) = arith\.constant (-?\d+) : index", line):
            prog.ops.append(("const", m.group(1), int(m.group(2))))
        elif m := re.match(
            r"npu\.dma\.load (%\w+)\[(%\w+), (%\w+)\] to (%\w+)(?: \{[^}]*\})? :", line
        ):
            prog.ops.append(("load", m.group(1), m.group(2), m.group(3), m.group(4)))
        elif m := re.match(
            r"npu\.matmul_tile (%\w+), (%\w+), (%\w+)(?: (\{[^}]*\}))? :", line
        ):
            prog.ops.append(
                (
                    "mm",
                    m.group(1),
                    m.group(2),
                    m.group(3),
                    "accumulate" in (m.group(4) or ""),
                )
            )
        elif m := re.match(
            r"npu\.eltwise (relu|bias_add) (%\w+)(?:, (%\w+))?(?: \{[^}]*\})? :", line
        ):
            prog.ops.append(("eltwise", m.group(1), m.group(2), m.group(3)))
        elif m := re.match(
            r"npu\.dma\.store (%\w+) to (%\w+)\[(%\w+), (%\w+)\](?: \{[^}]*\})? :", line
        ):
            prog.ops.append(("store", m.group(1), m.group(2), m.group(3), m.group(4)))
    return prog


def execute(prog: Program, inputs: list[np.ndarray], cfg: NpuConfig | None = None):
    """Runs the program. `inputs` fill the first arguments; the remaining ones are outputs.
    Returns (the output arrays, the Report of the reference for the same program)."""
    cfg = cfg or NpuConfig()
    sram = np.zeros(cfg.sram_bytes, dtype=np.uint8)
    value: dict[str, np.ndarray] = {}  # SSA name -> the array (a view for SRAM buffers)
    where: dict[str, int] = {}  # SSA name -> SRAM offset, or DDR base address
    is_sram: dict[str, bool] = {}
    consts: dict[str, int] = {}
    ddr_next = 0

    def new_ddr(name: str, arr: np.ndarray):
        nonlocal ddr_next
        value[name], where[name], is_sram[name] = arr, ddr_next, False
        ddr_next += arr.nbytes

    outputs = []
    for i, (name, shape) in enumerate(prog.args):
        if i < len(inputs):
            arr = np.ascontiguousarray(inputs[i], dtype=np.float32)
            assert arr.shape == shape, (name, arr.shape, shape)
        else:
            arr = np.zeros(shape, dtype=np.float32)
            outputs.append(arr)
        new_ddr(name, arr)

    ref = []
    loose = 0  # SRAM bytes handed to buffers without an offset, past the planned ones
    for op in prog.ops:
        kind = op[0]
        if kind == "global":
            new_ddr(op[1], prog.globals[op[2]].copy())
        elif kind == "dalloc":
            new_ddr(op[1], np.zeros(op[2], dtype=op[3]))
        elif kind == "const":
            consts[op[1]] = op[2]
        elif kind == "alloc":
            _, name, shape, off, dtype = op
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            if off is None:
                off, loose = loose, loose + -(-size // cfg.align) * cfg.align
            value[name] = sram[off : off + size].view(dtype).reshape(shape)
            where[name], is_sram[name] = off, True
        elif kind == "load":
            _, src, i, j, dst = op
            r, c = value[dst].shape
            es = value[dst].itemsize
            value[dst][...] = value[src][
                consts[i] : consts[i] + r, consts[j] : consts[j] + c
            ]
            stride = value[src].shape[1] * es
            ref.append(
                load(
                    cfg,
                    "load",
                    where[src] + consts[i] * stride + consts[j] * es,
                    where[dst],
                    r,
                    c * es,
                    stride,
                )
            )
        elif kind == "mm":
            _, a, b, c, acc = op
            int8 = value[a].dtype == np.int8
            prod = (
                value[a].astype(np.int32) @ value[b].astype(np.int32)
                if int8
                else value[a] @ value[b]
            )
            if acc:
                value[c][...] += prod
            else:
                value[c][...] = prod
            (m, k), n = value[a].shape, value[b].shape[1]
            ref.append(
                matmul(cfg, "mm", where[a], where[b], where[c], m, n, k, acc, int8)
            )
        elif kind == "dequant":
            _, src, scale, dst = op
            value[dst][...] = value[src].astype(np.float32) * value[scale].reshape(
                1, -1
            )
            ref.append(
                vpu(
                    cfg,
                    "dequant",
                    value[src].size,
                    (
                        ("sram", where[src], where[src] + value[src].nbytes),
                        ("sram", where[scale], where[scale] + value[scale].nbytes),
                    ),
                    (("sram", where[dst], where[dst] + value[dst].nbytes),),
                )
            )
        elif kind == "quant":
            _, src, dst, scale = op
            value[dst][...] = quantize_np(value[src], scale)
            ref.append(
                vpu(
                    cfg,
                    "quant",
                    value[src].size,
                    (("sram", where[src], where[src] + value[src].nbytes),),
                    (("sram", where[dst], where[dst] + value[dst].nbytes),),
                )
            )
        elif kind == "host":
            _, which, src, dst, attrs, layout = op
            c, h, w = attrs["image"]
            if which == "im2col":
                kh, kw = attrs["kernel"]
                sh, sw = attrs["strides"]
                ph, pw = attrs["padding"]
                img = (
                    value[src].reshape(c, h, w)
                    if layout == "nchw"
                    else value[src].reshape(h, w, c).transpose(2, 0, 1)
                )
                padded = np.pad(img, ((0, 0), (ph, ph), (pw, pw)))
                oh, ow = (h + 2 * ph - kh) // sh + 1, (w + 2 * pw - kw) // sw + 1
                cols = np.empty((oh * ow, c * kh * kw), dtype=np.float32)
                for y in range(oh):
                    for x in range(ow):
                        patch = padded[:, y * sh : y * sh + kh, x * sw : x * sw + kw]
                        cols[y * ow + x] = patch.reshape(-1)
                value[dst][...] = cols
            else:
                value[dst][...] = (
                    value[src].reshape(h, w, c).transpose(2, 0, 1).reshape(c * h, w)
                )
            ref.append(
                host(
                    which,
                    (where[src], where[src] + value[src].nbytes),
                    (where[dst], where[dst] + value[dst].nbytes),
                )
            )
        elif kind == "eltwise":
            _, which, buf, operand = op
            if which == "relu":
                np.maximum(value[buf], 0, out=value[buf])
                ref.append(eltwise(cfg, "relu", where[buf], value[buf].size))
            else:
                value[buf][...] += value[operand].reshape(1, -1)
                ref.append(
                    eltwise(
                        cfg,
                        "bias",
                        where[buf],
                        value[buf].size,
                        (where[operand], value[operand].nbytes),
                    )
                )
        else:
            _, src, dst, i, j = op
            r, c = value[src].shape
            es = value[src].itemsize
            value[dst][consts[i] : consts[i] + r, consts[j] : consts[j] + c] = value[
                src
            ]
            stride = value[dst].shape[1] * es
            ref.append(
                store(
                    cfg,
                    "store",
                    where[dst] + consts[i] * stride + consts[j] * es,
                    where[src],
                    r,
                    c * es,
                    stride,
                )
            )
    return outputs, run(cfg, ref)
