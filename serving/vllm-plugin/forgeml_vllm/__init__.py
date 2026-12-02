"""T52: run OPT's `fc1 -> ReLU` in vLLM as ForgeML's fused Triton kernel (`gpu/kernels/fused_linear.py`).

Install it next to vLLM (`pip install -e serving/vllm-plugin`; the folder is not named like the package, or running a script of
`serving/` would import the folder, as a namespace package, instead of the package) and it does nothing until
`FORGEML_OP=1` is in the environment: the baseline and the ForgeML run use the same install.

How it works, and what it depends on (vLLM 0.34.0):
- `register()` is the `vllm.general_plugins` entry point. It replaces `OPTDecoderLayer.forward` by a
  copy whose `fc1 + activation_fn` is one call of `torch.ops.forgeml.fused_linear_relu`. Layers it
  cannot serve (not ReLU, quantized, no bias) keep the original forward.
- The op is a `torch.library` custom op with a fake implementation, so `torch.compile` (which vLLM
  runs the decoder under) treats it as one opaque node, and it can be captured in a CUDA graph.
- The kernel is loaded by file path, not `import kernels`: that name belongs to other packages.
- The autotuner must never run inside a CUDA-graph capture or a serving step (it would stall the
  server for seconds). On the first call for a layer shape the op therefore tunes every power-of-two
  batch size up to `WARM_UP_TO` tokens; vLLM's first call is its memory-profiling run, before any
  request and before capture.
"""

import importlib.util
import logging
import os
import sys
from pathlib import Path

import torch

logger = logging.getLogger(
    "vllm.forgeml"
)  # under "vllm", the only logger tree vLLM sets up

KERNEL = Path(
    os.environ.get("FORGEML_KERNEL")
    or Path(__file__).resolve().parents[3] / "gpu" / "kernels" / "fused_linear.py"
)
WARM_UP_TO = 8192  # tokens: vLLM's default max_num_batched_tokens for a model this size is at most this

_kernel = None
_warmed: set[tuple] = set()


def kernel():
    """The module of gpu/kernels/fused_linear.py, loaded once, by path."""
    global _kernel
    if _kernel is None:
        spec = importlib.util.spec_from_file_location("forgeml_fused_linear", KERNEL)
        _kernel = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = (
            _kernel  # triton's JIT looks the module up to read its source
        )
        spec.loader.exec_module(_kernel)
    return _kernel


def _warm_up(weight: torch.Tensor, bias: torch.Tensor | None) -> None:
    n, k = weight.shape
    key = (n, k, weight.dtype, weight.device)
    if key in _warmed:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "ForgeML fused linear: first call for this shape is inside a CUDA graph capture"
        )
    _warmed.add(key)
    m = 1
    while m <= WARM_UP_TO:
        kernel().fused_linear(
            torch.zeros(m, k, dtype=weight.dtype, device=weight.device),
            weight,
            bias,
            True,
        )
        m *= 2
    logger.info(
        "ForgeML fused fc1+ReLU: tuned %s x %s %s for 1..%d tokens",
        n,
        k,
        weight.dtype,
        WARM_UP_TO,
    )


@torch.library.custom_op("forgeml::fused_linear_relu", mutates_args=())
def fused_linear_relu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    _warm_up(weight, bias)
    return kernel().fused_linear(x, weight, bias, True)


@fused_linear_relu.register_fake
def _(x, weight, bias):
    return x.new_empty(*x.shape[:-1], weight.shape[0])


def _servable(layer) -> bool:
    fc1 = layer.fc1
    return (
        layer.config.activation_function == "relu"
        and fc1.bias is not None
        and type(fc1.quant_method).__name__ == "UnquantizedLinearMethod"
        and fc1.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )


def register() -> None:
    if os.environ.get("FORGEML_OP") != "1":
        return
    from vllm.model_executor.models import opt

    layer_cls = opt.OPTDecoderLayer
    if getattr(
        layer_cls, "_forgeml_patched", False
    ):  # a plugin can be loaded more than once
        return
    original = layer_cls.forward

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not _servable(self):
            return original(self, hidden_states)
        # the body of OPTDecoderLayer.forward (vLLM 0.34.0), with fc1 + activation_fn fused
        residual = hidden_states
        if self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(hidden_states=hidden_states)
        hidden_states = residual + hidden_states
        if not self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)
        residual = hidden_states
        if self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = torch.ops.forgeml.fused_linear_relu(
            hidden_states, self.fc1.weight, self.fc1.bias
        )
        hidden_states, _ = self.fc2(hidden_states)
        hidden_states = residual + hidden_states
        if not self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)
        return hidden_states

    layer_cls.forward = forward
    layer_cls._forgeml_patched = True
    logger.info(
        "ForgeML: OPTDecoderLayer.forward now uses the fused fc1+ReLU kernel (%s)",
        KERNEL,
    )
