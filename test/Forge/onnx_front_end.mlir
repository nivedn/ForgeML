// IR from the ONNX front end (Inputs/onnx_*.mlir: real exports of examples/toy_mlp.py and
// examples/linear.py) goes through the whole pipeline like any other.

// RUN: forge-opt %S/Inputs/onnx_toy_mlp.mlir --forge-pipeline=alignment=1 --mlir-print-op-on-diagnostic=false 2>&1 | FileCheck %s --check-prefix=TOY
// RUN: forge-opt %S/Inputs/onnx_linear.mlir --forge-pipeline=alignment=1 --mlir-print-op-on-diagnostic=false 2>&1 | FileCheck %s --check-prefix=LINEAR

// Gemm and Relu: the same fused linear as from PyTorch, with the weight's transpose in front.
// TOY: arena 2304 bytes (no reuse 2304, lower bound 2304)
// TOY: forge.transpose {{.*}} {forge.offset = 0 : i64, forge.size = 1280 : i64}
// TOY: forge.linear %arg0, {{.*}} {forge.offset = 1280 : i64, forge.size = 1024 : i64, forge.tile = array<i64: 8, 32, 16>, forge.tile_bytes = array<i64: 5120, 1024>, relu}

// The exporter pre-transposes a bias-less weight, so there is no forge.transpose here. The
// PyTorch front end plans the same model with a 1280-byte transposed copy: 2304 bytes, not 1024.
// LINEAR: arena 1024 bytes (no reuse 1024, lower bound 1024)
// LINEAR-NOT: forge.transpose
// LINEAR: forge.matmul %arg0, {{.*}} {forge.offset = 0 : i64, forge.size = 1024 : i64, forge.tile = array<i64: 8, 32, 16>, forge.tile_bytes = array<i64: 5120, 1024>}
