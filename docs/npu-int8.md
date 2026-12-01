# INT8 against FP32 on the simulated NPU (T82)

**This machine is invented, and so is this data.** The NPU is the one of [npu-design.md](npu-design.md) (1 GHz, 3 MiB of SRAM, 32 bytes a cycle of DMA, a 32 x 32 array), with one more number I chose in [T81](npu-design.md): an int8 matmul takes two k steps a cycle, twice the multiply-adds of f32. The accuracy is measured on a classifier **trained here on a synthetic task** (ten Gaussian clusters in 784 dimensions), not on a real dataset, so it says how much int8 moves *this* model, not how int8 treats a real one. What can be trusted is narrower: the programs are written by the compiler, the simulator equals an independent numpy computation of the same int8 arithmetic **to the bit**, and the models are PyTorch's.

## What was run

Each model is compiled twice for the NPU with `--forge-npu-pipeline`: as f32, and quantized by `--forge-quantize` (per-channel int8 weights; activation scales from calibration on random inputs, the largest value over four batches and the input). Both run on the C++ simulator. For every int8 row the simulator's output is compared with `reference_mlp`, the numpy version of the same arithmetic (the benchmark stops if one bit differs), and the f32 output with PyTorch's. The accuracy numbers below are computed with that numpy reference, which the simulator was just shown to equal, on 4,000 test samples instead of the 64 a simulator run takes (`simulator_checked_samples` in `docs/data/npu-int8.json`).

## Cycles and DMA bytes

![f32 and int8](img/npu-int8.svg)

| model | cycles, f32 | cycles, int8 | speedup | DMA bytes, f32 | DMA bytes, int8 | int8 / f32 bytes | matrix unit, f32 | matrix unit, int8 | vector unit, f32 | vector unit, int8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist-mlp, batch 1 | 36,357 | 11,386 | 3.19x | 946,832 | 243,416 | 0.26 | 8,288 | 3,808 | 53 | 127 |
| mnist-mlp, batch 64 | 50,118 | 28,410 | 1.76x | 1,340,456 | 590,672 | 0.44 | 15,712 | 7,520 | 818 | 2,428 |
| ffn-512, batch 8 | 284,540 | 86,884 | 3.27x | 8,562,688 | 2,191,360 | 0.26 | 68,096 | 35,328 | 600 | 1,272 |
| ffn-512, batch 128 | 377,660 | 181,604 | 2.08x | 11,020,288 | 3,362,816 | 0.31 | 264,704 | 134,144 | 9,240 | 19,544 |
| ffn-1024, batch 256 | 2,300,324 | 1,244,504 | 1.85x | 47,206,400 | 16,031,744 | 0.34 | 2,105,344 | 1,064,960 | 36,936 | 78,128 |

- **The DMA bytes fall to 0.26 to 0.44 of f32's.** The weights are a quarter the size and the model's input is read once in f32 and written once in i8; the rest (scales, biases and the f32 output) is not smaller, which is why the ratio is above 0.25.
- **The speedup is 1.76x to 3.27x**, largest at batch 1 and 8, where the model streams its weights (3.19x and 3.27x), and smaller at the larger batches, where the activations and the matrix unit weigh more than the weights.
- **The vector unit is busier**, 2.1x to 3.0x: it dequantizes, adds the bias, applies the relu and requantizes where f32 only added and applied. It is 6.3% of the cycles for `ffn-1024` (78,128 of 1,244,504), and the engines overlap, so less than that is on the critical path.

**How much of the speedup is the rate I chose?** The same int8 programs on a matrix unit that is no faster for int8 than for f32 (`--int8-k=1`), against the rate of T81:

| model | speedup, bytes alone | speedup, with 2 k steps a cycle |
|---|---:|---:|
| mnist-mlp, batch 1 | 2.42x | 3.19x |
| mnist-mlp, batch 64 | 1.40x | 1.76x |
| ffn-512, batch 8 | 3.23x | 3.27x |
| ffn-512, batch 128 | 1.22x | 2.08x |
| ffn-1024, batch 256 | 1.01x | 1.85x |

The answer depends on what limits the model. `ffn-512` at batch 8 is bound by the bus: 3.23x from the bytes alone and 3.27x with the rate. `ffn-1024` at batch 256 is bound by the matrix unit: **1.01x from the bytes alone**, and its 1.85x is the factor of two I put into the machine and nothing else. A claim that int8 speeds up compute-bound work is a claim about the int8 hardware, which this simulator assumes.

## Accuracy

Against PyTorch's float output, on the benchmark's random inputs (the weights are the default random ones, so there are no labels):

| model | max error | mean error | output range | max error / range |
|---|---:|---:|---:|---:|
| mnist-mlp, batch 1 | 0.0019 | 0.00086 | 0.134 | 1.45% |
| mnist-mlp, batch 64 | 0.0054 | 0.00148 | 0.309 | 1.75% |
| ffn-512, batch 8 | 0.0147 | 0.00304 | 0.865 | 1.70% |
| ffn-512, batch 128 | 0.0175 | 0.00306 | 1.120 | 1.56% |
| ffn-1024, batch 256 | 0.0189 | 0.00334 | 1.099 | 1.72% |

The largest error is 1.45% to 1.75% of the largest output: about what per-channel int8 weights and per-tensor int8 activations leave, and it stays about the same from the 784-wide MLP to the 4,096-wide feed-forward block.

A classifier trained on the synthetic task (784 - 256 - 128 - 10, 4,000 training and 4,000 test samples, noise 8), float against int8 with the activation scales calibrated on the first *n* training samples:

| model | test accuracy | same prediction as float | largest logit error |
|---|---:|---:|---:|
| float (PyTorch) | 89.03% | | |
| int8, calibrated on 1 sample | 88.85% | 99.50% | 4.390 |
| int8, calibrated on 4 samples | 88.95% | 99.55% | 2.611 |
| int8, calibrated on 16 samples | 88.95% | 99.65% | 1.444 |
| int8, calibrated on 64 samples | 89.05% | 99.70% | 1.069 |
| int8, calibrated on 256 samples (headline) | 89.00% | 99.67% | 0.748 |
| int8, calibrated on 1024 samples | 89.00% | 99.60% | 0.333 |

- **Int8 costs 0.025 points of accuracy** at the headline calibration (89.00% against 89.03%), and every calibration size is within 0.18 points. 99.7% of the predictions are the float model's.
- **Calibration matters for the values and little for the answers.** With one calibration sample the largest logit is off by 4.39; with 1,024 it is off by 0.33. A scale taken from few samples clips the inputs it has not seen to 127, and an argmax survives clipping better than a value does (my reading; clipping was not isolated).

## What this does not show

- **A real model.** No trained network from a real dataset, no convolutions in int8 on the NPU (T81 left them out), no attention, no layer norm: only matmul, bias and relu. Post-training int8 is known to be harder on networks with outliers than on this toy; that is not measured here.
- **Calibration by the maximum.** One outlier in the calibration data sets the scale for the layer. Percentile or entropy calibration is not tried.
- **The rate.** See the table above: the compute-bound row is the assumption, not a result.
- **Time on the host.** None of this includes the host, and the f32 side of the comparison is the compiler's best program, not a hand-tuned one.
