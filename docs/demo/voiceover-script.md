# Voice-over script (T58)

Fourteen clips, one per screen. Read each aloud **in your own words if you like**: the numbers matter, the
wording does not. Save clip N as `docs/demo/voice/NN.m4a` (`01.m4a` ... `14.m4a`), then run
`uv run --with pillow --with playwright --with imageio-ffmpeg python docs/demo/make_video.py`. The picture
lasts as long as your clip, so you do not have to match any timing. Silence at the start and end of a clip is
trimmed. A missing clip is read by the synthetic voice, so you can do a few at a time.

Recording on a Mac: Voice Memos (one memo per clip, then drag out the `.m4a`), or QuickTime Player > File >
New Audio Recording. Quiet room, the same distance from the microphone each time, a normal pace. About
761 words in all, roughly 5 minutes.

## 01  (65 words, about 26 s)
**On screen:** the case study page, top: the title, four result cards, the yellow 'Read this first' box

> This is ForgeML, a small neural-network compiler I built on MLIR, with four experiments around it. I built it to learn how these systems work. Read the yellow box first: the CPU code runs at three to twenty-five percent of PyTorch's speed, the NPU is invented and simulated, the KV-cache work is a simulation, and the GPU kernel inside vLLM is not faster than stock.

## 02  (46 words, about 18 s)
**On screen:** the pipeline diagram

> A PyTorch model is imported into my own dialect, called forge. Four passes then fuse operations, tile the matmuls, and plan memory. From there the model goes three ways: to the CPU through upstream MLIR, to a simulated NPU, and to Triton source for a GPU.

## 03  (64 words, about 25 s)
**On screen:** terminal: `just demo`, stages 1 and 2 (import, then the passes)

> One command, just demo, runs the whole CPU pipeline on a small two-layer model, one stage at a time. Stage one imports the model: two matmuls, two adds and a relu. Stage two runs my passes. Fusion turns them into two linear ops, each with a tile size, and every intermediate value gets an offset in one shared arena of about twelve thousand bytes.

## 04  (29 words, about 11 s)
**On screen:** terminal: `just demo`, stages 3 and 4 (linalg, then the loops)

> Stage three lowers the forge ops to linalg. Stage four turns the tiles into scf for loops, one loop over the output columns and one over the reduction dimension.

## 05  (51 words, about 20 s)
**On screen:** terminal: `just demo`, stages 5 to 7 (vectors, LLVM, the run and MATCH)

> Stage five turns the operations of a tile into vector ops, and stage six lowers everything to the LLVM dialect. Stage seven runs it on the CPU and compares it with PyTorch. The first values are identical, the worst element uses point four percent of the tolerance, and it prints match.

## 06  (38 words, about 15 s)
**On screen:** terminal: `forge-opt ... --forge-pipeline | head -8`

> This is the IR after the passes, on a second two-layer model. Every value has an offset in one shared arena, and every linear op carries a tile size: eight by sixteen by sixteen for the first one.

## 07  (60 words, about 24 s)
**On screen:** the page: the memory-planning diagram (boxes packed into 12 KiB)

> Each intermediate value is alive from the op that makes it to its last reader. Values that are never alive together can share bytes. Here weight two reuses the space of weight one once weight one is dead, so the arena is twelve thousand two hundred and eighty-eight bytes, where separate buffers would take seventeen thousand four hundred and eight.

## 08  (49 words, about 19 s)
**On screen:** terminal: `just memory`, the table of four models

> I ran it on four models. With fusion, the arena is twenty-nine to sixty-eight percent smaller than giving every value its own space, and it equals the lower bound in every case. The catch, which I measured and wrote down: the CPU program does not use this plan yet.

## 09  (67 words, about 26 s)
**On screen:** terminal: `forge-opt ... | forge-triton -`, the generated kernel

> From the same tiled IR, a second tool, forge-triton, writes a Triton kernel. Masks appear only where a tile does not divide the problem, here eight rows and ten columns against tiles of sixteen. The bias and the relu come after the dot, and there is no K loop because K fits in one tile. It matches torch on an RTX 4090. I have not timed it.

## 10  (62 words, about 24 s)
**On screen:** the page: the RTX 4090 roofline chart

> I also wrote a fused linear-plus-relu Triton kernel by hand and measured it on an RTX 4090, against ceilings I measured on the card itself. At decode shapes it reaches ninety-five to ninety-nine percent of the card's bandwidth. But the fusion itself did not pay anywhere: it is only one point oh one to one point one two times a separate relu.

## 11  (66 words, about 26 s)
**On screen:** the page: the vLLM bar charts (throughput, time per token, time to first token)

> Then I put the kernel inside vLLM, replacing the first layer of OPT's MLP. It generates correct text, and decode speed is the same as stock vLLM. I expected that: decode is bound by reading the weights, and fusion does not change how many bytes are read. Time to first token was fifteen to twenty percent worse at thirty-two streams, and I do not know why.

## 12  (65 words, about 26 s)
**On screen:** the page: 'What went wrong, and what caught it'

> What I am proudest of is this list of mistakes the tests caught. A CPU benchmark that was measuring a memory leak. TF32 hiding inside a matmul. A split-K kernel I wrote on a wrong hypothesis, which a sweep showed never wins. A baseline flattered by vLLM's prefix cache. And two implementations of the KV scheduler that agreed with each other and were both wrong.

## 13  (77 words, about 30 s)
**On screen:** the page: the 'Honest scope' table

> And this is the honest scope. Everything is built and tested, with its limit written next to it: the CPU program does not use the memory plan, the KV cache is a simulation, the NPU is an invented machine, and the generated kernels are not timed. Not done: dynamic shapes, attention, softmax and normalization in the compiler, and Metal runs. Every claim here is a command you can run, and CI runs the tests on every push.

## 14  (22 words, about 8 s)
**On screen:** the end card: ForgeML, the repository address

> That is ForgeML. The code, the tests and the write-ups are at github.com/nivedn/ForgeML. Thanks for watching.
