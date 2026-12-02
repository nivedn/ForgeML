# Demo video: storyboard (T58)

The video is `forgeml-demo.mp4`, built by `make_video.py` from this storyboard: `uv run --with pillow --with playwright --with imageio-ffmpeg python docs/demo/make_video.py` (macOS, Google Chrome, `just build` done). Every terminal screen is the real output of the command shown; every page screen is a screenshot of `docs/case-study.html`; captions are burned in. The voice is macOS `say` (Samantha) until you record your own: **[voiceover-script.md](voiceover-script.md)** has the 14 lines, what is on screen for each, and how to save the clips (`docs/demo/voice/01.m4a` ... `14.m4a`); the build then uses your clips, sized to your speech.

The table below is the original plan for a live screen recording, if you prefer that. Record it with QuickTime (File > New Screen Recording) or `brew install asciinema` and `asciinema rec`; read the narration or paraphrase it. Times in the table are for a live take (about four minutes); the built video is shorter.

Before recording: `just build`, `cd python && uv sync`, a terminal at the repository root with a large font, a dark theme, and `PS1='$ '`. Open `docs/case-study.html` in a browser (a local file is fine). Every command below takes under five seconds unless noted.

| # | time | on screen | say |
|---|---|---|---|
| 1 | 0:00 | the case study page, top | "ForgeML is a small neural-network compiler on MLIR, and four experiments around it. I built it to learn how these systems work. The yellow box is the honest version: the CPU code is 3 to 25% of PyTorch's speed, the NPU is invented, the KV cache is a simulation, and the GPU kernel inside vLLM is not faster." |
| 2 | 0:25 | the pipeline diagram | "A PyTorch model is imported into my own dialect. Passes fuse, tile and plan memory. From there it goes to the CPU through upstream MLIR, to a simulated NPU, and to Triton source for a GPU." |
| 3 | 0:50 | terminal: `just demo` | "One command runs the whole CPU pipeline on a small model, one stage at a time." Pause at stage 2 (fusion: two matmuls, two adds, a relu become two `forge.linear`), at stage 4 (`scf.for` loops), and at stage 7 (forge and PyTorch print the same numbers; MATCH). |
| 4 | 1:40 | `build/bin/forge-opt test/Forge/Inputs/two_layer.mlir --forge-pipeline 2>/dev/null \| head -8` | "This is the IR after the passes: every value has an offset in one shared arena, and every linear has a tile size." |
| 5 | 2:00 | the memory diagram on the page, then terminal: `just memory` | "Values that are never alive together share bytes. The arena is 29 to 68% smaller and equals the lower bound. The catch, which I measured and wrote down: the CPU program does not use the plan yet." |
| 6 | 2:30 | terminal: `build/bin/forge-opt test/Forge/Inputs/two_layer.mlir --forge-fuse --forge-tile \| build/bin/forge-triton - \| head -30` | "And from the same tiled IR, a generator writes a Triton kernel: masks only where a tile does not divide the problem, bias and ReLU after the K loop. It passes against torch on an RTX 4090. I have not timed it." |
| 7 | 3:00 | the roofline and the serving chart on the page | "The hand-written fused kernel reaches 95 to 99% of the card's bandwidth at decode shapes. Put inside vLLM it gives the same output and the same speed as stock. I expected that: decode is bound by reading weights, which fusion does not change." |
| 8 | 3:30 | the "What went wrong" list, then the scope table | "What I'm proudest of is the list of mistakes the tests caught: a benchmark that measured a leak, TF32 hiding in a matmul, a hypothesis, split-K, that was wrong. Every claim is a command you can run, and CI runs the tests on every push." |
| 9 | 3:55 | the README status table | "ForgeML. Thanks for watching." |

## Optional extras (each rewrites files under `docs/`; run `git checkout docs` afterwards)

- `just npubench` (about 15 s): the simulated NPU's roofline. `just kvbench` (about 10 s): paged against contiguous allocation.

## Notes

- Do not run the GPU or vLLM parts live: they need a rented GPU. The page shows their charts, which come from files in `docs/data`.
- If a command prints more than fits, pipe it through `head`, as above. `forge-opt --forge-pipeline` prints a remark on stderr, so the first command hides it with `2>/dev/null`.
