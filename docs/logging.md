# Logging

One logging scheme for the whole project: the C++ tools, the Python drivers and the GPU and serving
scripts write the same line format, controlled by the same three environment variables. Run something
with logging on, read the file, and it tells you what each stage decided and, when something failed,
which stage and why.

```bash
FORGE_LOG=info FORGE_LOG_FILE=run.log just demo --model convnet
less run.log
```

## The line

```
2026-12-02T09:50:01.123Z INFO  run=3fa91c2e pid=4121 memory-plan: @main buffers=4 arena=1152 no_reuse=1536 lower_bound=1152 alignment=64
└──── UTC, ms ──────────┘ level  └ the run ┘ └ process ┘ └ stage ┘  message, then key=value pairs
```

- **run** is one id for everything one command started. Python makes it up when `FORGE_RUN_ID` is not
  set and exports it, so the `forge-opt` or `forge-npu-sim` it starts writes the same id. To follow
  one run through a file that many runs appended to: `grep run=3fa91c2e run.log`.
- **pid** tells the processes of one run apart (the driver, `forge-opt`, `forge-bench`, `kv_sim`).
- **stage** is the component: a pass (`fuse`, `tile`, `memory-plan`, `npu-plan-sram`), a tool
  (`forge-opt`), `exec` (Python starting a tool), `importer`, `verify`, `serving`, `gpu`, `kv-scheduler`.
- The message is a short sentence, then `key=value` pairs with no spaces inside a value, so it can be
  searched (`grep 'arena='`) and cut (`awk`). A traceback follows its record, indented four spaces.

## The variables

| variable | values | default |
|---|---|---|
| `FORGE_LOG` | `off`, `error`, `warn`, `info`, `debug`, `trace` | `warn` |
| `FORGE_LOG_FILE` | a path; lines are appended, so several runs can share one file | stderr |
| `FORGE_RUN_ID` | any word without spaces | made up |

At the default level a normal run writes nothing, and a failure still writes its `ERROR` line. A
misspelled `FORGE_LOG` is reported once on stderr and treated as `warn`.

What each level is for:

- `error`: something failed, and the line says what and why (numbers included).
- `warn`: something unexpected that did not stop the run.
- `info`: the story of a run. Every tool's start (with its arguments) and end; every compiler pass
  with the function it ran on, how long it took and the op count before and after (a fusion or a
  lowering shows as the count changing); every tile chosen; every memory plan; each driver's steps.
- `debug`: the reasons. Why a matmul was not fused, each buffer's offset and lifetime, each command
  line a driver ran, each scheduler admission.
- `trace`: reserved; nothing writes at it yet.

## Reading a log

| you want | do |
|---|---|
| the failure | `grep -n ' ERROR ' run.log`; the line names the stage, and the text of the tool's own message is in `stderr=` on the `exec` line |
| what one pass did | `grep 'pass: forge-fuse' run.log`, and at `debug`, `grep 'fuse:' run.log` for each rewrite |
| why a model got this tile or arena | `grep -E 'tile:|memory-plan:' run.log` |
| the commands a driver ran | `FORGE_LOG=debug`, then `grep 'exec: run' run.log` (paste one to rerun it by hand) |
| one run out of many | `grep run=<id> run.log` |
| the order across processes | lines of one file are already in write order; to merge files, `sort -s -k1,1` |

When a pass fails, MLIR's own diagnostic (with the source location) goes to stderr as before; the log
line says which pass, on which function, after how many seconds, and for the tile and SRAM passes it
repeats the numbers. When Python starts a tool that fails, the `exec` line has the exit code and the
last 1500 characters of its stderr, so a CI log or a file from a colleague's machine is enough to
begin with.

## Where it is, and how to add a line

| side | code | use |
|---|---|---|
| C++ (header only) | `standalone/log/forge_log.h` | `FORGE_LOG(Info, "tile") << "M=" << m << " tile=" << t;` |
| Python | `python/src/forge_importer/log.py` | `log.get("verify").info("%s ok=%s", name, ok)`; `log.run(cmd)` to start a tool; `log.start("forge-run", argv)` first in a `main` |
| `gpu/`, `serving/` | `gpu/bench/logsetup.py`, `serving/logsetup.py` | load `log.py` by path (standard library only), then the same calls |

`forge-opt` has a pass instrumentation (`tools/forge-opt/forge-opt.cpp`) that logs every pass of every
pipeline, so a new pass needs no code for the basic lines; add a line for what it *decided*.

Conventions: a component name in lower-case words joined by `-`; `key=value` for numbers; one line per
decision, not per element; errors carry the numbers that explain them (`peak=... sram=...`). The
stream operands of a line below the chosen level are not evaluated, so a `Debug` line in a loop costs
a comparison; still, do not log per element at `info`.

The header uses only the standard library and is included as `"log/forge_log.h"` (the root
`CMakeLists.txt` and the standalone projects put `standalone/` on the include path).

## What it does not do

- **vLLM's own logs.** The serving plugin logs through `vllm.forgeml`, which goes to vLLM's handler in
  vLLM's format. `serving/run_baseline.py` and `parity.py` write ours around it.
- **Rotation or size limits.** The file only grows; delete it between sessions.
- **Machine-readable output.** The line is text; `key=value` is the structure. JSON lines would be a
  second formatter in each language.
- **The tests' output.** Tests run at the default level and write nothing; `python/tests/test_log.py`,
  `test/Forge/logging.mlir` and `standalone/log/log_test.cpp` hold the format and the contract.
- **GPU scripts on a GPU.** `gpu/bench` and `serving` write their lines, and they are tested only by
  loading the module here; the CUDA run is not part of CI (`gpu/README.md`).
