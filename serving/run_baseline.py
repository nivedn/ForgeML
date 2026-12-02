"""T51: serve a model with vLLM and measure latency and throughput, for the M8 comparison.

    python serving/run_baseline.py                          # facebook/opt-1.3b, three concurrencies
    python serving/run_baseline.py --label forgeml          # T54: the same run with the ForgeML op
    python serving/run_baseline.py --model facebook/opt-125m --num-prompts 20 --concurrencies 1 4   # smoke

Starts `vllm serve`, waits until it answers, runs `vllm bench serve` (vLLM's own load generator:
random prompts of fixed length, so the baseline and the ForgeML run see the same requests) at each
concurrency, stops the server, and writes ../docs/data/serving-<label>-<model>.json. Needs only the
standard library: run it with the Python that has vLLM installed. OPT is the default because its MLP
is `fc1 -> ReLU -> fc2`, the op T52 replaces.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from logsetup import log  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KEEP = [  # the fields of vLLM's result that the comparison uses
    "completed", "request_throughput", "output_throughput", "total_token_throughput",
    "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
    "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms",
    "mean_itl_ms", "median_itl_ms", "p99_itl_ms",
    "mean_e2el_ms", "median_e2el_ms", "p99_e2el_ms", "duration",
]  # fmt: skip


def wait_ready(url: str, server: subprocess.Popen, timeout: float = 600) -> None:
    t0 = time.time()
    deadline = t0 + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            log.get("serving").error(
                "vllm serve exited with code %s before it was ready", server.returncode
            )
            sys.exit(
                f"vllm serve exited with code {server.returncode}: see the log above"
            )
        try:
            if urllib.request.urlopen(f"{url}/health", timeout=2).status == 200:
                log.get("serving").info("server ready after %.0f s", time.time() - t0)
                return
        except OSError:
            time.sleep(2)
    server.terminate()
    log.get("serving").error("server not ready after %.0f s; terminated it", timeout)
    sys.exit(f"vllm serve was not ready after {timeout:.0f} s")


def versions() -> dict:
    code = "import torch,vllm;print(torch.__version__,vllm.__version__,torch.cuda.get_device_name(0))"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    torch_v, vllm_v, gpu = out.stdout.strip().split(" ", 2)
    return {"torch": torch_v, "vllm": vllm_v, "gpu": gpu}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="run_baseline", description=__doc__.split("\n")[0])
    p.add_argument("--model", default="facebook/opt-1.3b")
    p.add_argument(
        "--label",
        help="names the output (default: baseline, or forgeml with --forgeml)",
    )
    p.add_argument(
        "--forgeml",
        action="store_true",
        help="run with the ForgeML fused fc1+ReLU op (T52)",
    )
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--input-len", type=int, default=128)
    p.add_argument("--output-len", type=int, default=128)
    p.add_argument("--num-prompts", type=int, default=200)
    p.add_argument("--concurrencies", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--max-model-len", type=int, default=1024)
    args = p.parse_args(argv)
    log.start("run_baseline", argv)
    args.label = args.label or ("forgeml" if args.forgeml else "baseline")
    env = dict(os.environ)
    if args.forgeml:
        # vLLM caches compiled graphs by config and model source, not by what a plugin patched in:
        # a shared cache could hand the ForgeML run the baseline's graph. A cache of its own.
        env["FORGEML_OP"] = "1"
        cache = Path.home() / ".cache" / "vllm-forgeml"
        shutil.rmtree(
            cache, ignore_errors=True
        )  # a graph compiled by an earlier, unpatched run
        env["VLLM_CACHE_ROOT"] = str(cache)

    url = f"http://127.0.0.1:{args.port}"
    out_dir = ROOT / "docs" / "data"
    out_dir.mkdir(exist_ok=True)
    server = subprocess.Popen(
        ["vllm", "serve", args.model, "--dtype", "float16", "--port", str(args.port),
         "--max-model-len", str(args.max_model_len), "--seed", "0",
         # the same prompts are sent at every concurrency: a prefix cache would serve the later runs
         "--no-enable-prefix-caching"],
        env=env,
    )  # fmt: skip
    log.get("serving").info(
        "started vllm serve pid=%d model=%s forgeml_op=%s", server.pid, args.model, args.forgeml
    )
    runs = []
    try:
        wait_ready(url, server)
        for conc in args.concurrencies:
            result = out_dir / f".{args.label}-c{conc}.json"
            log.get("serving").info("bench concurrency=%d prompts=%d", conc, args.num_prompts)
            subprocess.run(
                ["vllm", "bench", "serve", "--backend", "vllm", "--model", args.model,
                 "--port", str(args.port), "--dataset-name", "random", "--seed", "0",
                 "--random-input-len", str(args.input_len), "--random-output-len", str(args.output_len),
                 "--num-prompts", str(args.num_prompts), "--max-concurrency", str(conc),
                 "--save-result", "--result-dir", str(out_dir), "--result-filename", result.name],
                check=True,
            )  # fmt: skip
            full = json.loads(result.read_text())
            result.unlink()
            runs.append(
                {"concurrency": conc, **{k: full[k] for k in KEEP if k in full}}
            )
            log.get("serving").info(
                "concurrency=%d completed=%s output_tok_s=%.0f median_ttft_ms=%.1f median_tpot_ms=%.2f",
                conc, full.get("completed"), full["output_throughput"],
                full["median_ttft_ms"], full["median_tpot_ms"],
            )  # fmt: skip
    except subprocess.CalledProcessError as e:
        log.get("serving").error("%s failed with exit code %d", e.cmd[:3], e.returncode)
        raise
    finally:
        server.terminate()
        server.wait(timeout=60)
        log.get("serving").info("server stopped, exit code %s", server.returncode)

    data = {
        "label": args.label, "forgeml": args.forgeml, "model": args.model, "dtype": "float16",
        "input_len": args.input_len, "output_len": args.output_len, "num_prompts": args.num_prompts,
        **versions(), "runs": runs,
    }  # fmt: skip
    path = (
        out_dir
        / f"serving-{args.label}-{re.sub(r'[^a-z0-9]+', '-', args.model.lower())}.json"
    )
    path.write_text(json.dumps(data, indent=1) + "\n")
    for r in runs:
        print(
            f"c={r['concurrency']:>3}: {r['output_throughput']:.0f} out tok/s, "
            f"TTFT {r['median_ttft_ms']:.1f} ms, TPOT {r['median_tpot_ms']:.2f} ms"
        )
    print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
