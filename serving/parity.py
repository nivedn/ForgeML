"""T52/T53: do the stock model and the ForgeML-patched one generate the same text?

    python serving/parity.py --out /tmp/stock.json
    FORGEML_OP=1 python serving/parity.py --out /tmp/forgeml.json
    python serving/parity.py --compare /tmp/stock.json /tmp/forgeml.json

Greedy decoding (temperature 0) of fixed prompts with vLLM's offline `LLM`. The fused kernel adds in
a different order than cuBLAS, so a logit can differ in its last bits and, now and then, flip a token
that was nearly tied; the comparison therefore reports how many tokens match, not just whether all do.
Run the two generations in separate processes (the patch is made at import time).
"""

import argparse
import json
import sys

from logsetup import log

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "In 1969, humans first",
    "The three laws of thermodynamics state that",
    "Once upon a time, in a small village by the sea,",
    "To make a good cup of coffee you need",
    "The main difference between a compiler and an interpreter is",
    "Q: What is 17 times 23? A:",
]


def generate(model: str, max_tokens: int) -> dict:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        dtype="float16",
        max_model_len=1024,
        seed=0,
        enable_prefix_caching=False,
    )
    outs = llm.generate(
        PROMPTS, SamplingParams(temperature=0, max_tokens=max_tokens, logprobs=2)
    )
    result = {
        "model": model,
        "prompts": PROMPTS,
        "token_ids": [],
        "text": [],
        "margin": [],
    }
    for o in outs:
        c = o.outputs[0]
        result["token_ids"].append(list(c.token_ids))
        result["text"].append(c.text)
        # per step: logprob of the chosen token minus the best other one in the top 2 (>= 0 for
        # greedy): how close the step was to a tie
        result["margin"].append(
            [
                lp[t].logprob
                - max((v.logprob for k, v in lp.items() if k != t), default=-1e9)
                for t, lp in zip(c.token_ids, c.logprobs)
            ]
        )
    return result


def compare(a: dict, b: dict) -> int:
    total = same = 0
    for i, (pa, pb, prompt) in enumerate(zip(a["token_ids"], b["token_ids"], PROMPTS)):
        n = min(len(pa), len(pb))
        first = next((i for i in range(n) if pa[i] != pb[i]), None)
        total += max(len(pa), len(pb))
        same += n if first is None else first
        verdict = (
            "same" if first is None and len(pa) == len(pb) else f"DIFF at token {first}"
        )
        if first is not None and "margin" in a:
            verdict += f" (stock margin {a['margin'][i][first]:.3f} nats)"
        print(f"{verdict:>40}  {prompt!r}")
    print(f"{same}/{total} tokens before the first difference of each prompt")
    log.get("parity").info("compared prompts=%d same_tokens=%d total_tokens=%d", len(PROMPTS), same, total)
    return 0 if same == total else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="facebook/opt-1.3b")
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2)
    args = p.parse_args()
    log.start("parity")
    if args.compare:
        return compare(*(json.load(open(f)) for f in args.compare))
    with open(args.out, "w") as f:
        json.dump(generate(args.model, args.max_tokens), f)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
