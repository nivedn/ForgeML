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
    outs = llm.generate(PROMPTS, SamplingParams(temperature=0, max_tokens=max_tokens))
    return {"model": model, "prompts": PROMPTS, "token_ids": [list(o.outputs[0].token_ids) for o in outs],
            "text": [o.outputs[0].text for o in outs]}  # fmt: skip


def compare(a: dict, b: dict) -> int:
    total = same = 0
    for pa, pb, prompt in zip(a["token_ids"], b["token_ids"], PROMPTS):
        n = min(len(pa), len(pb))
        first = next((i for i in range(n) if pa[i] != pb[i]), None)
        total += max(len(pa), len(pb))
        same += n if first is None else first
        print(
            f"{'same' if first is None and len(pa) == len(pb) else 'DIFF at token ' + str(first):>16}  {prompt!r}"
        )
    print(f"{same}/{total} tokens before the first difference of each prompt")
    return 0 if same == total else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="facebook/opt-1.3b")
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2)
    args = p.parse_args()
    if args.compare:
        return compare(*(json.load(open(f)) for f in args.compare))
    with open(args.out, "w") as f:
        json.dump(generate(args.model, args.max_tokens), f)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
