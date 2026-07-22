# SPDX-License-Identifier: Apache-2.0
"""Phase-0 premise check for a static hot-expert pin: profile per-expert
selection counts on DeepSeek-V4-Pro under Sluice streaming (8xH100, EP=8).

Runs a ShareGPT-derived natural-language workload through the engine with
``SLUICE_EXPERT_COUNTS`` enabled (see offloader.py) so every rank appends
cumulative per-layer expert-selection snapshots. The prompt list is shuffled
with a fixed seed, so a time-split of the snapshot stream is a random A/B
prompt split — ``analyze_expert_counts.py`` uses that for hot-set
rank-stability. Routing statistics are what this run is FOR; synthetic
random-token prompts route unnaturally, hence real text.

Config mirrors the measured-good V4-Pro setup (results/v4pro_8xh100.md):
marlin backend, fp8 KV, eager, gpu_mem_util=0.45, SLUICE_SLOTS=16.
"""

import json
import os
import random
import time
import urllib.request

from vllm import LLM, SamplingParams

SHAREGPT_URL = (
    "https://huggingface.co/datasets/anon8231489123/"
    "ShareGPT_Vicuna_unfiltered/resolve/main/"
    "ShareGPT_V3_unfiltered_cleaned_split.json"
)

FALLBACK_PROMPTS = [
    "Explain the difference between a process and a thread in detail.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "What are the main causes of the French Revolution?",
    "def quicksort(arr):\n    # complete this implementation\n",
    "Summarize the plot of Hamlet in three paragraphs.",
    "How does a transformer neural network compute attention?",
    "Give me a recipe for a vegetarian lasagna with a bechamel sauce.",
    "Translate the following to German and explain the grammar: 'I would have gone.'",
    "What is the time complexity of Dijkstra's algorithm and why?",
    "Draft a polite email declining a job offer but keeping the door open.",
    "Explain quantum entanglement to a curious twelve-year-old.",
    "Compare and contrast REST and GraphQL APIs for a mobile backend.",
    "What were the economic consequences of the Marshall Plan?",
    "Write a haiku sequence about the four seasons, with commentary.",
    "How do I set up a Kubernetes CronJob that runs every 15 minutes?",
    "Describe the water cycle and how climate change affects it.",
]


def load_prompts(work_dir: str, n_prompts: int, seed: int) -> tuple[list[str], str]:
    """ShareGPT first human turns, cached on the PVC; fallback to a built-in
    list (flagged, so the report can note the weaker workload)."""
    cache = os.path.join(work_dir, "datasets", "sharegpt_v3.json")
    try:
        if not os.path.exists(cache):
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            print(f"PROFILE: downloading ShareGPT to {cache} ...", flush=True)
            urllib.request.urlretrieve(SHAREGPT_URL, cache + ".tmp")
            os.replace(cache + ".tmp", cache)
        with open(cache) as f:
            data = json.load(f)
        pool = []
        for conv in data:
            turns = conv.get("conversations") or []
            if turns and turns[0].get("from") == "human":
                text = (turns[0].get("value") or "").strip()
                # chars as a cheap pre-filter; exact token filter after load.
                if 128 <= len(text) <= 6000:
                    pool.append(text)
        random.Random(seed).shuffle(pool)
        if len(pool) >= n_prompts:
            return pool, "sharegpt"
        print(f"PROFILE: ShareGPT pool too small ({len(pool)})", flush=True)
    except Exception as e:  # noqa: BLE001 - fall back, don't die
        print(f"PROFILE: ShareGPT unavailable ({e!r}); using fallback prompts",
              flush=True)
    pool = [
        f"{p}\n\n(Variation {i}: answer thoroughly.)"
        for i in range(1 + n_prompts // len(FALLBACK_PROMPTS))
        for p in FALLBACK_PROMPTS
    ]
    random.Random(seed).shuffle(pool)
    return pool, "fallback"


def main() -> None:
    work = os.environ.get("PROFILE_WORK", "/work")
    out_dir = os.environ.get("PROFILE_OUT", "/work/results_pin0")
    n_prompts = int(os.environ.get("PROFILE_PROMPTS", "512"))
    seed = int(os.environ.get("PROFILE_SEED", "0"))
    max_tokens = int(os.environ.get("PROFILE_MAX_TOKENS", "128"))
    min_tokens = int(os.environ.get("PROFILE_MIN_TOKENS", "64"))
    max_len = int(os.environ.get("MAX_LEN", "2048"))
    os.makedirs(out_dir, exist_ok=True)

    assert os.environ.get("SLUICE_EXPERT_COUNTS"), (
        "SLUICE_EXPERT_COUNTS must be set or this run profiles nothing"
    )

    pool, source = load_prompts(work, n_prompts, seed)

    # Construct sampling params BEFORE the engine: a bad kwarg then costs
    # seconds, not a full 800-GiB model load. (No truncate_prompt_tokens —
    # not a SamplingParams field in this vLLM; the token filter below already
    # bounds prompt length.)
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        min_tokens=min_tokens,
    )

    tp = int(os.environ.get("TP", "8"))
    llm_kwargs = dict(
        model=os.environ.get("MODEL", "deepseek-ai/DeepSeek-V4-Pro"),
        tensor_parallel_size=tp,
        trust_remote_code=True,
        enforce_eager=True,
        max_model_len=max_len,
        max_num_batched_tokens=int(os.environ.get("MAX_BT", "2048")),
        max_num_seqs=int(os.environ.get("MAX_SEQS", "16")),
        gpu_memory_utilization=float(os.environ.get("GPU_MEM", "0.45")),
    )
    if tp > 1:
        llm_kwargs["enable_expert_parallel"] = True
    # Model-specific knobs, env-driven so the profiler is not V4-Pro-only.
    # moe_backend must honor expert_map (marlin for FP8/NVFP4, triton for
    # unquantized bf16); kv_cache_dtype default auto unless the model needs fp8.
    if os.environ.get("MOE_BACKEND"):
        llm_kwargs["moe_backend"] = os.environ["MOE_BACKEND"]
    if os.environ.get("KV_DTYPE"):
        llm_kwargs["kv_cache_dtype"] = os.environ["KV_DTYPE"]
    llm = LLM(**llm_kwargs)
    print("LOADED_OK", flush=True)

    # Exact token-length filter (prompt must leave room for the output).
    tok = llm.get_tokenizer()
    limit = max_len - max_tokens - 16
    prompts = []
    for text in pool:
        n = len(tok.encode(text))
        if 32 <= n <= min(1536, limit):
            prompts.append(text)
        if len(prompts) == n_prompts:
            break
    assert len(prompts) >= max(64, n_prompts // 4), (
        f"too few usable prompts after token filter: {len(prompts)}"
    )

    meta = {
        "model": "deepseek-ai/DeepSeek-V4-Pro",
        "source": source,
        "n_prompts": len(prompts),
        "seed": seed,
        "max_tokens": max_tokens,
        "min_tokens": min_tokens,
        "slots": os.environ.get("SLUICE_SLOTS"),
        "counts_every": os.environ.get("SLUICE_EXPERT_COUNTS_EVERY"),
        "start_ts": time.time(),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"PROFILE: {len(prompts)} prompts from {source}", flush=True)

    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp)
    dt = time.perf_counter() - t0

    gen_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
    in_tokens = sum(len(o.prompt_token_ids) for o in outs)
    meta.update(
        {
            "end_ts": time.time(),
            "wall_s": dt,
            "prompt_tokens": in_tokens,
            "gen_tokens": gen_tokens,
        }
    )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(
        f"PROFILE_DONE prompts={len(prompts)} prompt_tok={in_tokens} "
        f"gen_tok={gen_tokens} wall_s={dt:.0f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
