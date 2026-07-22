# SPDX-License-Identifier: Apache-2.0
"""One arm of the decode-solely ladder (P/D decode-worker emulation).

Static-batch lockstep decode: exactly c tiny prompts prefill once (the
KV-create wave — the P/D handoff analogue, excluded from measurement), then
decode with ZERO arrivals: every measured step is pure decode, no mixed
steps, no scans in the window. Decode time is isolated by differencing
(prefill+1 vs prefill+NDEC), so the wave's cost cancels arithmetically; v1's
prefix caching additionally makes the measured runs' prefill a cache hit.

Prints LADDER_MARK lines around each timed window so the job summarizer can
delta the cumulative per-rank DIAG counters into per-window streamed bytes
(set SLUICE_STATS_EVERY low, e.g. 500, for ~8-step boundary granularity).

Env knobs:
    ARM_TAG        (required) arm name stamped on every CSV row / mark line
    OUT_CSV        results CSV, appended (default /work/results_d0/ladder.csv)
    CONCURRENCIES  comma list of lockstep batch sizes (default 1,2,4,8,16,32)
    NDEC           decode length of the timed window (default 512)
    PROMPT_TOK     prompt length in tokens (default 24)
    EVAL_SEED      prompt-pool sampling seed (default 2)
    PROFILE_WORK   prompt-pool root for load_prompts (default /work)
    MODEL / TP / GPU_MEM / MAX_LEN / MAX_BT / MAX_SEQS
                   engine sizing (defaults: DeepSeek-V4-Pro / 4 / 0.35 /
                   1024 / 2048 / 32)
    KV_DTYPE / MOE_BACKEND
                   optional engine overrides (unset = vLLM defaults)
    EAGER          0 lifts enforce_eager for the SLUICE_GRAPH=1 M1 run
                   (every layer must be static_full)
    PIECEWISE      1 = piecewise CUDA graphs (attention/norms captured, the
                   Sluice hook eager in a dynamo graph break); forces
                   EAGER=0 and needs SLUICE_PIECEWISE=1 on the offloader
    INDUCTOR_PARTITION
                   1 = partition at inductor level instead of fx (cheaper
                   piece transitions; the benched router-split config)
    FULLPW         1 = cudagraph_mode FULL_AND_PIECEWISE instead of
                   PIECEWISE (pair with SLUICE_OPTIMISTIC_FULL=1; needs
                   PIECEWISE=1 for the compilation config to apply)
    SLUICE_*       ambient offloader arm; unset SLUICE_SLOTS runs vanilla
                   resident vLLM (the hook-floor reference). With
                   SLUICE_PIN_FILE set, the run asserts the pin engaged.
"""

import glob
import json
import os
import time

from vllm import LLM, SamplingParams

from profile_expert_counts import load_prompts


def main() -> None:
    tag = os.environ["ARM_TAG"]
    out_csv = os.environ.get("OUT_CSV", "/work/results_d0/ladder.csv")
    concs = [
        int(x)
        for x in os.environ.get("CONCURRENCIES", "1,2,4,8,16,32").split(",")
    ]
    ndec = int(os.environ.get("NDEC", "512"))
    prompt_tok = int(os.environ.get("PROMPT_TOK", "24"))
    seed = int(os.environ.get("EVAL_SEED", "2"))

    pool, _source = load_prompts(
        os.environ.get("PROFILE_WORK", "/work"), max(concs) * 3, seed
    )

    pin_file = os.environ.get("SLUICE_PIN_FILE")
    if pin_file:
        for m in glob.glob(pin_file + ".applied.rank*.json"):
            os.remove(m)

    # EAGER=0 lifts enforce_eager so vLLM captures CUDA graphs (M1 graph run;
    # SLUICE_GRAPH=1 must also be set, and every layer must be static_full).
    eager = os.environ.get("EAGER", "1") != "0"
    # PIECEWISE=1: offloaded decode with piecewise CUDA graphs — attention/norms
    # captured, the Sluice hook runs eager in a dynamo graph break. Needs
    # SLUICE_PIECEWISE=1 on the offloader side.
    piecewise = os.environ.get("PIECEWISE", "0") == "1"
    if piecewise:
        eager = False
    kwargs = dict(
        model=os.environ.get("MODEL", "deepseek-ai/DeepSeek-V4-Pro"),
        tensor_parallel_size=int(os.environ.get("TP", "4")),
        enable_expert_parallel=True,
        trust_remote_code=True,
        enforce_eager=eager,
        max_model_len=int(os.environ.get("MAX_LEN", "1024")),
        max_num_batched_tokens=int(os.environ.get("MAX_BT", "2048")),
        max_num_seqs=int(os.environ.get("MAX_SEQS", "32")),
        gpu_memory_utilization=float(os.environ.get("GPU_MEM", "0.35")),
    )
    if os.environ.get("KV_DTYPE"):
        kwargs["kv_cache_dtype"] = os.environ["KV_DTYPE"]
    if os.environ.get("MOE_BACKEND"):
        kwargs["moe_backend"] = os.environ["MOE_BACKEND"]
    if piecewise:
        cc = {"cudagraph_mode": "PIECEWISE"}
        # FULLPW=1: FULL_AND_PIECEWISE instead — FULL graphs for uniform
        # decode batches, piecewise otherwise (the SLUICE_OPTIMISTIC_FULL
        # arm; Sluice refuses FULL without that flag).
        if os.environ.get("FULLPW", "0") == "1":
            cc["cudagraph_mode"] = "FULL_AND_PIECEWISE"
        # INDUCTOR_PARTITION=1: partition at inductor level instead of fx —
        # candidate for cheaper piece transitions (the structural split tax).
        if os.environ.get("INDUCTOR_PARTITION", "0") == "1":
            cc["use_inductor_graph_partition"] = True
        kwargs["compilation_config"] = cc
    # AC_FA_SPLITS1=1: pin FlashAttn-MLA decode splits to 1 for
    # cudagraph-eligible batches. FULL uniform-decode graphs bake the FA
    # split-KV schedule at capture, so replays are not bit-equal to the
    # piecewise artifact (dynamic splits) and optimistic-full verdicts
    # count the tie-flipped routings as misses; splits=1 aligns both
    # worlds inside the arm without batch-invariant mode's global tax.
    if os.environ.get("AC_FA_SPLITS1", "0") == "1":
        kwargs["attention_config"] = {
            "flash_attn_max_num_splits_for_cuda_graph": 1
        }
    llm = LLM(**kwargs)
    print(f"LOADED_OK arm={tag}", flush=True)

    if pin_file:
        marks = glob.glob(pin_file + ".applied.rank*.json")
        assert marks, f"arm {tag}: SLUICE_PIN_FILE set but no engagement marker"
        tot = sum(json.load(open(m))["pinned"] for m in marks)
        print(
            f"PIN_ENGAGED arm={tag} ranks={len(marks)} pinned_total={tot}",
            flush=True,
        )

    tok = llm.get_tokenizer()
    prompts = []
    for text in pool:
        ids = tok.encode(text)
        if len(ids) >= prompt_tok:
            prompts.append(tok.decode(ids[:prompt_tok]))
        if len(prompts) == max(concs):
            break
    assert len(prompts) == max(concs), f"only {len(prompts)} usable prompts"

    g = lambda n: SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)

    rows = []
    for c in concs:
        batch = prompts[:c]
        llm.generate(batch, g(8))  # warm cache/pins + prefix-cache the prompts
        t0 = time.perf_counter()
        llm.generate(batch, g(1))
        t1 = time.perf_counter()
        print(f"LADDER_MARK arm={tag} c={c} phase=start", flush=True)
        tA = time.perf_counter()
        llm.generate(batch, g(ndec))
        tB = time.perf_counter()
        print(f"LADDER_MARK arm={tag} c={c} phase=end", flush=True)
        dt = max((tB - tA) - (t1 - t0), 1e-9)
        row = {
            "tag": tag,
            "c": c,
            "ndec": ndec,
            "decode_tok_s": round(c * (ndec - 1) / dt, 2),
            "tpot_ms": round(1000.0 * dt / max(ndec - 1, 1), 2),
            "wall_s": round(tB - tA, 1),
        }
        rows.append(row)
        print(f"LADDER_DONE {json.dumps(row)}", flush=True)

    header = not os.path.exists(out_csv)
    with open(out_csv, "a") as f:
        if header:
            f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")
    print(f"ARM_DONE arm={tag} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
