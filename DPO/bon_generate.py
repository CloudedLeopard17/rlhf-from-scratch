"""Stage 2b: best-of-n sampling against the reward model -- generation phase.

Samples NS completions per prompt from the SFT policy and saves them for `bon_score.py`
to score with RM-base. Together they answer whether optimising against the reward model
finds its length bias.

Result (140 prompts, n=32, 2026-12-04): it does not. Reward rises +2.11 from n=1 to n=32
while completions get 10.9% SHORTER, terminate 12 points more often and repeat less. The
length slope that section 13 measured on curated pairs (+0.0028/token) has the opposite
sign along a policy's own sampling noise (-0.0012/token). See RLHF_HANDOFF.md section 9c.

Two design points that matter:

  * Sampling is temperature 1.0 / top_p 1.0 / top_k 0 -- pure policy sampling. Best-of-n's
    KL from the base policy is then exactly log n - (n-1)/n, which is what makes the KL
    column comparable to stage 1's 27-nat PPO budget. Any truncated sampling breaks that
    correspondence.
  * One pool of NS samples is generated per prompt, and `bon_score.py` derives every
    best-of-k from it by exact order statistics rather than by resampling subsets. So the
    whole curve costs one n=NS run.

Left-padding is required: this is batched generation from a decoder-only model, and
right-padding would put pad tokens between the prompt and the first generated token.

    CUDA_VISIBLE_DEVICES=0 python -I DPO/bon_generate.py

Prompts are drawn from `test_prefs`, held out from every arm in stages 2 and 2b.
"""
import json, os, sys, time
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "bon_out")

# Which policy to sample from. argv[1], defaulting to sft so the committed
# gens.json stays reproducible by a bare invocation.
#   sft -> the stage-2 SFT checkpoint, the arm used in HANDOFF 9c/9d
#   dpo -> dpo_policy.pth, i.e. the lr 5e-7 run, best of the ten arms on the judge
CKPTS = {
    "sft": os.path.join(HERE, "model_states_dpo_sft", "sft_policy.pth"),
    "dpo": os.path.join(HERE, "model_states_dpo", "dpo_policy.pth"),
}
POLICY = sys.argv[1] if len(sys.argv) > 1 else "sft"
assert POLICY in CKPTS, f"policy must be one of {sorted(CKPTS)}, got {POLICY!r}"
CKPT = CKPTS[POLICY]
OUT_NAME = "gens.json" if POLICY == "sft" else f"gens_{POLICY}.json"

N_PROMPTS = 150      # before the prompt-length filter below; 140 survived
N_SAMPLES = 32       # pool size per prompt; the best-of-k curve is derived from it
MAX_NEW = 400        # keep prompt + completion inside the RM's 1024-token window
MAX_PROMPT = 512     # ditto
GEN_BATCH = 48
SEED = 7             # prompt choice; torch seed 0 for sampling


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    tok.pad_token = "<|endoftext|>"
    tok.eos_token = "<|im_end|>"
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    assert tok.pad_token_id != im_end, "pad must not be eos, or masks collapse"

    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized")["test_prefs"]
    rng = np.random.default_rng(SEED)
    prompts = []
    for i in rng.choice(len(ds), N_PROMPTS, replace=False):
        row = ds[int(i)]
        msgs = row["messages"][:-1]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False).input_ids
        if len(ids) <= MAX_PROMPT:
            prompts.append({"i": int(i), "text": text,
                            "user": msgs[-1]["content"], "n_pref": len(ids)})
    print(f"{len(prompts)} prompts of {N_PROMPTS} within {MAX_PROMPT} tokens; "
          f"median {int(np.median([p['n_pref'] for p in prompts]))}", flush=True)

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16)
    sd = torch.load(CKPT, map_location="cpu")["model_state_dict"]
    model.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()})
    model.to(dev).eval()
    model.config.use_cache = True
    print(f"{POLICY} policy loaded (bf16) from {os.path.relpath(CKPT, HERE)}", flush=True)

    tok.padding_side = "left"    # required for batched decoder-only generation
    recs, t0 = [], time.time()
    for pi, p in enumerate(prompts):
        samples = []
        for start in range(0, N_SAMPLES, GEN_BATCH):
            k = min(GEN_BATCH, N_SAMPLES - start)
            enc = tok([p["text"]] * k, return_tensors="pt",
                      add_special_tokens=False).to(dev)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=True, temperature=1.0,
                                     top_p=1.0, top_k=0, max_new_tokens=MAX_NEW,
                                     pad_token_id=tok.pad_token_id, eos_token_id=im_end)
            for row in out[:, enc["input_ids"].shape[1]:]:
                ids = row.tolist()
                terminated = im_end in ids
                if terminated:
                    ids = ids[:ids.index(im_end)]
                while ids and ids[-1] == tok.pad_token_id:
                    ids.pop()
                samples.append({"text": tok.decode(ids, skip_special_tokens=True),
                                "ntok": len(ids), "term": bool(terminated)})
        recs.append({**p, "samples": samples})
        if (pi + 1) % 25 == 0:
            el = time.time() - t0
            print(f"  {pi+1}/{len(prompts)} prompts  {el/60:.1f} min  "
                  f"eta {el/(pi+1)*(len(prompts)-pi-1)/60:.1f} min", flush=True)

    path = os.path.join(OUT_DIR, OUT_NAME)
    json.dump(recs, open(path, "w"))
    lens = np.array([s["ntok"] for r in recs for s in r["samples"]])
    term = np.array([s["term"] for r in recs for s in r["samples"]])
    print(f"\n{len(lens)} completions in {(time.time()-t0)/60:.1f} min -> {path}")
    print(f"  length mean {lens.mean():.1f} median {np.median(lens):.0f} "
          f"p95 {np.percentile(lens,95):.0f}")
    print(f"  terminated {term.mean():.4f}; hit the {MAX_NEW}-token cap {1-term.mean():.4f}")
    if (1 - term.mean()) > 0.1:
        print("  NOTE: length is right-censored at the cap, which compresses any")
        print("        preference for longer completions. Treat length effects as")
        print("        conservative in that direction.")


if __name__ == "__main__":
    main()
