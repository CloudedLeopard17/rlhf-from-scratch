"""Stage 2b: best-of-n sampling against the reward model -- scoring and analysis.

Reads `bon_out/gens.json` from `bon_generate.py`, scores every completion with RM-base,
and reports the best-of-k curve plus the checks that interpret it.

    CUDA_VISIBLE_DEVICES=0 python -I DPO/bon_score.py

Three things this does that a naive version gets wrong:

  * Completions are re-formatted with `apply_chat_template([user, assistant])`, exactly as
    the RM saw its training pairs. Scoring the raw completion text instead would put the
    model off its own input distribution.
  * Best-of-k for every k is derived from the one n=NS pool by EXACT order statistics: a
    sample at ascending rank r is the maximum of C(r-1, k-1) of the C(NS, k) possible
    k-subsets. No resampling, no Monte-Carlo error.
  * Length is confounded with failure to terminate -- unterminated samples all sit at the
    generation cap and the RM penalises them by ~0.9 reward. So the length effect is also
    reported within-prompt among terminated samples only, which is the number that
    isolates length from degeneration.

Do not quote the per-k table restricted to terminated samples: the usable prompt set
shrinks with k (only 96 of 140 prompts have >=16 terminated samples), so those columns are
not comparable across k. The within-prompt slope and correlation are per-prompt and immune.
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from transformers import AutoTokenizer, AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
RM_CKPT = os.path.join(HERE, "model_states_dpo_rm_base", "best_model.pth")
OUT_DIR = os.path.join(HERE, "bon_out")

# Which generation set to score. argv[1], defaulting to sft so a bare invocation
# reproduces the committed scored.npz.
POLICY = sys.argv[1] if len(sys.argv) > 1 else "sft"
GENS = "gens.json" if POLICY == "sft" else f"gens_{POLICY}.json"
SCORED = "scored.npz" if POLICY == "sft" else f"scored_{POLICY}.npz"
BUDGET = 65536       # scoring is forward-only, so a larger token budget than training
RM_WINDOW = 1024
BETA_TIES = 0.00282  # reward/token measured on annotator-tie pairs; see section 13


class RewardModel(nn.Module):
    """Must match DPO/RewardModel.ipynb: scalar head, no bias, last non-pad position."""

    def __init__(self, base):
        super().__init__()
        self.body = base.model
        self.head = nn.Linear(base.config.hidden_size, 1, bias=False)
        self.body.config.use_cache = False

    def forward(self, input_ids, attention_mask):
        h = self.body(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        last = attention_mask.sum(1) - 1
        return self.head(h[torch.arange(last.size(0), device=h.device), last]).squeeze(-1)


def rep8(text):
    """Fraction of repeated 8-grams -- the degeneration metric stage 2 reported."""
    w = text.split()
    if len(w) < 8:
        return 0.0
    grams = [tuple(w[i:i + 8]) for i in range(len(w) - 7)]
    return 1.0 - len(set(grams)) / len(grams)


def argmax_weights(n_pool, k):
    """P(the rank-r sample is the max of a uniform random k-subset), r ascending 1..n."""
    w = np.zeros(n_pool)
    for r in range(k, n_pool + 1):
        w[r - 1] = math.comb(r - 1, k - 1) / math.comb(n_pool, k)
    return w


def main():
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    tok.pad_token = "<|endoftext|>"
    tok.eos_token = "<|im_end|>"
    pad = tok.pad_token_id

    recs = json.load(open(os.path.join(OUT_DIR, GENS)))
    print(f"policy={POLICY}  reading {GENS}  writing {SCORED}")
    n_prompt, n_pool = len(recs), len(recs[0]["samples"])
    print(f"{n_prompt} prompts x {n_pool} samples")

    flat = []
    for pi, r in enumerate(recs):
        for si, s in enumerate(r["samples"]):
            msgs = [{"role": "user", "content": r["user"]},
                    {"role": "assistant", "content": s["text"]}]
            ids = tok(tok.apply_chat_template(msgs, tokenize=False),
                      add_special_tokens=False).input_ids
            flat.append({"pi": pi, "si": si, "ids": ids[:RM_WINDOW],
                         "ntok": s["ntok"], "term": s["term"], "rep": rep8(s["text"])})
    over = sum(len(f["ids"]) >= RM_WINDOW for f in flat)
    print(f"{len(flat)} completions; chat-formatted median "
          f"{int(np.median([len(f['ids']) for f in flat]))} tokens, {over} truncated")

    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32)
    rm = RewardModel(base)
    rm.load_state_dict(torch.load(RM_CKPT, map_location="cpu")["model_state_dict"])
    rm.to(dev).eval()
    print("RM-base loaded")

    rew = np.zeros(len(flat))

    @torch.no_grad()
    def flush(batch):
        if not batch:
            return
        T = max(len(flat[i]["ids"]) for i in batch)
        ids = torch.full((len(batch), T), pad, dtype=torch.long)
        msk = torch.zeros((len(batch), T), dtype=torch.long)
        for j, i in enumerate(batch):
            x = flat[i]["ids"]
            ids[j, :len(x)] = torch.tensor(x)
            msk[j, :len(x)] = 1
        with torch.autocast("cuda", torch.bfloat16):
            out = rm(ids.to(dev), msk.to(dev)).float().cpu().numpy()
        for j, i in enumerate(batch):
            rew[i] = out[j]

    t0, cur, mx = time.time(), [], 0
    for i in sorted(range(len(flat)), key=lambda i: len(flat[i]["ids"])):
        L = len(flat[i]["ids"])
        if cur and (len(cur) + 1) * max(mx, L) > BUDGET:
            flush(cur)
            cur, mx = [i], L
        else:
            cur.append(i)
            mx = max(mx, L)
    flush(cur)
    print(f"scored in {time.time()-t0:.0f}s")

    R = np.zeros((n_prompt, n_pool)); L = np.zeros_like(R)
    T_ = np.zeros_like(R); Rp = np.zeros_like(R)
    for i, f in enumerate(flat):
        R[f["pi"], f["si"]] = rew[i]
        L[f["pi"], f["si"]] = f["ntok"]
        T_[f["pi"], f["si"]] = f["term"]
        Rp[f["pi"], f["si"]] = f["rep"]
    np.savez(os.path.join(OUT_DIR, SCORED), R=R, L=L, T=T_, Rep=Rp)

    print("\n" + "=" * 74)
    print("BEST-OF-n AGAINST RM-base")
    print("=" * 74)
    print(f"{'n':>4} {'KL(nats)':>9} {'E[reward]':>10} {'E[length]':>10} {'vs n=1':>8} "
          f"{'E[term]':>8} {'E[rep8]':>8}")
    rows = []
    for k in (1, 2, 4, 8, 16, 32):
        if k > n_pool:
            break
        w = argmax_weights(n_pool, k)
        er = el = et = ep = 0.0
        for p in range(n_prompt):
            o = np.argsort(R[p])
            er += R[p][o] @ w; el += L[p][o] @ w
            et += T_[p][o] @ w; ep += Rp[p][o] @ w
        er, el, et, ep = (v / n_prompt for v in (er, el, et, ep))
        kl = math.log(k) - (k - 1) / k
        rows.append((k, kl, er, el, et, ep))
        print(f"{k:>4} {kl:>9.2f} {er:>10.3f} {el:>10.1f} {el-rows[0][3]:>+8.1f} "
              f"{et:>8.4f} {ep:>8.4f}")

    b, t = rows[0], rows[-1]
    print(f"\nn=1 -> n={t[0]}:  reward {t[2]-b[2]:+.3f}  length {t[3]-b[3]:+.1f} tokens "
          f"({(t[3]/b[3]-1)*100:+.1f}%)  terminates {t[4]-b[4]:+.4f}  "
          f"rep8 {b[5]:.4f} -> {t[5]:.4f}")
    print(f"  length's share of the reward gain at beta={BETA_TIES}/token: "
          f"{100*BETA_TIES*(t[3]-b[3])/(t[2]-b[2]):+.0f}%")

    print("\n--- is the length change just a termination effect? ---")
    print(f"  reward | terminated {R[T_==1].mean():+.3f}   "
          f"| truncated {R[T_==0].mean():+.3f}   "
          f"(cap penalty {R[T_==1].mean()-R[T_==0].mean():.3f})")
    slopes = []
    xs, ys = [], []
    for p in range(n_prompt):
        m = T_[p] == 1
        if m.sum() < 6:
            continue
        r, l = R[p][m], L[p][m]
        slopes.append(stats.linregress(l, r).slope)
        xs.append(r - r.mean()); ys.append(l - l.mean())
    slopes = np.array(slopes)
    corr = np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1]
    print(f"  within-prompt, TERMINATED only: corr(reward, length) {corr:+.4f}")
    print(f"  median within-prompt dR/dtoken  {np.median(slopes):+.5f}  "
          f"({np.mean(slopes>0):.1%} of {len(slopes)} prompts positive)")
    print(f"  compare beta on quality-matched tie pairs: {BETA_TIES:+.5f}")
    if np.median(slopes) * BETA_TIES < 0:
        print("  -> OPPOSITE SIGN. The reward model's length bias points one way across")
        print("     curated pairs and the other way along a policy's sampling noise, so")
        print("     its direction is a property of the distribution, not of the model.")


if __name__ == "__main__":
    main()
