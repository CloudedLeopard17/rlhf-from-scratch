"""
Stage 2b: does best-of-n stack with DPO, or overlap with it?

9d showed best-of-32 against RM-base beats a single SFT sample at a 0.669 judge win rate.
The open question is whether that gain survives on a policy that has already been aligned.
If it does, the RM carries signal the DPO objective never extracted and PPO against it is
motivated. If it vanishes, the RM's signal was largely "repair the SFT policy's failure
modes" -- which is what DPO already did -- and PPO would mostly re-extract gains in hand.

Judges a 2x2 over {SFT, DPO} x {n=1, best-of-32}, all on the same 140 prompts through one
harness, reusing the judge primitives from `bon_judge.py` unchanged:

  replicate   SFT-bo32  vs SFT-n1    9d's comparison, as a consistency check (expect ~0.669)
  bon_on_dpo  DPO-bo32  vs DPO-n1    the question: does filtering still help after DPO?
  dpo_vs_sft  DPO-n1    vs SFT-n1    DPO's own gain, on THIS prompt set
  stacked     DPO-bo32  vs SFT-n1    the total, both applied
  null        SFT-n1    vs SFT-n1'   harness floor; truth is exactly 0.5

The n=1 arm uses the same sample slot in both pools. Each pool is 32 iid draws, so slot k
is an iid draw from its own policy; sharing the index costs nothing and keeps `replicate`
numerically identical to 9d, which drew with default_rng(11) in exactly this order.

Usage:  CUDA_VISIBLE_DEVICES=0 TQDM_DISABLE=1 python -I DPO/bon_judge_cross.py
Writes: DPO/bon_out/judged_cross.npz
"""

import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# -I (isolated) drops the script's own directory from sys.path, so the sibling
# import below needs it back. The judge primitives are reused unchanged so that
# 9d stays reproducible from bon_judge.py alone.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bon_judge as J  # noqa: E402

BATCH = 6          # 8 provoked a recovered allocator OOM in 9d on a 23.8 GiB card


def main():
    g_sft = json.load(open(os.path.join(J.OUT_DIR, "gens.json")))
    g_dpo = json.load(open(os.path.join(J.OUT_DIR, "gens_dpo.json")))
    R_sft = np.load(os.path.join(J.OUT_DIR, "scored.npz"))["R"]
    R_dpo = np.load(os.path.join(J.OUT_DIR, "scored_dpo.npz"))["R"]

    N, S = R_sft.shape
    assert R_dpo.shape == (N, S), f"pool shape mismatch: {R_dpo.shape} vs {(N, S)}"
    assert [r["i"] for r in g_sft] == [r["i"] for r in g_dpo], \
        "prompt sets differ between the two generation runs"
    print(f"{N} prompts x {S} samples, same prompt set in both pools")

    # Reproduce 9d's draws exactly: same seed, same call order.
    rng = np.random.default_rng(J.SEED)
    n1 = rng.integers(0, S, size=N)
    n1b = np.array([rng.choice([j for j in range(S) if j != n1[p]]) for p in range(N)])
    bo_sft = R_sft.argmax(axis=1)
    bo_dpo = R_dpo.argmax(axis=1)

    def txt(pool, idx, p):
        return pool[p]["samples"][int(idx[p])]["text"]

    # (name, x pool, x index, y pool, y index) -- score is P(x beats y)
    COMPARISONS = [
        ("replicate",  g_sft, bo_sft, g_sft, n1),
        ("bon_on_dpo", g_dpo, bo_dpo, g_dpo, n1),
        ("dpo_vs_sft", g_dpo, n1,     g_sft, n1),
        ("stacked",    g_dpo, bo_dpo, g_sft, n1),
        ("null",       g_sft, n1b,    g_sft, n1),
    ]

    tok = AutoTokenizer.from_pretrained(J.JUDGE)
    tok.padding_side = "left"
    for s, t in ((" A", J.TOK_A), (" B", J.TOK_B), (" C", J.TOK_C)):
        assert tok.encode(s, add_special_tokens=False) == [t], f"verdict token drift on {s!r}"
    model = AutoModelForCausalLM.from_pretrained(J.JUDGE, dtype=torch.bfloat16).to("cuda").eval()
    print(f"judge loaded: {J.JUDGE}")

    jobs = []
    for name, xp, xi, yp, yi in COMPARISONS:
        for p in range(N):
            x, y = txt(xp, xi, p), txt(yp, yi, p)
            for first in (0, 1):                      # first=0 => x is shown as Response A
                a, b = (x, y) if first == 0 else (y, x)
                jobs.append((name, p, first, J.build(tok, g_sft[p]["user"], a, b)))

    print(f"{len(jobs)} forward passes ({len(COMPARISONS)} comparisons x {N} prompts x 2 orders)")
    pa, pb, pc = (np.zeros(len(jobs)) for _ in range(3))
    for s in range(0, len(jobs), BATCH):
        ch = jobs[s:s + BATCH]
        a, b, c = J.judge_batch(model, tok, [j[3] for j in ch])
        pa[s:s + len(ch)], pb[s:s + len(ch)], pc[s:s + len(ch)] = a, b, c
        if (s // BATCH) % 25 == 0:
            print(f"  {s + len(ch)}/{len(jobs)}", flush=True)

    names = np.array([j[0] for j in jobs])
    pidx = np.array([j[1] for j in jobs])
    first = np.array([j[2] for j in jobs])
    # x wins: when x was shown as A, that is P(A); when shown as B, P(B). Ties at 0.5.
    win = np.where(first == 0, pa, pb) + 0.5 * pc

    out, res = {}, {}
    for name, *_ in COMPARISONS:
        m = names == name
        res[name] = np.array([win[m & (pidx == p)].mean() for p in range(N)])
        out[name] = res[name]
    np.savez(os.path.join(J.OUT_DIR, "judged_cross.npz"),
             n1=n1, n1b=n1b, bo_sft=bo_sft, bo_dpo=bo_dpo,
             pa=pa, pb=pb, pc=pc, names=names, pidx=pidx, first=first, **out)

    LABEL = {
        "replicate":  "SFT-bo32  vs SFT-n1   (9d replication, expect ~0.669)",
        "bon_on_dpo": "DPO-bo32  vs DPO-n1   (does filtering help after DPO?)",
        "dpo_vs_sft": "DPO-n1    vs SFT-n1   (DPO's own gain, this prompt set)",
        "stacked":    "DPO-bo32  vs SFT-n1   (both applied)",
        "null":       "SFT-n1'   vs SFT-n1   (harness floor, truth 0.5)",
    }
    print("\n" + "=" * 74)
    print(f"{'comparison':<52} {'win':>6} {'SE':>6} {'z':>6}")
    print("-" * 74)
    for name, *_ in COMPARISONS:
        s = res[name]
        se = s.std(ddof=1) / np.sqrt(N)
        print(f"{LABEL[name]:<52} {s.mean():6.4f} {se:6.4f} {(s.mean()-0.5)/se:+6.2f}")
    print("=" * 74)

    # The actual question, paired per prompt so the prompt effect cancels.
    d = res["bon_on_dpo"] - res["replicate"]
    se = d.std(ddof=1) / np.sqrt(N)
    print(f"\nbon_on_dpo - replicate   {d.mean():+.4f} +/- {se:.4f}  z = {d.mean()/se:+.2f}")
    print("  ~0  => the two gains stack; filtering helps as much after DPO as before")
    print("  <0  => they overlap; DPO already captured what the RM was selecting for")

    for name in ("replicate", "bon_on_dpo"):
        print(f"\n{name}: prompts won {(res[name] > 0.5).sum()}/{N}")


if __name__ == "__main__":
    main()
