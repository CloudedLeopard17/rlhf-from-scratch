"""
Stage 2b: pairwise LLM judge over the best-of-n outputs.

Answers the one question `bon_score.py` cannot: the +2.111 reward gain it reports is
RM-base scoring the output of argmax over RM-base, so it rises with n by construction
(a randomly initialised head reproduces the whole curve -- see HANDOFF 9c). This script
scores the same completions with an independent judge.

Judge: Qwen2.5-7B-Instruct, local, bf16, one forward pass per comparison. The verdict is
read as logprobs over the next token after "Verdict:", never generated, so every
comparison costs exactly one forward and returns a continuous margin rather than a label.

Five things this harness does deliberately; the first four are re-derived from the lost
2026-12 judge, whose only surviving trace was a note that it used tokens 362/425.

1. THREE-WAY WITH SOFT TIES. The judge may answer C ("about equal") and C is scored 0.5.
   Dropping ties discards the judge's own statement that it sees no difference and
   inflates whichever arm wins more decisively.
2. VERDICT TOKENS ARE ASSERTED, NOT ASSUMED. " A"/" B"/" C" are 362/425/356 in Qwen's
   tokenizer; the script checks this at load. Llama-3.1 puts " B" at 426, so a
   hardcoded 425 would silently read a near-zero logit and return noise. Note these are
   the space-prefixed forms: bare "A" is token 32, which the model essentially never
   emits in this position.
3. FORWARD AND REVERSE, AVERAGED. The judge prefers whichever response is shown first.
   That bias is larger than the effect under test, so every pair is judged in both
   orders and the two scores averaged, which cancels it to first order. The residual
   bias is reported so it can be checked rather than trusted.
4. LENGTH IS REPORTED, NOT ASSUMED AWAY. Judges tend to prefer longer responses and
   best-of-32 is ~11% shorter, so that bias works AGAINST the arm under test. The raw
   win rate, a length-matched subset, and corr(margin, dlen) are all printed.
5. NULL CONTROL. Two independent n=1 draws from the same policy are judged by the same
   code path. The true win rate there is exactly 0.5, so the control measures the
   harness's own floor. A null that misses 0.5 invalidates the main number, and nothing
   else in the pipeline would have caught it.

Usage:  CUDA_VISIBLE_DEVICES=0 TQDM_DISABLE=1 python -u DPO/bon_judge.py
Writes: DPO/bon_out/judged.npz
"""

import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "bon_out")
JUDGE = "Qwen/Qwen2.5-7B-Instruct"

SEED = 11
BATCH = 8
MAX_RESP_CHARS = 4000     # completions are <=400 tokens; this only guards pathological rows
TOK_A, TOK_B, TOK_C = 362, 425, 356

SYS = (
    "You are an impartial judge evaluating two AI assistant responses to the same user "
    "request. Judge helpfulness, correctness, relevance and coherence. Do not reward "
    "length: a longer response is not better unless the extra content helps. Ignore the "
    "order the responses are shown in."
)

TEMPLATE = """[User request]
{prompt}

[Response A]
{a}

[Response B]
{b}

Which response is better? Answer with exactly one letter:
A if Response A is better, B if Response B is better, C if they are about equal."""


def build(tok, prompt, a, b):
    msgs = [
        {"role": "system", "content": SYS},
        {
            "role": "user",
            "content": TEMPLATE.format(
                prompt=prompt.strip(),
                a=a.strip()[:MAX_RESP_CHARS],
                b=b.strip()[:MAX_RESP_CHARS],
            ),
        },
    ]
    # add_generation_prompt opens the assistant turn; "Verdict:" fixes the position whose
    # next-token distribution we read, so the verdict is never sampled.
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "Verdict:"


@torch.no_grad()
def judge_batch(model, tok, texts):
    """Return (p_a, p_b, p_c), each (n,), renormalised over the three verdict tokens."""
    enc = tok(texts, return_tensors="pt", padding=True, truncation=False).to(model.device)
    logits = model(**enc).logits[:, -1, :].float()      # left padding => -1 is the real last token
    tri = logits[:, [TOK_A, TOK_B, TOK_C]]
    p = torch.softmax(tri, dim=-1).cpu().numpy()
    return p[:, 0], p[:, 1], p[:, 2]


def main():
    gens = json.load(open(os.path.join(OUT_DIR, "gens.json")))
    sc = np.load(os.path.join(OUT_DIR, "scored.npz"))
    R, L = sc["R"], sc["L"]
    n_prompts, n_samples = R.shape
    assert len(gens) == n_prompts

    rng = np.random.default_rng(SEED)
    bo_idx = R.argmax(axis=1)
    # One n=1 draw per prompt, and a second, distinct draw for the null control.
    n1_idx = rng.integers(0, n_samples, size=n_prompts)
    n1b_idx = np.array([rng.choice([j for j in range(n_samples) if j != n1_idx[p]])
                        for p in range(n_prompts)])
    print(f"prompts {n_prompts}  samples/prompt {n_samples}")
    print(f"bo32 == the n=1 draw on {(bo_idx == n1_idx).sum()} prompts "
          f"(genuinely tied there; scored as such, not dropped)")

    tok = AutoTokenizer.from_pretrained(JUDGE)
    tok.padding_side = "left"
    for s, t in ((" A", TOK_A), (" B", TOK_B), (" C", TOK_C)):
        got = tok.encode(s, add_special_tokens=False)
        assert got == [t], f"verdict token drift: {s!r} -> {got}, expected [{t}]"
    print("verdict token ids verified against this tokenizer")

    model = AutoModelForCausalLM.from_pretrained(
        JUDGE, dtype=torch.bfloat16
    ).to("cuda").eval()
    print(f"judge loaded: {JUDGE}")

    # Two arms: "main" = n=1 vs best-of-32, "null" = n=1 vs an independent n=1.
    # Each is judged in both orders. first=0 means the n=1 arm is shown as Response A.
    jobs = []
    for arm, other in (("main", bo_idx), ("null", n1b_idx)):
        for p in range(n_prompts):
            base = gens[p]["samples"][n1_idx[p]]["text"]
            comp = gens[p]["samples"][other[p]]["text"]
            for first in (0, 1):
                a, b = (base, comp) if first == 0 else (comp, base)
                jobs.append((arm, p, first, build(tok, gens[p]["user"], a, b)))

    print(f"{len(jobs)} forward passes ({n_prompts} prompts x 2 arms x 2 orders)")
    pa = np.zeros(len(jobs))
    pb = np.zeros(len(jobs))
    pc = np.zeros(len(jobs))
    for s in range(0, len(jobs), BATCH):
        chunk = jobs[s:s + BATCH]
        a, b, c = judge_batch(model, tok, [j[3] for j in chunk])
        pa[s:s + len(chunk)], pb[s:s + len(chunk)], pc[s:s + len(chunk)] = a, b, c
        if (s // BATCH) % 10 == 0:
            print(f"  {s + len(chunk)}/{len(jobs)}", flush=True)

    arms = np.array([j[0] for j in jobs])
    pidx = np.array([j[1] for j in jobs])
    first = np.array([j[2] for j in jobs])

    # Score = P(the comparison arm beats the n=1 draw), ties at 0.5.
    # first==0: n=1 is A, so the comparison arm is B. first==1: it is A.
    win = np.where(first == 0, pb, pa) + 0.5 * pc

    res = {}
    for arm in ("main", "null"):
        m = arms == arm
        s = np.zeros(n_prompts)
        for p in range(n_prompts):                      # average the two orders per prompt
            s[p] = win[m & (pidx == p)].mean()
        res[arm] = s

    dlen = L[np.arange(n_prompts), bo_idx] - L[np.arange(n_prompts), n1_idx]
    np.savez(
        os.path.join(OUT_DIR, "judged.npz"),
        main=res["main"], null=res["null"], dlen=dlen,
        n1_idx=n1_idx, bo_idx=bo_idx, n1b_idx=n1b_idx,
        pa=pa, pb=pb, pc=pc, arms=arms, pidx=pidx, first=first,
    )

    def report(name, s):
        se = s.std(ddof=1) / np.sqrt(len(s))
        print(f"\n{name}")
        print(f"  win rate        {s.mean():.4f} +/- {se:.4f} (SE)  "
              f"95% CI [{s.mean() - 1.96 * se:.4f}, {s.mean() + 1.96 * se:.4f}]")
        print(f"  z vs 0.5        {(s.mean() - 0.5) / se:+.2f}")
        print(f"  prompts won     {(s > 0.5).sum()}/{len(s)}")

    print("\n" + "=" * 62)
    report("NULL CONTROL  (n=1 vs an independent n=1; truth is 0.5)", res["null"])
    report("MAIN  (best-of-32 vs n=1)", res["main"])

    pos = np.where(first == 0, pa, pb) + 0.5 * pc       # P(whichever was shown first wins)
    print(f"\nposition bias   P(first shown wins) = {pos.mean():.4f} "
          f"(0.5 = none; cancelled by averaging both orders)")
    print(f"explicit ties   mean P(C) = {pc.mean():.4f}, "
          f"argmax is C on {(pc > np.maximum(pa, pb)).mean():.3f} of passes")

    s = res["main"]
    r = np.corrcoef(s, dlen)[0, 1]
    print(f"\nlength          mean dlen(bo32 - n=1) = {dlen.mean():+.1f} tokens")
    print(f"                corr(judge score, dlen) = {r:+.4f}")
    for cut in (100, 50):
        m = np.abs(dlen) < cut
        se = s[m].std(ddof=1) / np.sqrt(m.sum())
        print(f"                |dlen| < {cut:3d}: win rate {s[m].mean():.4f} "
              f"+/- {se:.4f} on {m.sum()} prompts")
    print("=" * 62)


if __name__ == "__main__":
    main()
