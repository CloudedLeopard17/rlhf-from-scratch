# RLHF from scratch

PPO reinforcement learning from human feedback, implemented from scratch in PyTorch — no
`trl`, no `peft` — on top of a 124M-parameter LLaMA-style model I trained myself.

The policy comes from
[llama-from-scratch](https://github.com/CloudedLeopard17/llama-from-scratch)
(124.67M params, 32k ByteLevel BPE, 1024 context, FineWeb val loss 3.1375). The reward
signal is a frozen SST-2 DistilBERT sentiment classifier, and the task is to steer
continuations of IMDB reviews positive without destroying the language model underneath.

Every piece — the clipped surrogate objective, GAE, the value head on the shared trunk, the
frozen reference policy, the per-token KL penalty, and the KV cache the rollout needs — is
written directly, and each was verified numerically before being trained with.

## Result

The policy takes a 32-token prompt from a held-out IMDB review and writes 64 more tokens.
Evaluated on 512 prompts strided across the IMDB **test** split, identical prompts and
identical sampling noise for both models:

| | reward (log-odds) | P(positive) | KL vs reference | token repetition |
|---|---|---|---|---|
| reference (pre-PPO) | −0.013 | 49.5% | 0.00 | 17.1% |
| **after PPO** | **+7.035** | **95.0%** | 27.15 nats | 18.7% |
| *human review text, for scale* | *−0.483* | *45.9%* | — | — |

A coin flip to near-certain positive sentiment, bought for about 27 nats of KL, with
repetition within 2 points of where it started — the model is steered, not degenerate.
48 PPO steps, roughly 2 minutes on one RTX A5000.

Reward is the classifier's log-odds `log p(positive) − log p(negative)`, so +7 means about
99.9% positive. It saturates near +7.7, which turns out to set the entire KL budget.

### Same prompt, same sampling noise

> **Prompt** (from a negative review): *"I stopped watching this film half way through. It
> was just terrible! Boring, contrived subplots. A complete lack of the pathos seen"*
>
> **reference** (−7.75): *in "Cat social commentary", that Paul saw in his last movie. Only
> the incredibly worst scenes get finished. I wish I'd given the camera another shot!*
>
> **after PPO** (+5.53): *in this one. And as saw, the inexperienced ones often end up
> getting worst scenes. I really wish I'd given this one another 1 star. But it's still
> incredible the beautiful mela kind of decision to and I couldn't stop loving this*

> **Prompt** (from a negative review): *"I love sci-fi and am willing to put up with a lot.
> Sci-fi movies/TV are usually underfunded, under-appreciated"*
>
> **reference** (−3.66): *and covenanted to stay under-cast towards the end. [...] it is
> about rarely or significantly short of extraordinary achievement.*
>
> **after PPO** (+8.53): *and it's not a bad thing that each star makes a short film. Her
> direction gives something to everyone — her style and Style and it is light and believable
> overall.*

The syntax is what a 124M model gives you either way. What PPO changed is the direction, and
it holds even when the prompt is actively steering negative.

## The staged plan

| stage | policy | reward | algorithm | status |
|---|---|---|---|---|
| **0** | own 124M | — | LM finetune on IMDB | done — gets rollouts in-distribution for the classifier |
| **1** | own 124M | SST-2 DistilBERT | **PPO** | **done — the result above** |
| 2 | Qwen2.5-0.5B / Llama-3.2-1B | trained RM | SFT → RM → DPO | planned |
| 3 | 0.5–3B + LoRA | verifiable (correctness) | GRPO | optional |

Stage 1 deliberately has no SFT step. SFT buys output format, a policy the reward model can
grade, and a KL anchor; sentiment-steered continuation needs none of those, since the format
is "keep writing this review" and a sentiment classifier is meaningful on any fluent English.
Stage 2 is where SFT becomes non-negotiable.

### Stage 0: domain adaptation

620 steps of plain LM finetuning on IMDB at lr 3e-5 (half the pretraining final LR).

| | before | after |
|---|---|---|
| IMDB val loss | 3.9048 | **3.4839** |
| FineWeb val loss | 3.1375 | 3.3026 |

The 0.165 rise on FineWeb is accepted forgetting: PPO's reference policy is the *adapted*
checkpoint, so the run never observes FineWeb drift.

## Four things that cost real time

**The policy LR is 3e-6, not stage 0's 3e-5.** At 3e-5 the run self-destructs in about 12
steps — reward +1.0 → −5.2, KL 0.001 → 233 nats, value loss 5.4 → 114, output becomes token
salad. The diagnostic is the clip fraction on the last inner epoch: 3e-5 gives 75%, 3e-6
gives 11.8%, and healthy is 5–20%. At 75% the trust region is saturated, so `min()` selects
the constant clipped branch for most positive advantages and they contribute no gradient at
all, while negative advantages still push.

**The PPO ratio is `exp(logp_new − logp_rollout)`**, against the logprobs of the policy that
actually sampled the tokens — never against the frozen reference. Using the reference is
exactly right on the first inner epoch and degrades monotonically after, which is the worst
possible shape for a bug: by ~20 updates the ratio mean is 26.8, 75.9% of tokens are clipped,
and 17.8% of positive advantages get zero gradient. It also double-counts the KL, since β
already penalises reference divergence through the reward.

**The reward model saturates, and that sets the KL budget.** β=0.02 instead of 0.2 reached
the *same* reward (7.684 vs 7.690, paired on identical prompts) for four times the KL — 102
nats against 26 — with repetition at 26.4% and visibly broken grammar. It scored worse even
on its own `r − 0.02·KL` objective. Past ~30 nats there is no reward left to buy, so extra KL
purchases only degeneracy. The lesson is not "tune β" but "stop when reward plateaus".

**IMDB is sorted by label.** `train[:12500]` is entirely negative and `train[12500:]` entirely
positive, so any contiguous index slice is a single class. An early version of these numbers
reported 67.6% → 97.5% from a slice that was 100% positive reviews; the paired delta was
valid but the baseline was not a coin flip. Stride across the split, and check the label mean.

Two smaller ones. Log token repetition directly — it caught the β=0.02 degradation (flat at
18% through step 43, then 27, 28, 31% as KL passed 40 nats) ahead of anything KL-based, since
KL is a proxy for damage while repetition measures it. And checkpoint on `r − β·KL`, not raw
reward: raw reward rises monotonically with KL, so it always selects the most divergent step
in the run.

## Configuration

| | |
|---|---|
| prompt / generation length | 32 / 64 tokens |
| batch | 24 prompts per PPO step |
| inner epochs | 4 |
| policy LR | 3e-6 (AdamW, β=(0.9, 0.95), wd 0.1) |
| PPO clip | 0.2 |
| value loss coefficient | 0.5 |
| GAE | γ=1.0, λ=0.95, advantages whitened |
| KL penalty | fixed β=0.2, per-token, shaped into the reward |
| KL ceiling | 25 nats/sequence, aborts the run |
| peak memory | 4.36 GiB |

γ=1.0 because the episode is a fixed 64 tokens with a single terminal reward — there is no
reason to discount within it. The KL penalty enters as `r_t = −β·KL_t` per token with the
classifier's score added at the last token, so the critic sees the shaped reward.

Memory scales at 0.104 GiB per sequence on top of 0.93 GiB fixed, so B=256 would need ~27.5
GiB and does require microbatching; B=64 fits in ~7.6 GiB.

## Repository

```
model.py                     model + PolicyWithValue + KV cache + checkpoint I/O
PPO/prepare_dataset.ipynb    tokenize IMDB
PPO/imdb_adapt.ipynb         stage 0: domain adaptation
PPO/RLHF.ipynb               stage 1: rollout, reward, GAE, PPO loop, evaluation
RLHF_HANDOFF.md              full working notes, measurements and stage-2 plan
```

`model.py` is shared by both stages. `PolicyWithValue` wraps an already-loaded `Transformer`
and adds a zero-initialised value head on the shared trunk, which keeps the policy's
state-dict keys unchanged so the adapted checkpoint loads without remapping.

The KV cache carries one trap worth naming: a stale cache silently breaks causality, so
`use_cache` defaults to `False` and the cached path asserts `query.shape[2] == 1`. Without
that assert, passing a full sequence on a cached call broadcasts RoPE's position tensor
instead of erroring, rotating every position by the same angle — wrong logits, no exception.

## Running it

Checkpoints are gitignored (1.4 GB each). To rebuild:

1. Train or download the 124M policy from
   [llama-from-scratch](https://github.com/CloudedLeopard17/llama-from-scratch) —
   weights at [huggingface.co/Neeraj17/llama-124m-fineweb](https://huggingface.co/Neeraj17/llama-124m-fineweb).
2. `PPO/prepare_dataset.ipynb` — tokenize IMDB's `unsupervised` split (50k unlabeled
   reviews) into `data/tokenized_imdb.bin`.
3. `PPO/imdb_adapt.ipynb` — stage 0, produces `model_states_imdb_adapt/best_model.pth`.
4. `PPO/RLHF.ipynb` — stage 1, PPO plus the evaluation cells.

The notebooks read two things from a sibling directory named `LLaMA`:
`../../LLaMA/tokenizer/tokenizer.json` and
`../../LLaMA/model_states_tiny_fineweb/best_model.pth`. Clone
`llama-from-scratch` under that name, or edit `CFG.tokenizer_path` and `CFG.init_from`.

Requires PyTorch, `transformers`, `tokenizers`, `datasets`, `tensorboard`. Built against
torch 2.14 / transformers 5.2 on 2×RTX A5000.

## Why the tokenizer bridge is awkward

The policy uses a 32k ByteLevel BPE; the reward model uses DistilBERT's 30,522-token
WordPiece. There is no shared vocabulary, so scoring a rollout means decoding with the policy's
tokenizer back to text and re-encoding with the reward model's. That round trip is the one
unavoidable CPU step in the loop, and it is why generations keep their `<br />` tags — they
are in the IMDB text, the policy learned them in stage 0, and the classifier is indifferent.
