# RLHF from scratch

Two complete RLHF pipelines implemented from scratch in PyTorch — no `trl`, no `peft`:
**PPO** with a value head on a 124M model I trained myself, and **SFT → DPO** on
Qwen2.5-0.5B over real human preference pairs.

Every piece is written directly and verified numerically before being trained with: for PPO,
the clipped surrogate, GAE, the shared-trunk value head, the per-token KL penalty and the KV
cache the rollout needs; for DPO, the sequence-summed log-ratio objective and the cached
frozen reference.

---

## The staged plan

| stage | policy | reward | algorithm | status |
|---|---|---|---|---|
| **0** | own 124M | — | LM finetune on IMDB | done — gets rollouts in-distribution for the classifier |
| **1** | own 124M | SST-2 DistilBERT | **PPO** | **done** — 49.5% → 95.0% positive for 27 nats of KL |
| **2** | Qwen2.5-0.5B | implicit (no RM) | **SFT → DPO** | **done** — 0.604 held-out preference accuracy, 10/10 clean terminations |
| **2b** | Qwen2.5-0.5B | **explicit** Bradley-Terry RM | reward modelling | **done** — 0.735 held-out pairwise accuracy; the +0.12 over DPO's implicit reward is length-confounded |
| 3 | 0.5–3B + LoRA | verifiable (correctness) | GRPO | optional |

Stage 1 deliberately has no SFT step. SFT buys output format, a policy the reward model can
grade, and a KL anchor; sentiment-steered continuation needs none of those, since the format
is "keep writing this review" and a sentiment classifier is meaningful on any fluent English.
Stage 2 is where SFT becomes non-negotiable.

Stage 2 trains no reward model. DPO's reward is implicit in the policy-vs-reference log-ratio,
so the RM, the critic and the rollouts all drop out, leaving policy + frozen reference. An
explicit RM on the same pairs was still worth building as a *baseline* for the implicit
reward, and stage 2b does that. It wins by 0.12 on raw pairwise accuracy and by nothing at
all once response length is controlled for — see below.

---

## Stage 1: PPO on a 124M policy

The policy comes from
[llama-from-scratch](https://github.com/CloudedLeopard17/llama-from-scratch)
(124.67M params, 32k ByteLevel BPE, 1024 context, FineWeb val loss 3.1375). The reward
signal is a frozen SST-2 DistilBERT sentiment classifier, and the task is to steer
continuations of IMDB reviews positive without destroying the language model underneath.

### Result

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

#### Same prompt, same sampling noise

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

### Stage 0: domain adaptation

620 steps of plain LM finetuning on IMDB at lr 3e-5 (half the pretraining final LR).

| | before | after |
|---|---|---|
| IMDB val loss | 3.9048 | **3.4839** |
| FineWeb val loss | 3.1375 | 3.3026 |

The 0.165 rise on FineWeb is accepted forgetting: PPO's reference policy is the *adapted*
checkpoint, so the run never observes FineWeb drift.

### Four things that cost real time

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

### Configuration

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

---

## Stage 2: SFT → DPO on Qwen2.5-0.5B

Real preference RLHF. `HuggingFaceH4/ultrafeedback_binarized` — 57,417 pairs after a
1024-token filter — SFT on the chosen responses first, then DPO on the pairs. Full finetune
in fp32 on one A5000, no LoRA.

### Result

| | train (in-sample) | valid (held out) |
|---|---|---|
| preference accuracy | 0.947 | **0.604** |
| β × implicit reward margin | +3.27 | +0.58 |

One epoch, 3,589 optimiser steps, 1.71 h at 9,685 tok/s with `torch.compile(dynamic=True)`
(1.58× over eager). β=0.1, LR 5e-7 cosine with 3% warmup, batch 2 × 8 accumulation,
completion logprobs **summed over the sequence** — never token-mean, which is a different
objective and the most common from-scratch DPO bug.

The step-0 loss averaged **0.6889** against the theoretical −log(0.5) = 0.6931. At
initialisation the policy *is* the reference, so the margin is identically zero and the loss
must be log 2. That identity is the cheapest end-to-end test of the entire cached-reference
pipeline and it costs one training step: a wrong reference checkpoint, a misaligned cache or a
quantised one all surface here as a step-0 loss that is not log 2.

On prompts inside a 0.5B model's competence, DPO terminates on `<|im_end|>` 10/10 against
SFT's 9/10, with 8-gram repetition 0.3% against 4.7%. It reliably stops, and it stops looping.
On prompts outside its competence — translation into Norwegian, recall of specific entities,
multi-turn protocols — both models fail and DPO's failures are *longer*, so the prompt set
decides the verdict. `DPO/generate_samples.ipynb` holds a vetted set and the reasoning behind
it.

SFT is worth one epoch and no more. Epoch 0 gives val NLL 1.3108 against 1.3545 for the base;
epochs 1 and 2 give 1.3231 and 1.3792, and epoch 2 is worse than the untrained model while
train loss keeps falling. NLL also understates what SFT buys: the base model stops on
`<|im_end|>` for 0/4 prompts, SFT for 4/4.

### Three things that cost real time

**The reference logprob cache must be computed in fp32.** π_ref is frozen, so the completion
logprobs are computed once up front — one live model at train time instead of two, and two
forwards per batch instead of four. But bf16 `log_softmax` plus a bf16 sum quantised the
summed logprobs by up to **4.562 nats**: an 8-bit mantissa gives about 1-nat spacing near −500
and 4 nats near −2000. A *cached* error is a frozen per-example bias rather than averaging
noise, so it never washes out. There is a second reason beyond precision — bf16 matmul
reduction order depends on tile shape and padding, so a row's logprob shifts depending on
which batch it travelled in, which makes the cached value ill-defined.

**`train_sft` is byte-identical to `train_prefs.chosen`** — 61,124 of 61,124 prompts shared,
and the SFT target is literally the chosen response of every DPO training pair. So the
reference model has memorised the chosen side of the training pairs, while `test_prefs` is
disjoint from both. Reference per-token logprob on chosen is −1.0481 on train against −1.2630
on valid; on rejected it matches (−1.4066 against −1.4298), because rejected text was never
trained on either.

That inflation changes the sign of the *summed* reference log-ratio, **+10.61 on train against
−44.72 on valid**, and the cause splits exactly. Writing `pt` for a row's per-token mean
logprob, `ref_log_ratio = n_c·(pt_c − pt_r) + (n_c − n_r)·pt_r` — a quality term and a length
term, holding per row to 1e-6:

| | train | valid |
|---|---|---|
| quality `n_c·(pt_c − pt_r)` | +80.39 | +31.02 |
| length `(n_c − n_r)·pt_r` | −69.78 | −75.74 |
| reference log-ratio | **+10.61** | **−44.72** |

The length term barely moves; the quality term loses 49.4 nats, which is the leakage
arithmetic closing — chosen inflated 0.2149 nats/token against rejected's 0.0232, a net
advantage shift of 0.1917 over ~265 completion tokens. **The positive sign on train is
manufactured by SFT.** Without the leakage train would look like valid, where the length
penalty wins: chosen completions run 34 tokens longer and `corr(ratio, n_c − n_r)` is −0.741,
so when the preferred answer is the longer one the reference ranks it *below* the rejected one
four times out of five. Two cautions on the sign — it is the residual of two near-cancelling
~75-nat terms, and the means are tail-dominated (medians are only +9.30 and −9.16).

**What this does and does not explain.** It makes train and valid DPO *loss* incomparable,
because the reference sits somewhere different on each split. It does **not** explain the
0.947-vs-0.604 accuracy spread *through the log-ratio level*. Accuracy tests
`pi_log_ratio > ref_log_ratio`, where the reference log-ratio appears on both sides and
cancels, leaving `drift_c·n_c − drift_r·n_r > 0` — how far the policy *moved*, not where the
reference *sat*, so its absolute level is irrelevant.

**The leakage does explain the spread, through the dynamics instead.** A withheld-slice
baseline settled it: the run was repeated with 2,000 of 57,417 `train_prefs` pairs excluded
from DPO training, then evaluated on those and on `test_prefs`.

| | withheld `train_prefs` | `test_prefs` |
|---|---|---|
| accuracy | 0.8995 | 0.6131 |
| per-token drift chosen | −0.1707 | −0.2868 |
| per-token drift rejected | −0.4322 | −0.4248 |
| frac chosen logp down | 0.7015 | 0.9761 |

`test_prefs` reproduces the original 0.604. Holding rows out of DPO costs only 0.0475 of the
0.3429 spread — 14%. The other 86% is not distribution shift either: the two splits match on
score_chosen (7.825 vs 7.846), score_rejected (5.954 vs 6.029), score-gap deciles, chosen
chars (1295 vs 1334) and completion tokens (266/233 vs 271/234), with zero `prompt_id` overlap.
What differs is SFT exposure alone — 100% of `train_prefs` chosen completions appear in
`train_sft` against 3.2% of `test_prefs`. **Holding a row out of DPO does not hold it out of
SFT**, and the policy is initialised from the SFT checkpoint.

Matching on reference confidence does not close the gap: nearest-neighbour matching on
reference per-token chosen logp (1,985 rows to within 0.02 nats, both means −1.0375) still
gives 0.9008 against 0.6484, chosen drift −0.1672 against −0.3487. That is expected — a
`test_prefs` row at −1.04 is intrinsically predictable text, while a withheld row at −1.04 may
be memorised text. The effect is in how the chosen side *moves*, not in where the reference
sits, which is why the cancellation algebra above is correct and the conclusion it was used to
deny is nonetheless true. Right conclusion, wrong mechanism.

Two consequences. **A withheld `train_prefs` slice is not a valid held-out set for this
pipeline** — SFT has seen its chosen text — so `test_prefs` is the only clean one short of
retraining SFT. And whether SFT memorisation is the whole 86% needs an SFT rerun withholding
the same rows, which has not been done. The leakage itself is the standard Zephyr /
alignment-handbook recipe, so it is not a setup error.

**DPO builds its margin by suppression, and only half of that generalises.** Per-token drift
of the policy away from the reference:

| | chosen | rejected |
|---|---|---|
| train | −0.1501 | −0.4021 |
| valid | −0.2716 | −0.4111 |

The rejected column matches across splits: pushing rejected responses down transfers almost
perfectly. The chosen column nearly doubles — **97.2% of held-out chosen completions became
less likely under the policy than under the reference**. The margin exists because both sides
fall and rejected falls faster. Total weight drift over the epoch is 0.0546% relative RMS, so
DPO moves the policy very little; the 27.6-nat margin comes from summing small per-token
shifts over hundreds of tokens. An RPO-style NLL term on the chosen completion is the standard
fix, and it is the next experiment.

One more trap worth naming: **DPO valid loss rises while valid accuracy improves** — 0.693 →
0.849 against 0.500 → 0.604. `−logsigmoid` is convex and the margin distribution is wide (p1
−48.5, p50 +4.8, p99 +66.4), so the worst 5% of pairs carry 25.5% of the loss. Select
checkpoints on preference accuracy, not on DPO valid loss.

---

## Stage 2b: an explicit reward model on the same pairs

A scalar Bradley-Terry head on Qwen2.5-0.5B's last non-pad hidden state, `L = −logsigmoid(r_c − r_r)`,
trained on the same 57,417 pairs. Two arms differing in one line: the body initialised from
stage 2's SFT checkpoint (**RM-sft**) or left at raw pretrained Qwen (**RM-base**).

### Result

| model | held-out pairwise accuracy |
|---|---|
| **RM-base** | **0.7351** |
| RM-sft | 0.7309 |
| best DPO arm, implicit reward | 0.6146 |
| mean of 10 DPO arms | 0.6051 (sd 0.0076) |

1,723 steps, 55 min at 17,533 tok/s. Ties are 13.3% of held-out pairs and both arms score
0.506–0.510 on them — within one SE of chance, so the 0.9334 accuracy ceiling that follows
from annotator ties is real and measured, not assumed. Accuracy on resolvable pairs is 0.7716.

**The +0.12 over DPO is mostly a length artefact.** The RM's reward correlates with response
length at +0.25; every DPO arm correlates at −0.31 to −0.46 and scores *below chance* when the
chosen response is the longer one. UltraFeedback's chosen responses are longer 55% of the time,
so the two models' opposite biases decide the comparison:

| subset | n | RM-base | best DPO arm | difference |
|---|---|---|---|---|
| all pairs | 1,884 | 0.7362 | 0.6146 | +0.122 (p = 6e-18) |
| \|Δlen\| < 25 tokens | 379 | 0.6702 | 0.6464 | +0.024 (p = **0.47**) |
| rejected longer | 811 | 0.6634 | 0.7744 | **−0.111** (p = 5e-09) |

Away from length, at this scale, they are a coin flip. The mechanism on the DPO side is the
chosen-logprob suppression already measured in stage 2: the implicit reward is a *sum* over
tokens, so an average per-token decline accumulates with length and penalises long responses.

**The SFT initialisation buys nothing and costs a contaminated metric.** The two arms are
statistically indistinguishable held out (paired McNemar over 312 discordant examples,
p = 0.336). But `train_sft` IS `train_prefs.chosen`, so RM-sft's body arrived pre-fitted to the
chosen half of its own training set:

| | `train_prefs` | held out | gap |
|---|---|---|---|
| RM-sft | **0.9246** | 0.7266 | +0.198 |
| RM-base | 0.8259 | 0.7362 | +0.090 |

Difference in differences **+0.108** (p = 2e-17). A reward-model accuracy read off `train_prefs`
in this pipeline is ~20 points optimistic. Initialise the RM from the base model.

**The RM has a measurable length bias and it is not fixable post hoc.** On the 251 pairs where
annotators recorded no quality difference — so a length-blind model must sit at chance whichever
side is longer — both arms prefer the longer response by ~0.29 in accuracy terms (z = 4.6).
That prices out at +0.0028 reward per token, so across curated response pairs **~400 appended
tokens buy as much reward as one median true preference step**. Subtracting a fitted `β·len` does
not fix it: β fitted on `train_prefs` is 3–11× too small because memorisation suppresses the
slope, and even an oracle β costs 3 points of accuracy and 2 points of *length-balanced*
accuracy, so the linear term carries real signal as well as bias. The training data's own
length-label correlation is only 0.548, and on tied pairs it points the other way — the model
amplified a weak cue rather than inheriting it, which is shortcut learning and needs a
representation-level fix, not reweighting.

**But optimising against the RM makes completions shorter, not longer.** Best-of-n over 140
held-out prompts × 32 SFT samples, scored by RM-base:

| n | KL (nats) | E[reward] | E[length] | E[terminates] | E[8-gram rep] |
|---|---|---|---|---|---|
| 1 | 0.00 | −0.367 | 246.1 | 0.6652 | 0.0060 |
| 8 | 1.20 | +1.141 | 227.1 | 0.7719 | 0.0028 |
| 32 | 2.50 | **+1.744** | **219.4** (−10.9%) | **0.7857** | **0.0023** |

Reward rises by 1.90 median preference steps for 2.5 nats while length *falls*. Not a
termination artefact: among terminated samples only, within-prompt, corr(reward, length) is
−0.1042 and the median per-prompt slope is −0.00123 reward/token — opposite in sign to the
+0.00282 above, at about half the magnitude.

Both measurements are right; they are slopes along different directions. The tie-pair β compares
two complete curated responses at matched annotator score, where length co-varies with
thoroughness. Best-of-n compares 32 samples from one weak 0.5B policy at temperature 1.0, where a
longer sample is longer because it rambled — and the RM's coherence and termination features
punish that harder than its mild taste for length rewards it. So **the direction of a reward
model's length bias is a property of the reward model and the distribution being optimised over,
not of the reward model alone.**

Which makes this RM safe as a best-of-n filter and still unproven as an optimisation target:
best-of-n only reweights what the policy already emits, while PPO moves the support, and the
tie-pair exploit lives in a direction this policy's sampling noise barely reaches. A length
penalty and KL control still stand for any PPO run.

**The reward column above is decoration, and an independent judge confirms the result anyway.**
Reward had to rise with n: best-of-32 selects `argmax RM(y)` and then reports `RM(y)`. A random
scalar with the same within-prompt spread (sd 1.143) reproduces the entire curve — +1.997 at
n=32 against the measured +1.744 — so a randomly initialised head would have looked just as
good. The columns a random selector cannot fake are termination, repetition and length.

So the completions were judged by `Qwen2.5-7B-Instruct`, reading verdict logprobs in both
presentation orders, ties scored 0.5:

| | win rate | SE | z vs 0.5 |
|---|---|---|---|
| null control (n=1 vs an independent n=1) | 0.4694 | 0.0230 | −1.33 |
| **best-of-32 vs n=1** | **0.6694** | 0.0235 | **+7.22** |

The null control is the load-bearing row — it shares the entire code path with the main
comparison and its true value is exactly 0.5, so it measures the harness's floor rather than the
completions. Best-of-32 wins 106 of 140 prompts, hard verdicts give 0.6982, and length-matching
barely moves it (0.6571 at `|Δlen| < 50`). The judge disagreed with itself across the two
orderings on 36% of prompts, which is why both orders are mandatory and not a precaution.

Best of all, **`corr(judge score, RM margin) = +0.3335`** — split at the median margin, the judge
win rate is 0.600 where the RM was barely confident and 0.750 where it was confident. The RM's
scalar tracks quality that a 7B judge independently recognises, which is the one claim the
+1.744 could never have supported.

**And the gain survives on a policy that is already aligned.** Repeating the whole thing on the
best DPO arm, judged on the same 140 prompts through the same harness:

| comparison | win rate | z |
|---|---|---|
| SFT best-of-32 vs SFT n=1 | 0.6681 | +7.15 |
| **DPO best-of-32 vs DPO n=1** | **0.6350** | **+5.59** |
| DPO n=1 vs SFT n=1 | 0.6461 | +6.04 |
| **DPO best-of-32 vs SFT n=1** | **0.7662** | **+12.99** |
| null control | 0.4701 | −1.30 |

Filtering against the RM still buys a large, significant improvement after DPO has optimised on
the same preference data, and paired against the SFT-side gain the difference is −0.033 ± 0.033.
So the RM carries signal the DPO objective never extracted, rather than merely repairing the SFT
policy's failure modes — which is what makes PPO against it worth running. Treating the win rates
as Bradley-Terry logits, chaining the measured gains predicts 0.761 against 0.767 observed.

Two things to hold alongside it. DPO made the policy 17% more verbose and *less* likely to
terminate (288 vs 246 tokens, 0.534 vs 0.665) — textbook DPO length inflation, visible before any
scoring. And its pool is censored at 46.6% against SFT's 33.5%, so more of best-of-n's value on
the DPO side is termination repair, which means −0.033 is better read as an upper bound on how
well the gains stack than as proof they stack perfectly.

### Two architecture details that are not cosmetic

**The head must have `bias=False`.** The bias has *exactly* zero gradient under a
Bradley-Terry loss — measured `|grad b| = 0.0e+00` against `|grad w| = 0.21` — because the loss
sees only `r_c − r_r` and the bias cancels. Reward is unidentified up to an additive shift, so
never report a mean reward; margins and accuracies only. The scale *is* identified.

**Head init scale decides the first step.** `1/sqrt(hidden_size)` starts the run at a loss of
2.97, not log 2, because the scored hidden states have RMS 9.6 rather than 1 — the final RMSNorm
has a learned weight of RMS 7.12. `std=0` gives exactly log 2 and zero gradient into the body,
since `dL/dh ∝ w`. Usable range is 1e-4 to 1e-3, and then the step-0 loss is log 2, which is the
same end-to-end check stage 2 uses and catches a wrong checkpoint, a bad init and a pooling index
on a pad token in one training step.

---

## Repository

```
model.py                     model + PolicyWithValue + KV cache + checkpoint I/O
PPO/prepare_dataset.ipynb    tokenize IMDB
PPO/imdb_adapt.ipynb         stage 0: domain adaptation
PPO/RLHF.ipynb               stage 1: rollout, reward, GAE, PPO loop, evaluation
DPO/SFT.ipynb                stage 2: SFT on UltraFeedback's chosen responses
DPO/get_ref_logp.ipynb       stage 2: cache the frozen reference's completion logprobs
DPO/dpo.ipynb                stage 2: DPO loss, training loop, reward-accuracy eval
DPO/generate_samples.ipynb   stage 2: SFT vs DPO generations on a vetted prompt set
DPO/RewardModel.ipynb        stage 2b: Bradley-Terry reward model, SFT-initialised arm
DPO/rm_base_train.py         stage 2b: the base-initialised arm (the one to use)
DPO/bon_generate.py          stage 2b: best-of-n sampling from the SFT policy
DPO/bon_score.py             stage 2b: score the pool, exact best-of-k order statistics
DPO/bon_judge.py             stage 2b: pairwise judge with a null control, both orders
DPO/bon_judge_cross.py       stage 2b: the SFT/DPO x n=1/best-of-32 grid
RLHF_HANDOFF.md              full working notes and every measurement, per stage
```

`model.py` is shared by both stages. `PolicyWithValue` wraps an already-loaded `Transformer`
and adds a zero-initialised value head on the shared trunk, which keeps the policy's
state-dict keys unchanged so the adapted checkpoint loads without remapping.

The KV cache carries one trap worth naming: a stale cache silently breaks causality, so
`use_cache` defaults to `False` and the cached path asserts `query.shape[2] == 1`. Without
that assert, passing a full sequence on a cached call broadcasts RoPE's position tensor
instead of erroring, rotating every position by the same angle — wrong logits, no exception.

## Running it

Checkpoints are gitignored — 1.4 GB each for stage 1, 5.5–5.9 GB for stage 2. To rebuild:

1. Train or download the 124M policy from
   [llama-from-scratch](https://github.com/CloudedLeopard17/llama-from-scratch) —
   weights at [huggingface.co/Neeraj17/llama-124m-fineweb](https://huggingface.co/Neeraj17/llama-124m-fineweb).
2. `PPO/prepare_dataset.ipynb` — tokenize IMDB's `unsupervised` split (50k unlabeled
   reviews) into `data/tokenized_imdb.bin`.
3. `PPO/imdb_adapt.ipynb` — stage 0, produces `model_states_imdb_adapt/best_model.pth`.
4. `PPO/RLHF.ipynb` — stage 1, PPO plus the evaluation cells.

Stage 2 is independent of stages 0–1 and needs none of the above — it starts from the
HuggingFace Qwen2.5-0.5B checkpoint:

1. `DPO/SFT.ipynb` — SFT on `train_sft`, writes `model_states_dpo_sft/`. Keep epoch 0.
2. `DPO/get_ref_logp.ipynb` — caches the reference logprobs to `ref_logp_{train,valid}.npz`.
   Both caches are committed, so this is only needed if the SFT checkpoint changes.
3. `DPO/dpo.ipynb` — DPO, writes `model_states_dpo/`. Check that the step-0 loss is near
   0.6931 before letting it run.
4. `DPO/generate_samples.ipynb` — SFT vs DPO generations side by side.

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
