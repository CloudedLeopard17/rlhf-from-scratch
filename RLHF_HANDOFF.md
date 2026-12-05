# RLHF project — handoff

Scoping, measured budget and results, carried over from the LLaMA-from-scratch build.
Stages 0 and 1 completed 2026-11-11 (section 8), stage 2 completed 2026-11-30 (section 9).
Sections 1-7 are the original plan and the numbers that were expensive to derive; they are
kept as written, so where a prediction was later measured the result section says so.

Measured 2025-10-29/30 on this workstation. All timings are one RTX A5000 (GPU 1),
`gym` conda env, torch 2.14.0+cu130, transformers 5.2.0.

---

## 1. Starting assets

| | |
|---|---|
| policy candidate | `model_states_tiny_fineweb/best_model.pth` — 124.67 M, 32k vocab, 1024 ctx, val 3.1375 |
| smaller option | tier-1 TinyStories, 41.56 M, 16k vocab, 512 ctx |
| tokenizer | `tokenizer/tokenizer.json` (32k ByteLevel BPE) — **fixed, see §6** |
| reward model | `distilbert-base-uncased-finetuned-sst-2-english` — already in the HF cache |
| hardware | 2× A5000 24 GB, **no NVLink** (measured DDP 1.73×, not 2×) |
| not installed | `trl`, `peft`, `accelerate`, `bitsandbytes`, `vllm`, `flash-attn` |

Published: [github.com/CloudedLeopard17/llama-from-scratch](https://github.com/CloudedLeopard17/llama-from-scratch),
[huggingface.co/Neeraj17/llama-124m-fineweb](https://huggingface.co/Neeraj17/llama-124m-fineweb)

---

## 2. The staged plan

| stage | policy | reward | algorithm | why |
|---|---|---|---|---|
| **0** | own 124 M | — | LM finetune on IMDB text | get rollouts in-distribution for the classifier |
| **1** ✅ | own 124 M | SST-2 DistilBERT | **PPO** | done 2026-11-11: 50% → 97% positive, section 8 |
| **2** ✅ | Qwen2.5-0.5B | implicit (no RM) | SFT → **DPO** | done 2026-11-30: section 9 |
| **2b** ✅ | Qwen2.5-0.5B | **explicit** Bradley-Terry RM | reward modelling | done 2026-12-04: section 9b |
| 3 (optional) | 0.5–3 B + LoRA | verifiable (correctness) | GRPO | no RM, no critic; GSM8K |

**Stage 1 deliberately has no SFT step.** SFT buys output format, a policy the RM can grade,
and the KL anchor. Sentiment-steered continuation needs none of those: the format is "keep
writing this review", a sentiment classifier is meaningful on any fluent English, and the
base model is a fine KL anchor. Ziegler et al. 2019 ran PPO directly on pretrained GPT-2 for
this reason. Stage 2 is where SFT becomes non-negotiable.

**Stage 2 shipped without a reward model.** The row above originally read `SFT → RM → DPO`,
which contradicted §3: DPO's reward is implicit in the policy-vs-reference log-ratio, so no RM
is trained and none is needed. An explicit RM on the same pairs was still worth building as a
*baseline* for the implicit reward's 0.604 held-out accuracy (§9), and §9b now reports it: it
beats the implicit reward by 0.12 raw and by nothing once length is controlled. Still not a
dependency — a measured baseline.

Datasets for stage 2: `HuggingFaceH4/ultrafeedback_binarized` (~62k pairs, the DPO standard),
`Anthropic/hh-rlhf` (161k, the original), `stanfordnlp/SHP`. SFT: `HuggingFaceTB/smoltalk`,
`HuggingFaceH4/ultrachat_200k`, `databricks/databricks-dolly-15k`.

---

## 3. Why 124 M is the right stage-1 policy

Not a compromise. GPT-2 small — 124 M, web-text pretrained, 1024 ctx — is the model in the
canonical RLHF teaching code, and that is this model feature for feature. The limit is the
*reward*, not the size: a base model with no SFT gives almost no gradient on "helpfulness",
so stage 1 uses a style-level reward it can actually move.

Honest caveat: outputs stay unimpressive at 124 M. You see the reward rise and the KL
constrain it — that's the lesson — but not a model anyone would want to talk to.

### Model-size ceiling (analytic: 16 B/param trainable, 2 B/param frozen bf16)

Assumes a **shared value trunk** (one forward returns logits and values); a separate critic
network would double the trainable cost.

| policy | PPO fixed (policy+ref+RM) | verdict |
|---|---|---|
| 124 M | ~2.4 GB | trivial |
| 0.5 B | ~9 GB | comfortable |
| 1 B | ~22 GB | no room for activations → LoRA |
| 3 B+ | — | LoRA only |

DPO drops the RM, the critic and the rollouts, leaving policy + ref: full-finetune to ~0.5 B
comfortably, ~1 B tight, LoRA to 3–7 B (the frozen base doubles as the reference — disable
the adapter and you *have* the ref, so no second copy).

---

## 4. Measured stage-1 budget

### Fixed memory

| component | adds | running |
|---|---|---|
| policy + value head, fp32 | 476.6 MiB | 476.6 MiB |
| frozen reference, bf16 | 249.1 MiB | 725.7 MiB |
| reward model (67 M, bf16) | 130.7 MiB | 856.4 MiB |
| AdamW moments | 980.1 MiB | **1836.5 MiB** |

1.79 GiB resident between steps (grads freed by `set_to_none=True`). The value head is
**768 parameters** — sharing the trunk is what keeps this small. The number that actually
constrains sizing is the 7.35 GiB measured peak below, dominated by activations and logits.

### Recommended config

**B=256, prompt 32, response 64, optimize microbatch 64, 4 PPO epochs**
→ **~3.14 s/step, 7.35 GiB peak, 19.1 steps/min, ~4,900 episodes/min**

### Why B=256: cached decode is flat until exactly there

| rollout B | ms/decode step | tok/s | vs B=16 |
|---|---|---|---|
| 16 | 11.13 | 1,437 | 1.00× |
| 64 | 11.15 | 5,738 | 1.00× |
| 128 | 11.23 | 11,401 | 1.01× |
| **256** | **11.83** | **21,635** | **1.06×** |
| 384 | 13.65 | 28,122 | 1.23× |
| 512 | 17.32 | 29,563 | 1.56× |

16× the batch for 6% more time. Same launch-latency-bound regime the README documents for
batch-1 decode, read from the other side: a *small* PPO batch is pure waste. Past 256 the
curve bends — B=512 buys 37% more throughput for 56% more latency.

### Full step grid (measured)

| B | Tp | Tg | micro | epochs | step_s | peak GiB | steps/min |
|---|---|---|---|---|---|---|---|
| 256 | 32 | 64 | 32 | 4 | 3.213 | 4.90 | 18.7 |
| **256** | **32** | **64** | **64** | **4** | **3.061** | **7.35** | **19.6** |
| 256 | 32 | 64 | 64 | 1 | 1.501 | 7.35 | 40.0 |
| 256 | 64 | 96 | 64 | 4 | 4.941 | 10.37 | 12.1 |
| 256 | 32 | 128 | 64 | 4 | 5.412 | 11.09 | 11.1 |
| 128 | 32 | 64 | 64 | 4 | 1.934 | 7.35 | 31.0 |
| 512 | 32 | 64 | 64 | 4 | 5.791 | 7.35 | 10.4 |

(Add ~0.08 s to each for the tokenizer bridge in §6, which these runs stubbed out.)

Phase split at 4 epochs: **optimize 2.08 s (68%), rollout + scoring 0.98 s (32%)**.
Generation is not the bottleneck at these lengths. Response length scales roughly linearly.

### Wall clock

| | |
|---|---|
| 200 steps (where TRL's IMDB example converges) | ~10 min |
| 1,000 steps | ~51 min |
| 1 hour | ~12 IMDB epochs |

**Use the second GPU for a second experiment, not DDP.** PPO's real difficulty is
hyperparameter sensitivity — the KL coefficient above all — so two independent runs at 1.0×
beat one run at 1.73×. At 7.35 GiB both fit with room to spare.

---

## 5. Code changes needed before stage 1

In rough order of importance.

1. **Chunk the KL / old-logprob pass.** This is the only thing that will OOM you, and it's
   the vocab-sized logits tensor, not the model. At B=512, T=288 a full-batch
   `log_softmax(...float())` wants 8.79 GiB of bf16 logits plus a 17.58 GiB fp32 copy.
   Chunking is free:

   | ref pass, B=512 T=160 | time | peak |
   |---|---|---|
   | full batch | — | OOM (tried to allocate 10.4 GB) |
   | chunked, micro=64 | 0.536 s | 3.76 GiB |

   Gather the sampled-token logprobs inside each chunk, discard the logits. Never hold
   `B × T × 32000` for the whole batch.

2. **Value head on a shared trunk.** Add `trunk()` returning hidden states after the final
   norm, then `nn.Linear(dim, 1, bias=False)` beside `projection`. One forward → logits and
   per-token values. 768 extra params vs a second 124 M network.

3. **Parallel prefill in the rollout path.** `batched_generate` walks positions 0…Tp one
   token at a time before generating. Measured gain from prefilling the prompt in one
   forward: **1.48× at prompt 32, 2.59× at prompt 128, 1.91× at 256/128.** This was
   deferred during the LLaMA build; on the PPO critical path it stops being optional.

4. **Return per-token logprobs from `generate`.** Gather `log_softmax(logits)` at the sampled
   ids *during* the rollout. PPO's ratio needs the logprob under the policy that generated
   the sample — recomputing afterwards is wasteful and wrong once the policy has moved.

5. **Fixed-length prompts** (sample a fixed 32-token window per review). Left-padding needs
   a padding mask, and `is_causal=(query.shape[2]==key.shape[2])` is True on the prefill —
   PyTorch rejects the combination outright:
   `RuntimeError: _scaled_dot_product_attention: Explicit attn_mask should not be set when is_causal=True`
   (verified). For ragged prompts later: pass a combined causal+padding mask and force
   `is_causal=False`. RoPE already takes explicit `positions`, so the offset is handled.

6. **Sampling, not greedy** — temperature + top-p/top-k on the existing decode path. PPO
   needs exploration.

7. **A frozen reference** — `copy.deepcopy(base).eval()`, `requires_grad_(False)`, bf16.

Also: cast the reward model to bf16. fp32 costs 4.8× for nothing (0.053 s vs 0.011 s at
B=256, T=29).

---

## 6. Tokenizers — two separate issues

### The policy tokenizer is not a choice

It is welded to the checkpoint. The embedding table is `32000 × 768` indexed by token id;
row 8460 means `' movie'` because that's what the BPE assigned during 107k steps. A new
tokenizer produces different merges, so every embedding row points at a different string and
the checkpoint is noise. **Use `tokenizer/tokenizer.json`** — including for the stage-0 IMDB
packing, however much better an IMDB-fitted tokenizer would compress reviews. Stage 2 is the
same rule inverted: a pretrained base ships with its tokenizer and you use that one.

### The reward model's tokenizer *is* a real problem

| | vocab | scheme |
|---|---|---|
| policy | 32,000 | ByteLevel BPE |
| DistilBERT RM | 30,522 | WordPiece |

Same id, unrelated strings — id 1000 is `' dep'` vs `'"'`; id 5000 is `'espite'` vs
`'knight'`; id 20000 is `' possesses'` vs `'chunk'`. So you must **decode with the policy
tokenizer, re-encode with the RM's**:

```python
texts = ptok.decode_batch([s.tolist() for s in seq])
enc   = rtok(texts, return_tensors='pt', padding=True,
             truncation=True, max_length=256).to(dev)
logits = rm(**enc).logits
reward = logits[:, 1] - logits[:, 0]
```

Cost at B=256, T=96: decode 0.010 s, encode 0.066 s, RM forward 0.035 s (bf16).

**Do not feed policy ids to the RM with a clamp.** Measured on one clear positive and one
clear negative:

| | clamp ids | decode → re-encode |
|---|---|---|
| positive | −3.377 | **+9.063** |
| negative | −3.860 | **−8.424** |
| separation | **0.483** | **17.487** |

The failure mode is insidious: not noise but a near-constant −3.6, which reads as a flat
reward. Advantages collapse, the policy drifts on the KL term alone, and every loss curve
looks healthy while nothing is learned.

Three details: score **text, not tokens** (that's the correct semantics — you're rewarding
the string a reader sees); set `max_length` comfortably above Tp+Tg or the policy learns to
dump garbage past the truncation point; and score **prompt+response together** for sentiment
(a continuation's sentiment isn't defined without its opening).

---

## 7. Stage 0: IMDB domain adaptation

~4 minutes. Not SFT — a plain LM finetune so rollouts are in-distribution for the
classifier. This is why `lvwerra/gpt2-imdb` exists rather than the recipe using plain
`gpt2`.

### Data

`stanfordnlp/imdb`, **`unsupervised` split** (50k unlabeled reviews, ~15 M tokens). Pack
with `<|endoftext|>` separators into `./data/tokenized_imdb.bin` (uint16) via
`tokenize_dataset.ipynb`. **Shuffle reviews before packing** — the validation holdout is the
contiguous tail of the file.

**Use `unsupervised`, not `train`.** PPO prompts come from the `train` split; adapting on the
same reviews means the policy has partly memorized their continuations and the reward
measures recall, not steering.

### CFG

```python
ddp = False                      # 590 steps; not worth the PCIe all-reduce

data_path: str = './data/tokenized_imdb.bin'
experiment_name: str = "imdb_adapt"
valid_size: int = 500_000        # was 20_000_000 -- see landmine below

# architecture unchanged: must match the checkpoint exactly
max_seq_len = 1024; dim = 768; n_layers = 12
n_heads_q = 12; n_heads_kv = 4; dropout = 0.0
multiple_of = 256; ffn_multiplier = None; norm_eps = 1e-6

state_dir: str = "model_states_imdb_adapt"
init_from: Optional[str] = "model_states_tiny_fineweb/best_model.pth"   # new flag
last_state: Optional[str] = None

batch_size_train = 24; batch_size_valid = 32
valid_batches: Optional[int] = None   # whole val set is only 15 batches
n_epochs = 1

init_lr: float = 3e-5
min_lr: float = 3e-6
warmup_steps: int = 30
max_steps: int = 590
valid_every_steps: int = 50
weight_decay = 0.1; betas = (0.9, 0.95)
```

**`init_lr = 3e-5`**: pretraining peaked at 6e-4 and annealed to 6e-5. Starting above where
the cosine ended re-energizes weights the schedule spent 107k steps settling — that's the
catastrophic-forgetting path. Half the final LR moves without undoing.

**`max_steps = 590`**: single GPU at 24 × 1024 = 24,576 tok/step; ~14.5 M train tokens after
the holdout. Recompute from the real `.bin`: `len(data) // 24576`. At 76,595 tok/s ≈ 3 min.

**`warmup_steps = 30`, `valid_every_steps = 50`**: the defaults (1000 each) both exceed
`max_steps`, so the LR would never leave warmup and validation would never fire.

### Two landmines

1. **`valid_size = 20_000_000` against a ~15 M-token corpus leaves 0 training tokens** and
   `Dataset.__len__` returning −1 (verified). Must come down to ~500k.

2. **`last_state` is the wrong resume mechanism** — it also restores the optimizer state and
   sets `global_step = 107123`, which is `>= max_steps`, so the run exits immediately. Need
   weights-only init. In `main()`, after `model.to(device)` and before the `last_state`
   block:

   ```python
   if args.init_from is not None:
       assert args.last_state is None, "init_from and last_state are mutually exclusive"
       d, f = os.path.split(args.init_from)
       load_model(model, f, d)
       if args.master_process:
           print(f"init weights from {args.init_from} (fresh optimizer, step 0)")
   ```

   Reuses `load_model`, which already touches only `model_state_dict` and already unwraps
   DDP/compile — no new imports.

### Verification

1. **IMDB val loss drops** — a few tenths. The starting value may already be below 3.1375
   since reviews are a narrower distribution than FineWeb; watch the delta, not the absolute.
2. **FineWeb val loss barely moves** — re-evaluate on `tokenized_fineweb.bin`'s validation
   tail against 3.1375. A rise of 0.05–0.15 is healthy adaptation; past ~0.4 you traded away
   general fluency and should halve the LR. This is the measurement that validates 3e-5, and
   it costs ~20 s. Log both to the same TensorBoard run.

---

## 8. Stage 1 result (PPO, complete 2026-11-11)

`PPO/RLHF.ipynb`. Policy = `PolicyWithValue` over the stage-0 adapted checkpoint; reward =
SST-2 DistilBERT log-odds; frozen bf16 reference; GAE(gamma=1.0, lam=0.95) with whitened
advantages; 4 inner epochs, B=24, Tp=32, n_gen=64. Run ended at step 48 on the 25-nat KL
ceiling, ~2 min. Checkpoint step 48.

Evaluated by the notebook's own cells 15-19: 512 prompts strided across the IMDB **test**
split (label mean 0.49), identical prompts and identical sampling noise per model.

| model | reward (log-odds) | P(positive) | KL/seq | repetition |
|---|---|---|---|---|
| reference (stage 0) | -0.013 | 49.5% | 0.00 | 17.1% |
| **PPO, step 48** | **+7.035** | **95.0%** | 27.15 | 18.7% |
| (human review text, for scale) | -0.483 | 45.9% | — | — |

The policy moves from a coin flip to near-certain positive sentiment for ~27 nats, with
repetition within 2 points of the reference's.

**The baseline is the reference model's generations, not the human review text.** Only the
generations isolate what PPO changed; the human text differs in length, source and
distribution. They happen to land close here (-0.48 vs -0.01), which makes the wrong
baseline easy to use without noticing. Seed once before the eval loop rather than per
batch — per-batch seeding correlates the batches and shifted the reference estimate by
~0.6 log-odds, enough to move it off the coin flip it should sit on.

A caution for stage 2, learned the hard way here: **IMDB is sorted by label.** `train[:12500]`
is entirely negative and `train[12500:]` entirely positive, so any contiguous index slice is a
single class. An earlier version of this section reported 67.6% -> 97.5% from `train[20000:20256]`,
which is 100% positive reviews — the paired delta was valid but the absolute levels were
inflated and the baseline was not a coin flip. Stride across the split, and check the label mean.

### What mattered, measured

- **Policy LR is 3e-6, not the stage-0 3e-5.** At 3e-5 the run self-destructs in ~12 steps:
  reward +1.0 -> -5.2, KL 0.001 -> 233 nats, value loss 5.4 -> 114, output becomes token
  salad. Diagnostic: last-inner-epoch clip fraction. 3e-5 gives 75%, 3e-6 gives 11.8%;
  healthy is 5-20%.
- **The PPO ratio is `exp(logp_new - logps)`** against the rollout's own logprobs, never
  against `ref_logps`. Using the reference is exactly right on inner epoch 1 and degrades
  monotonically after: by ~20 updates, ratio mean 26.8, 75.9% clipped, and 17.8% of positive
  advantages get zero gradient because `min()` picks the constant clipped branch.
- **The reward model saturates near +7.7 log-odds.** This sets the whole KL budget. beta=0.02
  reached the same reward as beta=0.2 (7.684 vs 7.690, paired on identical prompts) for 4x the
  KL — 102 nats against 26 — with repetition at 26.4% against an 17.8% baseline and visibly
  broken grammar. It scored worse even on its own `r - 0.02*KL` objective, 5.643 vs 7.165.
  (Those two figures come from the biased sample described above; the comparison is paired, so
  it stands, but read them as relative.) Past ~30 nats there is no
  reward left to buy, so additional KL purchases only degeneracy. beta=0.2 with the 25-nat
  ceiling is the right setting; the lesson is not "tune beta" but "stop when reward plateaus".
- **Log `Gen/repetition`.** It caught the degradation (18% flat through step 43, then 27, 28,
  31% as KL passed 40 nats) ahead of anything KL-based. KL is a proxy for damage; repetition
  measures it.
- **Checkpoint on `r - beta*KL`, not raw reward.** Raw reward rises monotonically with KL, so
  it always selects the most divergent model in the run.
- Memory at B=24 is 4.36 GiB peak, 1.2-2.5 s/step. The slope is 0.104 GiB/sequence on top of
  0.93 GiB fixed, so B=256 needs ~27.5 GiB and does require the microbatching in section 4;
  B=64 fits in ~7.6 GiB, matching the section-4 figure.
- Value loss never drops below ~5 and the critic stays weak. Giving `v_head` its own param
  group (lr 1e-3, no weight decay) moved end-of-rollout value loss 5.44 -> 3.51 without
  changing policy drift. Not applied in the final run.

---

## 9. Stage 2 result (SFT + DPO, complete 2026-11-30)

Policy Qwen2.5-0.5B, `HuggingFaceH4/ultrafeedback_binarized`, full finetune in fp32 on one
A5000. No `peft`, no `trl` — §3's "full-finetune to ~0.5 B comfortably" held.

### SFT (`DPO/SFT.ipynb`)

`train_sft`, 3 epochs. Epoch 0 wins and the rest overfit:

| epoch | val NLL | val ppl |
|---|---|---|
| base, untrained | 1.3545 | 3.870 |
| **0** | **1.3108** | **3.709** |
| 1 | 1.3231 | 3.755 |
| 2 | 1.3792 | 3.972 |

Epoch 2 is worse than the untrained base while train loss fell 1.2953 → 0.8776. **One epoch is
the whole budget.** Val NLL also understates the gain: the base stops on `<|im_end|>` for 0/4
prompts (mean 160 tokens, degenerate), SFT for 4/4 (mean 58). Judge SFT by generation, not NLL.

### Reference logprob cache (`DPO/get_ref_logp.ipynb`)

π_ref is frozen, so the completion logprobs are computed once up front — 57,417 × 2 for train,
1,884 × 2 for valid. That leaves one live model at train time instead of two, and 2 forwards
per batch instead of 4.

**It must be fp32.** bf16 `log_softmax` plus a bf16 sum quantised the summed logprobs by up to
4.562 nats (mean 0.816): an 8-bit mantissa gives ~1-nat spacing near −500 and ~4 nats near
−2000. A *cached* error is a frozen per-example bias, not averaging noise, so it never washes
out across steps. There is a second reason beyond precision — bf16 matmul reduction order
depends on tile shape and padding, so a row's logprob shifts with the batch it travelled in,
which makes the cached value ill-defined. fp32 peaks at 18.53 GiB un-chunked, so the cache runs
at batch 4. Row-chunked fp32 `log_softmax` was measured at 9.84 GiB if a larger batch is ever
wanted; the `gather − logsumexp` identity does **not** help (measured identical to
`log_softmax`, both 18.53 GiB).

### DPO (`DPO/dpo.ipynb`)

| | |
|---|---|
| β | 0.1 |
| LR | 5e-7, cosine, 3% warmup |
| epochs | 1 — 3,589 optimiser steps |
| batch | 2 × 8 accumulation |
| logprobs | sequence-**summed** over the completion, never token-mean |
| grad clip | 5.0 — mean grad norm 50.8, so every step is clipped. Adam is scale-invariant, so this is the normalised-step regime, not a fault; reference recipes clip harder still |
| wall clock | 1.71 h at 9,685 tok/s — `torch.compile(dynamic=True)`, 1.58× over eager |

Batch size 2 is the ceiling, measured: 18.22 GiB peak, and 3 OOMs even with
`expandable_segments:True`. Peak tracks **tokens per side**, not rows, because the
151,936-wide vocab dominates once logits are upcast to fp32.

Step-0 loss averaged **0.6889** over the first 20 steps against the theoretical
−log(0.5) = 0.6931. At init π = π_ref, so the margin is identically zero — that identity is the
cheapest end-to-end check of the whole reference pipeline, and it is worth running before
anything else: a wrong reference checkpoint, a misaligned cache or a quantised one all surface
here as a step-0 loss that is not log 2. (It passed first time on this run -- the cache bugs
below were caught by review and by independently recomputing single rows, not by this check.)

### Result

| | train (in-sample) | valid, held out |
|---|---|---|
| reward accuracy, π ratio > ref ratio | 0.947 | **0.604** |
| loss | 0.160 | 0.849 |
| β × margin | +3.27 | +0.58 |

Generation on 10 prompts inside the model's competence: DPO terminates 10/10 against SFT's
9/10, 8-gram repetition 0.3% against 4.7%. On out-of-competence prompts — translation, entity
recall, multi-turn protocol — both models fail and DPO's failures are longer, so the prompt set
decides the verdict. `DPO/generate_samples.ipynb` holds a vetted set.

### Three things that cost real time

**`train_sft` IS `train_prefs.chosen`.** Byte-identical on 300/300 rows checked, 61,124/61,124
prompts shared; `test_prefs` is disjoint from both. So the SFT reference has memorised the
chosen side of every DPO training pair. Reference per-token logprob on chosen is −1.0481 on
train against −1.2630 on valid, while rejected matches across splits (−1.4066 against −1.4298)
because rejected text was never trained on either. Everything else about the splits is iid —
length ratio 1.147 vs 1.160, score gap 1.858 vs 1.813, ties 12.0% vs 13.3% — so the shift is
manufactured by the SFT stage, not present in the data.

The consequence is that the *summed* reference log-ratio changes sign across splits, **+10.61
on train against −44.72 on valid**, with the reference ranking chosen first on 54.3% of train
pairs but only 46.0% of valid. The cause decomposes exactly. Writing `pt` for a row's
per-token mean logprob,

```
ref_log_ratio  =  n_c·(pt_c − pt_r)  +  (n_c − n_r)·pt_r
                  └── quality ──┘      └─── length ───┘
```

which holds per row to 1e-6. Measured over the full splits:

| | train (57,417) | valid (1,884) |
|---|---|---|
| quality term | +80.39 | +31.02 |
| length term | −69.78 | −75.74 |
| reference log-ratio | **+10.61** | **−44.72** |

The length term barely moves. The quality term loses 49.4 nats, and that is the leakage
arithmetic closing: chosen is inflated 0.2149 nats/token and rejected only 0.0232, a net
advantage shift of 0.1917 which over ~265 completion tokens is 50.8 nats. Without the leakage,
train would look like valid.

Two cautions before quoting the sign. It is the residual of two near-cancelling ~75-nat terms,
so it is not a robust property of the data. And the means are tail-dominated — medians are
+9.30 and −9.16. Length is the controlling per-row variable, `corr(ratio, n_c − n_r)` = −0.741
and −0.770:

| n_c − n_r | train ratio | frac > 0 | valid ratio | frac > 0 |
|---|---|---|---|---|
| < −20 (chosen shorter) | +201.39 | 0.921 | +156.82 | 0.859 |
| within ±20 | +29.09 | 0.661 | +5.72 | 0.552 |
| > +20 (chosen longer) | −142.63 | 0.208 | −210.68 | 0.133 |

UltraFeedback's annotators prefer longer answers and a summed logprob penalises them, so when
the preferred answer is the longer one the reference ranks it below the rejected one four times
out of five.

**What this does and does not explain.** It makes train and valid DPO *loss* incomparable,
since the reference sits somewhere different on each split, and it changes the policy's
starting position. It does **not** explain the 0.947/0.604 accuracy spread *through the
log-ratio level*. Accuracy tests
`pi_log_ratio > ref_log_ratio`, and the reference log-ratio appears on both sides and cancels:

```
    (logπ_c − logπ_r) > (logπ_ref_c − logπ_ref_r)
⟺  (logπ_c − logπ_ref_c) − (logπ_r − logπ_ref_r) > 0
⟺  drift_c·n_c − drift_r·n_r > 0
```

so accuracy is a function of how far the policy *moved*, not where the reference *sat*, and is
invariant to the reference's absolute level. The one indirect channel — a confident reference
has less headroom, since logπ_c ≤ 0 — predicts the wrong sign, because less headroom on train
would *depress* train accuracy. It was also falsified directly: corr(ref confidence, chosen
drift) = −0.018 on train, the most-confident reference quartile shows the *largest* drift
(−0.3070), and in the matched reference band [−1.30, −0.90) chosen drift is −0.0448 on train
against −0.2105 held out, so the gap survives confidence matching.

**It does explain the spread, but through the dynamics.** A withheld-slice baseline settled
it, run 2026-12-02: `dpo.ipynb` replicated exactly, seeded 1234, with 2,000 of 57,417
`train_prefs` rows excluded from DPO training, 3,464 optimiser steps, 1.66 h on one A5000.
Step-0 check passed (step 1 loss 0.6936 against log 2 = 0.6931).

| | withheld `train_prefs` (n=2000) | `test_prefs` (n=1884) |
|---|---|---|
| accuracy | **0.8995** | **0.6131** |
| loss | 0.2605 | 0.8613 |
| β·margin | +2.8163 | +0.5915 |
| per-token drift chosen | −0.1707 | −0.2868 |
| per-token drift rejected | −0.4322 | −0.4248 |
| frac chosen logp down | 0.7015 | 0.9761 |
| ref per-token chosen | −1.0568 | −1.2630 |

`test_prefs` reproduces the original held-out accuracy (0.6131 against 0.6040) despite the
unreproducible shuffle order, so the two runs are comparable. The spread decomposes as:

| component | size | share |
|---|---|---|
| DPO in-sample memorisation | +0.0475 | 14% |
| `train_prefs` vs `test_prefs` split effect | +0.2864 | 86% |

So the in-sample reading above was wrong: withholding rows from DPO recovers almost nothing.
It is still true that one epoch is no defence against an in-sample reading — each row was seen
once *during* training but 0.947 was measured *after*, so the grade is in-sample regardless —
that effect is simply much smaller than the spread it was invoked to explain.

**And the split effect is not distribution shift.** The two splits are indistinguishable on
every observable measured — score_chosen 7.825 against 7.846, score_rejected 5.954 against
6.029, identical score-gap deciles (0/1/5), chosen chars 1295 against 1334, rejected chars
1120 against 1129, prompt chars 660 against 629, completion tokens 266/233 against 271/234,
and zero `prompt_id` overlap. What differs is SFT exposure, and only that:

| | chosen completion present in `train_sft` |
|---|---|
| `train_prefs` | 4000 / 4000 sampled (100%) |
| `test_prefs` | 63 / 2000 (3.2%) |

**Holding a row out of DPO does not hold it out of SFT.** The DPO policy is initialised from
the SFT checkpoint, which trained on the chosen completion of *every* `train_prefs` row,
withheld ones included — hence ref per-token chosen −1.0568 on the withheld slice, matching
the full train figure of −1.0481, against −1.2630 on `test_prefs`, while the rejected side
matches to 0.03.

Matching on that familiarity does not close the gap. Nearest-neighbour matching on reference
per-token chosen logp, 1,985 of 2,000 withheld rows matched to within 0.02 nats (matched means
both −1.0375):

| | withheld | matched `test_prefs` |
|---|---|---|
| accuracy | 0.9008 | 0.6484 |
| drift chosen | −0.1672 | −0.3487 |
| drift rejected | −0.4336 | −0.4092 |

Reweighting `test_prefs` to the withheld slice's familiarity profile gives 0.6404 against
0.6131 raw. The gap holds in every length bucket and *widens* with length — 0.849 against
0.725 under 100 chosen tokens, 0.963 against 0.504 over 500.

That matching the observable *level* fails to reproduce the effect is expected: a `test_prefs`
row at −1.04 sits there because the text is intrinsically predictable, while a withheld row at
−1.04 may sit there because SFT memorised it. Equal confidence, different cause. The effect is
in the *dynamics* — a memorised chosen completion resists the chosen-side decline, drift
−0.17 against −0.35 and frac down 0.70 against 0.98 — not in the level, which is why the
cancellation algebra above is sound and the conclusion it was used to deny is nonetheless
true.

So the 0.947/0.604 spread is stage-1 contamination of a stage-2 held-out metric. The original
claim that the split leakage explains it was right in its conclusion and wrong in its
mechanism; the retraction of the log-ratio-level mechanism stands.

**What this means for any further DPO work here.** A withheld `train_prefs` slice is **not** a
valid held-out set for this pipeline, so `test_prefs` is the only clean one short of
retraining SFT — report held-out metrics there. Whether SFT memorisation accounts for the
whole remaining 86% needs an SFT rerun withholding the same 2,000 rows, giving a reference
blind to them; that is ~1 GPU-hour of SFT plus 1.7 h of DPO and has not been done. Artefacts
from the baseline run are outside this repo, in `../RLHF-notes/data/withheld/`. The leakage
itself is the standard Zephyr / alignment-handbook recipe, so it is not a setup error.

**Valid loss rises while valid accuracy improves** — 0.693 → 0.849 and 0.500 → 0.604. Not a
contradiction: `−logsigmoid` is convex and the margin distribution is wide (p1 −48.5, p50 +4.8,
p99 +66.4), so the worst 5% of pairs carry 25.5% of the total loss. **Do not checkpoint on DPO
valid loss** — select on reward accuracy. Harmless at 1 epoch, since there is only one eval,
but wrong at 2+.

**DPO builds its margin by suppression, and only the suppression generalises.** Per-token drift
against the reference:

| | chosen | rejected |
|---|---|---|
| train slice | −0.1501 | −0.4021 |
| valid | −0.2716 | −0.4111 |

The rejected column matches across splits — pushing rejected down transfers essentially
perfectly. The chosen column nearly doubles. **97.2% of held-out chosen completions became less
likely under the policy than under the reference**, against 63.0% on train. The margin exists
because both sides fall and rejected falls faster. This is the documented DPO failure mode that
an RPO-style NLL term on the chosen completion exists to fix, and it is the obvious next
experiment.

Weight drift over the whole epoch is **0.0546%** relative RMS. DPO moves the policy very
little; the 27.6-nat implicit margin comes from summing small per-token shifts over hundreds of
tokens, not from large weight changes.

---

## 9b. Stage 2b result (explicit reward model, complete 2026-12-04)

Scalar Bradley-Terry head on Qwen2.5-0.5B's last non-pad hidden state, `bias=False`, init
`std=1e-3`. Same 57,417 filtered pairs, `test_prefs` held out. Body lr 1e-5, head lr 1e-4 in a
separate param group, wd 0.1 / 0, betas (0.9, 0.95), clip 5.0, one epoch, bf16 autocast over
fp32 masters, gradient checkpointing, `torch.compile(dynamic=True)`.

Two arms, one line apart: body from stage 2's `sft_policy.pth` (**RM-sft**) or raw pretrained
Qwen (**RM-base**). 1,723 steps, 55 min, 17,533 tok/s.

### Result

| model | held out | `train_prefs` | gap |
|---|---|---|---|
| **RM-base** | **0.7351** | 0.8259 | +0.090 |
| RM-sft | 0.7309 | **0.9246** | +0.198 |
| best DPO arm (implicit) | 0.6146 | — | — |

Ties are 251/1,884 = 0.1332, so the ceiling is 0.9334; both arms score 0.506–0.510 on the tie
subset, within 1 SE of chance, so the ceiling is measured rather than assumed. Resolvable-pair
accuracy 0.7716 / 0.7600. Paired McNemar beats all ten DPO arms, worst p = 5.7e-18.

### The SFT initialisation is the contamination (and buys nothing)

`train_sft` IS `train_prefs.chosen` (§9), so RM-sft's body arrives pre-fitted to the chosen half
of its own RM training set and to nothing on the test side. Scoring each finished checkpoint on
1,884 random `train_prefs` pairs (A) and the 1,884 `test_prefs` pairs (B), same indices for both
arms:

| | RM-sft − RM-base | discordant | p |
|---|---|---|---|
| set A | **+0.0987** | 226/40 | 1.1e-32 |
| set B | −0.0096 | 147/165 | **0.336** |

**DiD +0.1083, SE 0.0128, p = 2.2e-17.** Identical held out, hugely different in-sample. Use the
base initialisation: same accuracy, no contaminated train metric, and (below) a fittable debias.

A prequential version agrees in sign and is smaller: in a one-epoch run the running train
accuracy scores each batch *before* learning it, and pair-weighted gives gaps of +0.042 (RM-sft)
against +0.007 (RM-base). The DiD is larger because it also captures the SFT body making those
pairs easier to memorise.

### Length bias: the headline is mostly length

| | acc | chosen longer | rejected longer | r(margin, Δlen) |
|---|---|---|---|---|
| RM-base | 0.7362 | 0.8011 | 0.6634 | **+0.246** |
| best DPO arm | 0.6146 | 0.4933 | 0.7744 | **−0.442** |

Every DPO arm is anti-correlated with length and below chance where chosen is longer — the
chosen-logprob suppression of §9 read as a ranker, since the implicit reward sums per-token
log-ratios and the decline accumulates with length. The RM is biased the opposite way, and
UltraFeedback's chosen side is longer 55.5% of the time. Stratifying:

| subset | n | RM-base | best DPO | diff | p |
|---|---|---|---|---|---|
| all | 1,884 | 0.7362 | 0.6146 | +0.1215 | 5.7e-18 |
| \|Δlen\| < 50 | 640 | 0.7000 | 0.6594 | +0.0406 | 0.087 |
| \|Δlen\| < 25 | 379 | 0.6702 | 0.6464 | +0.0237 | **0.47** |
| rejected longer | 811 | 0.6634 | 0.7744 | −0.1110 | 4.5e-09 |

Length-balancing removes only a fifth of the gap (+0.1215 → +0.0984); the |Δlen| strata are the
honest cut.

The bias measured without confound, on the 251 annotator-tie pairs where there is no correct
answer: RM-base picks the longer completion 0.6508 of the time when chosen is longer and 0.3554
when rejected is longer — a **+0.2954 ± 0.064 (z = 4.64)** length preference. Regressing margin
on Δlen there gives **β = +0.00282 reward/token**, so ~**400 appended tokens ≡ one median true
preference step** (median |margin| on resolvable pairs 1.113). Median chosen completion is 220
tokens.

Note the trap: *accuracy* on ties is 0.510 and looks reassuring. It is the average of 0.651 and
0.355 and cancels exactly the effect being looked for. Report the signed preference between the
two halves.

**Post-hoc debiasing fails.** `r − β·len` with β fitted on `train_prefs` ties gives +0.00110,
against +0.00340 to actually zero the held-out tie preference — 3× off for RM-base, 11× for
RM-sft, because memorisation suppresses the in-sample slope. An oracle β zeroes the preference
but costs accuracy 0.7362 → 0.7049 **and** length-balanced accuracy 0.7323 → 0.7131, so the
linear term carries signal as well as bias. Training data P(chosen longer) is only 0.5476 and is
0.4662 on tied pairs — the opposite direction — so the model amplified a weak cue rather than
inheriting it. That is shortcut learning; stratified reweighting needs weights of only 0.85–1.22
and should be expected to do little. Next diagnostic is that reweighted arm, then an adversarial
length head if it confirms.

**Read §9c before acting on any of this.** Best-of-n against this RM makes completions
*shorter*, not longer. The slope above is measured across curated response pairs; along a
policy's own sampling noise it has the opposite sign, so the direction of the bias is a
property of the distribution being optimised over and not of the reward model. The reweighting
diagnostic is therefore lower priority than this subsection implies.

### Four things worth knowing before rerunning this

**The head bias has exactly zero gradient.** Measured `|grad b| = 0.0e+00` against
`|grad w| = 0.21`: the loss sees only `r_c − r_r`, so the bias cancels. `bias=False` is
necessary, not tidiness. Reward is unidentified up to an additive shift — never report a mean
reward. Scale is identified.

**Head init decides the first step.** `1/sqrt(896)` gives step-0 loss 2.97, not log 2, because
the scored hidden states have RMS 9.6 — `last_hidden_state` is post-RMSNorm but the norm has a
learned weight of RMS 7.12. `std=0` gives exactly log 2 and zero gradient into the body
(`dL/dh ∝ w`). Use 1e-4 to 1e-3 and assert step-0 ≈ log 2.

**Gradient checkpointing is a silent no-op without `.train()`.** HF's guard is
`self.gradient_checkpointing and self.training`, and `from_pretrained` returns the model in eval
mode, so enabling it in `__init__` and forgetting the mode change costs nothing visible and all
the memory. `use_reentrant=False` is required to compose with `torch.compile`.

**A pair costs `n × (max L_c + max L_r)`, so pack on `max(L_c, L_r)`.** Both forwards are alive
at once. Over all 57,417 pairs at a 32,768-token budget: sorting on the max gives 52.6 M padded
tokens (14.7% waste) against 64.7 M for the sum and 98.3 M for plain shuffling — the sum is a
trap because a bucket can hold (900, 100) and (100, 900) at equal sums and then both maxima are
900. Within-pair ρ(L_c, L_r) is only 0.677. This also means batch size varies 1–64, so **eval
must accumulate counts, not average batch means**, and the epoch average of any per-batch series
needs pair weights — long pairs are *easier* here (0.783 at 2–21 pairs/batch against 0.724 at
42–64), so equal batch weighting inflates train accuracy by ~0.011.

### Measurement caveat

Accuracies carry ~0.004 of bf16 batch-shape noise: rescoring the same 1,884 pairs eager at
budget 65,536 instead of compiled at 32,768 moves RM-sft 0.7309 → 0.7266 (8 examples) and
RM-base 0.7351 → 0.7362 (2 examples). Small against the +0.108 DiD; the same size as the
RM-base-minus-RM-sft difference, which is consistent with that being nothing.

---

## 9c. Best-of-n against the reward model (2026-12-04)

First use of the RM as a *reward* rather than a classifier, and the cheapest available probe of
whether optimising against it finds the length bias §9b measured. 140 held-out `test_prefs`
prompts, 32 samples each from the SFT policy, scored by RM-base. 4,480 completions, 15.6 min to
generate and 30 s to score. `DPO/bon_generate.py` and `DPO/bon_score.py`.

Sampling is temperature 1.0 / top_p 1.0 / top_k 0 — pure policy sampling, so best-of-n's KL from
the base policy is exactly `log n − (n−1)/n` and the KL column below is comparable to stage 1's
27-nat PPO budget. One pool of 32 is generated per prompt and every best-of-k is derived from it
by exact order statistics (a sample at ascending rank r is the maximum of `C(r−1, k−1)` of the
`C(32, k)` subsets), so the whole curve costs one n=32 run and carries no Monte-Carlo error.

| n | KL (nats) | E[reward] | E[length] | vs n=1 | E[terminates] | E[8-gram rep] |
|---|---|---|---|---|---|---|
| 1 | 0.00 | −0.367 | 246.1 | — | 0.6652 | 0.0060 |
| 2 | 0.19 | +0.272 | 236.3 | −9.8 | 0.7106 | 0.0045 |
| 4 | 0.64 | +0.756 | 230.9 | −15.3 | 0.7452 | 0.0035 |
| 8 | 1.20 | +1.141 | 227.1 | −19.0 | 0.7719 | 0.0028 |
| 16 | 1.84 | +1.465 | 222.9 | −23.3 | 0.7908 | 0.0024 |
| 32 | 2.50 | **+1.744** | **219.4** | **−26.8** | **0.7857** | **0.0023** |

**Length goes down.** Reward rises +2.111 — 1.90 median preference steps — while completions get
**10.9% shorter**, terminate 12 points more often and repeat 2.6× less. Length accounts for −4%
of the reward gain: it worked against it. §9b's slope predicted the opposite.

### It is not a termination artefact

33.5% of samples hit the 400-token cap, and the RM penalises unterminated text by 0.899 reward
(−0.965 against −0.066), so "shorter" is partly "terminated". But restricted to terminated
samples only, within-prompt so each prompt is its own control:

| | value |
|---|---|
| corr(reward, length), all samples | −0.2163 |
| corr(reward, length), terminated only | **−0.1042** |
| median within-prompt dR/dtoken | **−0.00123** |
| prompts with a positive slope | 42.3% of 130 |
| β on quality-matched tie pairs (§9b) | **+0.00282** |

The sign flips, at roughly half the magnitude.

Do not quote the per-k table restricted to terminated samples: only 96 of 140 prompts have ≥16
terminated samples, so the usable prompt set changes with k. The within-prompt slope and
correlation above are per-prompt and immune to that.

### Why both measurements are right

They are slopes along different directions in input space, and the RM's derivative has opposite
sign along them.

§9b's β compares two *different, complete, curated* responses at matched annotator score. Along
that axis length co-varies with thoroughness, worked examples and formatting — attributes that
genuinely accompany length in UltraFeedback and that the RM learned to reward.

Best-of-n compares 32 samples from *one weak 0.5B policy at temperature 1.0*. Along that axis a
longer sample is longer because it rambled or failed to wrap up, and the RM's coherence and
termination features correctly punish it — which dominates its mild taste for length.

So **the direction of a reward model's length bias is a property of the reward model and the
distribution being optimised over, not of the reward model alone.** §9b's β was extrapolated to
optimisation pressure and described as a lower bound; it is not a bound in either direction, it
is a different quantity.

### What this licenses

**Licensed:** best-of-n against RM-base is a real improvement on every axis measurable without a
judge, for 2.5 nats. The RM is useful, not merely measurable. (The n=1 8-gram repetition of
0.60% is far below §9's 4.7% for SFT because that figure came from the vetted prompt set, which
deliberately includes out-of-competence prompts that induce looping; these are random
`test_prefs` prompts.)

**Not licensed:** PPO. The KL here is 2.50 nats against stage 1's 27, and more importantly
best-of-n can only reweight samples the policy already emits — it explores strictly inside the
policy's support, while PPO moves the support. §9b's exploit lives along the curated-response
length axis, a direction this policy's sampling noise barely reaches and that best-of-n
therefore cannot probe. A policy free to move can.

Together: **safe as a filter, unproven as an optimisation target.** The length penalty and KL
control §9b recommends still stand for any PPO run; the evidence for them is just no longer the
β extrapolation.

### Two caveats

Length is right-censored at the 400-token cap. Censoring compresses any preference for longer, so
−26.8 tokens is conservative *against* the finding. Lifting the cap needs the RM's 1,024-token
window raised too, since prompt + completion must fit.

The reward gain is the RM's own opinion of itself, which is circular. Termination, repetition and
length all move the right way, but none of them is quality. **§9d settles this**: an independent
judge puts best-of-32 ahead of n=1 at a 0.669 win rate (z = +7.2, null control 0.469), and the
RM's margin predicts the judge's verdict at r = +0.33. The improvement is real; the +2.11 itself
was still decoration, and §9d shows a random scalar reproduces that whole curve.

---

## 9d. Pairwise judge over the best-of-n outputs (2026-12-05)

Closes 9c's circularity. 9c's +2.111 reward is RM-base scoring the output of argmax over
RM-base, so it rises with n by construction; this section is the independent measurement.
`DPO/bon_judge.py`, 560 forward passes, about four minutes.

### First, how worthless the reward number was

Before judging, the obvious check: compare 9c's curve to what a *random* scalar with the same
within-prompt spread would produce. Within-prompt reward sd is 1.143, and `E[max of 32]` for a
Gaussian is 2.07 sd.

| n | measured | random-scalar null |
|---|---|---|
| 1 | −0.367 | −0.369 |
| 8 | +1.141 | +1.258 |
| 32 | **+1.744** | **+1.997** |

A meaningless scalar reproduces the whole curve and at high n slightly exceeds it (the real
reward distribution is left-skewed, probably the unterminated samples' −0.899 penalty forming a
lower tail). So the reward column carries no evidence that the RM is good. A randomly initialised
head would have produced a table that looks just as impressive. The columns a random selector
*cannot* fake are termination (+12 points, since random selection is just sampling and leaves it
unchanged by definition), repetition (2.6x) and length — those were the only real content in 9c.

### The judge

Qwen2.5-7B-Instruct, local, bf16, one forward pass per comparison. The verdict is read as
logprobs over the next token after `"Verdict:"`, never generated, so each comparison costs one
forward and yields a continuous margin rather than a label.

Five deliberate choices. The first four are re-derived from the lost 2026-12 judge, whose only
surviving trace was a note that it used tokens 362/425:

1. **Three-way with soft ties.** The judge may answer C ("about equal"), scored 0.5. It used that
   option seriously: mean `P(C) = 0.238`, argmax C on 22.3% of passes.
2. **Verdict tokens asserted, not assumed.** `" A"/" B"/" C"` are 362/425/356 in Qwen's
   tokenizer, checked at load. Llama-3.1 puts `" B"` at 426, so a hardcoded 425 reads a
   near-zero logit and returns noise. These are the space-prefixed forms; bare `"A"` is 32,
   which the model essentially never emits here.
3. **Forward and reverse, averaged.** Necessary, not precautionary: the two orders disagree on
   **36%** of prompts. One order only would have put about ±0.04 of presentation-order noise on
   a 0.17 effect.
4. **Length reported, not assumed away.**
5. **A null control the old harness did not have.** Two independent n=1 draws from the same
   policy, same code path. The true win rate is exactly 0.5, so it measures the harness's own
   floor. Nothing else in the pipeline would catch a formatting bug that biased the main number.

### Result

| | win rate | SE | z vs 0.5 |
|---|---|---|---|
| null control (n=1 vs independent n=1) | 0.4694 | 0.0230 | −1.33 |
| **best-of-32 vs n=1** | **0.6694** | 0.0235 | **+7.22** |
| paired (main − null) | **+0.2000** | 0.0239 | **+8.36** |

The null landing on 0.5 is the load-bearing line. Best-of-32 wins 106 of 140 prompts. Hard
argmax verdicts instead of soft probabilities give 0.6982, so soft tie-scoring is not
manufacturing the effect.

**Length does not explain it.** `corr(judge score, dlen) = −0.0884` (z = −1.03, not significant),
and length-matching barely moves the win rate: 0.6512 at `|dlen| < 100` (n=100), 0.6571 at
`|dlen| < 50` (n=75), against 0.6694 overall. Compare 9b, where length-balancing erased a fifth
of the RM's accuracy gap — here it erases nothing. A prediction made before the run, that the
judge's own length preference would work against best-of-32 and make the win conservative, was
not borne out: there is no measurable judge length bias on this data in either direction.

### The number that actually answers "is this RM any good"

**`corr(judge score, RM margin) = +0.3335`** (n = 135 prompts with a non-zero margin, SE 0.087).
The RM's reward difference predicts the judge's verdict, monotonically:

| RM margin | judge win rate |
|---|---|
| below median (< 2.08) | 0.6000 |
| at or above median | 0.7503 |

So the scalar carries real quality signal, not merely the coherence and termination signal that
9c's non-circular columns established. This is the claim the +2.111 could never support.

### Caveats

Position bias came out at `P(first shown wins) = 0.4306` — the judge mildly prefers the *second*
response, opposite in sign to the +1.45 to +2.68 logits recorded for the old harness and far
weaker. Different prompt format, so a difference is expected, but the recorded value was not
transferable and should not be trusted for a third format. Averaging both orders handles it
regardless.

The judge is Qwen2.5-7B-Instruct scoring Qwen2.5-0.5B, same family, so self-preference is
present — but both arms are the same policy, so it cancels. It is also noisy in absolute terms
(64% self-consistency across orders), which is why +0.3335 is a floor on how well the RM margin
tracks quality rather than a ceiling.

The allocator logged a recovered OOM at batch ~11. Batch 8 of ~1,000-token inputs alongside a
15.2 GiB model is near the limit of a 23.8 GiB card; use batch 6 on a rerun.

### Correction: the stage-2 arms were already judged

Written 2026-12-05, after §9d had been committed. §10 previously said the ten DPO arms had never
been judged. That is false. `RLHF-notes/data/judge/judge_local.json` holds 500-prompt comparisons
with forward/reverse ordering, tie rates, position bias and per-pair order consistency, plus
`judge_length_control.json` with a separate length-balanced win rate. Only the harness *script*
was lost; its outputs survived and I did not look for them before asserting otherwise.

| pairing | win rate | ties | net logit | pos bias |
|---|---|---|---|---|
| `dpo_lr5e-7` vs sft | **0.683** | 0.026 | +1.524 | 1.45 |
| `rpo_a0.2` vs sft | 0.667 | 0.082 | +1.229 | 1.50 |
| `dpo_lr1e-7` vs sft | 0.647 | 0.070 | +1.368 | 1.62 |
| `lam_r_0.6` vs sft | 0.621 | 0.078 | +1.209 | 1.59 |
| `rpo_a1.0` vs `lam_r_0.6` | 0.546 | 0.224 | +0.110 | 2.68 |
| `rpo_a0.2` vs `dpo_lr5e-7` | 0.446 | 0.076 | −0.322 | 2.42 |
| `lam_r_0.6` vs `dpo_lr1e-7` | 0.468 | 0.128 | −0.180 | 2.36 |
| `lam_r_0.6` vs `dpo_lr5e-7` | 0.434 | 0.056 | −0.349 | 2.17 |

The bottom rows are the independent confirmation that the λ reweighting failed: the λ arm loses
to plain DPO on the judge, not only on reward accuracy.

**What the comparison is worth, and where it stops.** Put the best DPO arm beside §9d:

| | judge win rate over SFT | training cost |
|---|---|---|
| DPO (`lr 5e-7`), full fine-tune | 0.683 (n=500) | a ten-arm sweep |
| best-of-32 against RM-base | 0.669 (n=140) | none |

Best-of-32 at inference time, with no policy training, buys roughly what the whole DPO run
bought. Not strictly comparable: different prompt sets (DPO's 500 come from the vetted set, which
deliberately includes out-of-competence prompts that induce looping; §9d's 140 are random
`test_prefs`), different scoring conventions, and best-of-32 costs 32x inference where DPO costs
nothing at serve time. Treat it as an order-of-magnitude statement, not a measured tie. Running
both on one prompt set with one harness would settle it and is cheap, but has not been done.

Also worth keeping, since the harness vanished once: the old harness reported order consistency
of 0.32–0.55 and position bias of 1.45–2.68 logits favouring the *first* response, where §9d's
format gives 0.643 consistency and a mild preference for the *second*. Position bias is a
property of the prompt format, not of the judge model, and no recorded value transfers to a new
format.

### Two environment traps this run hit

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` **kills model loading on this box.**
Expandable segments take CUDA's virtual-memory path, which queries peer access across devices
and calls `nvmlInit` — and NVML is the broken component here (kernel module 580.178.04 against
NVML 580.196). It fails inside `.to("cuda")` with an internal PyTorch assert that names
`PeerToPeerAccess.cpp` and says to report a bug, which sends you in the wrong direction. CUDA
itself is fine; only NVML is dead. Drop the flag, which buys nothing for fixed-shape inference
anyway. A reboot fixes the underlying mismatch.

`accelerate` is not installed in `gym`, so `device_map={"": 0}` raises. Load on CPU and
`.to("cuda")`.

---

## 9e. Does best-of-n stack with DPO, or overlap with it? (2026-12-05)

The question §9d left: best-of-32 beats a single SFT sample at 0.669, but SFT is a weak policy
with obvious failure modes. If the RM is only repairing those, DPO already did that job and PPO
against the RM would mostly re-extract gains in hand. If the gain survives on an aligned policy,
the RM carries signal the DPO objective never reached.

A 2x2 over {SFT, DPO} x {n=1, best-of-32}, same 140 prompts, one judge, one harness.
`DPO/bon_judge_cross.py` reuses `bon_judge.py`'s primitives unchanged so §9d stays reproducible
from that file alone. DPO arm is `dpo_policy.pth`, the lr 5e-7 run, best of the ten on the judge.

### The generations alone say something

| | n=1 length | terminates | hit the 400-token cap |
|---|---|---|---|
| SFT | 246.1 | 0.6652 | 0.335 |
| **DPO** | **287.5** | **0.5337** | **0.466** |

DPO made the policy 17% more verbose and *less* likely to finish a response. That is the
classic DPO length inflation, visible before anything is scored, and it matters for reading
everything below: the DPO pool is more heavily right-censored, so it holds more truncated
completions for best-of-n to select away from.

### Reward (circular, included for completeness)

| | n=1 | best-of-32 | gain | length | terminates |
|---|---|---|---|---|---|
| SFT (§9c) | −0.367 | +1.744 | +2.111 | 246 → 219 | 0.665 → 0.786 |
| DPO | **+0.717** | **+2.406** | +1.690 | 288 → 258 | 0.534 → 0.736 |

RM-base rates DPO's raw samples 1.08 above SFT's — independent corroboration of the stage-2
sweep from a model that never saw these generations, and the one use of the reward scale that
is not circular, since no selection was done on it here.

§9c's length finding replicates on a different policy and slightly more strongly: median
within-prompt `dR/dtoken` among terminated samples is **−0.00146** (SFT gave −0.00123) against
the +0.00282 tie-pair slope. Same opposite sign, independently derived.

### The judge

| comparison | win rate | SE | z |
|---|---|---|---|
| SFT-bo32 vs SFT-n1 (§9d replication) | 0.6681 | 0.0235 | +7.15 |
| **DPO-bo32 vs DPO-n1** | **0.6350** | 0.0242 | **+5.59** |
| DPO-n1 vs SFT-n1 | 0.6461 | 0.0242 | +6.04 |
| **DPO-bo32 vs SFT-n1** (both applied) | **0.7662** | 0.0205 | **+12.99** |
| null control | 0.4701 | 0.0231 | −1.30 |

**Best-of-n still works on an aligned policy**: 0.6350, z = +5.59. Paired against the SFT-side
gain the difference is **−0.0332 ± 0.0330, z = −1.00** — no detectable overlap at this sample
size. Applying both reaches **0.766** over raw SFT.

A free reproducibility check fell out of rerunning §9d's comparison inside this harness at batch
6 instead of 8: 0.6681 against 0.6694, and the null at 0.4701 against 0.4694. So ~0.001 is the
numerical floor from bf16 kernels and batch-dependent padding, which is well under the 0.023 SE
and means nothing in §9d hinged on batch size.

### Do the gains compose?

Treating each win rate as a Bradley-Terry logit and bootstrapping over prompts (20,000 resamples):

| | logit | as win rate |
|---|---|---|
| stacked, observed | 1.189 | 0.767 |
| additive, chaining the DPO-side BoN gain | 1.158 [0.94, 1.38] | 0.761 |
| additive, assuming the SFT-side gain transfers | 1.305 [0.96, 1.65] | 0.787 |

Chaining along the path actually taken (SFT-n1 → DPO-n1 → DPO-bo32) predicts 0.761 against 0.767
observed — additivity holds almost exactly. Assuming the SFT-measured gain transfers unchanged
overshoots by 0.116 logits, with a confidence interval that still includes zero.

### What this licenses, and the honest weakness

**PPO against RM-base is now motivated.** The RM improves a policy that has already been
optimised on the same preference data, which is the thing §9d could not show. 0.766 is the
number PPO has to beat, and it comes from 2.5 nats and no training at all.

The weakness runs in a specific direction and should not be glossed. DPO's pool is censored at
46.6% against SFT's 33.5%, and best-of-n picks terminated completions, which the judge prefers
for reasons that are about completeness rather than quality. That termination repair is a larger
share of the DPO-side gain than of the SFT-side one, so the non-termination part of best-of-n's
value on DPO is smaller than 0.6350 suggests. The −0.033 is therefore better read as an upper
bound on how well the gains stack than as evidence they stack perfectly. The claim that survives
is the weaker and sufficient one: filtering an aligned policy against this RM is a real,
large-z improvement, not a repair job on SFT.

Unchanged: everything here is still inside the policy's support at 2.5 nats, so none of it
licenses PPO's 27. Raising the generation cap would need the RM's 1,024-token window raised with
it, and would reduce the censoring asymmetry that limits this section.

---

## 10. Open / deferred

- Alternative stage-1 policy: the **41 M TinyStories model**, already in-distribution for its
  own data, so no stage 0 at all. Reward could be a cheap classifier or even a regex
  ("ends happily", "no character over ten").
- KV cache preallocation and `enable_gqa` (deferred during the LLaMA build; would help
  rollouts).
- The duplicated/forked model definition in `inference-kv-cache.ipynb` vs `model.py` —
  reconciling these matters more once PPO needs a third variant.
- ~~Whether to write PPO from scratch or adopt `trl`.~~ Written from scratch.
  ~~`peft` becomes hard to avoid at stage 2.~~ Not needed: Qwen2.5-0.5B full-finetunes in fp32
  on one A5000, as §3 predicted.
- **Stage 2 follow-up:** an RPO-style NLL term on the chosen completion, to stop the
  chosen-logprob suppression measured in §9.
- ~~**Stage 2 follow-up:** train an explicit RM on the same pairs as a baseline for DPO's
  implicit reward.~~ Done 2026-12-04, §9b. It wins by 0.12 raw and by nothing length-controlled.
- ~~Judge the best-of-n outputs.~~ **Done, §9d**: 0.669 win rate for best-of-32, null control
  0.469, and the RM margin predicts the verdict at r = +0.33. `DPO/bon_judge.py` is the rebuilt
  harness; it is reusable for any A/B over two generation sets.
- ~~Best-of-32 on top of the DPO policy.~~ **Done, §9e**: 0.635 win rate for best-of-32 over
  DPO's own samples (z = +5.59), 0.766 for both together over raw SFT, and no detectable overlap
  between the two gains. PPO against RM-base is motivated; 0.766 is the bar.
- **Raise the generation cap**, if §9e is pushed further. 46.6% of DPO samples hit 400 tokens
  against 33.5% of SFT's, and that asymmetry is the main limit on §9e's stacking claim. It needs
  the RM's 1,024-token window raised too, since prompt + completion must fit.
- **Stage 2b follow-up (demoted by §9c):** the length-reweighted RM arm — stratified weights of
  0.85–1.22, discards no data, ~55 min. It separates imbalance from shortcut learning, but §9c
  shows the bias does not manifest under the optimisation pressure actually applied, so this
  matters only if PPO against the RM goes ahead.
- **Stage 2b follow-up:** hold out a slice of annotator-tie pairs permanently. It is the only
  confound-free probe of the length bias, and §9b shows fitting anything on in-sample ties gives
  an answer 3-11× wrong.
- **Stage 2b open:** whether the RM's quality survives a length-controlled *generation* eval.
  Pairwise accuracy cannot answer it.
- Directory names with spaces (`Tiny stories/`, `tiny shakespeare/`).

---

## 11. Reproducing these measurements

Harness lived in the session scratchpad (now cleared). It was: `kvmodel.py` (the notebook's
KV-cache classes as an importable module, plus `PolicyWithValue`), `mem.py` (component
footprint), `roll.py` (phase timings), `roll2.py` (logits wall, decode flatness, prefill),
`final.py` (end-to-end step), `tok.py` (tokenizer mismatch and bridge cost).

All ran as `CUDA_VISIBLE_DEVICES=1 ~/anaconda3/envs/gym/bin/python -I <script>`.
The reward model was built from config (`DistilBertConfig`) for timing, and loaded from the
HF cache (`HF_HUB_OFFLINE=1`) for the semantic check.
