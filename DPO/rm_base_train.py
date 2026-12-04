import os
import torch
import math
import time
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from dataclasses import dataclass
from datasets import load_dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from collections import defaultdict
from functools import partial
from tokenizers import Tokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from tqdm.auto import tqdm

#defualt is highest
torch.set_float32_matmul_precision('high')


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@dataclass
class RewardModelConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B"
    lr_head: float = 1e-4
    learning_rate: float = 1e-5
    weight_decay: float = 0.1
    wd_head: float = 0.0
    grad_clip: float = 5.0
    betas: tuple = (0.9, 0.95)    
    max_tokens: int = 32768      # BOTH sides together, per micro-batch
    max_rows: int = 64           # pairs, a safety cap under the budget
    num_workers: int = 6
    num_epochs: int = 1
    eval_every: int = 400
    max_seq_length: int = 1024
    grad_accumulation_steps: int = 1
    state_dir: str = "./model_states_dpo_rm_base"
    experiment_name: str = "reward_model_base_training"
    best_state_file_name: str = "best_model"
    last_state: Optional[str] = None

config = RewardModelConfig()


tokenizer = AutoTokenizer.from_pretrained(config.model_name)
tokenizer.eos_token = "<|im_end|>"          # 151645
assert tokenizer.pad_token_id != tokenizer.eos_token_id


ds_train = load_dataset("HuggingFaceH4/ultrafeedback_binarized")['train_prefs']
ds_valid = load_dataset("HuggingFaceH4/ultrafeedback_binarized")['test_prefs']


def encode_ds(row):

    prefix = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=False,
                                            add_generation_prompt=True)
    n_pref = len(tokenizer(prefix, add_special_tokens=False).input_ids)
    full_chosen   = tokenizer.apply_chat_template(row["chosen"], tokenize=False)
    full_rejected   = tokenizer.apply_chat_template(row["rejected"], tokenize=False)
    ids_chosen = tokenizer(full_chosen, add_special_tokens=False).input_ids
    ids_rejected = tokenizer(full_rejected, add_special_tokens=False).input_ids
    scores_chosen = row["score_chosen"]
    scores_rejected = row["score_rejected"]

    return {"n_pref": n_pref, "input_ids_c": ids_chosen, 'input_ids_r': ids_rejected, "scores_c": scores_chosen, "scores_r": scores_rejected}
ds_train = ds_train.map(encode_ds)
ds_valid = ds_valid.map(encode_ds)


ds_train = ds_train.filter(lambda r: (len(r['input_ids_c'])< config.max_seq_length) and\
                (len(r['input_ids_r'])< config.max_seq_length))

ds_valid = ds_valid.filter(lambda r: (len(r['input_ids_c'])< config.max_seq_length) and\
                (len(r['input_ids_r'])< config.max_seq_length))


class Dataset(torch.utils.data.Dataset):
    def __init__(self, ds):
        super().__init__()
        self.ds = ds
    def __getitem__(self, index):
        ids_c = self.ds[index]['input_ids_c']
        ids_r = self.ds[index]['input_ids_r']
        n_pref = self.ds[index]['n_pref']
        scores_c = self.ds[index]['scores_c']
        scores_r = self.ds[index]['scores_r']
        
        return {
            'input_ids_c': torch.tensor(ids_c),
            'input_ids_r': torch.tensor(ids_r),
            'scores_c': torch.tensor(scores_c),
            'scores_r': torch.tensor(scores_r)
        }
    
    def __len__(self):
        return len(self.ds)


def collate_fn(batch, pad_id):
    T_r = max([len(b['input_ids_r']) for b in batch])
    T_c = max([len(b['input_ids_c']) for b in batch])

    input_ids_r = torch.full((len(batch), T_r), pad_id, dtype=torch.long)
    attn_mask_r = torch.zeros((len(batch), T_r), dtype=torch.long)
    scores_r = torch.zeros(len(batch), dtype=torch.float32)

    input_ids_c = torch.full((len(batch), T_c), pad_id, dtype=torch.long)
    attn_mask_c = torch.zeros((len(batch), T_c), dtype=torch.long)
    scores_c = torch.zeros(len(batch), dtype=torch.float32)    

    for i, b in enumerate(batch):
        input_ids_r[i, 0:len(b['input_ids_r'])] = b['input_ids_r']
        input_ids_c[i, 0:len(b['input_ids_c'])] = b['input_ids_c']
        attn_mask_r[i, 0:len(b['input_ids_r'])] = 1
        attn_mask_c[i, 0:len(b['input_ids_c'])] = 1
        scores_c[i] = b['scores_c']
        scores_r[i] = b['scores_r']

    return {
        'input_ids_r': input_ids_r,
        'input_ids_c': input_ids_c,
        'scores_r': scores_r,
        'scores_c': scores_c,
        'attention_mask_r': attn_mask_r,
        'attention_mask_c': attn_mask_c,
        }


def save_model(model, optimizer, epoch, device, state_file_name, state_dir, loss):
    
    if not os.path.exists(state_dir):
        os.makedirs(state_dir)

    if 'best' in state_file_name:
        state_path = os.path.join(state_dir, state_file_name + '.pth')
    else:   
        state_path = os.path.join(state_dir, state_file_name + '_' + str(epoch)+ '.pth')

    # make sure you transfer the model to cpu.
    if device.type == 'cpu':
        model.to('cpu')

    # save the state_dict
    model = getattr(model, '_orig_mod', model)   # torch.compile
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'step': torch.tensor(epoch),
        'loss': torch.tensor(loss)
    }, state_path)
    
    #transfer model to gpu again
    if device.type == 'cuda':
        model.to('cuda')
    
    return


@torch.no_grad()
def eval(train_config, model, loader, gstep, writer=None):
    batch_loss = np.array([])
    model.eval()
    batch_iterator = tqdm(loader, desc=f"Evaluating step {gstep}")
    t0 = time.time()
    batch_loss = np.array([])
    ratios_com = np.array([])

    n_pairs = 0; loss_sum = 0.0; correct = 0
    for step, batch in enumerate(batch_iterator):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", torch.bfloat16):
            score_c = model(input_ids=batch["input_ids_c"],
                            attention_mask=batch["attention_mask_c"])
            score_r = model(input_ids=batch["input_ids_r"],
                            attention_mask=batch["attention_mask_r"])

        # batch sizes vary under a token budget, so weight by pairs, not by batch
        b = score_c.numel()
        loss_sum += (-F.logsigmoid(score_c - score_r)).sum().item()
        correct  += (score_c > score_r).sum().item()
        n_pairs  += b

        del score_c, score_r

    dt = time.time() - t0
    epoch_loss = loss_sum / n_pairs
    epoch_ratio_greater = correct / n_pairs
    if writer is not None:
        writer.add_scalar('Loss/Valid', epoch_loss, gstep)
        writer.add_scalar('RatioGreater/Valid', epoch_ratio_greater, gstep)
        
    print('EVAL: Step: {} Loss: {:.3f} Accuracy {:.4f} Time: {:.2f}s'.format(
            gstep, epoch_loss, epoch_ratio_greater, dt))
        
    model.train()  
    return  epoch_loss, epoch_ratio_greater


def train(train_config, model, loader, optimizer, epoch_idx, schedular=None, writer=None,
          gstep=0, best_loss=float('inf')):
    batch_loss = np.array([])
    norms = np.array([])
    model.train()
    batch_iterator = tqdm(loader, desc=f"Processing Epoch {epoch_idx}")
    t0 = time.time()
    tokens_processed = 0
    win_loss = 0.0
    win_reward = 0.0
    win_greater =0.0
    batch_loss = np.array([])
    batch_ratios_greater = np.array([])

    for step, batch in enumerate(batch_iterator):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast("cuda", torch.bfloat16):
            score_c = model(input_ids=batch["input_ids_c"],
                            attention_mask=batch["attention_mask_c"])
            score_r = model(input_ids=batch["input_ids_r"],
                            attention_mask=batch["attention_mask_r"])
 
        
        loss = -F.logsigmoid(score_c-score_r).mean()
        win_loss +=loss.item()
        win_greater += (score_c>score_r).float().mean().item()
        loss = loss / train_config.grad_accumulation_steps
        loss.backward()
        n = int(batch["input_ids_c"].numel()+batch["input_ids_r"].numel())
        tokens_processed +=n

        del score_c, score_r, loss
        last = (step + 1 == len(loader))
        if last or ((step+1)%train_config.grad_accumulation_steps==0):

            batch_loss = np.append(batch_loss, [win_loss/train_config.grad_accumulation_steps])
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
            norms = np.append(norms, [norm.item()])
            batch_ratios_greater = np.append(batch_ratios_greater, [win_greater/train_config.grad_accumulation_steps])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if schedular is not None:
                schedular.step()

            if writer is not None:
                writer.add_scalar('Loss/Train', batch_loss[-1], gstep)
                writer.add_scalar('Norm', norms[-1], gstep)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], gstep)   
                writer.add_scalar('RatioGreater/Train', batch_ratios_greater[-1], gstep)
                # 9.3: batch size varies 1..64 under the token budget, so the epoch average
                # of the series above is a mean of batch means. Log the weight to fix it later.
                writer.add_scalar('batch/pairs', int(batch["input_ids_c"].shape[0]), gstep)

            win_loss = 0.0
            win_greater = 0.0
            gstep +=1
            if ((gstep+1) % train_config.eval_every == 0) or last:
                eval_loss, eval_greater = eval(train_config, model, valid_loader, gstep, writer)
                if eval_loss < best_loss:  
                    print(f"Improved saving model.")                     
                    best_loss = eval_loss
                    save_model(model, optimizer, gstep, device,
                            train_config.best_state_file_name,\
                            train_config.state_dir, eval_loss)
        
            batch_iterator.set_postfix({"loss": f"{batch_loss[-1]:.4f}"})


    dt = time.time() - t0
    tokens_per_sec = tokens_processed/dt
    epoch_loss = batch_loss.mean()
    epoch_norm = norms.mean() if len(norms) else float('nan')
    epoch_ratio_greater = batch_ratios_greater.mean()
    print('Epoch: {} Train Loss: {:.3f} Average Norm: {:.3f} Ratio>RefRatio\
        {:.3f} Tokens/sec: {:.2f} Time: {:.2f}s'.format(
        epoch_idx, epoch_loss, epoch_norm, epoch_ratio_greater,tokens_per_sec, dt))
        
    return gstep, best_loss


def main(args, model, optimizer, train_loader, valid_loader, schedular, summary_writer, device):
    model.to(device)
    global_step = 0
    best_loss = float(np.inf)

    if args.last_state is not None:
        state = torch.load(os.path.join(args.state_dir, args.last_state))
        getattr(model, "_orig_mod", model).load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        best_loss = state["loss"].item(); global_step = state["step"].item()

    t_begin = time.time()
    for epoch in range(args.num_epochs):
        global_step, best_loss = train(
            args, model, train_loader, optimizer, epoch, schedular, summary_writer,
            global_step, best_loss)
        
    print(f"Total time: {time.time()-t_begin:.2f}, Best Valid Loss: {best_loss:.3f}")


class RewardModel(nn.Module):
    def __init__(self, sft_model):
        super().__init__()
        self.body = sft_model.model
        self.head = nn.Linear(sft_model.config.hidden_size, 1, bias=False)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
        self.body.config.use_cache = False
        self.body.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    def forward(self, input_ids, attention_mask):
        outputs = self.body(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        last = attention_mask.sum(1) - 1      #last non padding token
        reward = self.head(last_hidden_state[torch.arange(last.size(0)), last]).squeeze(-1)
        return reward


model_sft = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32)
# RM-BASE: body stays at the raw pretrained Qwen2.5-0.5B. This one line, commented out,
# is the entire difference from the RM-sft arm.
# model_sft.load_state_dict(torch.load('./model_states_dpo_sft/sft_policy.pth')['model_state_dict'])
print('RM-BASE: body = raw Qwen/Qwen2.5-0.5B, SFT checkpoint NOT loaded')

model = RewardModel(model_sft).to(device)


model = torch.compile(model, dynamic=True)


class PairLengthGroupedBatchSampler(torch.utils.data.Sampler):
    """Batches of similar length under a TOKEN budget, for PAIRS.

    Adapted from SFT.ipynb's LengthGroupedBatchSampler. Two differences, both because an
    RM example is two sequences scored in two forwards whose graphs are alive at once:

      cost of a batch = n * (max len_c + max len_r)        -- not n * max
      sort key        = max(len_c, len_r)                  -- not len_c, not the sum

    Measured over all 57,417 pairs at max_tokens=32768: sorting on max gives 52.6M padded
    tokens (14.7% waste) against 64.7M for the sum and 98.3M for plain shuffling. The sum
    is the trap -- a bucket can hold (900,100) and (100,900) at equal sums, and then both
    maxima are 900, so the batch costs n*1800 for pairs holding 1000 real tokens each.
    len_c and len_r correlate at only rho = 0.677 within a pair, so they do diverge.

    NOTE: max_tokens is NOT SFT's 3072. That number existed because of the 151,936-wide
    vocabulary logits, which a reward model does not have.

    shuffle -> sort by max-length inside mega-batches -> pack greedily -> shuffle the
    batch order, so length does not predict position in the epoch.
    """

    def __init__(self, len_c, len_r, max_tokens, max_rows=64, mega_factor=50, seed=0):
        self.lc = np.asarray(len_c)
        self.lr = np.asarray(len_r)
        self.key = np.maximum(self.lc, self.lr)
        self.max_tokens = max_tokens
        self.max_rows = max_rows
        self.mega = mega_factor * max_rows
        # 9.5: derive each epoch's generator from (seed, epoch) rather than carrying
        # mutable state. Carrying it made the epoch depend on how many times anything
        # called iter(loader) -- including the step-0 check -- and made __len__ a lie.
        self.seed = seed
        self.epoch = 0
        self._len = len(self._build(np.random.default_rng([seed, 0])))

    def _build(self, rng):
        idx = rng.permutation(len(self.key))
        batches = []
        for s in range(0, len(idx), self.mega):
            chunk = idx[s:s + self.mega]
            chunk = chunk[np.argsort(self.key[chunk], kind="stable")]
            cur, mc, mr = [], 0, 0
            for j in chunk:
                nmc = max(mc, int(self.lc[j]))
                nmr = max(mr, int(self.lr[j]))
                over = (len(cur) + 1) * (nmc + nmr) > self.max_tokens
                if cur and (over or len(cur) + 1 > self.max_rows):
                    batches.append(cur)
                    cur, mc, mr = [int(j)], int(self.lc[j]), int(self.lr[j])
                else:
                    cur.append(int(j))
                    mc, mr = nmc, nmr
            if cur:
                batches.append(cur)        # flush at the mega-batch boundary
        return batches

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        batches = self._build(rng)
        self._len = len(batches)
        for k in rng.permutation(len(batches)):
            yield batches[k]

    def __len__(self):
        return self._len


dataset_train = Dataset(ds_train)
dataset_valid = Dataset(ds_valid)

len_c_train = [len(x) for x in ds_train["input_ids_c"]]
len_r_train = [len(x) for x in ds_train["input_ids_r"]]
len_c_valid = [len(x) for x in ds_valid["input_ids_c"]]
len_r_valid = [len(x) for x in ds_valid["input_ids_r"]]

train_sampler = PairLengthGroupedBatchSampler(len_c_train, len_r_train,
                    max_tokens=config.max_tokens, max_rows=config.max_rows, seed=0)
valid_sampler = PairLengthGroupedBatchSampler(len_c_valid, len_r_valid,
                    max_tokens=config.max_tokens, max_rows=config.max_rows, seed=1)

# batch_sampler is mutually exclusive with batch_size / shuffle / sampler / drop_last
train_loader = DataLoader(dataset_train, batch_sampler=train_sampler,
                          num_workers=config.num_workers, pin_memory=True,
                          collate_fn=partial(collate_fn, pad_id=tokenizer.pad_token_id))

valid_loader = DataLoader(dataset_valid, batch_sampler=valid_sampler,
                          num_workers=config.num_workers, pin_memory=True,
                          collate_fn=partial(collate_fn, pad_id=tokenizer.pad_token_id))

print(f"train {len(ds_train)} pairs -> {len(train_sampler)} batches")
print(f"valid {len(ds_valid)} pairs -> {len(valid_sampler)} batches")


lr_params =  [
    {"params": model._orig_mod.body.parameters(), "lr": config.learning_rate,\
      "weight_decay": config.weight_decay},
    {"params": model._orig_mod.head.parameters(),\
      "lr": config.lr_head, "weight_decay": config.wd_head}
    ]


optimizer = AdamW(lr_params, lr= config.learning_rate, betas= config.betas,\
                   weight_decay=config.weight_decay)


total = config.num_epochs * (len(train_loader) // config.grad_accumulation_steps + 1)
scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.03 * total), total)


summary_writer = SummaryWriter(log_dir=config.experiment_name)


# Cheapest end-to-end check of the whole pipeline, and it must run before training.
# The head is initialised at std 1e-3, so the margin is ~0 and the loss must be ~log 2.
# A value that is not log 2 means a wrong checkpoint, a bad head init, or pooling at the
# wrong position. Also assert the gathered position is a real token, not padding.
_b = next(iter(train_loader))
_b = {k: v.to(device) for k, v in _b.items()}
for _side in ("c", "r"):
    _ids, _m = _b[f"input_ids_{_side}"], _b[f"attention_mask_{_side}"]
    _last = _m.sum(1) - 1
    _tok = _ids[torch.arange(_last.size(0), device=device), _last]
    assert (_tok != tokenizer.pad_token_id).all(), f"side {_side}: pooling on a pad token"
    assert (_m.sum(1) > 0).all()

model.eval()
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    _sc = model(input_ids=_b["input_ids_c"], attention_mask=_b["attention_mask_c"])
    _sr = model(input_ids=_b["input_ids_r"], attention_mask=_b["attention_mask_r"])
_l0 = (-F.logsigmoid(_sc - _sr)).mean().item()
print(f"STEP0 loss {_l0:.4f}   log 2 = {math.log(2):.4f}   "
      f"mean|margin| {(_sc - _sr).abs().mean().item():.4f}   pairs {_sc.numel()}")
assert abs(_l0 - math.log(2)) < 0.02, "step-0 loss is not log 2"
model.train()
del _b, _sc, _sr


main(config, model, optimizer, train_loader, valid_loader, scheduler, summary_writer, device)
