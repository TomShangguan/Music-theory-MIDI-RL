"""GRPO for MIDI-LLM on the v0 constraints (basic version), one GPU.

  python bench/rl/grpo.py --run_dir RUN --captions TRAIN_CAPTIONS.jsonl [--steps 200] [--time_budget_min 55]
  python bench/rl/grpo.py --check_sync --run_dir RUN     # LoRA export vs vLLM, then exit

Each step:
  1. draw P prompts from the RL environment (bench/v0/prompts.sample_item on train-split captions,
     train wordings only; combos uniform);
  2. vLLM generates G samples per prompt with the current LoRA adapter, under MIDI-LLM's benchmark rule:
     2,046 MIDI tokens, no stop, temperature 1, top-p 0.98, top-k 50, MIDI tokens only;
  3. reward_rl.reward scores each sample (CPU pool). With --chance_cap above 0 (the default) the reward
     is the requested score minus the sample's chance score under the generator's other values;
  4. advantages, one per completion token: w_seq * (the sample's reward minus its group mean, scaled by
     the batch std of those differences) + w_tok * (the per-note credit of credit.py: each violation
     of a check is blamed on the tokens of the notes that caused it, minus its chance of being a
     violation under the generator's other values). Each part is divided by a running average of
     earlier batches' standard deviations (--scale_ema). --credit none drops the second term, which
     with --chance_cap 0 and --scale_ema 0 is the plain GRPO of the first runs. --credit_fams key keeps
     both terms for key alone: other constraint types add nothing, and a prompt without a key gets zero
     advantage, so only the KL term of step 5 acts on it. --bench v3 draws benchmark v3's prompts: the range
     is one per named instrument, credited per instrument (credit.range_parts), with a guard per instrument
     part and a charge for a restricted instrument that does not play (reward_rl). --stops 10/20/30 scores every sample as if
     generation had ended at 10, at 20 and at 30 s (the first event starting at or after the stop, as
     bench/v0/by_time.py does) and averages: a token gets the mean over the stops of what each cut gives
     it, nothing from a stop it comes after, and training uses the tokens up to the last cut only. vLLM
     still generates --max_tokens; the cut is made afterwards, which is the same distribution;
  5. one AdamW step on the LoRA weights (fully on-policy, so the PPO ratio is 1):
     loss = mean over completion tokens of  -A * ratio + beta * KL_k3(policy || base),
     with log-probs over the MIDI-token softmax (the tokens vLLM may sample). The base model for the
     KL is the same network with the adapter switched off. --range_target W (benchmark v3) trains the pitch of
    every note of a restricted instrument toward the starting model's distribution with the out-of-range pitches
    removed (range_target_loss). --range_dense W (benchmark v3) adds the exact
     range loss in place of the sampled range credit: at every note of a restricted instrument,
     W * (the model's probability of a pitch outside the requested range minus that of a pitch outside a
     range drawn by chance), over all pitches of that instrument (range_dense_loss), summed and divided by
     the number of completion tokens. It needs no group of samples per prompt, so --group 1 with
     --prompts_per_step 128 gives every sample its own prompt;
  6. the adapter is written in PEFT format and vLLM loads it under a new id for the next step.

The HF model trains in the main process; vLLM runs in its own engine process on the same GPU with a
fixed share of memory (--vllm_mem). Resumable: ckpt.pt in run_dir is picked up automatically, and the
loop stops before --time_budget_min so a follow-up job can continue.
Not modelled: vLLM samples with top-k/top-p while the loss uses the full MIDI softmax (no importance
correction), as in most GRPO setups.
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OSCAR_DIR = HERE.parent / "oscar"
for p in (HERE, HERE.parent / "v0", HERE.parent / "v3", OSCAR_DIR):
    sys.path.insert(0, str(p))
from midi_llm_utils import AMT_GPT2_BOS_ID, LLAMA_VOCAB_SIZE  # noqa: E402

MODEL = "slseanwu/MIDI-LLM_Llama-3.2-1B"
SYSTEM = "You are a world-class composer. Please compose some music according to the following description: "
MIDI_LO, MIDI_HI = LLAMA_VOCAB_SIZE, LLAMA_VOCAB_SIZE + AMT_GPT2_BOS_ID   # = ALLOWED_TOKEN_IDS
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PAD_ID = 128009                                                            # <|eot_id|>, masked anyway


# --- LoRA (no peft on Oscar; saved in PEFT's format so vLLM can load it) -------------------

class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale, self.enabled = base, alpha / r, True
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))             # PEFT's default init

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        return y + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scale


def add_lora(model, r, alpha):
    for p in model.parameters():
        p.requires_grad_(False)
    for name, mod in list(model.named_modules()):
        for child, sub in list(mod.named_children()):
            if child in TARGETS and isinstance(sub, nn.Linear):
                setattr(mod, child, LoRALinear(sub, r, alpha))
    return lora_modules(model)


def lora_modules(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def lora_params(model):
    return [p for m in lora_modules(model).values() for p in (m.lora_A, m.lora_B)]


def set_lora(model, on):
    for m in lora_modules(model).values():
        m.enabled = on


def lora_state(model):
    return {n: (m.lora_A.detach().cpu(), m.lora_B.detach().cpu()) for n, m in lora_modules(model).items()}


def load_lora_state(model, state):
    for n, m in lora_modules(model).items():
        a, b = state[n]
        m.lora_A.data.copy_(a)
        m.lora_B.data.copy_(b)


def save_peft(model, path, r, alpha, base=MODEL):
    from safetensors.torch import save_file
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    sd = {}
    for n, m in lora_modules(model).items():
        sd[f"base_model.model.{n}.lora_A.weight"] = m.lora_A.detach().float().cpu().contiguous()
        sd[f"base_model.model.{n}.lora_B.weight"] = m.lora_B.detach().float().cpu().contiguous()
    save_file(sd, str(path / "adapter_model.safetensors"))
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base, "r": r,
           "lora_alpha": alpha, "target_modules": list(TARGETS), "lora_dropout": 0.0, "bias": "none",
           "fan_in_fan_out": False, "use_rslora": False, "use_dora": False, "modules_to_save": None,
           "init_lora_weights": True, "inference_mode": True}
    (path / "adapter_config.json").write_text(json.dumps(cfg, indent=1))


# --- log-probs over the MIDI-token softmax ---------------------------------------------------

def collate(seqs, idx, device):
    """Right-padded (ids, mask, start, comp_mask): start[i] = index of the first completion token."""
    L = max(len(seqs[i][0]) + len(seqs[i][1]) for i in idx)
    T = max(len(seqs[i][1]) for i in idx)
    ids = torch.full((len(idx), L), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(idx), L), dtype=torch.long)
    comp = torch.zeros((len(idx), T), dtype=torch.bool)
    start = []
    for r, i in enumerate(idx):
        p, c = seqs[i]
        ids[r, :len(p) + len(c)] = torch.tensor(p + c)
        mask[r, :len(p) + len(c)] = 1
        comp[r, :len(c)] = True
        start.append(len(p))
    return ids.to(device), mask.to(device), torch.tensor(start, device=device), comp.to(device)


def midi_logprobs(model, ids, mask, start, T, entropy=False, with_logits=False):
    """(B, T) log-probs of the completion tokens under softmax over MIDI tokens only (+ entropy). With
    with_logits also the (B, T, MIDI vocabulary) logits: row t is the distribution completion token t came from."""
    h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    pos = (start[:, None] - 1 + torch.arange(T, device=ids.device)[None]).clamp(max=ids.size(1) - 2)
    hs = h.gather(1, pos[..., None].expand(-1, -1, h.size(-1)))
    logits = (hs @ model.lm_head.weight[MIDI_LO:MIDI_HI].T).float()
    tgt = (ids.gather(1, pos + 1) - MIDI_LO).clamp(0, MIDI_HI - MIDI_LO - 1)
    lse = torch.logsumexp(logits, -1)
    logp = logits.gather(-1, tgt[..., None]).squeeze(-1) - lse
    ent = None
    if entropy:
        with torch.no_grad():
            lp = logits - lse[..., None]
            ent = -(lp.exp() * lp).sum(-1)
    return (logp, ent, logits) if with_logits else (logp, ent)


def range_dense_loss(logits, groups):
    """The exact range loss of one sample (--range_dense). logits: (T, MIDI vocabulary) of its completion.
    groups: one (positions, weights, cols, out, chance) per restricted instrument (dense_range()).

    At each position where the sample plays a note of the instrument, take the model's distribution over all the
    note tokens that instrument could play there (cols; softmax over those alone, so it is the choice of pitch
    given that the instrument plays) and add weight * (P(pitch outside the requested range) - P(pitch outside a
    range drawn by chance)). This is the expectation of credit.range_parts()' penalty minus chance over the pitch
    the model could have sampled, instead of its value at the one pitch it did sample; it says nothing about
    whether or when the instrument plays. Returns (loss sum, sum of w * P(out), sum of w * P(chance), sum of w)."""
    dev = logits.device
    tot = logits.new_zeros(())
    s_out = s_ch = s_w = 0.0
    for pos, w, cols, out, ch in groups:
        lg = logits[torch.as_tensor(pos, device=dev)[:, None], torch.as_tensor(cols, device=dev)[None, :]]
        p = torch.softmax(lg, -1)
        w = torch.as_tensor(w, dtype=torch.float32, device=dev)
        po = (p * torch.as_tensor(out, device=dev)).sum(-1)
        pc = (p * torch.as_tensor(ch, device=dev)).sum(-1)
        tot = tot + (w * (po - pc)).sum()
        s_out, s_ch = s_out + float((w * po).detach().sum()), s_ch + float((w * pc).detach().sum())
        s_w += float(w.sum())
    return tot, s_out, s_ch, s_w


def range_target_loss(logits, ref_logits, groups):
    """The range target loss of one sample (--range_target). logits, ref_logits: (T, MIDI vocabulary) of its
    completion under the trained model and under the starting model (adapter off). groups: as range_dense_loss().

    At each position where the sample plays a note of a restricted instrument, the target is the starting model's
    distribution over that instrument's note tokens (cols) with the pitches outside the requested range set to
    zero, renormalised; the loss is weight * KL(target || trained model over cols). It is zero exactly when the
    model keeps the starting model's preferences among the pitches in range and plays none outside: narrowing
    to a few pitches or jumping to the far register raises it. Not centred on chance (a centred difference of
    two such terms has no lower bound), so a model that ignores the request can gain by drifting toward the
    pitches most ranges contain: read the chance-adjusted metrics for that.
    Returns (loss sum, sums over the positions of w * {P(out) of the model, P(out by chance), the starting
    model's mass in range, the target's entropy, the entropy of the model's in-range pitches}, with "w" the
    sum of w)."""
    dev = logits.device
    tot = logits.new_zeros(())
    s = {"out": 0.0, "chance": 0.0, "ref_in": 0.0, "ent_target": 0.0, "ent_model": 0.0, "w": 0.0}
    for pos, w, cols, out, ch in groups:
        ix = (torch.as_tensor(pos, device=dev)[:, None], torch.as_tensor(cols, device=dev)[None, :])
        logp = torch.log_softmax(logits[ix], -1)
        w = torch.as_tensor(w, dtype=torch.float32, device=dev)
        inside = 1.0 - torch.as_tensor(out, dtype=torch.float32, device=dev)
        with torch.no_grad():
            ref_p = torch.softmax(ref_logits[ix].float(), -1)
            ref_in = (ref_p * inside).sum(-1)
            t = (ref_p + 1e-9) * inside                      # no mass in range at all: uniform over the range
            t = t / t.sum(-1, keepdim=True)
            p = logp.exp()
            q = p * inside
            q = q / q.sum(-1, keepdim=True).clamp_min(1e-12)
            s["out"] += float((w * (p * (1.0 - inside)).sum(-1)).sum())
            s["chance"] += float((w * (p * torch.as_tensor(ch, device=dev)).sum(-1)).sum())
            s["ref_in"] += float((w * ref_in).sum())
            s["ent_target"] += float((w * -torch.xlogy(t, t).sum(-1)).sum())
            s["ent_model"] += float((w * -torch.xlogy(q, q).sum(-1)).sum())
            s["w"] += float(w.sum())
        tot = tot + (w * (torch.xlogy(t, t) - t * logp).sum(-1)).sum()
    return tot, s


def train_step(model, opt, seqs, adv, args, device, dense=None):
    """One on-policy GRPO update. seqs: [(prompt ids, completion ids)]; adv[i] is one advantage for the
    whole sequence (a number) or one per completion token (an array as long as the completion).
    dense (--range_dense or --range_target): per sequence None or the groups of range_dense_loss(); the loss
    gains weight * (sum of those losses) / (number of completion tokens)."""
    model.train()
    n_tok = sum(len(c) for _, c in seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    kl_sum = pg_sum = 0.0
    d_sum = d_out = d_ch = d_w = 0.0
    w_dense = float(getattr(args, "range_dense", 0.0) or 0.0) if dense is not None else 0.0
    w_target = float(getattr(args, "range_target", 0.0) or 0.0) if dense is not None else 0.0
    t_sum, t_s = 0.0, {}
    ent = None
    for k in range(0, len(order), args.micro_bs):
        idx = order[k:k + args.micro_bs]
        ids, mask, start, comp = collate(seqs, idx, device)
        T = comp.size(1)
        ref = ref_lg = None
        if args.beta > 0 or w_target > 0:
            with torch.no_grad():
                set_lora(model, False)
                ref, _, *ref_lg = midi_logprobs(model, ids, mask, start, T, with_logits=w_target > 0)
                set_lora(model, True)
            if args.beta <= 0:
                ref = None
        logp, e, *lg = midi_logprobs(model, ids, mask, start, T, entropy=ent is None,
                                     with_logits=w_dense > 0 or w_target > 0)
        if e is not None:
            ent = float(e[comp].mean())
        a = torch.zeros(len(idx), T, dtype=torch.float32, device=device)
        for r, i in enumerate(idx):
            n = len(seqs[i][1])
            if np.ndim(adv[i]) == 0:
                a[r, :n] = float(adv[i])
            else:
                assert len(adv[i]) == n, (len(adv[i]), n)
                a[r, :n] = torch.as_tensor(np.asarray(adv[i]), dtype=torch.float32, device=device)
        pg = -a * torch.exp(logp - logp.detach())
        loss_tok = pg
        if ref is not None:
            d = ref - logp
            kl = torch.exp(d) - d - 1
            loss_tok = pg + args.beta * kl
            kl_sum += float(kl.detach()[comp].sum())
        loss = loss_tok[comp].sum() / n_tok
        if w_dense > 0:
            for r, i in enumerate(idx):
                if dense[i]:
                    d, so, sc, sw = range_dense_loss(lg[0][r], dense[i])
                    loss = loss + w_dense * d / n_tok
                    d_sum, d_out, d_ch, d_w = d_sum + float(d.detach()), d_out + so, d_ch + sc, d_w + sw
        if w_target > 0:
            for r, i in enumerate(idx):
                if dense[i]:
                    d, st = range_target_loss(lg[0][r], ref_lg[0][r], dense[i])
                    loss = loss + w_target * d / n_tok
                    t_sum += float(d.detach())
                    for kk, vv in st.items():
                        t_s[kk] = t_s.get(kk, 0.0) + vv
        loss.backward()
        pg_sum += float(pg.detach()[comp].sum())
    gn = torch.nn.utils.clip_grad_norm_(lora_params(model), args.max_grad_norm)
    opt.step()
    opt.zero_grad(set_to_none=True)
    out = {"kl": kl_sum / n_tok, "pg_loss": pg_sum / n_tok, "entropy_mb0": ent, "grad_norm": float(gn)}
    if w_dense > 0:          # before this step's update: the model that drew the samples
        out.update({"dense_loss": w_dense * d_sum / n_tok, "dense_n": d_w,
                    "dense_out": d_out / d_w if d_w else None, "dense_chance": d_ch / d_w if d_w else None,
                    "dense_gap": (d_out - d_ch) / d_w if d_w else None})
    if w_target > 0:         # P(out) under the same names as --range_dense, so the runs compare
        tw = t_s.get("w", 0.0)
        per = lambda k: t_s[k] / tw if tw else None                                      # noqa: E731
        out.update({"target_loss": w_target * t_sum / n_tok, "target_kl": t_sum / tw if tw else None, "dense_n": tw,
                    "dense_out": per("out"), "dense_chance": per("chance"),
                    "dense_gap": (t_s["out"] - t_s["chance"]) / tw if tw else None,
                    "target_ref_in": per("ref_in"), "target_ent": per("ent_target"),
                    "target_ent_model": per("ent_model")})
    return out


# --- environment, rollouts, rewards ----------------------------------------------------------

def combos(spec):
    """--combos: "all" (the 15 combinations), or a list like "intervals" or "range/key+range"
    ("/" between combinations, "+" inside one; no commas, which sbatch --export would split)."""
    import prompts as P
    if spec in (None, "all"):
        return P.COMBOS
    out = [tuple(sorted(c.split("+"), key=P.FAMILIES.index)) for c in spec.split("/")]
    assert all(c in P.COMBOS for c in out), spec
    return out


def credit_fams(spec):
    """--credit_fams: None for "all", else the set of constraint types that get reward and per-note credit
    ("key" or "key+range"; "+" or "/" between them, no commas)."""
    import reward_rl as RL
    if spec in (None, "all"):
        return None
    out = frozenset(spec.replace("/", "+").split("+"))
    assert out and out <= set(RL.FAMILIES), spec
    return out


def load_caps(args):
    """The training captions; with --bench v3 each also carries the instruments that can get a range."""
    if getattr(args, "bench", "v0") == "v3":
        import prompts_v3 as P3
        return P3.load_captions(Path(args.captions))
    import prompts as P
    return P.load_captions(Path(args.captions))


def draw_items(caps, step, args):
    """One step's prompts. --bench v3 draws them from benchmark v3's generator (bench/v3/prompts_v3.py): the
    same as v0 for the combinations without a range; with one, a caption that names at least one of the four
    instruments and a range for one or more of the instruments it names. Training wordings only."""
    import prompts as P
    v3 = getattr(args, "bench", "v0") == "v3"
    if v3:
        import prompts_v3 as P3
    rng = random.Random(f"rl|{args.seed}|{step}")
    pool = combos(getattr(args, "combos", "all"))
    solo = {c["caption_id"] for c in caps if c["n_pitched"] <= 1}
    share = len(solo) / len(caps)
    if v3:                                           # a range prompt draws its caption from those naming an instrument
        named = [c for c in caps if c["range_groups"]]
        share_named = sum(c["caption_id"] in solo for c in named) / max(len(named), 1)
    pairs = v3 and getattr(args, "range_pairs", False)
    items = []
    while len(items) < args.prompts_per_step:
        fams = rng.choice(pool)
        if pairs and "range" in fams:                # two prompts that differ in the range sentences alone (pairs.py)
            import pairs as PR
            new = PR.pair_items(fams, caps, rng, split="train")[:args.prompts_per_step - len(items)]
        else:
            new = [(P3 if v3 else P).sample_item(fams, caps, rng, split="train")]
        for it in new:
            if "polyphony" in fams:                  # the limits this caption could have come with (chance baseline)
                import credit as C
                it["limit_probs"] = C.caption_limit_probs(fams, it["caption_id"] in solo,
                                                          share_named if v3 and "range" in fams else share)
            if "pair_side" in it:                    # the twin is the neighbouring item
                it["pair"] = f"rl_{step:05d}_{len(items) + 1 - 2 * it['pair_side']:02d}"
            items.append({"id": f"rl_{step:05d}_{len(items):02d}", **it})
    return items


def prompt_ids(tok, items):
    enc = tok([SYSTEM + it["prompt"] + " " for it in items])["input_ids"]
    return [ids + [AMT_GPT2_BOS_ID + LLAMA_VOCAB_SIZE] for ids in enc]


def make_llm(args):
    from vllm import LLM
    os.environ["MIDILLM_TOPK"] = str(args.top_k)
    # engine processes import the logits processors from bench/rl and bench/oscar
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(HERE), str(OSCAR_DIR), os.environ.get("PYTHONPATH")) if p)
    procs = ["midi_logitsproc:MidiOnly"] + (["topk_logitsproc:TopKMask"] if args.top_k > 0 else [])
    return LLM(model=args.model, tokenizer=args.model, dtype="bfloat16", gpu_memory_utilization=args.vllm_mem,
               max_model_len=args.max_model_len, max_num_seqs=args.prompts_per_step * args.group,
               seed=args.seed, enable_lora=True, max_lora_rank=args.lora_r, max_loras=1, logits_processors=procs)


def rollout(llm, prompts, args, n, lora_path=None, lora_id=None, max_tokens=None, logprobs=None):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    # MIDI-only via midi_logitsproc.MidiOnly: allowed_token_ids breaks with LoRA's padded vocabulary
    sp = SamplingParams(n=n, temperature=args.temperature, top_p=args.top_p, top_k=-1,
                        max_tokens=max_tokens or args.max_tokens, detokenize=False, logprobs=logprobs)
    lr = LoRARequest(f"step{lora_id}", lora_id, str(lora_path)) if lora_path else None
    return llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp, lora_request=lr, use_tqdm=False)


def stop_times(spec):
    """--stops: () for none, else the stop times in seconds, ascending ("10/20/30"; no commas)."""
    if not spec or spec in ("none", "0"):
        return ()
    out = tuple(float(x) for x in spec.replace("+", "/").split("/"))
    assert all(s > 0 for s in out) and list(out) == sorted(set(out)), spec
    return out


def _score(job):
    """(reward, info, penalties) of one sample. job = (tokens, item, caption, credit, second, chance_cap
    [, credit_fams [, stops]]). With stop times the sample is cut at each one (reward.stop_index) and every cut
    is scored like a whole sample with the guard floors of that stop: the reward is the mean over the stops,
    info is that of the longest cut plus "cuts" (token index per stop), "ended_by_stop" and "stops" (reward,
    gate and checks per stop), and the penalties are a list with one entry per stop."""
    tokens, item, cap, credit, second, chance_cap, *rest = job
    only = rest[0] if rest else None                    # --credit_fams: the types that count toward the reward
    stops = rest[1] if len(rest) > 1 else ()
    if not stops:
        return _score_one(tokens, item, cap, credit, second, chance_cap, only)
    import reward as R
    cuts = [R.stop_index(tokens, s)[0] for s in stops]
    per = [_score_one(tokens[:n], item, cap, credit, second, chance_cap, only, s) for n, s in zip(cuts, stops)]
    info = dict(per[-1][1])
    info["cuts"], info["ended_by_stop"] = cuts, cuts[-1] < len(tokens)
    info["stops"] = {f"{s:g}": {"reward": p[0], **{k: p[1][k] for k in ("gate_why", "checks", "all", "chance", "range_parts")
                                                   if k in p[1]}}
                     for s, p in zip(stops, per)}
    return float(np.mean([p[0] for p in per])), info, ([p[2] for p in per] if credit != "none" else None)


GUARD_CREDIT = os.environ.get("MIDI_RL_GUARD_CREDIT", "0") == "1"     # set by --guard_credit; the workers read it too
NARROW_CHARGE = float(os.environ.get("MIDI_RL_NARROW_CHARGE", "0"))    # set by --narrow_charge; the workers read it too
NARROW_FROM = float(os.environ.get("MIDI_RL_NARROW_FROM", "1"))        # set by --narrow_from


def _guard(p, info, fam):
    """The guard each token of one constraint type is under: the sample's guard of that type, or for a
    benchmark v3 range the guard of the token's own instrument (1 for the tokens of no restricted instrument)."""
    if "part" not in p:
        return info["guard"][fam]
    return np.array(list(info["part_guard"]) + [1.0], dtype=np.float32)[p["part"]]       # index -1 = no instrument


def _score_one(tokens, item, cap, credit, second, chance_cap, only=None, stop=None):
    import reward_rl as RL
    pens = None
    if credit != "none" or chance_cap > 0:
        import credit as C
        pens = C.penalties(tokens, item, intervals="pair" if credit == "none" else credit, second=second,
                           chance_cap=chance_cap)
    chance = {f: {"pass": p["chance_pass"], "partial": p["chance_partial"], "weight": p["weight"],
                  **({"parts": p["parts"]} if "parts" in p else {})}
              for f, p in pens.items()} if chance_cap > 0 else None
    r, info = RL.reward(tokens, item, chance, only, stop)
    if pens and GUARD_CREDIT:        # what a note earns for being allowed here and forbidden elsewhere, times the
        for f, p in pens.items():    # sample's guards: a sample that fits the prompt the cheap way earns less
            p["chance"] = np.where(p["pen"] > 0, p["chance"], p["chance"] * _guard(p, info, f)).astype(np.float32)
    if pens and NARROW_CHARGE and "gate_why" not in info:
        # A sample that fits the prompt the cheap way (guard under 1) is charged on every token that can be at
        # fault, the same amount whatever the prompt asks: NARROW_CHARGE * max(0, 1 - guard / NARROW_FROM). At 1, a
        # sample with guard 0 is treated as if every note broke the constraint. Without it such a sample has no
        # penalties at all and beats every ordinary sample of its prompt (rl_pn_range_guard, 2026-12-02).
        # NARROW_FROM under 1 leaves ordinary samples alone: 8-11% of the start model's samples have a range
        # guard under 0.75, 3-4% under 0.5, and those are sparser, so a charge from 1 pushes toward denser music.
        # A v3 range charges each restricted instrument's notes by that instrument's own guard.
        for f, p in pens.items():
            c = NARROW_CHARGE * np.maximum(0.0, 1.0 - _guard(p, info, f) / NARROW_FROM)
            p["chance"] = (p["chance"] - c * (p["cls"] >= 0)).astype(np.float32)
    info["recall"] = RL.instrument_recall(tokens, cap) if cap else None
    if pens and "gate_why" not in info:                  # the blame must add up to the benchmark's own count
        for f, p in pens.items():                        # (a v3 range: to its mean over the instruments, "partial")
            part = p["partial"] if "partial" in p else 1 - p["count"] / p["total"] if p["total"] else 1.0
            assert abs(part - info["checks"][f][1]) < 1e-9 and abs(p["note_sum"] - p["count"]) < 1e-3, \
                (f, part, info["checks"][f], p["note_sum"], p["count"])
    return r, info, (pens if credit != "none" else None)


def _range_part_stats(rows, suffix=""):
    """Benchmark v3's range per restricted instrument (reward_rl.range_part_rows), over the samples that pass the
    gates: the share that plays, and over those that play: range met and its chance, notes in range and their
    chance, and (whole-step rows only) the guard, the share of parts with a guard under 0.5 and the pitch span."""
    if not rows:
        return {}
    pl = [r for r in rows if r["plays"]]
    out = {f"range_play{suffix}": len(pl) / len(rows)}
    if pl:
        out[f"range_part_pass{suffix}"] = float(np.mean([r["ok"] for r in pl]))
        out[f"range_in{suffix}"] = float(np.mean([r["partial"] for r in pl]))
        if "fit" in pl[0]:
            out[f"range_part_pass_chance{suffix}"] = float(np.mean([r["fit"] for r in pl]))
            out[f"range_in_chance{suffix}"] = float(np.mean([r["chance_partial"] for r in pl]))
        if not suffix:
            out["range_guard"] = float(np.mean([r["guard"] for r in pl]))
            out["range_guard_low"] = float(np.mean([r["guard"] < 0.5 for r in pl]))
            out["range_span"] = float(np.mean([r["span"] for r in pl]))
    return out


def summarize(items, rewards, infos, G, only=None):
    """Per-step metrics from the rollouts. With `only` (--credit_fams) also the share of prompts that have a
    credited type and the mean reward on those (the other prompts' reward is a constant)."""
    import reward_rl as RL
    r = np.array(rewards)
    out = {}
    if only is not None:
        cred = np.repeat([bool(only & set(it["params"])) for it in items], G)
        out = {"credited_share": float(cred.mean()), "reward_credited": float(r[cred].mean()) if cred.any() else None}
    out = {**out, "reward": float(r.mean()), "reward_std": float(r.std()),
           "groups_no_spread": float(np.mean(r.reshape(-1, G).std(1) < 1e-6)),
           "all_pass": float(np.mean([i["all"] and "gate_why" not in i for i in infos])),
           "gate": float(np.mean(["gate_why" not in i for i in infos]))}
    for why in ("benchmark", "time_limit", "drums"):
        out[f"gated_{why}"] = float(np.mean([i.get("gate_why") == why for i in infos]))
    for f in RL.FAMILIES:
        sel = [i for k, i in enumerate(infos) if f in items[k // G]["params"]]
        if sel:
            out[f"{f}_pass"] = float(np.mean([i["checks"][f][0] and "gate_why" not in i for i in sel]))
            out[f"{f}_partial"] = float(np.mean([i["checks"][f][1] for i in sel]))
            if "chance" in sel[0]:       # the same samples under the generator's other values; gated as above
                out[f"{f}_pass_chance"] = float(np.mean([0.0 if "gate_why" in i else i["chance"][f][0] for i in sel]))
                out[f"{f}_partial_chance"] = float(np.mean([i["chance"][f][1] if i["gate"] else 0.0 for i in sel]))
    out.update(_range_part_stats([r for i in infos for r in i.get("range_parts", ())]))
    live = [(set(items[k // G]["params"]), i) for k, i in enumerate(infos) if "gate_why" not in i]
    for name, fams in (("fill", {"polyphony", "intervals"}), ("len_guard", {"polyphony", "intervals"}),
                       ("var_guard", {"key", "intervals"})):
        sel = [i[name] for p, i in live if p & fams]
        out[name] = float(np.mean(sel)) if sel else None
    for key in ("texture", "pitched_share", "pitch_classes", "variety", "n_parts", "last_onset_s", "note_len_s"):
        out[key] = float(np.mean([i[key] for i in infos]))
    for m in (1, 4, 8):                  # polyphony by requested limit (a limit of 1 is rare: about 1 prompt in 11)
        sel = [i for k, i in enumerate(infos) if items[k // G]["params"].get("polyphony", {}).get("max") == m]
        out[f"poly{m}_n"] = len(sel)
        if sel:
            out[f"poly{m}_pass"] = float(np.mean([i["checks"]["polyphony"][0] and "gate_why" not in i for i in sel]))
            out[f"poly{m}_partial"] = float(np.mean([i["checks"]["polyphony"][1] for i in sel]))
            out[f"poly{m}_texture"] = float(np.mean([i["texture"] for i in sel]))
    if only is not None:                 # does the music move where nothing is rewarded?
        for name, mask in (("cred", cred), ("uncred", ~cred)):
            sel = [i for k, i in enumerate(infos) if mask[k]]
            for key in ("pitch_classes", "texture", "note_len_s", "n_parts") if sel else ():
                out[f"{key}_{name}"] = float(np.mean([i[key] for i in sel]))
            if sel:
                out[f"gate_{name}"] = float(np.mean(["gate_why" not in i for i in sel]))
    rc = [i["recall"] for i in infos if i.get("recall") is not None]
    out["instrument_recall"] = float(np.mean(rc)) if rc else None
    if "stops" in infos[0]:              # with --stops everything above is the longest cut; here the curve over the stops
        out["ended_by_stop"] = float(np.mean([i["ended_by_stop"] for i in infos]))
        out["tokens_scored"] = float(np.mean([i["cuts"][-1] for i in infos]))
        for lab in infos[0]["stops"]:
            st = [i["stops"][lab] for i in infos]
            live = lambda s: "gate_why" not in s
            out[f"reward@{lab}"] = float(np.mean([s["reward"] for s in st]))
            out[f"gate@{lab}"] = float(np.mean([live(s) for s in st]))
            out[f"all_pass@{lab}"] = float(np.mean([s["all"] and live(s) for s in st]))
            for f in RL.FAMILIES:
                sel = [s for k, s in enumerate(st) if f in items[k // G]["params"]]
                if sel:
                    out[f"{f}_pass@{lab}"] = float(np.mean([s["checks"][f][0] and live(s) for s in sel]))
                    if "chance" in sel[0]:
                        out[f"{f}_pass_chance@{lab}"] = float(np.mean([s["chance"][f][0] if live(s) else 0.0 for s in sel]))
            sel = [s for k, s in enumerate(st) if items[k // G]["params"].get("polyphony", {}).get("max") == 1]
            if sel:
                out[f"poly1_pass@{lab}"] = float(np.mean([s["checks"]["polyphony"][0] and live(s) for s in sel]))
            out.update(_range_part_stats([r for s in st for r in s.get("range_parts", ())], f"@{lab}"))
    return out


def step_advantages(rewards, pens, items, infos, args, scales):
    """(advantages, anything to train on?, stats) for one batch: per sample an array with one value per
    completion token, or a single number with --credit none.

    Whole-sample part: the reward minus its group mean. Per-token part: credit.advantages. Each is divided by
    a scale. With --scale_ema above 0 the scale is a running average over earlier batches (`scales`, updated
    here after use; a first batch uses its own value), so it does not depend on what this batch happened to
    draw. With 0 it is this batch's own standard deviation, as in the first runs: that shrinks the penalties
    in the batches that have many of them (see credit.advantages).

    With --credit_fams only the listed constraint types count: a prompt without any of them gets exactly zero
    advantage (gated samples too), and the scales are taken over the credited prompts alone, so those are
    treated as in a run that draws only them. The other prompts still go through train_step, where the KL
    term holds the model to the starting model on them."""
    ema = getattr(args, "scale_ema", 0.0)
    only = credit_fams(getattr(args, "credit_fams", None))
    cred = np.array([only is None or bool(only & set(it["params"])) for it in items])

    def running(name, now):
        use = scales.get(name) if ema > 0 else None
        if ema > 0 and now > 1e-8:
            scales[name] = now if name not in scales else ema * scales[name] + (1 - ema) * now
        return use or now

    stops = stop_times(getattr(args, "stops", ""))
    if stops:
        return _stop_advantages(pens, items, infos, args, scales, stops, only, cred, running)
    r = np.array(rewards).reshape(len(items), args.group)
    centered = r - r.mean(1, keepdims=True)
    centered[~cred] = 0.0
    sd = running("seq", float(centered[cred].std()) if cred.any() else 0.0)
    seq_adv = (centered / (sd + 1e-6)).reshape(-1) if sd > 1e-8 else np.zeros(r.size)
    if args.credit == "none":
        return (args.w_seq * seq_adv).tolist(), sd > 1e-8, {"scale_seq": sd}
    import credit as C
    fams = sorted({f for it in items for f in it["params"] if only is None or f in only})
    used = {f: scales[f"tok_{f}"] for f in fams if f"tok_{f}" in scales} if ema > 0 else None
    tok_adv, stats = C.advantages(pens, items, args.group, ["gate_why" in i for i in infos], args.adv_clip, used,
                                  only)
    for f in fams:
        if stats.get(f"tok_{f}_std"):
            stats[f"tok_{f}_scale"] = running(f"tok_{f}", stats[f"tok_{f}_std"])
    adv = [args.w_seq * seq_adv[k] + args.w_tok * tok_adv[k] for k in range(len(tok_adv))]
    stats["adv_tok_abs"] = float(np.mean([np.abs(a).mean() for a in tok_adv]))
    if only is not None:                 # over the credited prompts alone: comparable with a run that draws only those
        sel = [np.abs(a).mean() for k, a in enumerate(tok_adv) if cred[k // args.group] and len(a)]
        stats["adv_tok_abs_credited"] = float(np.mean(sel)) if sel else None
    stats["scale_seq"] = sd
    return adv, any(np.abs(a).max() > 0 for a in adv), stats


def _stop_advantages(pens, items, infos, args, scales, stops, only, cred, running):
    """step_advantages with --stops: the objective is the mean over the stop times of what each cut scores, so
    a token's advantage is the mean over the stops of the advantage that stop gives it, and a stop gives nothing
    to the tokens after its cut (they cannot change its score). Each array ends at the sample's longest cut;
    the tokens after it are not trained on.

    Whole-sample part: per stop, the cut's reward minus its group mean, to the tokens before that cut; divided
    by the scale of the sample's mean over the stops, so a token before the first cut gets what it would get
    from the mean reward. Per-token part: credit.advantages per stop (its own gated samples dropped), all
    stops divided by the same running scale (a first batch: each by its own standard deviation)."""
    import credit as C
    labs = [f"{s:g}" for s in stops]
    n, S, G = len(infos), len(stops), args.group
    cuts = [i["cuts"] for i in infos]
    r = np.array([[i["stops"][lab]["reward"] for lab in labs] for i in infos]).reshape(len(items), G, S)
    cen = r - r.mean(1, keepdims=True)
    cen[~cred] = 0.0
    sd = running("seq", float(cen.mean(2)[cred].std()) if cred.any() else 0.0)
    cen = cen.reshape(n, S)
    seq = [np.zeros(c[-1], dtype=np.float32) for c in cuts]
    if sd > 1e-8:
        for k in range(n):
            for j in range(S):
                seq[k][:cuts[k][j]] += cen[k, j] / (sd + 1e-6) / S
    if args.credit == "none":
        return [args.w_seq * a for a in seq], sd > 1e-8, {"scale_seq": sd}
    fams = sorted({f for it in items for f in it["params"] if only is None or f in only})
    ema = getattr(args, "scale_ema", 0.0)
    used = {f: scales[f"tok_{f}"] for f in fams if f"tok_{f}" in scales} if ema > 0 else None
    tok = [np.zeros(c[-1], dtype=np.float32) for c in cuts]
    stats, stds = {}, {f: [] for f in fams}
    for j, lab in enumerate(labs):
        adv_j, st = C.advantages([p[j] if p is not None else None for p in pens], items, G,
                                 ["gate_why" in i["stops"][lab] for i in infos], args.adv_clip, used, only)
        for k in range(n):
            tok[k][:len(adv_j[k])] += adv_j[k] / S
        for f in fams:
            if st.get(f"tok_{f}_std"):
                stds[f].append(st[f"tok_{f}_std"])
        stats.update({k: v for k, v in st.items() if not k.endswith("_std")})        # blamed, chance: the longest cut's
    for f in fams:
        if stds[f]:
            stats[f"tok_{f}_std"] = float(np.mean(stds[f]))
            stats[f"tok_{f}_scale"] = running(f"tok_{f}", stats[f"tok_{f}_std"])
    adv = [args.w_seq * seq[k] + args.w_tok * tok[k] for k in range(n)]
    stats["adv_tok_abs"] = float(np.mean([np.abs(a).mean() for a in tok if len(a)]))
    if only is not None:
        sel = [np.abs(a).mean() for k, a in enumerate(tok) if cred[k // G] and len(a)]
        stats["adv_tok_abs_credited"] = float(np.mean(sel)) if sel else None
    stats["scale_seq"] = sd
    return adv, any(len(a) and np.abs(a).max() > 0 for a in adv), stats


def dense_range(items, pens, infos, args, stops):
    """--range_dense: per sample, what range_dense_loss() needs: None (no v3 range, or nothing to judge), or one
    (positions, weights, cols, out, chance) per restricted instrument that has judged notes.

    Positions: the note tokens of that instrument in the longest cut (credit.range_parts' "part"), the ones the
    sampled per-note credit judges. Weight: the share of the stop times whose cut contains the token and at which
    the sample passes the gates, so a token counts as often as it does in --stops' mean over the cuts (without
    stops: 1 for a sample that passes the gates). cols / out / chance: credit.range_dense_parts."""
    import credit as C
    G = args.group
    labs = [f"{s:g}" for s in stops]
    cache, out = {}, []
    for k, info in enumerate(infos):
        it = items[k // G]
        v = it["params"].get("range")
        pk = pens[k]
        if not v or "parts" not in v or pk is None:
            out.append(None)
            continue
        p = (pk[-1] if stops else pk)["range"]
        n = len(p["part"])
        if stops:
            w = np.zeros(n, dtype=np.float32)
            for cut, lab in zip(info["cuts"], labs):
                if "gate_why" not in info["stops"][lab]:
                    w[:cut] += 1.0 / len(stops)
        else:
            w = np.full(n, 0.0 if "gate_why" in info else 1.0, dtype=np.float32)
        if k // G not in cache:
            cache[k // G] = C.range_dense_parts(v, args.chance_cap)
        groups = []
        for j, d in enumerate(cache[k // G]):
            pos = np.nonzero((p["part"] == j) & (p["cls"] == C.NOTE) & (w > 0))[0]
            if len(pos):
                groups.append((pos, w[pos], d["cols"], d["out"], d["chance"]))
        out.append(groups or None)
    return out


# --- main ------------------------------------------------------------------------------------

def load_policy(args, device):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device)
    model.config.use_cache = False
    add_lora(model, args.lora_r, args.lora_alpha)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def check_sync(args):
    """Adapter with random B: vLLM's log-probs of its own samples vs HF with and without the adapter."""
    from transformers import AutoTokenizer
    run = Path(args.run_dir)
    llm = make_llm(args)
    device = torch.device("cuda")
    model = load_policy(args, device)
    torch.manual_seed(0)
    for m in lora_modules(model).values():
        m.lora_B.data.normal_(0, 0.02)
    save_peft(model, run / "sync_check", args.lora_r, args.lora_alpha, base=args.model)
    tok = AutoTokenizer.from_pretrained(args.model, pad_token="<|eot_id|>")
    caps = load_caps(args)
    prompts = prompt_ids(tok, draw_items(caps, 0, args)[:4])
    model.eval()
    res = {}
    for name, path in (("lora", run / "sync_check"), ("base", None)):
        outs = rollout(llm, prompts, args, 1, lora_path=path, lora_id=1 if path else None, max_tokens=150, logprobs=0)
        seqs = [(p, list(o.outputs[0].token_ids)) for p, o in zip(prompts, outs)]
        v = [lp[t].logprob for o in outs for t, lp in zip(o.outputs[0].token_ids, o.outputs[0].logprobs)]
        for on in (True, False):
            set_lora(model, on)
            with torch.no_grad():
                ids, mask, start, comp = collate(seqs, range(len(seqs)), device)
                h = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
                logits = (h @ model.lm_head.weight.T).float()
                # vLLM's default logprobs are raw (full vocabulary); the MIDI-only softmax is what we train on
                for norm, lp_all in (("full", torch.log_softmax(logits, -1)),
                                     ("midi", logits - torch.logsumexp(logits[..., MIDI_LO:MIDI_HI], -1, keepdim=True))):
                    hf = []
                    for r, (p, c) in enumerate(seqs):
                        pos = torch.arange(len(p) - 1, len(p) - 1 + len(c), device=device)
                        hf += lp_all[r, pos, torch.tensor(c, device=device)].tolist()
                    res[f"{norm}:vllm_{name}_vs_hf_{'lora' if on else 'base'}"] = \
                        float(np.mean(np.abs(np.array(v) - np.array(hf))))
    set_lora(model, True)
    print("SYNC " + json.dumps(res), flush=True)
    ok = any(res[f"{n}:vllm_lora_vs_hf_lora"] < 0.5 * res[f"{n}:vllm_lora_vs_hf_base"] and
             res[f"{n}:vllm_base_vs_hf_base"] < 0.5 * res[f"{n}:vllm_base_vs_hf_lora"] for n in ("full", "midi"))
    print("SYNC_OK" if ok else "SYNC_FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--captions", default=str(OSCAR_DIR / "captions" / "midicaps_train10k_stripped_qwen38_27b.jsonl"))
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prompts_per_step", type=int, default=16)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=2046)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.98)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--beta", type=float, default=0.04, help="KL to the base model, per token (k3)")
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--micro_bs", type=int, default=4)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--vllm_mem", type=float, default=0.35)
    ap.add_argument("--max_model_len", type=int, default=2560)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt_every", type=int, default=10)
    ap.add_argument("--rollouts_every", type=int, default=10)
    ap.add_argument("--time_budget_min", type=float, default=None)
    ap.add_argument("--combos", default="all", help='"all", or e.g. "intervals" or "range/key+range"')
    ap.add_argument("--bench", choices=["v0", "v3"], default="v0",
                    help="the benchmark whose prompt generator the environment uses. v3: the range is one per named "
                         "instrument (bench/v3), credited per instrument (credit.range_parts)")
    ap.add_argument("--miss_cost", type=float, default=1.0,
                    help="v3 range: what a restricted instrument that does not play scores in the whole-sample "
                         "reward, as minus this (reward_rl.MISS_COST); a playing one scores between -1 and 1")
    ap.add_argument("--guard_credit", action="store_true",
                    help="scale the per-note credit (what an allowed note earns) by the sample's guards of that type")
    ap.add_argument("--narrow_charge", type=float, default=0.0,
                    help="per-token charge on samples whose guard is under --narrow_from: this times "
                         "(1 - guard / narrow_from); 0 = off")
    ap.add_argument("--narrow_from", type=float, default=1.0, help="guard value from which --narrow_charge applies")
    ap.add_argument("--range_equal", type=float, default=0.0,
                    help="0..1: move the pay of in-range notes toward the mean over the requested range (credit.RANGE_EQUAL)")
    ap.add_argument("--credit", choices=["none", "pair", "group"], default="pair",
                    help="per-note credit (credit.py); pair/group = who shares a banned interval's penalty; "
                         "none = one advantage per sample, as in the first runs")
    ap.add_argument("--pair_second", type=float, default=0.75,
                    help="share of a banned pair's penalty given to the note written later")
    ap.add_argument("--w_seq", type=float, default=1.0, help="weight of the whole-sample advantage")
    ap.add_argument("--w_tok", type=float, default=1.0, help="weight of the per-token advantage")
    ap.add_argument("--adv_clip", type=float, default=20.0,
                    help="clip for the per-token advantage; wide, because a tight one cuts only the penalty side "
                         "(5 in the first pilots)")
    ap.add_argument("--scale_ema", type=float, default=0.9,
                    help="advantages are divided by a running average of the standard deviations of earlier "
                         "batches, with this decay; 0 = by this batch's own, as in the first runs")
    ap.add_argument("--chance_cap", type=float, default=0.5,
                    help="other-prompt baseline: every judged note, onset or pair also gets minus its chance of "
                         "being a violation under the generator's other values, at most this much, and the "
                         "whole-sample reward becomes requested minus chance. 0 = off (the first per-note pilots)")
    ap.add_argument("--credit_fams", default="all",
                    help='constraint types that get reward and per-note credit: "all", or e.g. "key" or "key+range". '
                         "Prompts are still drawn from --combos; one without a credited type gets zero advantage "
                         "and only the KL term")
    ap.add_argument("--stops", default="",
                    help='stop times in seconds, e.g. "10/20/30": every sample is cut at each one (the first event '
                         "starting at or after it) and the reward is the mean over the cuts; training uses the tokens "
                         "up to the last cut. Empty = whole samples of --max_tokens")
    ap.add_argument("--range_dense", type=float, default=0.0,
                    help="weight of the exact range loss (benchmark v3): at every note of a restricted instrument, "
                         "the model's probability of a pitch outside the requested range minus that of one outside "
                         "a range drawn by chance, over all pitches of that instrument (range_dense_loss). It takes "
                         "the place of the sampled per-note range credit, which must be off: --credit_fams without "
                         "range, or --w_seq 0 --w_tok 0. 0 = off")
    ap.add_argument("--range_target", type=float, default=0.0,
                    help="weight of the range target loss (benchmark v3): at every note of a restricted instrument, "
                         "KL from the starting model's pitch distribution with the pitches outside the requested "
                         "range removed (renormalised) to the trained model's (range_target_loss). Not together "
                         "with --range_dense; the sampled range credit must be off as for that. 0 = off")
    ap.add_argument("--range_pairs", action="store_true",
                    help="benchmark v3, training only: every range prompt comes as two prompts that differ in the "
                         "range sentences alone and give each restricted instrument opposite sides of a split pitch "
                         "(pairs.py). No register fits both, and the chance baseline is taken over the pair")
    ap.add_argument("--check_sync", action="store_true")
    args = ap.parse_args()
    assert not args.range_pairs or args.bench == "v3", "--range_pairs needs --bench v3"
    os.environ["MIDI_RL_RANGE_EQUAL"] = str(args.range_equal)     # read by credit.py, here and in the scoring workers
    import credit as _credit
    _credit.RANGE_EQUAL = args.range_equal
    global GUARD_CREDIT, NARROW_CHARGE, NARROW_FROM
    NARROW_CHARGE, NARROW_FROM = args.narrow_charge, args.narrow_from
    os.environ["MIDI_RL_NARROW_FROM"] = str(args.narrow_from)
    os.environ["MIDI_RL_NARROW_CHARGE"] = str(args.narrow_charge)
    GUARD_CREDIT = args.guard_credit
    os.environ["MIDI_RL_GUARD_CREDIT"] = "1" if args.guard_credit else "0"
    os.environ["MIDI_RL_MISS_COST"] = str(args.miss_cost)        # read by reward_rl.py, here and in the scoring workers
    import reward_rl as _reward_rl
    _reward_rl.MISS_COST = args.miss_cost
    assert args.bench == "v0" or args.range_equal == 0, "--range_equal is for the whole-sample range of v0"
    only = credit_fams(args.credit_fams)
    stops = stop_times(args.stops)
    assert not (args.range_dense > 0 and args.range_target > 0), "--range_dense or --range_target, not both"
    if args.range_dense > 0 or args.range_target > 0:
        assert args.bench == "v3" and args.credit != "none", "--range_dense needs --bench v3 and the per-note penalties"
        assert (only is not None and "range" not in only) or (args.w_seq == 0 and args.w_tok == 0), \
            "--range_dense replaces the sampled range credit: use --credit_fams without range, or --w_seq 0 --w_tok 0"
    t0 = time.time()
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)

    import multiprocessing as mp
    pool = mp.get_context("spawn").Pool(args.workers)       # before CUDA, so workers never touch it
    if args.check_sync:
        sys.exit(0 if check_sync(args) else 1)

    from transformers import AutoTokenizer
    caps = load_caps(args)
    cap_by_id = {c["caption_id"]: {k: c.get(k) for k in ("instrument_summary", "instrument_numbers_sorted")}
                 for c in caps}
    tok = AutoTokenizer.from_pretrained(args.model, pad_token="<|eot_id|>")
    llm = make_llm(args)
    device = torch.device("cuda")
    model = load_policy(args, device)
    opt = torch.optim.AdamW(lora_params(model), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    step = 0
    scales = {}                                              # running advantage scales (--scale_ema)
    ck = run / "ckpt.pt"
    if ck.exists():
        state = torch.load(ck, map_location="cpu", weights_only=False)
        load_lora_state(model, state["lora"])
        opt.load_state_dict(state["opt"])
        step = state["step"]
        scales = dict(state.get("scales", {}))
        print(f"resumed from step {step}", flush=True)
    (run / "args.json").write_text(json.dumps(vars(args), indent=1))
    adapter = run / "adapter_live"
    save_peft(model, adapter, args.lora_r, args.lora_alpha, base=args.model)
    print(f"READY startup={time.time() - t0:.0f}s step={step}", flush=True)

    last_step_s = None
    while step < args.steps:
        if args.time_budget_min and last_step_s and \
                (time.time() - t0 + 1.3 * last_step_s) / 60 > args.time_budget_min:
            print(f"TIME_BUDGET stop before step {step}", flush=True)
            break
        ts = time.time()
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / max(args.warmup, 1))
        items = draw_items(caps, step, args)
        prompts = prompt_ids(tok, items)
        outs = rollout(llm, prompts, args, args.group, lora_path=adapter, lora_id=step + 1)
        comps = [[list(c.token_ids) for c in o.outputs] for o in outs]
        flat = np.concatenate([np.asarray(c) for cs in comps for c in cs])
        assert flat.min() >= MIDI_LO and flat.max() < MIDI_HI, "non-MIDI token sampled: MidiOnly mask not active"
        t_gen = time.time() - ts

        jobs = [([t - LLAMA_VOCAB_SIZE for t in c], it, cap_by_id.get(it["caption_id"]), args.credit, args.pair_second,
                 args.chance_cap, only, stops) for it, cs in zip(items, comps) for c in cs]
        scored = pool.map(_score, jobs, chunksize=4)
        rewards = [s[0] for s in scored]
        infos = [s[1] for s in scored]
        t_rew = time.time() - ts - t_gen

        adv, live, tstats = step_advantages(rewards, [s[2] for s in scored], items, infos, args, scales)
        dense = dense_range(items, [s[2] for s in scored], infos, args, stops) if args.range_dense > 0 or args.range_target > 0 else None
        seqs =[(p, c) for p, cs in zip(prompts, comps) for c in cs]
        if stops:                                            # the music after the last stop is not part of the sample
            seqs = [(p, c[:infos[k]["cuts"][-1]]) for k, (p, c) in enumerate(seqs)]
            keep = [k for k, (_, c) in enumerate(seqs) if c]         # a first event at or after the last stop: nothing left
            seqs, adv = [seqs[k] for k in keep], [adv[k] for k in keep]
            dense = [dense[k] for k in keep] if dense is not None else None
        if dense is not None and not any(dense):
            dense = None
        tr = train_step(model, opt, seqs, adv, args, device, dense) if live or dense is not None else {}
        torch.cuda.empty_cache()
        t_train = time.time() - ts - t_gen - t_rew

        step += 1
        save_peft(model, adapter, args.lora_r, args.lora_alpha, base=args.model)
        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save({"step": step, "lora": lora_state(model), "opt": opt.state_dict(), "scales": scales},
                       run / "ckpt.tmp")
            os.replace(run / "ckpt.tmp", ck)
            save_peft(model, run / "adapters" / f"step_{step:05d}", args.lora_r, args.lora_alpha, base=args.model)
        if (step - 1) % args.rollouts_every == 0:                       # steps 1, 1 + every, ...
            (run / "rollouts").mkdir(exist_ok=True)
            with open(run / "rollouts" / f"step_{step:05d}.jsonl", "w", encoding="utf-8") as fh:
                for k, (tokens, it, *_) in enumerate(jobs):
                    fh.write(json.dumps({"id": it["id"], "sample": k % args.group, "prompt": it["prompt"],
                                         "params": it["params"], "reward": rewards[k],
                                         "info": {x: y for x, y in infos[k].items() if x != "checks"},
                                         "checks": infos[k]["checks"], "tokens": tokens}) + "\n")
        last_step_s = time.time() - ts
        row = {"step": step, "lr": opt.param_groups[0]["lr"], **summarize(items, rewards, infos, args.group, only), **tr,
               **tstats,
               "t_gen": round(t_gen, 1), "t_reward": round(t_rew, 1), "t_train": round(t_train, 1),
               "t_step": round(last_step_s, 1), "elapsed_min": round((time.time() - t0) / 60, 1),
               "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        with open(run / "log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print("STEP " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
              flush=True)

    torch.save({"step": step, "lora": lora_state(model), "opt": opt.state_dict(), "scales": scales}, run / "ckpt.tmp")
    os.replace(run / "ckpt.tmp", ck)
    print(f"DONE step={step} elapsed_min={(time.time() - t0) / 60:.1f}", flush=True)
    pool.close()


if __name__ == "__main__":
    main()
