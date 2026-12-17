"""Does a model read the request? Teacher-forced probe on real clips (no generation, no training).

  python bench/rl/read_probe.py --data sft_v5.jsonl --out DIR --n 400 \
      --models base=slseanwu/MIDI-LLM_Llama-3.2-1B sft=/path/merged rl=/path/merged ctl=/path/merged@/path/adapter

A real clip from an SFT set comes with requests that are true of it. The clip is fed as the completion under
several prompts that differ in one sentence only, and the model's next-token distribution is read at the clip's
own note tokens. A model that reads the sentence must put its pitches elsewhere when the sentence changes; a
model that ignores it gives the same distribution whatever the sentence says.

Range (benchmark v3, one restricted instrument part per clip, at that part's note tokens, softmax over the
instrument's own note tokens as in grpo.range_dense_loss):
  prompts   A = the clip's prompt (its range sentence is true of the clip)
            B = the same prompt with that sentence stating another range for the same instrument, drawn from the
                benchmark's ranges (credit.INST_RANGES) among those at least --min_out of the part's notes break
            0 = the same prompt without that sentence
  follow    P(pitch in B | prompt B) - P(pitch in B | prompt A): how much mass moves into a range because it is
            requested. "room" = 1 - P(pitch in B | prompt A) is what a perfect reader could move.
  state     P(pitch in A | prompt A) - P(pitch in A | prompt 0): what stating the true range adds.
  ll        log p(the clip's note | A) - log p(same | B), per note, over the full MIDI softmax; "ll_out" the same
            over the notes B forbids only.
Key (control: RL did teach key), at every pitched note token, softmax over all pitched note tokens:
  prompts   A = the clip's prompt, B = the same with the key name a tritone away (same mode), 0 = no key sentence
  follow    P(pitch class in B's scale | B) - P(same | A); state and ll as above.
Each clip counts once (mean over its note positions); the report gives the mean over clips +- its standard
error. Rows are taken in file order, one per caption, so every model sees the same clips and prompts.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grpo as G  # noqa: E402  (puts v0, v3 and oscar on the path)
import credit as C  # noqa: E402
import prompts as P0  # noqa: E402
import prompts_v3 as P3  # noqa: E402
import reward as R  # noqa: E402
from vocab import KEYS, pitch_name, scale_pcs  # noqa: E402

NOTE = 2                                              # the note token of a (time, duration, note) triple
ALL_NOTE_COLS = np.arange(R.NOTE_OFFSET, R.NOTE_OFFSET + 128 * 128, dtype=np.int64)   # programs 0..127, no drums


# --- prompts ---------------------------------------------------------------------------------

def swap_once(prompt, old, new):
    """prompt with its single occurrence of `old` replaced (new = None: the sentence removed); None if not single."""
    if prompt.count(old) != 1:
        return None
    if new is None:
        return " ".join(prompt.replace(old, " ").split())
    return prompt.replace(old, new)


def kind_of(lo, hi):
    return "floor" if hi == 127 else "ceiling" if lo == 0 else "window"


def range_case(row, rng, min_out=0.5, min_notes=8):
    """The range prompts of one row, or None: {"A", "B", "0", "pos", "cols", "inA", "inB", "outB_pos", ...}."""
    v = row["params"].get("range")
    if not v or "parts" not in v or "range" not in row.get("templates", {}):
        return None
    _, by_inst, _ = C.parse(row["tokens"])
    sents = P3.range_sentences(v, row["templates"]["range"])
    order = list(range(len(v["parts"])))
    rng.shuffle(order)
    for j in order:
        p = v["parts"][j]
        ns = [n for prog in p["programs"] for n in by_inst.get(prog, ())]
        if len(ns) < min_notes:
            continue
        lo, hi = P3.bounds(p)
        pitches = np.array([n.pitch for n in ns])
        if ((pitches < lo) | (pitches > hi)).any():           # the label must be true of the clip
            continue
        cands = [(a, b) for a, b, _ in C.INST_RANGES[p["instrument"]]
                 if ((pitches < a) | (pitches > b)).mean() >= min_out]
        if not cands:
            continue
        blo, bhi = rng.choice(cands)
        kind = kind_of(blo, bhi)
        flats = "b" in (p["low"] or "") + (p["high"] or "")
        q = {**p, "kind": kind, "low": None if blo == 0 else pitch_name(blo, flats),
             "high": None if bhi == 127 else pitch_name(bhi, flats)}
        new = P3.range_sentences({"parts": [q]}, row["templates"]["range"])[0]
        pb, p0 = swap_once(row["prompt"], sents[j], new), swap_once(row["prompt"], sents[j], None)
        if pb is None or p0 is None:
            continue
        pos = np.array(sorted(t + NOTE for n in ns for t in n.trips))
        pit = (np.array([row["tokens"][i] for i in pos]) - R.NOTE_OFFSET) % 128
        x = np.arange(128)
        k = len(p["programs"])
        return {"A": row["prompt"], "B": pb, "0": p0, "pos": pos,
                "cols": np.concatenate([R.NOTE_OFFSET + 128 * g + x for g in p["programs"]]).astype(np.int64),
                "inA": np.tile(((x >= lo) & (x <= hi)).astype(np.float32), k),
                "inB": np.tile(((x >= blo) & (x <= bhi)).astype(np.float32), k),
                "outB_pos": (pit < blo) | (pit > bhi),
                "meta": {"instrument": p["instrument"], "kindA": p["kind"], "kindB": kind, "A": [lo, hi],
                         "B": [blo, bhi], "notes": len(pos), "out_share": float(((pit < blo) | (pit > bhi)).mean())}}
    return None


def key_names(tonic, mode):
    long = tonic if len(tonic) == 1 else tonic[0] + ("-sharp" if tonic[1] == "#" else "-flat")
    return [f"{tonic} {mode}", f"{long} {mode}"]


def key_case(row, rng, min_notes=16):
    """The key prompts of one row, or None. B names the key a tritone away, written the way A's key is."""
    v = row["params"].get("key")
    if not v or "key" not in row.get("templates", {}):
        return None
    _, _, cls = C.parse(row["tokens"])
    pos = np.nonzero(cls == C.NOTE)[0]
    if len(pos) < min_notes:
        return None
    pcs_a = set(scale_pcs(v["tonic"], v["mode"]))
    wrong = [(t, m) for t, m in KEYS if m == v["mode"]
             and set(scale_pcs(t, m)) == {(pc + 6) % 12 for pc in pcs_a}]
    if not wrong:
        return None
    wt, wm = wrong[0]
    pa = row["prompt"]
    (short, long), (wshort, wlong) = key_names(v["tonic"], v["mode"]), key_names(wt, wm)
    if long != short and pa.count(long) == 1:
        old, new = long, wlong
    elif pa.count(short) == 1:
        old, new = short, wshort
    else:
        return None
    sents = [s for s in (t.format(key=old) for t in P0.TEMPLATES["key"]) if pa.count(s) == 1]
    if len(sents) != 1:
        return None
    sent = sents[0]
    pcs_b = set(scale_pcs(wt, wm))
    x = np.arange(128 * 128) % 128 % 12
    pit = (np.array([row["tokens"][i] for i in pos]) - R.NOTE_OFFSET) % 128 % 12
    return {"A": pa, "B": swap_once(pa, old, new), "0": swap_once(pa, sent, None), "pos": pos, "cols": ALL_NOTE_COLS,
            "inA": np.isin(x, sorted(pcs_a)).astype(np.float32), "inB": np.isin(x, sorted(pcs_b)).astype(np.float32),
            "outB_pos": ~np.isin(pit, sorted(pcs_b)),
            "meta": {"A": f"{v['tonic']} {v['mode']}", "B": f"{wt} {wm}", "notes": len(pos),
                     "out_share": float((~np.isin(pit, sorted(pcs_b))).mean())}}


def collect(path, n, seed, max_rows, min_out):
    """Up to n range cases and n key cases, in file order, one row per caption and probe."""
    rng = random.Random(f"read_probe|{seed}")
    out = {"range": [], "key": []}
    seen = {"range": set(), "key": set()}
    tried = {"range": 0, "key": 0}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_rows or all(len(v) >= n for v in out.values()):
                break
            row = json.loads(line)
            for name, make in (("range", lambda r: range_case(r, rng, min_out)), ("key", lambda r: key_case(r, rng))):
                if len(out[name]) >= n or name not in row["params"] or row["caption_id"] in seen[name]:
                    continue
                tried[name] += 1
                case = make(row)
                if case is None or case["B"] is None or case["0"] is None:
                    continue
                seen[name].add(row["caption_id"])
                case.update(id=row["id"], tokens=row["tokens"], split=row.get("split"))
                out[name].append(case)
    return out, tried


# --- model -----------------------------------------------------------------------------------

def load_model(spec, device):
    """'path' or 'path@adapter_dir' (a PEFT-format adapter written by grpo.save_peft)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path, _, adapter = spec.partition("@")
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    model.to(device).eval()
    if adapter:
        from safetensors.torch import load_file
        cfg = json.loads((Path(adapter) / "adapter_config.json").read_text())
        mods = G.add_lora(model, cfg["r"], cfg["lora_alpha"])
        sd = load_file(str(Path(adapter) / "adapter_model.safetensors"))
        for name, m in mods.items():
            m.lora_A.data.copy_(sd[f"base_model.model.{name}.lora_A.weight"])
            m.lora_B.data.copy_(sd[f"base_model.model.{name}.lora_B.weight"])
        assert len(sd) == 2 * len(mods), (len(sd), len(mods))
    return model, AutoTokenizer.from_pretrained(path)


@torch.no_grad()
def run_case(model, tok, case, device):
    """One clip under its three prompts -> the per-clip numbers (means over its note positions)."""
    comp = [t + G.MIDI_LO for t in case["tokens"]]
    prompts = G.prompt_ids(tok, [{"prompt": case[k]} for k in ("A", "B", "0")])
    seqs = [(p, comp) for p in prompts]
    ids, mask, start, _ = G.collate(seqs, [0, 1, 2], device)
    h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    pos = torch.as_tensor(case["pos"], device=device)
    cols = torch.as_tensor(case["cols"], device=device)
    tgt = torch.as_tensor([case["tokens"][i] for i in case["pos"]], device=device)
    in_a, in_b = (torch.as_tensor(case[k], device=device) for k in ("inA", "inB"))
    W = model.lm_head.weight[G.MIDI_LO:G.MIDI_HI]
    res = {}
    for r, name in enumerate(("A", "B", "0")):
        lg = (h[r, start[r] - 1 + pos] @ W.T).float()                  # (notes, MIDI vocabulary)
        ll = torch.log_softmax(lg, -1).gather(1, tgt[:, None]).squeeze(1)
        p = torch.softmax(lg[:, cols], -1)
        res[name] = {"mA": (p * in_a).sum(-1), "mB": (p * in_b).sum(-1), "ll": ll}
    out_b = torch.as_tensor(case["outB_pos"], device=device)
    d = res["A"]["ll"] - res["B"]["ll"]
    return {"mB_A": float(res["A"]["mB"].mean()), "mB_B": float(res["B"]["mB"].mean()), "mB_0": float(res["0"]["mB"].mean()),
            "mA_A": float(res["A"]["mA"].mean()), "mA_B": float(res["B"]["mA"].mean()), "mA_0": float(res["0"]["mA"].mean()),
            "ll": float(d.mean()), "ll_out": float(d[out_b].mean()) if bool(out_b.any()) else None,
            "ll_A": float(res["A"]["ll"].mean())}


def summarize(rows):
    def ms(xs):
        xs = np.array([x for x in xs if x is not None], dtype=np.float64)
        return [float(xs.mean()), float(xs.std(ddof=1) / np.sqrt(len(xs)))] if len(xs) > 1 else [None, None]
    return {"n": len(rows),
            "follow": ms([r["mB_B"] - r["mB_A"] for r in rows]), "room": ms([1 - r["mB_A"] for r in rows]),
            "state": ms([r["mA_A"] - r["mA_0"] for r in rows]),
            "mB_A": ms([r["mB_A"] for r in rows]), "mB_B": ms([r["mB_B"] for r in rows]),
            "mA_A": ms([r["mA_A"] for r in rows]), "mA_0": ms([r["mA_0"] for r in rows]),
            "mA_B": ms([r["mA_B"] for r in rows]),
            "ll": ms([r["ll"] for r in rows]), "ll_out": ms([r["ll_out"] for r in rows]),
            "ll_A": ms([r["ll_A"] for r in rows])}


def line(tag, s):
    pm = lambda k, f=100: "   n/a      " if s[k][0] is None else f"{f * s[k][0]:+7.2f} +-{f * s[k][1]:5.2f}"
    return (f"{tag:<22}{s['n']:>5} | follow {pm('follow')} of room {100 * s['room'][0]:5.1f} | state {pm('state')} | "
            f"ll {pm('ll', 1)} | ll_out {pm('ll_out', 1)} | in A: {100 * s['mA_A'][0]:5.1f} told A, "
            f"{100 * s['mA_0'][0]:5.1f} untold, {100 * s['mA_B'][0]:5.1f} told B")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="name=path or name=path@adapter_dir")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_rows", type=int, default=60000)
    ap.add_argument("--min_out", type=float, default=0.5)
    ap.add_argument("--max_len", type=int, default=2046)
    ap.add_argument("--cases_only", action="store_true", help="build and show the prompts, load no model")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cases, tried = collect(args.data, args.n, args.seed, args.max_rows, args.min_out)
    for cs in cases.values():
        for c in cs:
            if len(c["tokens"]) > args.max_len:
                c["tokens"] = c["tokens"][:args.max_len]
    for name, cs in cases.items():
        print(f"CASES {name}: {len(cs)} of {tried[name]} rows tried, {sum(c['meta']['notes'] for c in cs)} notes, "
              f"mean share of notes the other request forbids {np.mean([c['meta']['out_share'] for c in cs]):.2f}, "
              f"splits {sorted({str(c['split']) for c in cs})}  ({time.time() - t0:.0f} s)", flush=True)
    c = cases["range"][0]
    print("EXAMPLE range\n  A: " + c["A"] + "\n  B: " + c["B"] + "\n  0: " + c["0"] + f"\n  {c['meta']}")
    c = cases["key"][0]
    print("EXAMPLE key\n  A: " + c["A"] + "\n  B: " + c["B"] + "\n  0: " + c["0"] + f"\n  {c['meta']}", flush=True)
    (out / "cases.jsonl").write_text("".join(json.dumps({"probe": n, "id": c["id"], "A": c["A"], "B": c["B"], "0": c["0"],
                                                         **c["meta"]}) + "\n" for n, cs in cases.items() for c in cs),
                                     encoding="utf-8")
    if args.cases_only:
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {}
    for spec in args.models:
        name, _, path = spec.partition("=")
        t1 = time.time()
        model, tok = load_model(path, device)
        report[name] = {"model": path}
        for probe, cs in cases.items():
            rows = [{"id": c["id"], **c["meta"], **run_case(model, tok, c, device)} for c in cs]
            (out / f"{name}_{probe}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            report[name][probe] = summarize(rows)
            print("RESULT " + line(f"{name} {probe}", report[name][probe]), flush=True)
            if probe == "range":
                for kind in ("window", "floor", "ceiling"):
                    sub = [r for r in rows if r["kindB"] == kind]
                    if len(sub) > 1:
                        report[name][f"range_B_{kind}"] = summarize(sub)
                        print("RESULT " + line(f"{name} range B={kind}", report[name][f"range_B_{kind}"]), flush=True)
        print(f"MODEL {name} done in {time.time() - t1:.0f} s", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"DONE {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
