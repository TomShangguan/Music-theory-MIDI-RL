"""Remove key, tempo, meter and chord mentions from MidiCaps captions with an instruct LLM on vLLM.

  python strip_captions.py --input midicaps_test_raw.jsonl --model Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 \
      --out midicaps_test_stripped.jsonl --rejects midicaps_test_rejected.jsonl
  python strip_captions.py --check_only --input midicaps_test_stripped.jsonl   # re-run the checks on a file

Every rewrite is checked by problems() below:
  leaks()        a key, tempo/speed, meter or chord mention survived (regex);
  added_words()  2+ content words that are not in the original (invented description).
A rewrite with a problem goes back to the model with the problem named, for up to
--rounds repair rounds. What still fails goes to --rejects instead of --out.
"""

import argparse
import json
import re
import time
from collections import Counter

SYSTEM = """You edit text captions that describe pieces of music. Remove every mention of these four things:
1. Key or tonality: e.g. "in A minor", "in the key of Eb major", "a major key", "minor tonality".
2. Tempo or speed: BPM numbers, the word "tempo", tempo markings (Allegro, Andante, Moderato, Presto, Prestissimo, Adagio, Largo, Lento, Vivace, Grave), and speed words such as slow, fast, very fast, quick, brisk, moderate pace, slow-paced, fast-paced, mid-tempo.
3. Time signature or meter: e.g. "4/4", "3/4 time", "time signature", "meter", "common time".
4. Chords and harmony: chord names (Am, F#m, Cmaj7, G7, Bb, A/E, ...), "chord progression", "chord sequence", and any wording about harmony or the harmonic structure ("harmonic backbone", "harmonic foundation", "harmonies", "alternates between E and A"). Do not leave vague stand-ins for a removed chord progression such as "the recurring sequence" or "a repeating pattern"; drop them.

Keep everything else: genre, mood, atmosphere, instruments, style, intended use, song length, and energy or mood words such as upbeat, energetic, calm, or driving.
Change as little as possible: delete the removed phrases, and only where a deletion breaks a sentence, rewrite or merge it so the caption still reads naturally and grammatically. If a sentence only described removed things, drop it, but keep any mood it also expressed.
Never add new information or new descriptive words. Do not replace a removed tempo with other words about speed, pace, flow, movement or energy, and do not invent a new sentence to fill the gap.
Reply with the edited caption only, with no quotes or comments."""

FEWSHOT = [
    ("A slow and relaxing classical piece featuring a church organ and French horn, likely to be used as a soundtrack "
     "in a dramatic or emotional film. Written in A minor and 4/4 time. The chord progression of E7, Am, and E "
     "contributes to the piece's sentimental atmosphere.",
     "A relaxing classical piece featuring a church organ and French horn, likely to be used as a soundtrack in a "
     "dramatic or emotional film, with a sentimental atmosphere."),
    ("An electronic dance track with a driving beat, featuring synth bass, synth lead, and drums. The song is in C "
     "minor with a 4/4 time signature and a fast tempo of 128 bpm, built on a chord progression of Cm, Ab, and Bb.",
     "An electronic dance track with a driving beat, featuring synth bass, synth lead, and drums."),
    ("A melodic electronic composition with classical influences, featuring a string ensemble, trumpet, brass "
     "section, synth strings, and drums. Set in F# minor with a 4/4 time signature, it moves at an Allegro tempo. "
     "The mood evokes a cinematic, spacious, and epic atmosphere while maintaining a sense of relaxation.",
     "A melodic electronic composition with classical influences, featuring a string ensemble, trumpet, brass "
     "section, synth strings, and drums. The mood evokes a cinematic, spacious, and epic atmosphere while "
     "maintaining a sense of relaxation."),
    ("A slow-paced classical piece, likely part of a film soundtrack, featuring a string ensemble of violin, cello, "
     "and viola. The composition is in the key of C major with a 6/8 time signature, evoking a dark yet relaxing "
     "atmosphere. The harmonic structure revolves around the chords G and C, contributing to the song's cinematic "
     "and slightly romantic feel.",
     "A classical piece, likely part of a film soundtrack, featuring a string ensemble of violin, cello, and viola. "
     "The composition evokes a dark yet relaxing atmosphere, with a cinematic and slightly romantic feel."),
    ("A dark and dreamy electronic ambient piece, this short song features a piano, flute, drums, and ocarina. With "
     "a very fast tempo and a 4/4 time signature, it's set in the key of C minor and includes a chord sequence of "
     "Cm, F7/A, Am7b5, F7/A, and Eb6.",
     "A dark and dreamy electronic ambient piece, this short song features a piano, flute, drums, and ocarina."),
    ("Upbeat and playful jazz music with lively saxophones, like you're going out on a Sunday picnic.",
     "Upbeat and playful jazz music with lively saxophones, like you're going out on a Sunday picnic."),
]

ACC = r"(?:#|♯|b|♭|-sharp|-flat| sharp| flat)?"
LEAKS = {
    "key": [
        rf"\b[A-G]{ACC}\s*-?\s*(?:major|minor|maj|min|dorian|mixolydian|lydian|phrygian|aeolian|ionian|locrian)\b",
        r"(?i)(?<!low-)(?<!low )\bkey\b",
        r"(?i)\b(?:major|minor)\b",
        r"(?i)\btonal(?:ity|ities)\b|\btonal cent",
    ],
    "tempo": [
        r"(?i)\bbpm\b", r"(?i)beats? per minute", r"(?i)tempo",
        r"(?i)\b(?:adagio|adagietto|andante|andantino|allegro|allegretto|moderato|presto|prestissimo|largo|larghetto"
        r"|lento|vivace|vivacissimo|grave)\b",
        r"(?i)\b(?:slow|slower|slowly|fast|faster|quick|quickly|brisk|speedy|rapid|rapidly)\b",
        r"(?i)\bpace(?:d)?\b",
    ],
    "meter": [
        r"\b\d{1,3}\s*/\s*\d{1,3}\b", r"(?i)time signature", r"(?i)\bmet(?:er|re)\b",
        r"(?i)\b(?:common|cut|waltz|triple|duple|compound) time\b",
    ],
    "chord": [
        r"(?i)\bchords?\b", r"(?i)\bprogressions?\b",
        r"\b[A-G](?:#|b)?(?:maj|min|m|dim|aug|sus|add)\d*(?:/[A-G](?:#|b)?)?(?![a-z])",
        r"\b[A-G](?:#|b)?\d{1,2}\b",
        r"\b[A-G](?:#|b)?/[A-G](?:#|b)?\b",
        r"\b[A-G](?:#|b)?m?\s*,\s*[A-G](?:#|b)?m?\b",
        r"\b[A-G](?:#|b)(?![a-zA-Z])",
        r"\b[A-G](?:#|b)?m?\d*\s+(?:and|to)\s+[A-G](?:#|b)?m?\d*\b",
        r"\b(?:between|around|on)\s+[A-G](?:#|b)?m?\d*\b",
        r"(?i)\bharmon(?:ic|ically|y|ies|ious|iously|ize|ized|izing)\b",
        # vague stand-ins the model leaves where a chord progression was
        r"(?i)\bsequences?\b",
        r"(?i)\b(?:recurring|repeating|repeated|repetitive|alternating|cyclical|looping)\s+(?:\w+\s+)?"
        r"(?:patterns?|motifs?|structures?|cycles?|progressions?)\b",
    ],
}
LEAK_RE = {k: [re.compile(p) for p in v] for k, v in LEAKS.items()}

# Words a rewrite may introduce to stitch sentences back together (compared on their first
# 5 letters). Any other word that is not in the original counts as invented content.
GLUE = {"mood", "atmos", "evoki", "evoke", "evoca", "with", "that", "this", "piece", "song", "track", "compo",
        "music", "featu", "creat", "feel", "feels", "sense", "overa", "both", "which", "while", "also", "have",
        "havin", "style", "chara", "throu", "where", "there", "these", "those", "makin", "makes", "carri"}
WORD = re.compile(r"[a-z]+")


def leaks(text):
    """{family: [matched strings]} for every key/tempo/meter/chord mention found."""
    out = {}
    for fam, pats in LEAK_RE.items():
        hits = [m.group(0) for p in pats for m in p.finditer(text)]
        if hits:
            out[fam] = hits
    return out


def added_words(orig, new):
    """Content words (4+ letters, compared on their first 5 letters) in new that are not in orig."""
    seen = {w[:5] for w in WORD.findall(orig.lower())}
    return [w for w in WORD.findall(new.lower()) if len(w) >= 4 and w[:5] not in seen and w[:5] not in GLUE]


def problems(orig, new):
    """Hard problems that send a rewrite back for repair: leaks, invented words, empty text."""
    p = {}
    lk = leaks(new)
    if lk:
        p["leaks"] = lk
    add = added_words(orig, new)
    if len(add) >= 2:
        p["added"] = add
    if not new:
        p["empty"] = True
    return p


def repair_msg(orig, new, prob):
    parts = []
    if "leaks" in prob:
        hits = sorted({h for v in prob["leaks"].values() for h in v})
        parts.append("it still mentions " + ", ".join(f'"{h}"' for h in hits)
                     + " (key, tempo/speed, meter or chord information)")
    if "added" in prob:
        parts.append("it adds words that are not in the original: " + ", ".join(f'"{w}"' for w in prob["added"]))
    if "empty" in prob:
        parts.append("it is empty")
    return (f"Original caption:\n{orig}\n\nYour edit:\n{new}\n\nProblem: " + "; ".join(parts)
            + ".\nWrite a corrected edit of the original caption that follows all the rules. "
            "Reply with the edited caption only.")


def tidy(s):
    s = s.strip().strip('"').strip("“”").strip()
    return re.sub(r"\s+", " ", s)


def other_flags(orig, new, instruments):
    flags = []
    if new and len(new) > 1.15 * len(orig) + 20:
        flags.append("longer")
    lost = [i for i in (instruments or []) if i.lower() in orig.lower() and i.lower() not in new.lower()]
    if lost:
        flags.append("lost_instrument:" + ";".join(lost))
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out")
    ap.add_argument("--rejects")
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B-Instruct-2507-FP8")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0, help="skip the first N rows (run a long set as sequential parts)")
    ap.add_argument("--gpu_mem", type=float, default=0.90)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=3, help="repair rounds for rewrites with problems")
    ap.add_argument("--check_only", action="store_true")
    ap.add_argument("--repair_only", action="store_true",
                    help="input already has 'stripped' (an earlier run's kept + rejected rows): skip the first "
                         "rewrite and only repair rows that fail the current checks")
    # Options added for the model comparison (2026-11-16). None of them changes the prompt, checks or decoding.
    ap.add_argument("--revision", default=None, help="pin the model's HF revision")
    ap.add_argument("--no_thinking", action="store_true",
                    help="chat_template_kwargs enable_thinking=False (hybrid thinking models such as Qwen3.8)")
    ap.add_argument("--language_model_only", action="store_true",
                    help="skip a multimodal model's vision encoder (vLLM language_model_only)")
    ap.add_argument("--stats", default=None, help="write a JSON summary of the run here")
    ap.add_argument("--max_num_seqs", type=int, default=None,
                    help="vLLM max_num_seqs (hybrid models are capped by their Mamba cache blocks)")
    ap.add_argument("--kv_cache_dtype", default=None, help="vLLM kv_cache_dtype, e.g. fp8 (default: model dtype)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    rows = rows[args.offset:]
    if args.limit:
        rows = rows[: args.limit]

    if args.check_only:
        fam = Counter()
        bad = 0
        for r in rows:
            p = problems(r["original"], r["stripped"])
            bad += bool(p)
            fam.update(p.get("leaks", {}).keys())
            fam.update(k for k in p if k != "leaks")
        print(f"{len(rows)} rows, {bad} with problems, by kind {dict(fam)}")
        return

    orig_leak = Counter()
    for r in rows:
        orig_leak.update(leaks(r["original"]).keys())
    print(f"regex hits on the originals: {dict(orig_leak)} of {len(rows)}", flush=True)

    import vllm
    from vllm import LLM, SamplingParams

    t0 = time.time()
    extra = {"revision": args.revision} if args.revision else {}
    if args.language_model_only:
        extra["language_model_only"] = True
    if args.max_num_seqs:
        extra["max_num_seqs"] = args.max_num_seqs
    if args.kv_cache_dtype:
        extra["kv_cache_dtype"] = args.kv_cache_dtype
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_mem, max_model_len=args.max_model_len,
              tensor_parallel_size=args.tp, seed=0, **extra)
    startup = time.time() - t0
    print(f"startup {startup:.0f}s", flush=True)
    chat_kw = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_thinking else {}
    base = [{"role": "system", "content": SYSTEM}]
    for a, b in FEWSHOT:
        base += [{"role": "user", "content": a}, {"role": "assistant", "content": b}]

    def by_reason(rs):
        c = Counter()
        for r in rs:
            p = problems(r["original"], r["stripped"])
            c.update(p.get("leaks", {}).keys())
            c.update(k for k in p if k != "leaks")
        return dict(c)

    stats = {"model": args.model, "revision_arg": args.revision, "vllm": vllm.__version__,
             "no_thinking": args.no_thinking, "language_model_only": args.language_model_only,
             "gpu_mem": args.gpu_mem, "max_num_seqs": args.max_num_seqs, "kv_cache_dtype": args.kv_cache_dtype,
             "max_model_len": args.max_model_len,
             "rows": len(rows), "offset": args.offset, "startup_s": round(startup, 1), "rounds": []}
    gen_tokens = 0
    t1 = time.time()
    if args.repair_only:
        for r in rows:
            r["rounds"] = r.get("repair_rounds", r.get("rounds", 0))
    else:
        convs = [base + [{"role": "user", "content": r["original"]}] for r in rows]
        outs = llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=400), use_tqdm=False, **chat_kw)
        for r, o in zip(rows, outs):
            r["stripped"] = tidy(o.outputs[0].text)
            r["rounds"] = 0
            gen_tokens += len(o.outputs[0].token_ids)
        stats["round0_finish"] = dict(Counter(o.outputs[0].finish_reason for o in outs))
        stats["example_raw_output"] = outs[0].outputs[0].text[:400]
    todo = [r for r in rows if problems(r["original"], r["stripped"])]
    t_r0 = time.time() - t1
    print(f"round 0: {len(rows)} rewrites in {t_r0:.0f}s, {len(todo)} with problems", flush=True)
    stats["rounds"].append({"round": 0, "n_sent": len(rows), "s": round(t_r0, 1), "problems": len(todo),
                            "by_reason": by_reason(todo)})
    for rnd in range(1, args.rounds + 1):
        if not todo:
            break
        tr = time.time()
        n_sent = len(todo)
        convs = [base + [{"role": "user", "content": repair_msg(r["original"], r["stripped"],
                                                                problems(r["original"], r["stripped"]))}]
                 for r in todo]
        # first repair is greedy; later ones sample so a stuck caption gets a different attempt
        sp = SamplingParams(temperature=0.0 if rnd == 1 else 0.7, top_p=0.95, max_tokens=400, seed=rnd)
        outs = llm.chat(convs, sp, use_tqdm=False, **chat_kw)
        for r, o in zip(todo, outs):
            gen_tokens += len(o.outputs[0].token_ids)
            new = tidy(o.outputs[0].text)
            if len(problems(r["original"], new)) <= len(problems(r["original"], r["stripped"])):
                r["stripped"] = new
                r["rounds"] = r.get("rounds", 0) + 1
        todo = [r for r in todo if problems(r["original"], r["stripped"])]
        print(f"round {rnd}: {len(todo)} still with problems", flush=True)
        stats["rounds"].append({"round": rnd, "n_sent": n_sent, "s": round(time.time() - tr, 1),
                                "problems": len(todo), "by_reason": by_reason(todo)})
    t_all = time.time() - t1
    stats.update(gen_s=round(t_all, 1), gen_tokens=gen_tokens,
                 captions_per_s_round0=round(len(rows) / t_r0, 2) if t_r0 else None,
                 captions_per_s_total=round(len(rows) / t_all, 2) if t_all else None)

    keep_fields = ["caption_id", "location", "original", "stripped", "instrument_summary",
                   "instrument_numbers_sorted", "genre", "mood"]
    n_ok, fam, oth, rnds, oth_kept = 0, Counter(), Counter(), Counter(), Counter()
    with open(args.out, "w", encoding="utf-8") as fo, open(args.rejects, "w", encoding="utf-8") as fr:
        for r in rows:
            prob = problems(r["original"], r["stripped"])
            fl = other_flags(r["original"], r["stripped"], r.get("instrument_summary"))
            oth.update(f.split(":")[0] for f in fl)
            if prob:
                fam.update(prob.get("leaks", {}).keys())
                fam.update(k for k in prob if k != "leaks")
                r.update(problems=prob, flags=fl)
                fr.write(json.dumps(r, ensure_ascii=False) + "\n")
            else:
                rec = {k: r.get(k) for k in keep_fields}
                # bench/v0/prompts.py reads the instrument list from "instruments"
                rec["instruments"] = r.get("instrument_summary") or []
                rec["repair_rounds"] = r["rounds"]
                if fl:
                    rec["flags"] = fl
                oth_kept.update(f.split(":")[0] for f in fl)
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += 1
                rnds[r["rounds"]] += 1
    print(f"kept {n_ok} of {len(rows)} (by repair round {dict(sorted(rnds.items()))}); "
          f"rejected for {dict(fam)}; soft flags {dict(oth)}", flush=True)
    if args.stats:
        try:  # resolve the exact snapshot and quantization from the local HF cache
            import os
            from huggingface_hub import snapshot_download
            snap = snapshot_download(args.model, revision=args.revision, local_files_only=True)
            stats["revision"] = os.path.basename(snap)
            q = json.load(open(os.path.join(snap, "config.json"))).get("quantization_config") or {}
            stats["quantization"] = q.get("quant_method", "none") + (f" ({q['fmt']})" if q.get("fmt") else "")
        except Exception as e:  # noqa: BLE001
            stats["revision_error"] = repr(e)
        rej_rounds = Counter(r["rounds"] for r in rows if problems(r["original"], r["stripped"]))
        stats.update(kept=n_ok, rejected=len(rows) - n_ok, rejected_by_reason=dict(fam),
                     kept_by_repair_round={str(k): v for k, v in sorted(rnds.items())},
                     rejected_by_rounds_used={str(k): v for k, v in sorted(rej_rounds.items())},
                     soft_flags_all_rows=dict(oth), soft_flags_kept=dict(oth_kept))
        with open(args.stats, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
