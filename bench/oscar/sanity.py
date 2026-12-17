"""Compare vLLM samples with the local HF samples in bench/structure_outputs.

  python sanity.py --vllm speed_out.jsonl [--local ../structure_outputs] [--decode 6 --decode_dir sanity_mid]

The local samples were capped at 1023 new tokens (341 notes), so both sets are
cropped the same way before comparing: onsets <= 15.00 s and at most the first
341 notes. Density is measured over the first 5 s and 10 s, where the 341-note
cap almost never binds; the share of samples where it does bind is reported.
"""

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

TIME_END, DUR_OFF, NOTE_OFF, NOTE_END = 10000, 10000, 11000, 27512
REST = 27512  # AMT rest event (t, 10000, REST); events_to_midi skips it
LOCAL_CAP = 341


def notes_of(tokens):
    """(onset_s, dur_s, instr, pitch) for each note triple; also counts of REST events and of
    malformed triples (a token in the wrong slot; one such slip misaligns the rest of the sample)."""
    out, rests, bad = [], 0, 0
    for i in range(0, len(tokens) - 2, 3):
        t, d, n = tokens[i: i + 3]
        if 0 <= t < TIME_END and DUR_OFF <= d < NOTE_OFF and NOTE_OFF <= n < NOTE_END:
            out.append((t / 100, (d - DUR_OFF) / 100, (n - NOTE_OFF) // 128, (n - NOTE_OFF) % 128))
        elif 0 <= t < TIME_END and DUR_OFF <= d < NOTE_OFF and n == REST:
            rests += 1
        else:
            bad += 1
    return out, rests, bad


def feats(tokens):
    notes, rests, bad = notes_of(tokens)
    crop = [x for x in notes if x[0] <= 15.0][:LOCAL_CAP]
    def cap_before(t):  # the local 341-note cap ends the sample before time t
        return int(len(notes) >= LOCAL_CAP and notes[LOCAL_CAP - 1][0] < t)
    return {
        "n5": sum(1 for x in crop if x[0] < 5.0) / 5.0,
        "n10": sum(1 for x in crop if x[0] < 10.0) / 10.0,
        "instr10": len({x[2] for x in crop if x[0] < 10.0}),
        "drums": int(any(x[2] == 128 for x in crop)),
        "last_onset": notes[-1][0] if notes else 0.0,
        "cap10": cap_before(10.0),
        "cap15": cap_before(15.0),
        "rest": int(rests > 0),
        "malformed": int(bad > 0),
        "n_notes": len(notes),
    }


def summarize(rows):
    def ms(k):
        v = [r[k] for r in rows]
        return f"{st.mean(v):6.2f} +- {st.stdev(v) if len(v) > 1 else 0:5.2f}"
    return {
        "n": len(rows),
        "notes/s 0-5s": ms("n5"),
        "notes/s 0-10s": ms("n10"),
        "instruments 0-10s": ms("instr10"),
        "has drums": f"{st.mean(r['drums'] for r in rows):.2f}",
        "341-cap <10s": f"{st.mean(r['cap10'] for r in rows):.2f}",
        "341-cap <15s": f"{st.mean(r['cap15'] for r in rows):.2f}",
        "has REST": f"{st.mean(r['rest'] for r in rows):.2f}",
        "misaligned": sum(r["malformed"] for r in rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm", required=True)
    ap.add_argument("--local", default=str(Path(__file__).resolve().parents[1] / "structure_outputs"))
    ap.add_argument("--decode", type=int, default=0)
    ap.add_argument("--decode_dir", default="sanity_mid")
    ap.add_argument("--ref", default=None, help="extra reference jsonl in gen_vllm.py format (e.g. hf_ref.jsonl)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    local = defaultdict(list)
    for p in sorted(Path(args.local).glob("*_s*.tokens.json")):
        name = p.name.rsplit("_s", 1)[0]
        local[name].append(feats(json.loads(p.read_text())))

    def load(path):
        d, fin, recs = defaultdict(list), defaultdict(int), []
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            d[r["id"].rsplit("_", 1)[0]].append(feats(r["tokens"]))
            fin[r["finish_reason"]] += 1
            recs.append(r)
        return d, fin, recs

    vl, finish, recs = load(args.vllm)
    sources = [("local", local)]
    if args.ref:
        sources.append(("hf_ref", load(args.ref)[0]))
    sources.append(("vllm", vl))

    report = {"finish_reason": dict(finish), "captions": {}}
    keys = ["n", "notes/s 0-5s", "notes/s 0-10s", "instruments 0-10s", "has drums", "341-cap <10s", "341-cap <15s", "has REST", "misaligned"]
    print(f"{'caption':16s} {'src':6s} " + " | ".join(f"{k:>17s}" for k in keys))
    for name in sorted(set(local) | set(vl)):
        report["captions"][name] = {}
        for src, d in sources:
            if name not in d:
                continue
            s = summarize(d[name])
            report["captions"][name][src] = s
            print(f"{name:16s} {src:6s} " + " | ".join(f"{str(s[k]):>17s}" for k in keys))
    lo = [r["last_onset"] for rows in vl.values() for r in rows]
    print("vLLM finish reasons:", dict(finish))
    print(f"vLLM last onset: min {min(lo):.2f} median {st.median(lo):.2f} max {max(lo):.2f} s")
    report["vllm_last_onset"] = {"min": min(lo), "median": st.median(lo), "max": max(lo)}

    if args.decode:
        from anticipation.convert import events_to_midi
        import mido

        out_dir = Path(args.decode_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        seen = set()
        dec = []
        for r in recs:
            name = r["id"].rsplit("_", 1)[0]
            if name in seen:
                continue
            seen.add(name)
            path = out_dir / f"{r['id']}_s{r['sample']}.mid"
            events_to_midi(r["tokens"]).save(str(path))
            m = mido.MidiFile(str(path))
            n_on = sum(1 for tr in m.tracks for msg in tr if msg.type == "note_on" and msg.velocity > 0)
            dec.append({"file": str(path), "tokens_notes": len(notes_of(r["tokens"])[0]),
                        "midi_note_ons": n_on, "midi_len_s": round(m.length, 2)})
            if len(dec) >= args.decode:
                break
        for d in dec:
            print("decoded", d)
        report["decoded"] = dec

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
