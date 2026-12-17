"""Key-only prompts: the items of a run whose constraints include a key, prompted with the caption and the key
sentence alone (the other constraint sentences dropped).

  python make_key_items.py ~/scratch/eval/base_2000/items_constraint.jsonl OUT/items_key.jsonl

Each item keeps its key sentence exactly as it stands in the original prompt (same template and spelling of the
tonic), so a key-only sample differs from the caption + constraint one only by the sentences left out.
Ids get "_key"; generated files are then <id>_key_s0, which aggregate.py maps back to <id>.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "v0"))
import prompts as P0  # noqa: E402


def key_sentence(item):
    v, t = item["params"]["key"], item["templates"]["key"]
    spellings = {v["tonic"]}
    if len(v["tonic"]) > 1:
        spellings.add(v["tonic"][0] + ("-sharp" if v["tonic"][1] == "#" else "-flat"))
    found = [s for s in (P0.TEMPLATES["key"][t].format(key=f"{sp} {v['mode']}") for sp in spellings)
             if s in item["prompt"]]
    assert len(found) == 1, (item["id"], found)
    return found[0]


def main():
    src, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    n = 0
    with open(out, "w") as f:
        for line in open(src):
            r = json.loads(line)
            if "key" not in r["families"]:
                continue
            assert r["prompt"].startswith(r["caption"]), r["id"]
            prompt = r["caption"] + " " + key_sentence(r)
            f.write(json.dumps({"id": r["id"] + "_key", "caption_id": r["caption_id"], "combo": r["combo"],
                                "params": {"key": r["params"]["key"]}, "prompt": prompt}) + "\n")
            n += 1
    print(f"wrote {n} key-only items -> {out}")


if __name__ == "__main__":
    main()
