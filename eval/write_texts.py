"""Write one caption .txt per item for CLaMP 3, named by the item id.

  python write_texts.py RUN_DIR

Reads RUN_DIR/items_constraint.jsonl, writes RUN_DIR/text_caption/<id>.txt holding the item's caption
(the stripped style description, without constraint sentences): the text every sample is scored against.
"""

import json
import sys
from pathlib import Path

run = Path(sys.argv[1]).expanduser()
out = run / "text_caption"
out.mkdir(exist_ok=True)
n = 0
for line in open(run / "items_constraint.jsonl"):
    r = json.loads(line)
    (out / f"{r['id']}.txt").write_text(r["caption"].strip() + "\n")
    n += 1
print(f"wrote {n} captions -> {out}")
