"""Benchmark v3's range by instrument group (piano + guitars, bass) and kind at 20 s, with the median part span.

  python bench/v3/range_parts_extra.py      # rl_v3_keyrange step 200 (start) and rl_v3_pairs2_key step 370

Same comparison as range_respond.py: requested range / another range of the same instrument and kind, over the
parts that play. Needs the runs' out_0of1.jsonl under bench/oscar/outputs.
"""
import sys, json, random, statistics as st
from collections import defaultdict
from pathlib import Path
B=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(B/'v3'),str(B/'v0')]
import range_respond as RR, reward as R
items={it['id']:it for it in R.load_jsonl(str(B/'v3/main.jsonl')) if 'parts' in it['params'].get('range',{})}
pool=defaultdict(list)
for it in items.values():
    for p in it['params']['range']['parts']: pool[(p['instrument'],p['kind'])].append(p)
for run in ['v3_main_rl_v3_keyrange_step200','v3_main_rl_v3_pairs2_key_step370']:
    rng=random.Random(0); rows=defaultdict(list); spans=[]; allp=[]; pcs=[]
    for o in R.load_jsonl(str(B/f'oscar/outputs/{run}/out_0of1.jsonl')):
        it=items.get(o['id'])
        if not it: continue
        v=it['params']['range']; tk=o['tokens'][:R.stop_index(o['tokens'],20.0)[0]]
        if not R.score(tk,{'params':{'range':v},'window_s':None})['gate']: continue
        parts=R.parse_parts(tk); pcs.append(len({n.pitch%12 for k,ns in parts.items() for n in ns}))
        for p in v['parts']:
            ps=[n.pitch for g in p['programs'] for n in parts.get(g,())]
            if len(ps)<R.MIN_INSTRUMENT_NOTES: continue
            q=rng.choice(pool[(p['instrument'],p['kind'])])
            g='bass' if p['instrument']=='bass' else 'piano+guitar'
            r=(R.check_range_instrument(parts,p)[0],R.check_range_instrument(parts,q)[0])
            rows[(g,p['kind'])].append(r); spans.append(max(ps)-min(ps))
    print(run,'median span',st.median(spans),'pitch classes',st.median(pcs))
    for k,v in sorted(rows.items()): print('  ',k,len(v),*[f'{100*sum(x[i] for x in v)/len(v):.1f}' for i in (0,1)])
for f in ['v3_rl_v3_keyrange_step200','v3_rl_v3_pairs2_key_step370']:
    print(f, json.load(open(B/f'v3/results/{f}.json'))['stops']['20']['pitched_median'])
