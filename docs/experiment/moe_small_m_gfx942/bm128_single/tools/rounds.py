"""Per-round medians of each segment: rounds.py RAW.json [case-substr]"""
import json, statistics, sys
raw = json.load(open(sys.argv[1]))
want = sys.argv[2] if len(sys.argv) > 2 else ""
cases, variants = [], []
for r in raw:
    if r["case"] not in cases: cases.append(r["case"])
    if r["variant"] not in variants: variants.append(r["variant"])
for case in cases:
    if want not in case: continue
    print(case)
    for v in variants:
        rows = [r for r in raw if r["case"] == case and r["variant"] == v]
        rounds = sorted(set(r["round"] for r in rows))
        for key in ("gateup", "down"):
            vals = [round(statistics.median(r[key] for r in rows if r["round"] == rd)) for rd in rounds]
            allv = sorted(r[key] for r in rows)
            print(f"  {v:6s} {key:6s} {vals}  min {allv[0]:.1f} p10 {allv[len(allv)//10]:.1f} med {statistics.median(allv):.1f}")
