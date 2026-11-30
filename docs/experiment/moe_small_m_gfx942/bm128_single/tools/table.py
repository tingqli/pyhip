"""Markdown rows from ab_inproc AB lines: table.py BASE VARIANT[,VARIANT...] FILE...
Per case: path medians of BASE and of each variant (us), and the median over rounds of variant / BASE."""
import json, statistics, sys
base, variants = sys.argv[1], sys.argv[2].split(",")
for path in sys.argv[3:]:
    for line in open(path):
        if not line.startswith("AB "):
            continue
        _, case, js = line.split(" ", 2)
        d = json.loads(js)
        if base not in d:
            continue
        cells = [case.replace(":", " "), f"{d[base]['total']:.1f}"]
        for v in variants:
            if v not in d:
                cells += ["–", "–"]
                continue
            ratios = [a / b for a, b in zip(d[v]["rounds"], d[base]["rounds"])]
            seg = " / ".join(f"{d[v][k] / d[base][k]:.3f}" for k in ("gateup", "down"))
            cells += [f"{d[v]['total']:.1f}", f"{statistics.median(ratios):.3f}（{seg}）"]
        print("| " + " | ".join(cells) + " |")
