"""Pool bench rounds: per (routing, T) the median path time over all rounds and the speedup vs tuned asm.
usage: bench_agg.py DIR tagA:roundlist tagB:roundlist   e.g. head:1,2 fin2:1,2"""
import json, os, statistics, sys

d = sys.argv[1]
specs = [(a.split(":")[0], a.split(":")[1].split(",")) for a in sys.argv[2:]]
out = {}
for routing in ("ep_uniform", "random"):
    for tag, rounds in specs:
        for r in rounds:
            path = os.path.join(d, f"{tag}_{routing}_{r}.json")
            if not os.path.exists(path):
                continue
            j = json.load(open(path))
            for run in j["runs"]:
                key = (routing, run["tokens"])
                tuned = run["median_us"][run["tuned_asm"]]
                for name, samples in run["samples_us"].items():
                    if name.startswith("asm") or name.startswith("k: asm") or "sort" in name or "counts" in name or "zero" in name:
                        continue
                    e = out.setdefault(key, {}).setdefault(f"{tag}:{name}", dict(samples=[], ratios=[], valid=True))
                    e["samples"] += samples
                    if not name.startswith("k: "):
                        e["ratios"].append(tuned / statistics.median(samples))
                    e["valid"] &= j["valid"]
cols = []
for key in out:
    for c in out[key]:
        if c not in cols:
            cols.append(c)
paths = [c for c in cols if "k: " not in c]
kern = [c for c in cols if "k: " in c]
print("path: median us over all rounds (speedup vs tuned asm, mean of the rounds)")
print(f"{'case':18s}" + "".join(f"{c:>24s}" for c in paths))
for key in sorted(out):
    row = f"{key[0][:6] + ' ' + str(key[1]):18s}"
    for c in paths:
        e = out[key].get(c)
        row += f"{statistics.median(e['samples']):9.1f} ({statistics.mean(e['ratios']):.3f}x){'' if e['valid'] else '!':1s}".rjust(24) if e else " " * 24
    print(row)
print("\nkernels: median us over all rounds")
print(f"{'case':18s}" + "".join(f"{c.replace('k: ', ''):>22s}" for c in kern))
for key in sorted(out):
    row = f"{key[0][:6] + ' ' + str(key[1]):18s}"
    for c in kern:
        e = out[key].get(c)
        row += f"{statistics.median(e['samples']):22.1f}" if e else " " * 22
    print(row)
