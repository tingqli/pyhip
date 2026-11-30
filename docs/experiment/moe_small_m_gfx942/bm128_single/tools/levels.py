"""Per case of an ab_inproc raw json, each variant's rounds split by power level, and the path ratio to BASE within
each level. A round is in the fast level when the median of its GateUp segment is within 6 % of the variant's fastest
round; a case whose variants all stay in one level prints "-" for the other.

usage: python levels.py RAW.json BASE NAME [NAME ...] [--cases SUBSTRING]
"""
import collections
import json
import statistics as st
import sys


def main():
    args = sys.argv[1:]
    want = ""
    if "--cases" in args:
        want = args[args.index("--cases") + 1]
        del args[args.index("--cases"):args.index("--cases") + 2]
    raw = json.load(open(args[0]))
    base, names = args[1], args[2:]
    samples = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    cases = []
    for r in raw:
        if r["case"] not in cases:
            cases.append(r["case"])
        for segment in ("gateup", "total"):
            samples[r["case"]][(r["variant"], r["round"])][segment].append(r[segment])
    for case in cases:
        if want not in case:
            continue
        data = samples[case]
        rounds = sorted({round_ for _, round_ in data})
        print(f"{case} ({len(rounds)} rounds)")
        levels = {}
        for name in [base] + names:
            gateup = [st.median(data[(name, r)]["gateup"]) for r in rounds]
            total = [st.median(data[(name, r)]["total"]) for r in rounds]
            fast = [t for g, t in zip(gateup, total) if g <= min(gateup) * 1.06]
            slow = [t for g, t in zip(gateup, total) if g > min(gateup) * 1.06]
            levels[name] = [(len(level), st.median(level) if level else None) for level in (fast, slow)]
            print(f"  {name:6s} " + "  ".join(
                f"{label}: {count:2d} rounds" + (f", path {path:6.1f} us" if count else "")
                for label, (count, path) in zip(("fast", "slow"), levels[name])
            ))
        for name in names:
            cells = []
            for label, (_, path), (_, base_path) in zip(("fast", "slow"), levels[name], levels[base]):
                cells.append(f"{label} {path / base_path:.3f}" if path and base_path else f"{label} -")
            print(f"  {name} / {base}: " + ", ".join(cells))


if __name__ == "__main__":
    main()
