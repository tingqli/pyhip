"""Per case of an ab_inproc raw json: the segment medians (us) of BASE and of each NAME, and over the rounds the ratio
NAME / BASE and the difference NAME - BASE (us) of each segment as median and mean +- standard error.

usage: python seg.py RAW.json BASE NAME [NAME ...]
"""
import collections
import json
import statistics as st
import sys

SEGMENTS = ("total", "gateup", "down")


def main():
    raw = json.load(open(sys.argv[1]))
    base, names = sys.argv[2], sys.argv[3:]
    samples = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    cases = []
    for r in raw:
        if r["case"] not in cases:
            cases.append(r["case"])
        for segment in SEGMENTS:
            samples[r["case"]][(r["variant"], r["round"])][segment].append(r[segment])
    for case in cases:
        data = samples[case]
        rounds = sorted({round_ for _, round_ in data})
        print(f"{case} ({len(rounds)} rounds)")
        for name in [base] + names:
            medians = [st.median(sum((data[(name, r)][segment] for r in rounds), [])) for segment in SEGMENTS]
            print(f"  {name:6s} " + "  ".join(f"{segment} {value:7.1f}" for segment, value in zip(SEGMENTS, medians)))
        for name in names:
            for segment in SEGMENTS:
                pairs = [(st.median(data[(name, r)][segment]), st.median(data[(base, r)][segment])) for r in rounds]
                ratios = [a / b for a, b in pairs]
                diffs = [a - b for a, b in pairs]
                sem = lambda values: st.pstdev(values) / len(values) ** 0.5
                print(
                    f"  {name} vs {base}, {segment:6s}: ratio {st.median(ratios):.3f} (mean {st.mean(ratios):.4f} +- {sem(ratios):.4f})"
                    f"  diff {st.mean(diffs):+6.2f} +- {sem(diffs):.2f} us"
                )


if __name__ == "__main__":
    main()
