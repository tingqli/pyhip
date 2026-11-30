"""Rows of record §14.11 from ab/aiter_<model>.* (aiter default, fastest asm) and ab/aiter_<model>_tuned.* (aiter with the tuned config): python vs_aiter.py MODEL"""
import collections, json, os, statistics as st, sys
model = sys.argv[1]
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../ab")


def load(name):
    data = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in json.load(open(f"{R}/aiter_{name}.json")):
        data[r["case"]][(r["variant"], r["round"])].append(r["total"])
    best = {}
    for line in open(f"{R}/aiter_{name}.out"):
        if line.startswith("ASM "):
            _, case, js = line.split(" ", 2)
            best[case] = json.loads(js)["best"]
    return data, best


tuned, _ = load(f"{model}_tuned")
first, best = load(model)
for case in tuned:
    d2, d1 = tuned[case], first[case]
    r2, r1 = sorted({r for _, r in d2}), sorted({r for _, r in d1})
    med = lambda d, rs, v: st.median(sum((d[(v, r)] for r in rs), []))
    ratio = lambda d, rs, a, b: st.median([st.median(d[(a, r)]) / st.median(d[(b, r)]) for r in rs])
    has_merged = ("merged", r2[0]) in d2
    cells = [case, f"{med(d2, r2, 'new'):.0f}"]
    cells.append(f"{med(d2, r2, 'merged'):.0f}" if has_merged else "–")
    cells.append(f"{med(d2, r2, 'aiter'):.0f}")
    cells.append(f"{ratio(d2, r2, 'new', 'aiter'):.3f}")
    cells.append(f"{ratio(d2, r2, 'merged', 'aiter'):.3f}" if has_merged else "–")
    cells.append(f"{med(d1, r1, 'asm'):.0f} ({best[case]})")
    cells.append(f"{ratio(d1, r1, 'new', 'asm'):.3f}")
    cells.append(f"{med(d1, r1, 'aiter'):.0f}")
    print("| " + " | ".join(cells) + " |")
