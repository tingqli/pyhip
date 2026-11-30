"""Table rows of record §14.10 from two runs of ab_inproc.py --all2all (ab/models_<model>, ab/models_<model>2):
per case the received tokens and routes, the BM256 / only / tail blocks of the routing, the path medians of BASE and
NEW (us, mean of the runs), NEW's effective TFLOPS (6 * routes * I * H / time), and per run the paired ratio NEW / BASE
of the path and of the GateUp and Down segments (and of NEWC, if given).

usage: python models.py H,I,TOPK,GLOBAL_EXPERTS RUN1 RUN2 BASE NEW [NEWC]   (RUN: path without .json / .out)
"""
import collections
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../../tests/contrib/moe"))
import torch
import test_fmoe_a8w8_blockscale_asm_gfx942 as asm_t

EP = 8


def load(run):
    data = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for r in json.load(open(run + ".json")):
        for k in ("gateup", "down", "total"):
            data[r["case"]][(r["variant"], r["round"])][k].append(r[k])
    cases = {}
    for line in open(run + ".out"):
        if line.startswith("CASE "):
            fields = dict(p.split("=") for p in line.split()[2:])
            cases[line.split()[1]] = (int(fields["tokens"]), int(fields["routes"]))
    return data, cases


def blocks(case, topk, experts):
    """BM256 blocks, blocks that are their expert's only one and tail blocks of a case's routing (as ab_inproc)."""
    tokens, routing = case.split(":")
    ids, _ = asm_t.make_routes(EP * int(tokens), topk, experts, EP, routing, torch.Generator().manual_seed(0))
    big = only = tail = 0
    for count in torch.bincount(ids[ids < experts].long(), minlength=experts).tolist():
        full, rest = divmod(count, 256)
        big += full + (rest > 128)
        if 0 < rest <= 128:
            tail += full > 0
            only += full == 0
    return big, only, tail


def main():
    shape, run1, run2, base, new = sys.argv[1:6]
    newc = sys.argv[6] if len(sys.argv) > 6 else None
    H, I, topk, global_experts = map(int, shape.split(","))
    runs = [load(run1), load(run2)]
    for case, (tokens, routes) in runs[0][1].items():
        means, cells = [], {"path": [], "segments": [], "newc": []}
        for data, _ in runs:
            d = data[case]
            rounds = sorted({r for _, r in d})
            median = lambda v: st.median(sum((d[(v, r)]["total"] for r in rounds), []))
            ratio = lambda v, k: st.median([st.median(d[(v, r)][k]) / st.median(d[(base, r)][k]) for r in rounds])
            means.append((median(base), median(new)))
            cells["path"].append(f"{ratio(new, 'total'):.3f}")
            cells["segments"].append(f"{ratio(new, 'gateup'):.3f}, {ratio(new, 'down'):.3f}")
            if newc:
                cells["newc"].append(f"{ratio(newc, 'total'):.3f}")
        base_us, new_us = (st.mean(m[i] for m in means) for i in (0, 1))
        big, only, tail = blocks(case, topk, global_experts // EP)
        row = [case, str(tokens), str(routes), f"{big}/{only}/{tail}", f"{base_us:.0f}", f"{new_us:.0f}",
               f"{6 * routes * I * H / new_us / 1e6:.0f}", " / ".join(cells["path"]), " / ".join(cells["segments"])]
        if newc:
            row.append(" / ".join(cells["newc"]))
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
