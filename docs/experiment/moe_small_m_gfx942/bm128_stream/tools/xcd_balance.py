"""Per-XCD task mix of the contiguous-chunk mapping for a routing: big (row 128 valid), tail (continues expert), only."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../../tests/contrib/moe"))
import torch
import test_fmoe_a8w8_blockscale_asm_gfx942 as asm_t
from aiter import dtypes
from aiter.fused_moe import moe_sorting

I, H, TOPK, E, EP = 2048, 4096, 8, 32, 8
for case in sys.argv[1:]:
    tokens, routing = case.split(":"); tokens = int(tokens)
    ids, w = asm_t.make_routes(tokens, TOPK, E, EP, routing, torch.Generator().manual_seed(0))
    mask = (torch.arange(E * EP) < E).to(torch.int32).cuda()
    no_zero = torch.empty((0, 0), device="cuda", dtype=torch.bfloat16)
    s_ids, s_w, e_ids, n_valid, _ = moe_sorting(ids.cuda(), w.cuda(), E * EP, H, dtypes.bf16, 256, mask, output=no_zero)
    nv = int(n_valid[0]); blocks = (nv + 255) // 256
    s = s_ids[:blocks * 256].view(blocks, 256).cpu(); e = e_ids[:blocks].cpu()
    valid = ((s & 0xFFFFFF) < tokens) & ((s >> 24) < TOPK)
    rows = valid.sum(1)
    big = valid[:, 128]
    cont = torch.zeros(blocks, dtype=torch.bool); cont[1:] = e[1:] == e[:-1]
    kind = ["F" if b else ("T" if c else "S") for b, c in zip(big.tolist(), cont.tolist())]
    for n_tiles, name in ((16, "gateup"), (16, "down")):
        tasks = blocks * n_tiles; chunk = (tasks + 7) // 8
        per = []
        for x in range(8):
            t = range(x * chunk, min((x + 1) * chunk, tasks))
            c = {"F": 0, "T": 0, "S": 0}
            for task in t:
                c[kind[task // n_tiles]] += 1
            per.append(f"F{c['F']}/T{c['T']}/S{c['S']}")
        print(case, name, "blocks", blocks, "kinds", "".join(kind), "| per XCD tasks:", " ".join(per))
        break
    print("   rows of T/S blocks:", [int(r) for r, k in zip(rows.tolist(), kind) if k != "F"])
