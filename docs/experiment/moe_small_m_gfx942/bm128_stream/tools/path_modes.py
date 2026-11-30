"""Path time of fused_moe_a8w8_blockscale_gfx942 with single_store=True vs False (out.zero_() + atomics)."""
import json, os, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../../tests/contrib/moe"))
import torch
import test_fmoe_a8w8_blockscale_asm_gfx942 as asm_t
from aiter import dtypes
from aiter.fused_moe import moe_sorting
from pyhip.contrib.flydsl.moe_a8w8_blockscale_gfx942 import fused_moe_a8w8_blockscale_gfx942

I, H, TOPK, E, EP = 2048, 4096, 8, 32, 8
no_zero = torch.empty((0, 0), device="cuda", dtype=torch.bfloat16)
for case in sys.argv[1:]:
    tokens, routing = case.split(":"); tokens = int(tokens)
    inputs = asm_t.make_inputs(tokens, I, H, TOPK, E, EP, routing)
    expected = asm_t.reference(inputs)
    del inputs["w1_raw"], inputs["w2_raw"]
    out = torch.empty((tokens, H), device="cuda", dtype=torch.bfloat16)
    clones = [inputs] + [dict(inputs, **{n: inputs[n].clone() for n in ("a", "a_scale_t", "w1", "w1_scale", "w2", "w2_scale")})]
    n = 0
    def call(single, zero_sort):
        global n
        c = clones[n % 2]; n += 1
        s_ids, s_w, e_ids, n_valid, _ = moe_sorting(inputs["topk_ids"], inputs["topk_weights"], E * EP, H, dtypes.bf16, 256, inputs["expert_mask"], output=no_zero)
        fused_moe_a8w8_blockscale_gfx942(c["a"], c["a_scale_t"], c["w1"], c["w1_scale"], c["w2"], c["w2_scale"], s_ids, s_w, e_ids, n_valid, out, TOPK, single_store=single)
    modes = {"single_store": (True, False), "zero+atomic": (False, False)}
    res = {m: [] for m in modes}
    for m, a in modes.items():
        out.fill_(float("nan")); call(*a); torch.cuda.synchronize(); asm_t.check(inputs, out, expected)
    for r in range(12):
        for m, a in (list(modes.items()) if r % 2 == 0 else list(modes.items())[::-1]):
            torch.cuda._sleep(60_000_000)
            for _ in range(150):
                call(*a)
            ev = []
            for _ in range(8):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record(); call(*a); e.record(); ev.append((s, e))
            torch.cuda.synchronize()
            res[m] += [s.elapsed_time(e) * 1e3 for s, e in ev]
    print("MODES", case, json.dumps({m: [round(statistics.median(v), 1), round(sorted(v)[len(v) // 4], 1), round(sorted(v)[3 * len(v) // 4], 1)] for m, v in res.items()}), flush=True)
    del clones, inputs, expected
