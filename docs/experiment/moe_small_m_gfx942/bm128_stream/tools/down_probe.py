"""Sustained Down kernel-only loop: new (single_store / atomic) vs merged, MiMo EP8 shape via the asm test inputs.
usage: down_probe.py --variants new=NEW_TREE merged=TREE_8bfd22e --cases 256:ep_uniform"""
import argparse, importlib, json, os, statistics, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../../tests/contrib/moe"))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--cases", nargs="+", default=["256:ep_uniform"])
    p.add_argument("--rounds", type=int, default=10)
    args = p.parse_args()
    alias = tempfile.mkdtemp(prefix="dp_")
    names = []
    for v in args.variants:
        name, d = v.split("=")
        os.symlink(os.path.realpath(os.path.join(d, "pyhip")), os.path.join(alias, f"pyhip_{name}"))
        names.append(name)
    sys.path.insert(0, alias)
    import torch
    import test_fmoe_a8w8_blockscale_asm_gfx942 as asm_t
    from aiter import dtypes
    from aiter.fused_moe import moe_sorting

    I, H, TOPK, E, EP = 2048, 4096, 8, 32, 8
    no_zero = torch.empty((0, 0), device="cuda", dtype=torch.bfloat16)
    for case in args.cases:
        tokens, routing = case.split(":"); tokens = int(tokens)
        inputs = asm_t.make_inputs(tokens, I, H, TOPK, E, EP, routing)
        del inputs["w1_raw"], inputs["w2_raw"]
        s_ids, s_w, e_ids, n_valid, _ = moe_sorting(inputs["topk_ids"], inputs["topk_weights"], E * EP, H, dtypes.bf16, 256, inputs["expert_mask"], output=no_zero)
        out = torch.zeros((tokens, H), device="cuda", dtype=torch.bfloat16)
        w2s = [inputs["w2"]] + [inputs["w2"].clone() for _ in range(5)]
        fns = {}
        for name in names:
            entry = importlib.import_module(f"pyhip_{name}.contrib.flydsl.moe_a8w8_blockscale_gfx942")
            blocks = min(e_ids.numel(), entry.max_sorted_blocks(tokens, TOPK, E))
            ee = e_ids[:blocks]
            a2 = torch.empty((blocks * 256, I), device="cuda", dtype=dtypes.fp8)
            a2s = torch.empty((I // 128, blocks * 256), device="cuda")
            try:
                m = importlib.import_module(f"pyhip_{name}.contrib.flydsl.moe_merged_a8w8_blockscale_gfx942")
                m.moe_gateup_merged(inputs["a"], inputs["w1"], inputs["a_scale_t"], inputs["w1_scale"], s_ids, ee, n_valid, a2, a2s, TOPK)
                fns[name] = lambda w2, m=m, a2=a2, a2s=a2s, ee=ee: m.moe_down_merged(a2, w2, a2s, inputs["w2_scale"], s_ids, s_w, ee, n_valid, out, TOPK)
            except ModuleNotFoundError:
                g = importlib.import_module(f"pyhip_{name}.contrib.flydsl.moe_gateup_a8w8_blockscale_gfx942_lds")
                dn = importlib.import_module(f"pyhip_{name}.contrib.flydsl.moe_down_a8w8_blockscale_gfx942_lds")
                g.moe_gateup_a8w8_blockscale_gfx942_lds(inputs["a"], inputs["w1"], inputs["a_scale_t"], inputs["w1_scale"], s_ids, ee, n_valid, a2, a2s, TOPK)
                counts = torch.empty(tokens, device="cuda", dtype=torch.int32)
                dn.moe_route_counts(s_ids, n_valid, ee, counts, TOPK)
                fns[name + ":single"] = lambda w2, dn=dn, a2=a2, a2s=a2s, ee=ee, counts=counts: dn.moe_down_a8w8_blockscale_gfx942_lds(a2, w2, a2s, inputs["w2_scale"], s_ids, s_w, ee, n_valid, out, TOPK, zero_out=False, single_store=True, route_counts=counts)
                fns[name + ":atomic"] = lambda w2, dn=dn, a2=a2, a2s=a2s, ee=ee: dn.moe_down_a8w8_blockscale_gfx942_lds(a2, w2, a2s, inputs["w2_scale"], s_ids, s_w, ee, n_valid, out, TOPK, zero_out=False, single_store=False)
        n = 0
        def call(fn):
            nonlocal n
            w2 = w2s[n % 6]; n += 1
            fn(w2)
        keys = list(fns)
        for k in keys:
            for _ in range(3):
                call(fns[k])
        torch.cuda.synchronize()
        res = {k: [] for k in keys}
        for r in range(args.rounds):
            for k in (keys if r % 2 == 0 else keys[::-1]):
                torch.cuda._sleep(60_000_000)
                for _ in range(400):
                    call(fns[k])
                ev = []
                for _ in range(8):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record(); call(fns[k]); e.record(); ev.append((s, e))
                torch.cuda.synchronize()
                res[k].append(statistics.median(s.elapsed_time(e) * 1e3 for s, e in ev))
        print("DOWN", case, json.dumps({k: [round(statistics.median(v), 1), round(min(v), 1), round(max(v), 1)] for k, v in res.items()}), flush=True)
        del w2s, inputs

if __name__ == "__main__":
    main()
