"""GateUp kernel-only time vs K (hidden_dim) and expert count: separates the per-launch / per-task fixed time from the
streaming time. Queued calls, rotating weight clones, per-round medians.
usage: scale_k.py --k 1024 2048 4096 --experts 32 --routes 8"""
import os, argparse, json, math, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../../tests/contrib/moe"))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, nargs="+", default=[1024, 2048, 4096])
    p.add_argument("--experts", type=int, nargs="+", default=[32])
    p.add_argument("--routes", type=int, default=8, help="routes per expert")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--per-round", type=int, default=8)
    args = p.parse_args()
    import torch
    from aiter import dtypes
    import test_gateup_a8w8_blockscale_gfx942 as t

    I, TOPK = 2048, 8
    for experts in args.experts:
        for K in args.k:
            tokens = experts * args.routes
            torch.cuda.empty_cache()
            inputs = t.make_inputs(tokens, I, K, TOPK, experts, "ep_uniform")
            del inputs["w1_raw"]
            size = inputs["w1"].numel()
            clones = max(2, min(16, math.ceil(1.6 * 2**30 / size)))
            w1s = [inputs["w1"]] + [inputs["w1"].clone() for _ in range(clones - 1)]
            capacity = inputs["expert_ids"].numel() * t.SORT_BLOCK_M
            out = torch.empty((capacity, I), device="cuda", dtype=dtypes.fp8)
            out_scale = torch.empty((I // 128, capacity), device="cuda")
            n = 0
            def call():
                nonlocal n
                inputs["w1"] = w1s[n % clones]; n += 1
                t.run_kernel(inputs, out, out_scale, TOPK)
            for _ in range(3):
                call()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                call()
            torch.cuda.synchronize()
            est = (time.perf_counter() - t0) * 1e3 / 5
            rounds = []
            for r in range(args.rounds):
                torch.cuda._sleep(60_000_000)
                for _ in range(min(600, max(8, math.ceil(50.0 / est)))):
                    call()
                ev = []
                for _ in range(args.per_round):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record(); call(); e.record(); ev.append((s, e))
                torch.cuda.synchronize()
                rounds.append(statistics.median(s.elapsed_time(e) * 1e3 for s, e in ev))
            blocks = inputs["expert_ids"].numel()
            print("SCALE", json.dumps(dict(experts=experts, K=K, tokens=tokens, wgs=blocks * (I // 128), weights_mib=round(size / 2**20), clones=clones,
                                           min=round(min(rounds), 1), median=round(statistics.median(rounds), 1), rounds=[round(x, 1) for x in rounds])), flush=True)
            del w1s, inputs

if __name__ == "__main__":
    main()
