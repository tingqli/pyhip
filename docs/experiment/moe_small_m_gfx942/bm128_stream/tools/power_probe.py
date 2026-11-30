"""Sustained GateUp kernel-only loop with amdsmi power / clock sampling.
usage: power_probe.py --variants new=NEW_TREE merged=TREE_8bfd22e --tokens 256 --seconds 4"""
import argparse, importlib, json, os, statistics, sys, tempfile, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../../tests/contrib/moe"))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--tokens", type=int, nargs="+", default=[256])
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--repeat", type=int, default=2)
    args = p.parse_args()
    alias = tempfile.mkdtemp(prefix="pp_")
    names = []
    for v in args.variants:
        name, d = v.split("=")
        os.symlink(os.path.realpath(os.path.join(d, "pyhip")), os.path.join(alias, f"pyhip_{name}"))
        names.append(name)
    sys.path.insert(0, alias)
    import torch
    import amdsmi
    from aiter import dtypes
    import test_gateup_a8w8_blockscale_gfx942 as t

    amdsmi.amdsmi_init()
    gpu = int(os.environ.get("HIP_VISIBLE_DEVICES", "0").split(",")[0])
    handle = amdsmi.amdsmi_get_processor_handles()[gpu]

    def sample():
        power = amdsmi.amdsmi_get_power_info(handle).get("current_socket_power")
        try:
            clk = amdsmi.amdsmi_get_clk_freq(handle, amdsmi.AmdSmiClkType.GFX).get("clk_freq")
        except Exception:
            clk = None
        return power, clk

    I, K, TOPK, E = 2048, 4096, 8, 32
    fns = {}
    for name in names:
        try:
            m = importlib.import_module(f"pyhip_{name}.contrib.flydsl.moe_merged_a8w8_blockscale_gfx942")
            fns[name] = m.moe_gateup_merged
        except ModuleNotFoundError:
            m = importlib.import_module(f"pyhip_{name}.contrib.flydsl.moe_gateup_a8w8_blockscale_gfx942_lds")
            fns[name] = m.moe_gateup_a8w8_blockscale_gfx942_lds
    for tokens in args.tokens:
        inputs = t.make_inputs(tokens, I, K, TOPK, E, "ep_uniform")
        del inputs["w1_raw"]
        w1s = [inputs["w1"]] + [inputs["w1"].clone() for _ in range(3)]
        capacity = inputs["expert_ids"].numel() * t.SORT_BLOCK_M
        out = torch.empty((capacity, I), device="cuda", dtype=dtypes.fp8)
        out_scale = torch.empty((I // 128, capacity), device="cuda")
        n = 0
        def call(fn):
            nonlocal n
            w1 = w1s[n % 4]; n += 1
            fn(inputs["a"], w1, inputs["a_scale_t"], inputs["w1_scale"], inputs["sorted_ids"], inputs["expert_ids"], inputs["num_valid_ids"], out, out_scale, TOPK)
        for name in names:
            for _ in range(3):
                call(fns[name])
        torch.cuda.synchronize()
        for rep in range(args.repeat):
            for name in (names if rep % 2 == 0 else names[::-1]):
                time.sleep(1.0)
                samples, stop = [], False
                def sampler():
                    while not stop:
                        samples.append((time.perf_counter(),) + sample())
                        time.sleep(0.03)
                th = threading.Thread(target=sampler); th.start()
                t0 = time.perf_counter(); times = []
                while time.perf_counter() - t0 < args.seconds:
                    for _ in range(200):
                        call(fns[name])
                    ev = []
                    for _ in range(8):
                        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        s.record(); call(fns[name]); e.record(); ev.append((s, e))
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0, statistics.median(s.elapsed_time(e) * 1e3 for s, e in ev)))
                stop = True; th.join()
                powers = [s[1] for s in samples if s[0] - t0 > 1.0 and s[1] is not None]
                clks = [s[2] for s in samples if s[0] - t0 > 1.0 and s[2] is not None]
                late = [x for tt, x in times if tt > 1.0]
                print("POWER", json.dumps(dict(tokens=tokens, variant=name, rep=rep, us_median=round(statistics.median(late), 1), us_min=round(min(late), 1), us_max=round(max(late), 1),
                      power_w=[min(powers), statistics.median(powers), max(powers)] if powers else None,
                      clk=[min(clks), statistics.median(clks), max(clks)] if clks else None,
                      trace=[round(x, 1) for _, x in times][:40])), flush=True)
        del w1s, inputs

if __name__ == "__main__":
    main()
