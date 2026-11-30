"""In-process ABBA of source trees on the fused path (sort + counts + zero rows | GateUp | Down): same process, same
buffers and addresses, variant order reversed every round; queued calls as path_marks.py.

usage: python ab_inproc.py --variants old=OLD_TREE new=NEW_TREE --cases 8192:ep_uniform [--raw out.json]
--no-check NAME ...: variants whose output is not checked (timing-only variants that compute wrong values).

A variant is NAME=TREE[:MODE]. Without MODE the sort does not clear out and the tree's fused_moe_a8w8_blockscale_gfx942
runs (what the aiter hook does). MODE "cleared": the sort clears out and the entry runs with out_cleared=True. MODE
"merged": the sort clears out and the tree's fused_moe_a8w8_blockscale_gfx942_mixed runs (trees up to 8bfd22e).

--shape H,I,TOPK,GLOBAL_EXPERTS (default MiMo-V2.6-Flash 4096,2048,8,256) with --ep ranks: this rank owns the first
GLOBAL_EXPERTS / ep experts. --all2all: a case's T is the tokens per rank before the EP all-to-all; the inputs are the
tokens of ep * T (routed with the case's routing over all experts) that have a route to this rank, as a dispatch
delivers them. Without it a case's T tokens all reach the rank (test_fmoe_a8w8_blockscale_asm_gfx942.make_inputs).

Variants of the installed aiter (TREE is ignored, write -): "-:aiter" runs aiter.fused_moe as SGLang calls it on an
FP8 all-to-all receive buffer (FP8 activations, token-major a1_scale, expert_mask, num_local_tokens): the tuned row of
the shape if aiter has one, else its default. "-:asm" screens every 1-stage asm kernel of aiter
(test_fmoe_a8w8_blockscale_asm_gfx942.KERNELS: moe_sorting at the kernel's block_m clears out, then
fmoe_fp8_blockscale_g1u1) per case and times the fastest one that passes the output check ("ASM" lines). These
variants have no GateUp / Down marks: their segments are recorded as 0.
"""
import argparse, importlib, inspect, json, math, os, statistics, sys, tempfile, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../../tests/contrib/moe"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", required=True, help="name=dir[:mode], dir holds the pyhip package")
    parser.add_argument("--cases", nargs="+", default=["8192:ep_uniform"])
    parser.add_argument("--warmup-ms", type=float, default=50.0)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--per-round", type=int, default=8)
    parser.add_argument("--clones", type=int, default=2)
    parser.add_argument("--raw")
    parser.add_argument("--no-check", nargs="*", default=[])
    parser.add_argument("--shape", default="4096,2048,8,256", help="H,I,topk,global experts")
    parser.add_argument("--ep", type=int, default=8)
    parser.add_argument("--all2all", action="store_true", help="T is the tokens per rank before the all-to-all")
    args = parser.parse_args()
    alias = tempfile.mkdtemp(prefix="ab_inproc_")
    names, specs, packages = [], {}, {}
    for v in args.variants:
        name, spec = v.split("=")
        d, _, mode = spec.partition(":")
        assert mode in ("", "cleared", "merged", "aiter", "asm"), mode
        names.append(name)
        if mode in ("aiter", "asm"):
            specs[name] = (None, mode)
            continue
        tree = os.path.realpath(os.path.join(d, "pyhip"))
        if tree not in packages:
            # One package per tree: the variants of a tree share its modules and compiled kernels.
            packages[tree] = f"pyhip_{name}"
            os.symlink(tree, os.path.join(alias, packages[tree]))
        specs[name] = (packages[tree], mode)
    sys.path.insert(0, alias)
    import torch
    import test_fmoe_a8w8_blockscale_asm_gfx942 as asm_t
    import aiter
    import aiter.fused_moe as fm
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import moe_sorting

    H, I, TOPK, global_experts = map(int, args.shape.split(","))
    EP = args.ep
    assert global_experts % EP == 0, "the ranks must own the same number of experts"
    E = global_experts // EP
    marks = None

    def wrap(name, fn):
        def wrapped(*a, **k):
            if marks is not None:
                ev = torch.cuda.Event(enable_timing=True); ev.record(); marks.append((name, ev))
            return fn(*a, **k)
        return wrapped

    marked = set()

    def mark_calls(module, attribute, label):
        if (module.__name__, attribute) not in marked:
            marked.add((module.__name__, attribute))
            setattr(module, attribute, wrap(label, getattr(module, attribute)))

    # name -> (entry function, the sort clears out, extra arguments)
    entries = {}
    for name in names:
        package, mode = specs[name]
        if mode in ("aiter", "asm"):
            entries[name] = (mode, False, {})
            continue
        entry = importlib.import_module(f"{package}.contrib.flydsl.moe_a8w8_blockscale_gfx942")
        mark_calls(entry, "moe_gateup_a8w8_blockscale_gfx942_lds", "gateup")
        mark_calls(entry, "moe_down_a8w8_blockscale_gfx942_lds", "down")
        if mode == "merged":
            # The entry imports the two stages from this module at every call.
            merged = importlib.import_module(f"{package}.contrib.flydsl.moe_merged_a8w8_blockscale_gfx942")
            mark_calls(merged, "moe_gateup_merged", "gateup")
            mark_calls(merged, "moe_down_merged", "down")
            entries[name] = (entry.fused_moe_a8w8_blockscale_gfx942_mixed, True, {})
        elif mode == "cleared":
            entries[name] = (entry.fused_moe_a8w8_blockscale_gfx942, True, dict(out_cleared=True))
        else:
            run = entry.fused_moe_a8w8_blockscale_gfx942
            entries[name] = (run, False, dict(bm128=True) if "bm128" in inspect.signature(run).parameters else {})
    no_zero = torch.empty((0, 0), device="cuda", dtype=torch.bfloat16)
    raw = []
    make_routes = asm_t.make_routes

    def make_case_inputs(tokens, routing):
        if not args.all2all:
            return asm_t.make_inputs(tokens, I, H, TOPK, E, EP, routing)
        # make_inputs routes with make_routes(tokens, ...): hand it the received tokens' routes.
        ids, weights = make_routes(EP * tokens, TOPK, E, EP, routing, torch.Generator().manual_seed(0))
        received = (ids < E).any(dim=1)
        asm_t.make_routes = lambda *_: (ids[received], weights[received])
        try:
            return asm_t.make_inputs(int(received.sum()), I, H, TOPK, E, EP, routing)
        finally:
            asm_t.make_routes = make_routes

    for case in args.cases:
        tokens, routing = case.split(":"); tokens = int(tokens)
        torch.cuda.empty_cache()
        inputs = make_case_inputs(tokens, routing)
        tokens = inputs["a"].shape[0]
        print(f"CASE {case} shape={args.shape} ep={EP} all2all={args.all2all} tokens={tokens} routes={inputs['routes'][0].numel()}", flush=True)
        expected = asm_t.reference(inputs)
        del inputs["w1_raw"], inputs["w2_raw"]
        out = torch.empty((tokens, H), device="cuda", dtype=torch.bfloat16)
        clones = [inputs] + [dict(inputs, **{n: inputs[n].clone() for n in ("a", "a_scale_t", "w1", "w1_scale", "w2", "w2_scale")}) for _ in range(args.clones - 1)]
        for c in clones:
            # aiter.fused_moe takes the FP8 activations' scales token-major, as an all-to-all delivers them.
            c["a1_scale"] = c["a_scale_t"].t().contiguous()
        num_local_tokens = torch.tensor([tokens], device="cuda", dtype=torch.int32)
        asm_kernel = [None]
        n = 0

        def run_asm(c, kernel):
            cfg = asm_t.KERNELS[kernel]
            s_ids, s_w, e_ids, n_valid, _ = moe_sorting(inputs["topk_ids"], inputs["topk_weights"], E * EP, H, dtypes.bf16, cfg["block_m"], inputs["expert_mask"], output=out)
            aiter.fmoe_fp8_blockscale_g1u1(
                out, c["a"], c["w1"], c["w2"], s_ids, s_w, e_ids, n_valid, TOPK, c["a_scale_t"], c["w1_scale"], c["w2_scale"],
                cfg["knl_name"], fc_scale_blkn=128, fc_scale_blkk=128, activation=ActivationType.Silu, block_size_M=cfg["block_m"],
            )

        def call(name):
            nonlocal n
            run, sort_clears, extra = entries[name]
            c = clones[n % len(clones)]; n += 1
            if run == "aiter":
                fm.fused_moe(
                    c["a"], c["w1"], c["w2"], inputs["topk_weights"], inputs["topk_ids"], expert_mask=inputs["expert_mask"],
                    activation=ActivationType.Silu, quant_type=QuantType.per_128x128, w1_scale=c["w1_scale"], w2_scale=c["w2_scale"],
                    a1_scale=c["a1_scale"], dtype=dtypes.bf16, num_local_tokens=num_local_tokens, output=out,
                )
                return
            if run == "asm":
                run_asm(c, asm_kernel[0])
                return
            s_ids, s_w, e_ids, n_valid, _ = moe_sorting(inputs["topk_ids"], inputs["topk_weights"], E * EP, H, dtypes.bf16, 256, inputs["expert_mask"], output=out if sort_clears else no_zero)
            run(c["a"], c["a_scale_t"], c["w1"], c["w1_scale"], c["w2"], c["w2_scale"], s_ids, s_w, e_ids, n_valid, out, TOPK, **extra)

        if any(entries[v][0] == "asm" for v in names):
            # The fastest 1-stage asm kernel of aiter for this case, among those whose output passes the check.
            screen = {}
            # aiter's kernel_fits (csrc/py_itfs_cu/asm_fmoe.cu): a named kernel is launched without this check.
            rows = {r.knl_name: r for r in asm_t.pd.read_csv(asm_t.KERNEL_CSV).itertuples()}
            cus = torch.cuda.get_device_properties(0).multi_processor_count
            for kernel in asm_t.KERNELS:
                row = rows.get(asm_t.KERNELS[kernel]["knl_name"])
                if row is not None and not (
                    I % row.subGU_n == 0 and H % max(row.dim_align, 1) == 0 and H >= row.dim_min
                    and (row.ps == 0 or math.lcm(-(-I // row.subGU_n), max(row.tgs_align, 1)) <= row.tg_num_perCU * cus)
                ):
                    screen[kernel] = "does not fit the shape"
                    continue
                out.fill_(float("nan"))
                run_asm(clones[0], kernel)
                torch.cuda.synchronize()
                try:
                    asm_t.check(inputs, out, expected)
                except AssertionError as error:
                    screen[kernel] = f"FAIL {error}"
                    continue
                times = []
                for _ in range(3):
                    torch.cuda._sleep(60_000_000)
                    for i in range(8):
                        run_asm(clones[i % len(clones)], kernel)
                    events = []
                    for i in range(8):
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record(); run_asm(clones[i % len(clones)], kernel); end.record()
                        events.append((start, end))
                    torch.cuda.synchronize()
                    times += [a.elapsed_time(b) * 1e3 for a, b in events]
                screen[kernel] = round(statistics.median(times), 1)
            timed = {k: v for k, v in screen.items() if not isinstance(v, str)}
            asm_kernel[0] = min(timed, key=timed.get)
            print("ASM", case, json.dumps(dict(best=asm_kernel[0], us=screen)), flush=True)
        est = {}
        for name in names:
            for _ in range(3):
                out.fill_(float("nan")); call(name)
            torch.cuda.synchronize()
            if name not in args.no_check:
                asm_t.check(inputs, out, expected)
            t0 = time.perf_counter()
            for _ in range(5):
                call(name)
            torch.cuda.synchronize()
            est[name] = (time.perf_counter() - t0) * 1e3 / 5
        seg = {name: {"pre": [], "gateup": [], "down": [], "total": []} for name in names}
        for r in range(args.rounds):
            # ABBA: rounds 0, 3 forward and 1, 2 reversed (period 4).
            order = names if r % 4 in (0, 3) else names[::-1]
            for name in order:
                torch.cuda._sleep(60_000_000)
                for _ in range(min(400, max(8, math.ceil(args.warmup_ms / est[name])))):
                    call(name)
                recs = []
                for _ in range(args.per_round):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    marks = []
                    start.record(); call(name); end.record()
                    recs.append((start, marks, end)); marks = None
                torch.cuda.synchronize()
                for i, (start, ms, end) in enumerate(recs):
                    g = dict(ms)
                    if "gateup" in g and "down" in g:
                        sample = dict(pre=start.elapsed_time(g["gateup"]) * 1e3, gateup=g["gateup"].elapsed_time(g["down"]) * 1e3,
                                      down=g["down"].elapsed_time(end) * 1e3, total=start.elapsed_time(end) * 1e3)
                    else:
                        sample = dict(pre=0.0, gateup=0.0, down=0.0, total=start.elapsed_time(end) * 1e3)
                    for k, v in sample.items():
                        seg[name][k].append(v)
                    raw.append(dict(case=case, variant=name, round=r, sample=i, **{k: round(v, 2) for k, v in sample.items()}))
        result = {}
        for name in names:
            result[name] = {k: round(statistics.median(v), 1) for k, v in seg[name].items()}
            result[name]["rounds"] = [round(statistics.median(seg[name]["total"][i:i + args.per_round]), 1) for i in range(0, len(seg[name]["total"]), args.per_round)]
        base = result[names[0]]["rounds"]
        for name in names[1:]:
            ratios = [a / b for a, b in zip(result[name]["rounds"], base)]
            result[name]["paired_ratio"] = [round(statistics.median(ratios), 4), round(min(ratios), 4), round(max(ratios), 4)]
            result[name]["median_ratio"] = {
                k: round(result[name][k] / result[names[0]][k], 4) if result[names[0]][k] else None for k in ("pre", "gateup", "down", "total")
            }
        print("AB", case, json.dumps(result), flush=True)
        del clones, inputs, expected
    if args.raw:
        json.dump(raw, open(args.raw, "w"))


if __name__ == "__main__":
    main()
