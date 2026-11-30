"""Per K loop of a final ISA: instruction class counts (loops = backward branches with MFMAs in the body)."""
import re, sys, collections

def classify(op):
    if op.startswith("v_mfma"): return "mfma"
    if op.startswith("v_fma"): return "fma"
    if op.startswith("ds_read"): return "ds_rd"
    if op.startswith("ds_write"): return "ds_wr"
    if op.startswith("buffer_load"): return "vload"
    if op.startswith("buffer_store") or op.startswith("global_"): return "vstore"
    if op == "s_waitcnt": return "wait"
    if op == "s_barrier": return "barrier"
    if op.startswith("v_mov"): return "vmov"
    if op.startswith("s_") : return "scalar"
    return "valu"

for path in sys.argv[1:]:
    lines = [l.rstrip("\n") for l in open(path)]
    body = [(i, l.strip()) for i, l in enumerate(lines) if l.strip()]
    labels = {l[:-1]: n for n, (i, l) in enumerate(body) if l.endswith(":") and not l.startswith(";")}
    print(path)
    for key in ("vgpr_count", "vgpr_spill_count", "sgpr_spill_count", "codeLenInByte", "NumVgprs", "ScratchSize"):
        for l in lines:
            if key in l:
                print("  ", l.strip()); break
    tag = "?"
    for n, (i, l) in enumerate(body):
        # Trip count markers: the current BM128 ("bm128 k loops, ...") and the 8bfd22e pair tasks ("k loops S").
        m = re.search(r"; (bm128 k loops, [^;]*|k loops \d+|bm256 task|bm128 lds task|bm128 task)\s*$", l)
        if m: tag = m.group(1)
        m = re.match(r"s_cbranch\w+ (\S+)", l)
        if m and m.group(1) in labels and labels[m.group(1)] < n:
            seg = [x for _, x in body[labels[m.group(1)]:n + 1] if not x.startswith(";") and not x.endswith(":")]
            cnt = collections.Counter(classify(x.split()[0]) for x in seg)
            if cnt["mfma"] < 8: continue
            nt = sum(1 for x in seg if x.startswith("buffer_load") and re.search(r"\bnt\b", x))
            waits = collections.Counter(re.sub(r"\s+", " ", x) for x in seg if x.startswith("s_waitcnt"))
            print(f"  loop@{body[labels[m.group(1)]][0]:6d} after[{tag:32s}] n={len(seg):4d} " + " ".join(f"{k}={cnt[k]}" for k in ("mfma","fma","ds_rd","ds_wr","vload","wait","barrier","vmov","valu","scalar")) + f" nt={nt}")
            print("      waits:", dict(waits))
