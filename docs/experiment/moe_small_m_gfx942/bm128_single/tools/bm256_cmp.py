"""BM256 pipeline of two final ISAs (between the marker before `; bm256 task` and it): K loop and whole region,
compared with registers and labels masked."""
import re, sys, difflib

def region(path):
    lines = [l.rstrip("\n") for l in open(path)]
    marks = [i for i, l in enumerate(lines) if re.match(r"\s*; (bm256|bm128 lds|bm128) task\s*$", l)]
    end = next(i for i in marks if "bm256" in lines[i])
    begin = max(i for i in marks if i < end)
    return [l.strip() for l in lines[begin + 1:end] if l.strip() and not l.strip().startswith(";")]

def loop(b):
    labels = {l[:-1]: i for i, l in enumerate(b) if l.endswith(":")}
    best = None
    for i, l in enumerate(b):
        m = re.match(r"s_cbranch\w+ (\S+)", l)
        if m and m.group(1) in labels and labels[m.group(1)] < i:
            n = sum("v_mfma" in x for x in b[labels[m.group(1)]:i])
            if best is None or n > best[2]:
                best = (labels[m.group(1)], i, n)
    return b[best[0]:best[1] + 1]

def mask(l):
    l = re.sub(r"\bs\[\d+:\d+\]", "s[#]", l); l = re.sub(r"\bs\d+\b", "s#", l); l = re.sub(r"\.LBB\d+_\d+", ".L#", l)
    l = re.sub(r"\bv\[\d+:\d+\]", "v[#]", l); return re.sub(r"\bv\d+\b", "v#", l)

a, b = region(sys.argv[1]), region(sys.argv[2])
la, lb = loop(a), loop(b)
print(f"region lines {len(a)} / {len(b)}; K loop lines {len(la)} / {len(lb)}")
print("K loop identical (exact text):", la == lb, "| registers masked:", [mask(x) for x in la] == [mask(x) for x in lb])
ma, mb = [mask(x) for x in a], [mask(x) for x in b]
print("region identical with registers masked:", ma == mb)
if ma != mb:
    ops = [o for o in difflib.SequenceMatcher(None, [x.split()[0] for x in a], [x.split()[0] for x in b], autojunk=False).get_opcodes() if o[0] != "equal"]
    print("opcode hunks:", len(ops), ops[:8])
