#!/bin/bash
# Source tree of an experiment variant for ../../bm128_stream/tools/ab_inproc.py (--variants NAME=OUT_DIR/NAME).
# usage: make_variant.sh OUT_DIR NAME [KNOB=VALUE ...]
#   NAME three_way: the tree before record §14 (variants/three_way: the three-way switch).
#   NAME new:       the current src.
#   NAME curm, newm: three_way / new with the Down outputs of the blocks that continue an expert masked (timing only;
#                   variants/masked_tail_outputs_*.patch).
#   NAME newa:      new with the BM128 Down epilogue in the BM256 shape (variants/down_epilogue_2x128.patch).
#   other NAMEs:    the three_way kernels with the two-way dispatch (variants/two_way_dispatch.patch) and
#                   variants/bm128_knobs.py as the BM128 module, with the given knobs (README.md lists the variants), e.g.
#     make_variant.sh /tmp/v w8 WIDE_SLICES=0 TAIL_AUX=0
#     make_variant.sh /tmp/v r4t8 ROLES=True TAIL_AUX=0 TAIL_MIN_SLICES=8
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../../../.." && pwd)
OUT=$1
NAME=$2
shift 2
rm -rf "$OUT/$NAME"
mkdir -p "$OUT/$NAME"
cp -r "$REPO/src" "$OUT/$NAME/pyhip"
find "$OUT/$NAME" -name "__pycache__" -prune -exec rm -rf {} \;
F="$OUT/$NAME/pyhip/contrib/flydsl"
case "$NAME" in
    new) ;;
    newm) (cd "$F" && patch -s -p1 < "$HERE/../variants/masked_tail_outputs_new.patch") ;;
    newa) (cd "$F" && patch -s -p1 < "$HERE/../variants/down_epilogue_2x128.patch") ;;
    three_way) cp "$HERE"/../variants/three_way/*.py "$F/" ;;
    curm)
        cp "$HERE"/../variants/three_way/*.py "$F/"
        (cd "$F" && patch -s -p1 < "$HERE/../variants/masked_tail_outputs_three_way.patch")
        ;;
    *)
        cp "$HERE"/../variants/three_way/*.py "$F/"
        (cd "$F" && patch -s -p1 < "$HERE/../variants/two_way_dispatch.patch")
        cp "$HERE/../variants/bm128_knobs.py" "$F/moe_bm128_a8w8_blockscale_gfx942.py"
        for kv in "$@"; do
            grep -q "^${kv%%=*} = " "$F/moe_bm128_a8w8_blockscale_gfx942.py" || { echo "unknown knob ${kv%%=*}"; exit 1; }
            sed -i "s/^${kv%%=*} = .*/${kv%%=*} = ${kv#*=}/" "$F/moe_bm128_a8w8_blockscale_gfx942.py"
        done
        ;;
esac
echo "$OUT/$NAME"
