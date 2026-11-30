# BM128 pipeline rewrite: weights streamed into VGPRs (record §13)

Data and tools of [docs/record/moe_small_m_gfx942.md](../../../record/moe_small_m_gfx942.md) §13. The code is
`src/contrib/flydsl/moe_bm128_a8w8_blockscale_gfx942.py` plus the three-way switch at the end of the GateUp / Down
kernels; the design is in [docs/design_moe_a8w8_blockscale_gfx942.md](../../../design_moe_a8w8_blockscale_gfx942.md) §5.

Record §14 replaced the three-way switch and the two BM128 layouts measured here by one BM128 pipeline (4 compute
waves + 4 waves that feed A) for every block without a route at row 128: [../bm128_single/README.md](../bm128_single/README.md).
The tree of this page is kept in `../bm128_single/variants/three_way/`.

## Files

- `bench/8bfd22e_<routing>_<round>.json`: `tests/contrib/moe/bench_moe_small_m_gfx942.py --paths asm bm128 merged
  --kernels` of commit 8bfd22e (the 128-row LDS pipeline for every block without a route at row 128, and the merged
  kernels with pair tasks).
- `bench/new_<routing>_<round>.json`: the same tool of this change, `--paths asm flydsl flydsl_cleared --kernels`.
  - `flydsl`: the sort does not clear out (what the aiter hook does).
  - `flydsl_cleared`: the sort clears out and the entry runs with `out_cleared=True` (how the merged path cleared it).
- Both: MiMo-V2.6-Flash EP8 rank, T = 256 .. 8192, GPU 0000:22:00.0, the two trees alternating, two rounds, 32 samples
  per variant and round. Every idle gate of the tool passed (activity <= 5 %, VRAM <= 20 %). The installed amd-smi
  reports PTL state and format as N/A, so the PTL setting of these runs is not recorded.
- `abba_large.json`: raw samples of `tools/ab_inproc.py` for T = 4096 .. 16384, the tree before this change against the
  new one in one process on the same buffers (GPU 4, no idle gate).
- `tools/`:
  - `bench_agg.py`: the table of record §13.7 from `bench/`:
    `python tools/bench_agg.py bench 8bfd22e:1,2 new:1,2`.
  - `ab_inproc.py`: path time (sort + counts + clearing | GateUp | Down) of two or more source trees in one process,
    order reversed every round: `--variants old=DIR new=DIR --cases 8192:random` (DIR holds a `pyhip` directory, a copy
    of `src`). `NAME=DIR:cleared` has the sort clear out and passes `out_cleared=True`; `NAME=DIR:merged` runs the
    merged path of a tree up to 8bfd22e (record §14.9); `--no-check NAME` skips the output check of a timing-only
    variant. `--shape H,I,TOPK,GLOBAL_EXPERTS --ep N` sets the MoE shape (default MiMo-V2.6-Flash at EP8);
    `--all2all` makes a case's T the tokens per rank before the all-to-all (record §14.10).
    `NAME=-:aiter` runs `aiter.fused_moe` as SGLang calls it after the all-to-all (tuned row or default);
    `NAME=-:asm` times the fastest aiter 1-stage asm kernel of each case (record §14.11).
  - `power_probe.py`: sustained GateUp loop with amdsmi power sampling (750 W for every kernel measured).
  - `scale_k.py`: GateUp time against K and the number of experts (record §13.1).
  - `path_modes.py`: the entry with `single_store` True / False (record §13.6).
  - `down_probe.py`: Down kernel alone, new (single_store / atomic) against merged.
  - `xcd_balance.py`: BM256 / tail / only-block tasks per XCD of a routing (record §13.8).

## Reproduce

```bash
export PYTHONPATH=/path/to/flydsl-0.5.0:$PYTHONPATH HIP_VISIBLE_DEVICES=1
# this change
python tests/contrib/moe/bench_moe_small_m_gfx942.py --routing ep_uniform --paths asm flydsl flydsl_cleared --kernels \
    --tokens 256 512 1024 2048 4096 6144 8192 --json new_ep_uniform_1.json
# 8bfd22e: its sources and its bench tool
git archive 8bfd22e src tests | tar -x -C /tmp/t8bfd22e && mkdir /tmp/p8bfd22e && ln -s /tmp/t8bfd22e/src /tmp/p8bfd22e/pyhip
(cd /tmp/t8bfd22e/tests/contrib/moe && PYTHONPATH=/tmp/p8bfd22e:$PYTHONPATH python bench_moe_small_m_gfx942.py \
    --routing ep_uniform --paths asm bm128 merged --kernels --tokens 256 512 1024 2048 4096 6144 8192 --json 8bfd22e_ep_uniform_1.json)
```

Sustained timings jump between two power levels from round to round (10-15 % apart), so single rounds of one variant
differ by that much; compare variants over alternating rounds.
