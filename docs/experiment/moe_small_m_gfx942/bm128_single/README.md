# One BM128 pipeline on 8 waves, two-way switch (record §14)

Data and tools of [docs/record/moe_small_m_gfx942.md](../../../record/moe_small_m_gfx942.md) §14. The code is
`src/contrib/flydsl/moe_bm128_a8w8_blockscale_gfx942.py` plus the two-way switch at the end of the GateUp / Down
kernels; the design is in [docs/design_moe_a8w8_blockscale_gfx942.md](../../../design_moe_a8w8_blockscale_gfx942.md) §5.

Before this change (record §13) a block without a route at row 128 ran the BM128 pipeline if it was its expert's only
block (4 waves x 4 weight groups up to 6 slices, 8 waves x 2 groups for 7 and 8) and the 128-row LDS pipeline if it
continued the previous block's expert. Now every such block runs one BM128 pipeline: waves 0-3 compute (4 weight
groups each), waves 4-7 feed A into LDS.

## Files

- `variants/three_way/`: the three source files of the tree before this change (the baseline, "§13" in the record).
- `variants/bm128_knobs.py`: the BM128 module with the experiment switches, used with the three-way kernels reduced to
  the two-way dispatch (`variants/two_way_dispatch.patch`). `tools/make_variant.sh OUT NAME [KNOB=VALUE ...]` builds
  a tree; `NAME` `three_way` and `new` build the baseline and the current `src`, `curm`, `newm` and `newa` the patched
  trees of the table's last rows.

  | variant | knobs | what |
  |---|---|---|
  | `two_nt` | `WIDE_SLICES=6 TAIL_AUX=None` | every small block through the §13 BM128 pipeline, non-temporal B loads |
  | `two_def` | `WIDE_SLICES=6 TAIL_AUX=None B_AUX=0` | the same with the default cache policy |
  | `lds2` | – | every small block through the 128-row LDS pipeline (the three-way kernels with `run_task(SMALL_M_ROWS)` for every block without a route at row 128) |
  | `w8` | `WIDE_SLICES=0 TAIL_AUX=0` | 8 waves x 2 weight groups for every slice count; default policy for blocks that continue an expert |
  | `w8r` | `w8` + `REORDER=True` | barrier before the last slice's MFMAs, the next K block's first slice read under them |
  | `w8d` | `w8` + `A_DIRECT=True` | A straight into VGPRs too (no LDS, no barrier in the K loop) |
  | `c1a` | `WIDE_SLICES=6 TAIL_AUX=0 IDLE_ALIVE=True` | §13 layout, waves 4-7 stay and only meet the K loop's barriers |
  | `w8n` | `w8` + `DIAG_NO_A_COPY=True` | timing only: no A copy |
  | `w8m` | `w8n` + `DIAG_NO_A_READ=True` | timing only: no A copy, no A LDS read |
  | `r4` | `ROLES=True TAIL_AUX=0` | waves 0-3 compute, waves 4-7 feed A; blocks that continue an expert take their used slices |
  | `r4r` | `r4` + `REORDER=True` | |
  | `r4t4`, `r4t6`, `r4t8` | `r4` + `TAIL_MIN_SLICES=4`, `6`, `8` | blocks that continue an expert take at least that many slices (`r4t8` is what `src` does) |
  | `new2` | – | `src` with the Down epilogue of such blocks skipping slices without routes (not kept) |
  | `curm`, `newm` | `variants/masked_tail_outputs_three_way.patch`, `variants/masked_tail_outputs_new.patch` | timing only: `cur` / `new` with every store / atomic of the Down epilogue of the blocks that continue an expert masked at run time (packing, LDS transpose and branches still run) |
  | `newa` | `variants/down_epilogue_2x128.patch` | `src` with the BM128 Down epilogue in the BM256 shape: one transpose per slice, 2 rows x 128 B per store / atomic (correct; not kept) |

- `ab/<run>.out`: the `AB` lines of `../bm128_stream/tools/ab_inproc.py` (per case and variant: segment medians, the
  round medians of the path, the paired ratio to the first variant). MiMo-V2.6-Flash EP8 rank, one process and the
  same buffers per run, variant order reversed every round. `ab/final_*.json`, `ab/ep_tails*.json`, `ab/mask1.json`,
  `ab/epi_a1.json`, `ab/recheck2048.json`, `ab/merged_*.json`, `ab/models_*.json`, `ab/aiter_*.json`: raw samples of the
  final runs.

  The `models_*` runs (record §14.10) take the MoE shapes of Hugging Face configs at EP8: `mimo`
  (MiMo-V2.6-Flash, `--shape 4096,2048,8,256`), `dsv4flash` (DeepSeek-V4-Flash, `4096,2048,6,256`), `kimik3`
  (Kimi-K3 / K3.1-Pro latent MoE, `3584,3072,16,896`), `qwen38flash` (Qwen3.8-Flash-Next, `2560,640,10,512`). With
  `--all2all` a case's T is the tokens per rank before the dispatch; the `CASE` lines give the received tokens and
  routes.

  The `merged_*` runs (record §14.9) compare the current `src` with the merged kernels of commit 8bfd22e in one
  process. `merged`: `git archive 8bfd22e src | tar -x -C DIR`, then `merged=DIR_WITH_pyhip_LINK:merged` (the sort
  clears out, `fused_moe_a8w8_blockscale_gfx942_mixed`). `newc`: the current tree with `:cleared` (the sort clears
  out, `out_cleared=True`), the same path form as merged. `new`: the default path. Every variant's output passed
  the reference check at every case.

  | run | GPU | variants | rounds |
  |---|---|---|---|
  | `small`, `tails` | 6, 4 | `cur` (three_way), `two_nt`, `two_def`, `lds2` | 12 |
  | `small8`, `tails8` | 6, 4 | `cur`, `w8`, `w8r` | 12 |
  | `small8d`, `tails8d` | 6, 4 | `cur`, `w8`, `w8d` | 12 |
  | `small_r4`, `tails_r4` | 6, 4 | `cur`, `r4`, `r4r` | 12 |
  | `tails_t1`, `tails_t2` | 4, 6 | `cur`, `r4`, `r4t4`, `r4t6`, `r4t8` | 12 |
  | `tails_e` | 4 | `cur`, `new`, `new2` | 16 |
  | `final_small`, `final_tails` | 6, 4 | `cur`, `new` | 16 |
  | `final_small2`, `final_tails2` | 6, 4 | `cur`, `new` (`final_tails2`: `new` first) | 40, 24 |
  | `final_tails3` | 4 | `cur`, `new` (more token counts) | 16 |
  | `ep_tails` | 4 | `cur`, `new`, `new2` (ep_uniform, tail blocks of 32 to 128 rows) | 24 |
  | `ep_tails2` | 4 | `cur`, `new` (ep_uniform T = 9728, 10240, 10752: tail blocks of 48, 64, 80 rows) | 40 |
  | `mask1` | 4 | `cur`, `curm`, `new`, `newm` (ep_uniform T = 9216, 10240, 12288; the output check is skipped for `curm`, `newm`) | 24 |
  | `epi_a1` | 4 | `cur`, `new`, `newa` (ep_uniform T = 4096, 9216, 10240, 12288; random T = 12288) | 24 |
  | `recheck2048` | 4 | `cur`, `new` (T = 2048 ep_uniform and random, T = 1024 ep_uniform) | 40 |
  | `merged_small`, `merged_large`, `merged_32k` | 6, 4, 5 | `merged` (8bfd22e, `:merged`), `new`, `newc` (`new` with `:cleared`); T = 256 .. 4096, 6144 .. 16384, 32768 | 40, 24, 16 |
  | `merged_small2`, `merged_large2`, `merged_32k2` | 7, 1, 2 | the same with the order `new`, `newc`, `merged` | 40, 24, 24 |
  | `models_<model>`, `models_<model>2` | 4–7 | `merged`, `new`, `newc` (Qwen3.8-Flash: `old` = 8bfd22e default path instead of `merged`); `--all2all`, T = 1024 .. 4096 tokens per rank before the all-to-all, random and balanced; the second run in the reverse order | 24 |
  | `aiter_<model>` | 4–7 | `merged` (not Qwen), `new`, `aiter` (aiter.fused_moe untuned), `asm` (fastest aiter 1-stage asm kernel per case); `--all2all` as `models_*`; latest aiter main 4960107ee | 24 |
  | `aiter_<model>_tuned` | 4–7 | `merged` (not Qwen), `new`, `aiter` with `AITER_CONFIG_FMOE=aiter/tuned_fmoe_models.csv` | 24 |
  | `aiter_probe_ck64`, `aiter_probe_ck32`, `aiter_probe_tuned` | 0–2 | `new`, `aiter` with `aiter/forced_ck64.csv`, `aiter/forced_ck32.csv` (CK 2-stage forced) and the tuned config; MiMo 1024 random, 4096 balanced | 6 |

  The idle gate was read before and after each run with `amd-smi monitor` (`ab/gates.txt`: 0 % activity, once 4 %
  right after `final_small` ended; 0.3 GB VRAM, 0.9 GB right after `merged_32k` ended); the installed amd-smi reports
  the PTL state as N/A.
- `aiter/` (record §14.11): aiter's MoE tuner (`csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py --mp 4` of aiter main
  4960107ee) on the 12 rows of `untuned_fmoe_models.csv` (the four model shapes at EP8, token tiers 8192 / 16384 /
  32768): its picks `tuned_fmoe_models.csv`, the two best per row `profile_fmoe_models.csv`, the task summary
  `tune_summary.log`. `forced_ck64.csv`, `forced_ck32.csv`: the same rows with a CK 2-stage pair forced. The aiter
  tree is a `git clone --shared` of `/sgl-workspace/aiter` at 4960107ee with `aiter/_version.py` and `aiter/install_mode`
  copied, `3rdparty/composable_kernel` linked to the same commit's checkout, and the prebuilt JIT modules of sources
  that did not change copied (the others rebuild on first use, the CK FP8 block-scale stage 2 in about 9 minutes).
- `scale/scale_<x>.out`: `../bm128_stream/tools/scale_k.py`, GateUp kernel alone with 8 routes per expert (one slice).
  `a`, `b`: three_way against `w8` over K = 1024, 2048, 4096 and 16, 32 experts (GPU 5, 7). `c`: three_way, `c1a`,
  `w8` at K = 4096, 32 experts. `d`: three_way, `w8`, `w8n`, `w8m`. `TREE` lines name the tree of the `SCALE` lines
  that follow.
- `bench/<tree>_<routing>_<round>.json`: `tests/contrib/moe/bench_moe_small_m_gfx942.py --paths asm flydsl
  flydsl_cleared --kernels`, T = 256 .. 16384, GPU 0000:22:00.0, the three_way tree and the new one alternating, two
  rounds, 32 samples per variant and round. Every idle gate of the tool passed. The output check of `flydsl` and
  `flydsl_cleared` passed at every token count of all 8 runs; the asm kernels `novs_32x256` (T = 256, 1024),
  `novs_ps_32x256` (T = 512) and `vs_ps_32x256` (T = 512) failed theirs in 6 of the 8 runs (3 of each tree), as in
  record §5.
- `tools/`:
  - `make_variant.sh`: see above.
  - `table.py`: markdown rows of the record's tables from `ab/*.out`: `python tools/table.py cur new ab/final_small.out`.
  - `rounds.py`: per-round medians of the GateUp / Down segments from a raw `ab/*.json` (the two power levels).
  - `seg.py`: per case of a raw `ab/*.json`, the segment medians and the per-round ratio to a base variant (median,
    mean and standard error): `python tools/seg.py ab/ep_tails2.json cur new`.
  - `levels.py`: per case of a raw `ab/*.json`, each variant's rounds split by power level and the path ratio to a
    base variant within each level (T <= 1024): `python tools/levels.py ab/merged_small.json merged new newc`.
  - `models.py`: the tables of record §14.10 from the two runs of a model, with the block mix of each routing:
    `python tools/models.py 4096,2048,6,256 ab/models_dsv4flash ab/models_dsv4flash2 merged new newc`.
  - `vs_aiter.py`: the tables of record §14.11 from `ab/aiter_<model>*`: `python tools/vs_aiter.py kimik3`.
  - `loops.py`: per K loop of a `22_final_isa.s`, the instruction class counts (also the 8bfd22e merged kernels).
  - `bm256_cmp.py`: the BM256 pipeline of two `22_final_isa.s` with registers masked.

## Reproduce

```bash
export PYTHONPATH=/path/to/flydsl-0.5.0:$PYTHONPATH HIP_VISIBLE_DEVICES=4
T=docs/experiment/moe_small_m_gfx942
$T/bm128_single/tools/make_variant.sh /tmp/v three_way
$T/bm128_single/tools/make_variant.sh /tmp/v new
python $T/bm128_stream/tools/ab_inproc.py --variants cur=/tmp/v/three_way new=/tmp/v/new \
    --cases 256:ep_uniform 8192:random 9216:ep_uniform --rounds 16 --raw out.json | grep "^AB " > out.txt
python $T/bm128_single/tools/table.py cur new out.txt
# timing only: the Down outputs of the blocks that continue an expert masked in both trees (record 14.6)
for n in curm newm; do $T/bm128_single/tools/make_variant.sh /tmp/v $n; done
python $T/bm128_stream/tools/ab_inproc.py --variants cur=/tmp/v/three_way curm=/tmp/v/curm new=/tmp/v/new newm=/tmp/v/newm \
    --no-check curm newm --cases 10240:ep_uniform --rounds 24 --raw mask.json
python $T/bm128_single/tools/seg.py mask.json curm newm cur
# against the merged kernels of 8bfd22e (record 14.9)
mkdir -p /tmp/v/t8bfd22e /tmp/v/merged && git archive 8bfd22e src | tar -x -C /tmp/v/t8bfd22e && ln -s /tmp/v/t8bfd22e/src /tmp/v/merged/pyhip
python $T/bm128_stream/tools/ab_inproc.py --variants merged=/tmp/v/merged:merged new=/tmp/v/new newc=/tmp/v/new:cleared \
    --cases 2048:ep_uniform 8192:random 12288:ep_uniform --rounds 24 --raw merged.json | grep "^AB " > merged.txt
python $T/bm128_single/tools/table.py merged new,newc merged.txt
# a model shape at EP8, T tokens per rank before the all-to-all (record 14.10)
python $T/bm128_stream/tools/ab_inproc.py --shape 4096,2048,6,256 --ep 8 --all2all \
    --variants merged=/tmp/v/merged:merged new=/tmp/v/new newc=/tmp/v/new:cleared \
    --cases 2048:balanced 3072:random --rounds 24 --raw models.json | grep -E "^(CASE|AB) " > models.out
# bench against the tuned asm, one tree
PYTHONPATH=/tmp/v/three_way:$PYTHONPATH python tests/contrib/moe/bench_moe_small_m_gfx942.py --routing random \
    --paths asm flydsl flydsl_cleared --kernels --tokens 256 512 1024 2048 4096 6144 8192 9216 12288 16384 --json out.json
python $T/bm128_stream/tools/bench_agg.py $T/bm128_single/bench three_way:1,2 new:1,2
# against the latest aiter (record 14.11): PYTHONPATH starts with the aiter tree; AITER_CONFIG_FMOE selects the tuned rows
AITER_CONFIG_FMOE=$T/bm128_single/aiter/tuned_fmoe_models.csv PYTHONPATH=/tmp/aiter_latest:$PYTHONPATH \
    python $T/bm128_stream/tools/ab_inproc.py --shape 4096,2048,8,256 --ep 8 --all2all \
    --variants merged=/tmp/v/merged:merged new=/tmp/v/new aiter=-:aiter asm=-:asm --cases 2048:random --rounds 24
```

Sustained timings jump between two power levels from round to round (10-15 % apart); at T <= 1024 the median of one
variant in one run moves by up to 8 % with the share of rounds in each level. Compare variants by the paired ratio
over many alternating rounds, and repeat the run.
