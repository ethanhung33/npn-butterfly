# Scalable Exact NPN Classification on CPUs and GPUs via a Fast All-Phase Signature Transform

Code for the NTU-PP-MiniConf 2026 paper of the same title. `npn_canon` computes an exact NPN
canonical form for every function in a batch. A butterfly transform computes the shifted-cofactor
signature (SCC) of all 2^n input-phase assignments at once, so the phase-complete form κt of Zhou
et al. is affordable for every function. Functions are canonicalized in parallel with OpenMP
(`npn_canon`) or with a batched, pipelined CUDA implementation (`npn_canon_gpu`). Both produce the
same canonical forms, function by function. There is no limit on the number of inputs; the paper
measures 6 to 20.

## Repository layout

```
src/          our canonicalizer (npn_canon.cpp; GPU part npn_gpu.cu/.h), benchmark generators
              (gen_tt, gen_big, gen_classes), exhaustive reference for 2-5 inputs (small_ref),
              helpers (npn_ties, bdd_size)
baselines/    ABC patch (ABC -A 11, INF, INF+) and the Abdollahi & Pedram reimplementation
scripts/      measurement scripts (one job at a time; machine header in every output file)
analysis/     summaries and post-processing of the measurement outputs
plots/        figures of the paper
data/         our raw results behind every number in the paper (inputs are regenerated)
Makefile, setup_third_party.sh, gen_data.sh   build, third-party code, benchmark inputs
```

Run every command from the repository root. `make` puts the binaries there (`./npn_canon`, ...).

## 1. Hardware and environment used in the paper

| | |
|---|---|
| CPU | AMD EPYC 9755, 128 cores / 256 hardware threads (shared server; up to 64 threads used) |
| GPU | NVIDIA GeForce RTX 5090 (`sm_120`, 32 GB), driver 610.57.04 |
| OS | Rocky Linux 8.10 (kernel 4.18, glibc 2.28) |
| Compilers | g++ 14.2.1 (`-O3 -march=native -fopenmp`), CUDA 13.1 (`-O3 -arch=sm_120 -fmad=false`) |
| Python | 3.x with matplotlib (figures only) |
| Profiling (Section 6.7) | NVIDIA H100 80 GB HBM3 (`sm_90`), CUDA 12.4, gcc 12.5, 12 host threads, Nsight Systems / Compute |

Every result file in `data/` starts with a header that records the machine, compilers and load
average of that run.

## 2. Setup and build

```sh
./setup_third_party.sh   # clones GNN-NPN @ a5afdca and ABC @ 95fa450 into third_party/, patches and builds ABC
make -j8                 # CPU tools; needs g++ >= 9 (make CXX=/path/to/g++ for another compiler)
make gpu                 # GPU version; nvcc from PATH, default CUDA_ARCH=sm_120
make gpu CUDA_ARCH=sm_86 NVCC=/usr/local/cuda/bin/nvcc    # e.g. RTX 3090 / A6000
```

Third-party code is not redistributed here:

- **GNN-NPN** (https://github.com/UCLA-VAST/GNN-NPN, commit `a5afdca`, unmodified) provides the
  mockturtle and kitty headers and the 20 EPFL benchmark AIGs. Its benchmark generation is the
  basis of `gen_tt`.
- **ABC** (https://github.com/berkeley-abc/abc, commit `95fa450`) is the baseline.
  `baselines/abc-npn-per-function-timing.patch` adds:
  - per-function timing (`ABC_NPN_TIMES=file`) and canonical-form output (`ABC_NPN_CANON=file`);
  - the butterfly variant of phase recording (`NPN_FAST=1`; `NPN_FAST=2` runs both versions and
    aborts on any difference) and forced κt (`NPN_FORCE_CA=1`);
  - our reimplementation of the influence-aided forms of Zhang et al. (ICCAD 2023):
    `NPN_INF=1` (INF), `NPN_INF=3` (INF+, the reading used in the paper), and `NPN_INF=2` (the
    other INF+ reading).

## 3. Quick test (about a minute)

```sh
OMP_NUM_THREADS=16 ./npn_canon data/s1k_16.txt              # 1,000 16-input functions
./npn_canon --test data/s1k_12.txt 1000 3                     # invariance under random NPN transforms
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 ./npn_canon_gpu data/s1k_16.txt
OMP_NUM_THREADS=1 NPN_HASH_OUT=cpu.hash ./npn_canon data/s1k_16.txt
NPN_HASH_OUT=gpu.hash ./npn_canon_gpu data/s1k_16.txt && cmp cpu.hash gpu.hash && echo identical
```

Set `OMP_NUM_THREADS`. Without it, OpenMP uses every hardware thread.

`npn_canon_gpu` allocates about 7 GB of GPU memory at start-up, whatever the batch size: two
pipeline slots, each with a 1 GB butterfly-table buffer and a 2 GB key buffer. On a shared GPU
with less free memory it stops with `CUDA error out of memory`.

## 4. Benchmark inputs

```sh
./gen_data.sh small      # data/epfl_tt_{6,8,...,16}.txt, about 1 GB
./gen_data.sh big        # data/big/all_{18,20}.bin (about 12 GB) and 3,000-function samples
```

These are the unique cut functions of the 20 EPFL circuits, generated as in GNN-NPN:

| Inputs | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|
| Functions | 12,847 | 30,099 | 39,942 | 55,349 | 63,054 | 66,993 | 70,162 | 74,882 |

Input formats: `.txt` has one hex truth table per line, MSB first (as ABC `testnpn`). `.bin` is
the output of `gen_big`: a header `int K, int count`, then 64-bit words.

`data/s1k_<K>.txt` holds 1,000-function samples for quick tests.

**MCNC benchmark (Section 6.3).** The MCNC and LGSynth91 BLIF files are not included. To rebuild
the set:
1. Convert each BLIF file to an AIG with ABC:
   `third_party/abc/abc -q "read_blif f.blif; strash; write_aiger f.aig"`.
2. Generate the cut functions:
   `./gen_tt 16 data/mcnc/mcnc_tt_16.txt <dir>/*.aig`.

This gives 11,485 unique functions from 219 circuits.

## 5. Reproducing the paper

The measurement scripts run one job at a time and write one line per run after a machine
header. The paper reports the median of 3 runs. Our raw outputs are in `data/` under the names
below. The `eda41_*` names refer to our server.

| Paper | Command (our output) |
|---|---|
| Correctness (§6.2), 6–16 inputs vs. ABC | `scripts/partition_runs.sh log.txt` (`data/partition/`); compares partitions with `analysis/partition_check.py` |
| Correctness, 2–5 inputs vs. exhaustive search | `small_ref` and `npn_canon` hashes (`data/small/`) |
| Correctness, invariance at 18/20 inputs | `./npn_canon --test data/big/all_20.bin -1 3` (`-1`: all functions) (`data/sweep/eda41_invariance_*.txt`) |
| CPU vs. GPU, per function | `NPN_HASH_OUT=...` for both, compared with `data/gpu/<set>.cpu.hash` |
| Table 1, Fig. 1 (ABC long tail) | `scripts/baseline_zhang.sh 16 stock` (`data/zhang/stock_16.*`); `python3 analysis/sim_sched.py` |
| Table 2 (stage profile) | `OMP_NUM_THREADS=1 NPN_PROF_OUT=p.txt ./npn_canon_prof FILE`; `python3 analysis/summ_prof.py p.txt` (`data/prof/v2/`) |
| Table 3 (vs. ABC, INF, INF+) | `scripts/baseline_zhang.sh 16 "stock inf infpb"` (`data/zhang/`); simulated 16-thread times with `analysis/sim_sched.py` |
| Table 4 (6–16 inputs) | `scripts/small_sizes.sh OUT 3` (`data/sweep/eda41_small_sizes_*.txt`) |
| Table 5, Fig. 4 (strong scaling) | `DATA="data/epfl_tt_16.txt data/big/all_18.bin data/big/all_20.bin" scripts/sweep_threads.sh OUT 3 1 2 4 8 16`, then `... 32 48 64` (`data/sweep/eda41_rtx5090_v2*.txt`, `scale_big_32_64.txt`) |
| Weak scaling (§6.5) | `scripts/weak_scaling.sh OUT 3` (`data/sweep/eda41_rtx5090_v2_weak.txt`) |
| Fig. 5, Table 10 (throughput) | `THREADS=16 scripts/throughput.sh OUT 3` (`data/sweep/eda41_rtx5090_v2_tput.txt`) |
| Cost-sorted order (§6.5) | `python3 analysis/reorder.py data/big/all_20.bin PROF.txt sorted.bin cand` (`data/sweep/eda41_rtx5090_order20.txt`) |
| Table 6, Table 9 (ablations) | `scripts/ablation_switch.sh OUT 3`; `python3 analysis/summ_ablation.py OUT` (`data/sweep/eda41_rtx5090_v2_ablation.txt`) |
| Table 7 (GPU time split) | printed by `npn_canon_gpu` at the end of each run ("gpu pipelined: ... host: ... gpu: ...") |
| Table 11 (chunk size) | `THREADS="16 64" scripts/chunk_sweep.sh OUT 3` (`data/sweep/eda41_chunk.txt`) |
| MCNC (§6.3) | `npn_canon` and `scripts/baseline_zhang.sh` on the MCNC set (`data/mcnc/`) |
| Class coverage at 18/20 inputs (§6.8) | `GEN_BIG_COUNTS=c.txt ./gen_big ...`, `NPN_HASH_OUT`, `python3 analysis/npn_coverage.py` (`data/classes/exact/`) |
| Appendix C (Abdollahi & Pedram) | `./abdollahi FILE [max] [leafCap]` |
| Figures | `python3 plots/make_figs.py` (Figs. 1, 4, 5) and `plots/make_tikz.py` (diagrams), written to `figs/` |

`scripts/rerun_pruning.sh` runs the main measurements in sequence. It takes about 2 hours on our machine.

## 6. Switches

**`npn_canon` and `npn_canon_gpu`.** Environment variables; any non-empty value other than `0`
turns a switch on. The default is the full system.

- **Ablation switches**: `NPN_ABL_ALLOC` (no table reuse), `NPN_TABLE64` (int64 tables),
  `NPN_ABL_BFLY`, `NPN_ABL_LF`, `NPN_ABL_SYM` (copy-based symmetry test), `NPN_ABL_ENUM`,
  `NPN_ABL_TASKCAP`, `NPN_ABL_PRUNE` (no tied-phase pruning).
- **Scheduling**: `NPN_SCHED=static`, `NPN_CHUNK=k` (dynamic chunk size, default 1).
- **GPU only**: `NPN_GPU_OVERLAP=0`, `NPN_GPU_BATCH=k`.
- **Other**:
  - `NPN_SAMPLE=count,seed` (random subset);
  - `NPN_HASH_OUT=file` (per-function canonical-form hash);
  - `NPN_SYMCHECK=1` (old and new symmetry tests side by side; aborts on a difference);
  - `NPN_MODE=ne` (provable NE-only variant, slow on higher-order symmetry).

`npn_canon --semi FILE` times the semi-canonical form of Lazy Man's Logic Synthesis.

## 7. Other files

| File | Purpose |
|---|---|
| `src/gen_classes.cpp` | Lower and upper bounds on the NPN class count over all cuts (Walsh invariant / semi-canonical form) |
| `src/npn_ties.cpp`, `analysis/summ_ties.py` | Estimates the candidate count of ABC's κt path |
| `src/bdd_size.cpp` | BDD sizes of cut functions |
| `analysis/bin2hex.py` | Extracts functions from a `.bin` file as hex |
| `analysis/summ_*.py`, `analysis/weak_work.py` | Summaries of the measurement outputs |

## License

Our code is released under the MIT License (see `LICENSE`). ABC, GNN-NPN, mockturtle and kitty
keep their own licenses and are fetched by `setup_third_party.sh`, not included here.
