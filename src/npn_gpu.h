// GPU phase selection for npn_canon (build target npn_canon_gpu), batched over many functions.
// A job is one phase-normalised function g (one polarity, after find_atoms).  For every job the
// GPU builds the butterfly table T[X] = SCC of X.g for all 2^n input phases (uint32, exact for
// n <= 20 since T < 3^n), evaluates the phase key of all 2^m atom flip combinations, and returns
// the minimum packed (cost, SCC) per job plus every flip attaining it.  The host finishes the key
// comparison (sorted coefficients, across polarities) and the candidate enumeration.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

constexpr int GPU_MAX_VARS = 20;

struct GpuJob
{
  const uint64_t* words;          // truth table of g (max(1, 2^n/64) words)
  int m;                          // atoms
  int atom0[GPU_MAX_VARS];        // first member of each atom
  uint64_t mask[GPU_MAX_VARS];    // minterm XOR mask of each atom flip
};

struct GpuTie
{
  uint32_t job, X;
  int64_t coefs[GPU_MAX_VARS];    // raw (atom-ordered) coefficients
};

// Two slots (double buffering): while the GPU works on one batch, the host prepares the next and
// finishes the previous one.  A slot's jobs (and the truth tables they point to) must stay alive
// until gpu_wait on that slot returns.
constexpr int GPU_SLOTS = 2;
// n: inputs (same for all jobs); returns the largest batch (jobs) per slot
size_t gpu_init( int n, const double* lf );
// pack the jobs into pinned memory and queue upload + kernels on the slot's stream (returns at once)
void gpu_submit( int slot, const std::vector<GpuJob>& jobs );
// wait for the slot; minPack[j] = (cost << 32) | SCC of the best flip of job j.  Returns false if
// the tie buffer overflowed (caller redoes the batch on the CPU).
bool gpu_wait( int slot, std::vector<uint64_t>& minPack, std::vector<GpuTie>& ties );
// accumulated: [0] host packing (s), [1] upload, [2] butterfly, [3] keys + min, [4] ties (GPU ms
// from events, stored in s), [5] host blocked in gpu_wait (s)
extern double g_gpuSec[6];
