// Batched GPU phase selection for npn_canon; see npn_gpu.h.  Per batch of J jobs:
//   k_low   grid (2^(n-L), J): unpack bits, butterfly levels 0..L-1 in shared memory
//   k_high  one launch per remaining level, covering all jobs
//   k_key   one thread per (job, flip combination), flattened with per-job key offsets:
//           coefficients, sorted, permutation cost; writes packed (cost, SCC), atomicMin per job
//   k_ties  collects (job, flip) whose packed key equals the job minimum, with raw coefficients
// Must reproduce the CPU key bit for bit: cost is summed in the same order from the host's
// log2fact table and rounded with llround (built with -fmad=false).
#include "npn_gpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#define CK( x )                                                                                    \
  do                                                                                               \
  {                                                                                                \
    cudaError_t e_ = ( x );                                                                        \
    if ( e_ != cudaSuccess )                                                                       \
    {                                                                                              \
      fprintf( stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString( e_ ), __FILE__, __LINE__ ); \
      exit( 1 );                                                                                   \
    }                                                                                              \
  } while ( 0 )

double g_gpuSec[6];

namespace
{
constexpr int LOW = 13;                  // butterfly levels in shared memory (32 KB of uint32)
constexpr size_t TABLE_BYTES = 1ull << 30;  // budget for the batch's butterfly tables
constexpr size_t MAX_JOBS = 65535;  // gridDim.y limit
constexpr unsigned CAP = 1 << 20;        // tie buffer entries

__constant__ double c_lf[GPU_MAX_VARS + 1];

int g_n;
size_t g_N, g_W, g_maxJobs;

struct Slot
{
  cudaStream_t s;
  cudaEvent_t ev[5];
  size_t J = 0;
  uint64_t *d_words, *h_words;  // h_* pinned
  uint32_t* d_T;
  unsigned long long *d_pack, *d_min;
  uint64_t *d_keyOff, *h_keyOff;
  int *d_m, *h_m;
  uint32_t *d_bit, *d_mask, *h_bit, *h_mask;
  unsigned *d_cnt, *h_cnt;
  GpuTie* d_ties;
};
Slot g_slot[GPU_SLOTS];

__global__ void k_low( const uint64_t* w, uint32_t* T, int L, int n )
{
  extern __shared__ uint32_t s[];
  const int C = 1 << L;
  const size_t job = blockIdx.y;
  const size_t base = ( job << n ) + ( size_t( blockIdx.x ) << L );
  for ( int i = threadIdx.x; i < C; i += blockDim.x )
  {
    size_t g = base + i;  // jobs with n < 6 use one word each: index within the job's word
    size_t wi = n >= 6 ? g >> 6 : job;
    int bi = n >= 6 ? int( g & 63 ) : int( g - ( job << n ) );
    s[i] = ( w[wi] >> bi ) & 1;
  }
  __syncthreads();
  for ( int v = 0; v < L; v++ )
  {
    const int sh = 1 << v;
    for ( int p = threadIdx.x; p < C / 2; p += blockDim.x )
    {
      int j = ( ( p >> v ) << ( v + 1 ) ) | ( p & ( sh - 1 ) );
      uint32_t a = s[j], b = s[j + sh];
      s[j] = a + 2 * b;
      s[j + sh] = 2 * a + b;
    }
    __syncthreads();
  }
  for ( int i = threadIdx.x; i < C; i += blockDim.x ) T[base + i] = s[i];
}

__global__ void k_high( uint32_t* T, int v, size_t pairs )
{
  size_t p = size_t( blockIdx.x ) * blockDim.x + threadIdx.x;
  if ( p >= pairs ) return;
  const size_t sh = size_t( 1 ) << v;
  size_t j = ( ( p >> v ) << ( v + 1 ) ) | ( p & ( sh - 1 ) );  // job blocks are 2^n aligned
  uint32_t a = T[j], b = T[j + sh];
  T[j] = a + 2 * b;
  T[j + sh] = 2 * a + b;
}

__device__ __forceinline__ int find_job( const uint64_t* off, int J, uint64_t i )
{
  int lo = 0, hi = J;  // largest j with off[j] <= i
  while ( hi - lo > 1 )
  {
    int mid = ( lo + hi ) >> 1;
    if ( off[mid] <= i ) lo = mid;
    else hi = mid;
  }
  return lo;
}

__device__ __forceinline__ uint32_t phase_of( uint64_t local, int m, const uint32_t* mask )
{
  uint32_t X = 0;
  for ( int c = 0; c < m; c++ )
    if ( local >> c & 1 ) X ^= mask[c];
  return X;
}

__global__ void k_key( const uint32_t* Tall, int n, int J, const uint64_t* off, const int* jm, const uint32_t* jbit,
                       const uint32_t* jmask, unsigned long long* pack, unsigned long long* gmin )
{
  const uint64_t i = uint64_t( blockIdx.x ) * blockDim.x + threadIdx.x;
  const bool valid = i < off[J];
  int j = -1;
  unsigned long long my = ~0ull;
  if ( valid )
  {
    j = find_job( off, J, i );
    const int m = jm[j];
    const uint32_t* bit = jbit + j * GPU_MAX_VARS;
    const uint32_t* T = Tall + ( size_t( j ) << n );
    const uint32_t X = phase_of( i - off[j], m, jmask + j * GPU_MAX_VARS );
    const long long T0 = T[X];
    long long k[GPU_MAX_VARS];
    for ( int c = 0; c < m; c++ )
    {
      long long x = ( 2 * (long long)T[X ^ bit[c]] - T0 ) / 3;
      int q = c;
      while ( q > 0 && k[q - 1] > x )
      {
        k[q] = k[q - 1];
        q--;
      }
      k[q] = x;
    }
    double cost = 0;
    int d = 1;
    for ( int c = 1; c <= m; c++ )
      if ( c < m && k[c] == k[c - 1] )
        d++;
      else
      {
        cost += c_lf[d];
        d = 1;
      }
    long long ci = llround( cost * 1000 );
    my = ( (unsigned long long)ci << 32 ) | (uint32_t)T0;
    pack[i] = my;
  }
  // warp reduction when the whole warp belongs to one job, else one atomic per thread
  const int j0 = __shfl_sync( 0xffffffffu, j, 0 );
  if ( __all_sync( 0xffffffffu, j == j0 || !valid ) && j0 >= 0 )
  {
    for ( int o = 16; o > 0; o >>= 1 )
    {
      unsigned long long y = __shfl_down_sync( 0xffffffffu, my, o );
      my = y < my ? y : my;
    }
    if ( ( threadIdx.x & 31 ) == 0 ) atomicMin( gmin + j0, my );
  }
  else if ( valid )
    atomicMin( gmin + j, my );
}

__global__ void k_ties( const uint32_t* Tall, int n, int J, const uint64_t* off, const int* jm, const uint32_t* jbit,
                        const uint32_t* jmask, const unsigned long long* pack, const unsigned long long* gmin,
                        unsigned* cnt, GpuTie* out )
{
  const uint64_t i = uint64_t( blockIdx.x ) * blockDim.x + threadIdx.x;
  if ( i >= off[J] ) return;
  const int j = find_job( off, J, i );
  if ( pack[i] != gmin[j] ) return;
  unsigned idx = atomicAdd( cnt, 1u );
  if ( idx >= CAP ) return;
  const int m = jm[j];
  const uint32_t* bit = jbit + j * GPU_MAX_VARS;
  const uint32_t* T = Tall + ( size_t( j ) << n );
  const uint32_t X = phase_of( i - off[j], m, jmask + j * GPU_MAX_VARS );
  const long long T0 = T[X];
  GpuTie& t = out[idx];
  t.job = j;
  t.X = X;
  for ( int c = 0; c < m; c++ ) t.coefs[c] = ( 2 * (long long)T[X ^ bit[c]] - T0 ) / 3;
}

double now()
{
  return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count();
}
}  // namespace

size_t gpu_init( int n, const double* lf )
{
  if ( n > GPU_MAX_VARS )
  {
    fprintf( stderr, "gpu_init: %d inputs > %d\n", n, GPU_MAX_VARS );
    exit( 1 );
  }
  g_n = n;
  g_N = size_t( 1 ) << n;
  g_W = std::max<size_t>( 1, g_N / 64 );
  g_maxJobs = std::min( MAX_JOBS, TABLE_BYTES / ( g_N * 4 ) );
  const size_t J = g_maxJobs;
  CK( cudaMemcpyToSymbol( c_lf, lf, sizeof( double ) * ( n + 1 ) ) );
  for ( Slot& S : g_slot )
  {
    CK( cudaStreamCreateWithFlags( &S.s, cudaStreamNonBlocking ) );
    for ( auto& e : S.ev ) CK( cudaEventCreate( &e ) );
    CK( cudaMalloc( &S.d_words, J * g_W * 8 ) );
    CK( cudaMallocHost( &S.h_words, J * g_W * 8 ) );
    CK( cudaMalloc( &S.d_T, J * g_N * 4 ) );
    CK( cudaMalloc( &S.d_pack, J * g_N * 8 ) );  // 2^m <= 2^n flip combinations per job
    CK( cudaMalloc( &S.d_min, J * 8 ) );
    CK( cudaMalloc( &S.d_keyOff, ( J + 1 ) * 8 ) );
    CK( cudaMallocHost( &S.h_keyOff, ( J + 1 ) * 8 ) );
    CK( cudaMalloc( &S.d_m, J * 4 ) );
    CK( cudaMallocHost( &S.h_m, J * 4 ) );
    CK( cudaMalloc( &S.d_bit, J * GPU_MAX_VARS * 4 ) );
    CK( cudaMalloc( &S.d_mask, J * GPU_MAX_VARS * 4 ) );
    CK( cudaMallocHost( &S.h_bit, J * GPU_MAX_VARS * 4 ) );
    CK( cudaMallocHost( &S.h_mask, J * GPU_MAX_VARS * 4 ) );
    CK( cudaMalloc( &S.d_cnt, 4 ) );
    CK( cudaMallocHost( &S.h_cnt, 4 ) );
    CK( cudaMalloc( &S.d_ties, size_t( CAP ) * sizeof( GpuTie ) ) );
  }
  return J;
}

void gpu_submit( int slot, const std::vector<GpuJob>& jobs )
{
  Slot& S = g_slot[slot];
  const int n = g_n;
  const size_t N = g_N, W = g_W, J = jobs.size();
  if ( J == 0 || J > g_maxJobs )
  {
    fprintf( stderr, "gpu_submit: %zu jobs (max %zu)\n", J, g_maxJobs );
    exit( 1 );
  }
  S.J = J;
  double t0 = now();
  S.h_keyOff[0] = 0;
  for ( size_t j = 0; j < J; j++ )
  {
    const GpuJob& b = jobs[j];
    memcpy( S.h_words + j * W, b.words, W * 8 );
    S.h_m[j] = b.m;
    for ( int c = 0; c < b.m; c++ )
    {
      S.h_bit[j * GPU_MAX_VARS + c] = 1u << b.atom0[c];
      S.h_mask[j * GPU_MAX_VARS + c] = (uint32_t)b.mask[c];
    }
    S.h_keyOff[j + 1] = S.h_keyOff[j] + ( uint64_t( 1 ) << b.m );
  }
  const uint64_t keys = S.h_keyOff[J];
  g_gpuSec[0] += now() - t0;

  CK( cudaEventRecord( S.ev[0], S.s ) );
  CK( cudaMemcpyAsync( S.d_words, S.h_words, J * W * 8, cudaMemcpyHostToDevice, S.s ) );
  CK( cudaMemcpyAsync( S.d_keyOff, S.h_keyOff, ( J + 1 ) * 8, cudaMemcpyHostToDevice, S.s ) );
  CK( cudaMemcpyAsync( S.d_m, S.h_m, J * 4, cudaMemcpyHostToDevice, S.s ) );
  CK( cudaMemcpyAsync( S.d_bit, S.h_bit, J * GPU_MAX_VARS * 4, cudaMemcpyHostToDevice, S.s ) );
  CK( cudaMemcpyAsync( S.d_mask, S.h_mask, J * GPU_MAX_VARS * 4, cudaMemcpyHostToDevice, S.s ) );
  CK( cudaMemsetAsync( S.d_min, 0xff, J * 8, S.s ) );
  CK( cudaMemsetAsync( S.d_cnt, 0, 4, S.s ) );
  CK( cudaEventRecord( S.ev[1], S.s ) );

  const int L = n < LOW ? n : LOW;
  const int C = 1 << L;
  const int thr = C / 2 < 32 ? 32 : ( C / 2 > 1024 ? 1024 : C / 2 );
  k_low<<<dim3( unsigned( N >> L ), unsigned( J ) ), thr, C * 4, S.s>>>( S.d_words, S.d_T, L, n );
  const size_t pairs = J * N / 2;
  for ( int v = L; v < n; v++ ) k_high<<<unsigned( ( pairs + 255 ) / 256 ), 256, 0, S.s>>>( S.d_T, v, pairs );
  CK( cudaEventRecord( S.ev[2], S.s ) );

  const unsigned kb = unsigned( ( keys + 255 ) / 256 );
  k_key<<<kb, 256, 0, S.s>>>( S.d_T, n, int( J ), S.d_keyOff, S.d_m, S.d_bit, S.d_mask, S.d_pack, S.d_min );
  CK( cudaEventRecord( S.ev[3], S.s ) );
  k_ties<<<kb, 256, 0, S.s>>>( S.d_T, n, int( J ), S.d_keyOff, S.d_m, S.d_bit, S.d_mask, S.d_pack, S.d_min, S.d_cnt,
                               S.d_ties );
  CK( cudaMemcpyAsync( S.h_cnt, S.d_cnt, 4, cudaMemcpyDeviceToHost, S.s ) );
  CK( cudaEventRecord( S.ev[4], S.s ) );
  CK( cudaGetLastError() );
}

bool gpu_wait( int slot, std::vector<uint64_t>& minPack, std::vector<GpuTie>& ties )
{
  Slot& S = g_slot[slot];
  double t0 = now();
  CK( cudaStreamSynchronize( S.s ) );
  g_gpuSec[5] += now() - t0;
  for ( int k = 0; k < 4; k++ )
  {
    float ms;
    CK( cudaEventElapsedTime( &ms, S.ev[k], S.ev[k + 1] ) );
    g_gpuSec[1 + k] += ms / 1e3;
  }
  const unsigned nt = *S.h_cnt;
  minPack.resize( S.J );
  CK( cudaMemcpy( minPack.data(), S.d_min, S.J * 8, cudaMemcpyDeviceToHost ) );
  const bool ok = nt <= CAP;
  ties.resize( ok ? nt : 0 );
  if ( ok && nt ) CK( cudaMemcpy( ties.data(), S.d_ties, size_t( nt ) * sizeof( GpuTie ), cudaMemcpyDeviceToHost ) );
  return ok;
}
