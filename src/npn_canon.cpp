// Reference exact NPN canonical form for any number of inputs (ABC stops at 16), cost-aware
// (kappa_t style, Zhou et al. IEEE TC 2020) with all input-phase signatures from one butterfly.
//
// Definition.  For h in the NPN orbit of f let
//   coef_v(h) = SCC of the negative cofactor of h w.r.t. v       (SCC(h) = sum_m h(m) 2^|m|)
//   key(h)    = ( permcost(sorted coefs), SCC(h), sorted coefs ) with permcost = sum log2(d!)
//               over runs d of equal sorted coefs
// canon(f) = min_lex { h in orbit(f) : ones(h) <= 2^n/2,  key(h) = K*,  coefs(h) nondecreasing }
// where K* = min of key over orbit members with ones <= 2^n/2.  Every condition depends only on
// h or on the orbit, so canon is NPN-invariant; the set is nonempty, so canon is in the orbit.
//
// Enumeration.  T = butterfly of f (o-normalised) gives SCC of X.f for all 2^n input phases X:
// T[X], and coef_v(X.f) = (2 T[X ^ 1<<v] - T[X]) / 3.  Phases X that differ only by which
// members of an NE-symmetric class of f are flipped (same count per class) give the same set of
// sorted arrangements, so one representative per count vector is enough.  For every tied
// representative, all coef-sorted arrangements are enumerated (multiset permutations of labels
// (class, flipped) inside each tie run; equal labels give identical truth tables).
//
// Usage: npn_canon FILE(.txt hex | .bin) [max]           canonicalise, print summary
//        npn_canon --test FILE [max] [reps]              invariance test under random NPN
//        npn_canon --semi FILE [max]                     time Lazy Man's semi-canonical form
#include <kitty/kitty.hpp>
#ifdef NPN_GPU
#include "npn_gpu.h"
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using TT = kitty::dynamic_truth_table;

static int cmp_tt( const TT& a, const TT& b )  // compare as big numbers (most significant word first)
{
  auto n = a.num_blocks();
  for ( size_t i = n; i-- > 0; )
  {
    uint64_t x = a._bits[i], y = b._bits[i];
    if ( x != y ) return x < y ? -1 : 1;
  }
  return 0;
}

static uint64_t hash_tt( const TT& t )
{
  uint64_t h = 0x12345678ULL;
  for ( auto w : t._bits )
  {
    h ^= w + 0x9e3779b97f4a7c15ULL + ( h << 6 ) + ( h >> 2 );
    h *= 1099511628211ULL;
  }
  return h;
}

static double log2fact( int d )
{
  double s = 0;
  for ( int i = 2; i <= d; i++ ) s += std::log2( (double)i );
  return s;
}

static bool g_debug = false;
static std::unordered_set<uint64_t> g_distinct;
struct Stats
{
  long phaseReps = 0, tiedPhases = 0, candidates = 0;
};

// Stage profiling (build with -DNPN_PROF, run single-threaded): accumulated seconds per stage of
// canonicalize_abc.  PROF_MARK(k) charges the time since the previous mark to stage k.
#ifdef NPN_PROF
enum { P_COF, P_SYM, P_ALLOC, P_LOAD, P_BFLY, P_PHASE, P_ENUM, P_NUM };
static const char* g_profName[P_NUM] = { "cofactor", "symmetry", "alloc", "load", "butterfly", "phase", "enum" };
static double g_prof[P_NUM];
// symmetry-loop counters: swap checks, of which singleton pairs on the unmodified t, E-flips (stype 1),
// outer do-while rounds, functions
static long g_symChecks, g_symSingleClean, g_symFlip, g_symRounds, g_symCalls;
#define PROF_COUNT( x ) ( x )
static std::chrono::steady_clock::time_point g_profT;
#define PROF_START() ( g_profT = std::chrono::steady_clock::now() )
#define PROF_MARK( k )                                                                      \
  do                                                                                        \
  {                                                                                         \
    auto _t = std::chrono::steady_clock::now();                                             \
    g_prof[k] += std::chrono::duration<double>( _t - g_profT ).count();                     \
    g_profT = _t;                                                                           \
  } while ( 0 )
#else
#define PROF_COUNT( x ) ( (void)0 )
#define PROF_START() ( (void)0 )
#define PROF_MARK( k ) ( (void)0 )
#endif

// NE-symmetric classes (pure swap invariance): class id per variable
static std::vector<int> ne_classes( const TT& f )
{
  int n = f.num_vars();
  std::vector<int> cls( n, -1 );
  int k = 0;
  for ( int i = 0; i < n; i++ )
  {
    if ( cls[i] >= 0 ) continue;
    cls[i] = k;
    for ( int j = i + 1; j < n; j++ )
    {
      if ( cls[j] >= 0 ) continue;
      TT s = f;
      kitty::swap_inplace( s, i, j );
      if ( s == f ) cls[j] = k;  // NE-symmetry is an equivalence relation
    }
    k++;
  }
  return cls;
}

// apply arrangement: position p of the result gets variable ord[p] of h
static TT arrange( TT h, const std::vector<int>& ord )
{
  int n = h.num_vars();
  std::vector<int> cur( n ), where( n );
  std::iota( cur.begin(), cur.end(), 0 );
  std::iota( where.begin(), where.end(), 0 );
  for ( int p = 0; p < n; p++ )
  {
    int q = where[ord[p]];
    if ( q == p ) continue;
    kitty::swap_inplace( h, p, q );
    std::swap( cur[p], cur[q] );
    where[cur[p]] = p;
    where[cur[q]] = q;
  }
  return h;
}

struct Key
{
  int64_t cost, scc;
  std::vector<int64_t> coefs;  // sorted
  bool operator<( const Key& o ) const
  {
    if ( cost != o.cost ) return cost < o.cost;
    if ( scc != o.scc ) return scc < o.scc;
    return coefs < o.coefs;
  }
  bool operator==( const Key& o ) const { return cost == o.cost && scc == o.scc && coefs == o.coefs; }
};

static TT canonicalize_ne( const TT& f0, Stats* st = nullptr )
{
  const int n = f0.num_vars();
  const size_t N = size_t( 1 ) << n;
  const uint64_t ones = kitty::count_ones( f0 );
  std::vector<TT> pols;  // output polarities allowed by ones(h) <= N/2
  if ( ones * 2 <= N ) pols.push_back( f0 );
  if ( ones * 2 >= N ) pols.push_back( ~f0 );

  const std::vector<int> cls = ne_classes( f0 );  // same for f and ~f
  const int m = *std::max_element( cls.begin(), cls.end() ) + 1;
  std::vector<std::vector<int>> members( m );
  for ( int v = 0; v < n; v++ ) members[cls[v]].push_back( v );

  std::vector<int64_t> T( N );
  auto coefs_of = [&]( size_t X, std::vector<int64_t>& c ) {
    for ( int v = 0; v < n; v++ ) c[v] = ( 2 * T[X ^ ( size_t( 1 ) << v )] - T[X] ) / 3;
  };
  auto key_of = [&]( size_t X, Key& k, std::vector<int64_t>& tmp ) {
    coefs_of( X, tmp );
    k.coefs = tmp;
    std::sort( k.coefs.begin(), k.coefs.end() );
    double cost = 0;
    int d = 1;
    for ( int i = 1; i <= n; i++ )
      if ( i < n && k.coefs[i] == k.coefs[i - 1] ) d++;
      else
      {
        cost += log2fact( d );
        d = 1;
      }
    k.cost = (int64_t)std::llround( cost * 1000 );
    k.scc = T[X];
  };

  Key best;
  bool haveBest = false;
  std::vector<std::pair<int, size_t>> tied;  // (polarity index, X)
  std::vector<int64_t> tmp( n );
  for ( int pi = 0; pi < (int)pols.size(); pi++ )
  {
    const TT& g = pols[pi];
    for ( size_t i = 0; i < N; i++ ) T[i] = kitty::get_bit( g, i );
    for ( int v = 0; v < n; v++ )
    {
      const size_t s = size_t( 1 ) << v;
      for ( size_t i = 0; i < N; i += 2 * s )
        for ( size_t j = i; j < i + s; j++ )
        {
          int64_t a = T[j], b = T[j + s];
          T[j] = a + 2 * b;
          T[j + s] = 2 * a + b;
        }
    }
    // representatives: count r_c in [0, |class c|], flip the first r_c members
    std::vector<int> r( m, 0 );
    while ( true )
    {
      size_t X = 0;
      for ( int c = 0; c < m; c++ )
        for ( int t = 0; t < r[c]; t++ ) X |= size_t( 1 ) << members[c][t];
      Key k;
      key_of( X, k, tmp );
      if ( st ) st->phaseReps++;
      if ( !haveBest || k < best )
      {
        best = k;
        haveBest = true;
        tied.clear();
      }
      if ( k == best ) tied.push_back( { pi, X } );
      int c = 0;
      while ( c < m && r[c] == (int)members[c].size() ) r[c++] = 0;
      if ( c == m ) break;
      r[c]++;
    }
  }  // T is overwritten per polarity; it is recomputed for the candidates below
  if ( st ) st->tiedPhases += tied.size();
  if ( g_debug )
  {
    fprintf( stderr, "classes:" );
    for ( auto& mm : members ) fprintf( stderr, " %zu", mm.size() );
    fprintf( stderr, " | polarities %zu tied phases %zu\n", pols.size(), tied.size() );
  }

  TT bestTT;
  bool haveTT = false;
  std::vector<int> ord( n ), lab( n );
  for ( int pi = 0; pi < (int)pols.size(); pi++ )
  {
    bool any = false;
    for ( auto& t : tied ) any |= ( t.first == pi );
    if ( !any ) continue;
    const TT& g = pols[pi];
    // recompute T for this polarity
    for ( size_t i = 0; i < N; i++ ) T[i] = kitty::get_bit( g, i );
    for ( int v = 0; v < n; v++ )
    {
      const size_t s = size_t( 1 ) << v;
      for ( size_t i = 0; i < N; i += 2 * s )
        for ( size_t j = i; j < i + s; j++ )
        {
          int64_t a = T[j], b = T[j + s];
          T[j] = a + 2 * b;
          T[j + s] = 2 * a + b;
        }
    }
    for ( auto& t : tied )
    {
      if ( t.first != pi ) continue;
      size_t X = t.second;
      TT h0 = g;
      for ( int v = 0; v < n; v++ )
        if ( X >> v & 1 ) kitty::flip_inplace( h0, v );
      coefs_of( X, tmp );
      for ( int v = 0; v < n; v++ ) lab[v] = cls[v] * 2 + ( X >> v & 1 );
      // initial arrangement: by coef, then by label (so each tie run starts sorted by label)
      std::iota( ord.begin(), ord.end(), 0 );
      std::sort( ord.begin(), ord.end(), [&]( int a, int b ) {
        if ( tmp[a] != tmp[b] ) return tmp[a] < tmp[b];
        if ( lab[a] != lab[b] ) return lab[a] < lab[b];
        return a < b;
      } );
      std::vector<std::pair<int, int>> runs;  // [begin, end) of tie runs with length > 1
      for ( int i = 0; i < n; )
      {
        int j = i + 1;
        while ( j < n && tmp[ord[j]] == tmp[ord[i]] ) j++;
        if ( j - i > 1 ) runs.push_back( { i, j } );
        i = j;
      }
      if ( g_debug && &t == &tied[0] )
      {
        fprintf( stderr, "first tied X runs:" );
        for ( auto& rr : runs )
        {
          fprintf( stderr, " [" );
          for ( int q = rr.first; q < rr.second; q++ ) fprintf( stderr, "%d%s", lab[ord[q]], q + 1 < rr.second ? "," : "" );
          fprintf( stderr, "]" );
        }
        fprintf( stderr, "\n" );
      }
      // odometer over runs; each run steps through multiset permutations of its labels
      auto labcmp = [&]( int a, int b ) { return lab[a] < lab[b]; };
      while ( true )
      {
        TT h = arrange( h0, ord );
        if ( st ) st->candidates++;
        if ( g_debug ) g_distinct.insert( hash_tt( h ) );
        if ( !haveTT || cmp_tt( h, bestTT ) < 0 )
        {
          bestTT = h;
          haveTT = true;
        }
        size_t ri = 0;
        for ( ; ri < runs.size(); ri++ )
        {
          auto b = ord.begin() + runs[ri].first, e = ord.begin() + runs[ri].second;
          if ( std::next_permutation( b, e, labcmp ) ) break;  // wraps to sorted when false
        }
        if ( ri == runs.size() ) break;
      }
    }
  }
  return bestTT;
}

// ABC-style kappa_t (Abc_TtCanonicizeCA with NPN_FORCE_CA): symmetric groups found as in
// Abc_TgGroupSymmetry with fHigh (NE, E, multiform, higher-order) become atoms; each atom flips as
// a whole (members whose ABC symPhase is 0 do not flip) and moves as a block.  Candidates: for
// every tied atom phase, all orders of atoms inside runs of equal coefficient.
struct Atoms
{
  TT g;                                 // function after phase normalisation and E-flips
  std::vector<std::vector<int>> atoms;  // member chains
  std::vector<size_t> mask;             // minterm XOR mask when the atom flips
  std::vector<int> dead;                // variables outside the support (placed last)
};

// Word-level helpers for find_atoms (no table copies).  proj[v]: positions inside a 64-bit word
// whose minterm has x_v = 1, for v < 6.
static const uint64_t c_proj[6] = { 0xAAAAAAAAAAAAAAAAull, 0xCCCCCCCCCCCCCCCCull, 0xF0F0F0F0F0F0F0F0ull,
                                    0xFF00FF00FF00FF00ull, 0xFFFF0000FFFF0000ull, 0xFFFFFFFF00000000ull };

// number of minterms with x_v = 1 and f = 1
static uint64_t count_ones_pos( const TT& t, int v )
{
  const auto& w = t._bits;
  uint64_t c = 0;
  if ( v < 6 )
    for ( uint64_t x : w ) c += __builtin_popcountll( x & c_proj[v] );
  else
    for ( size_t i = 0; i < w.size(); i++ )
      if ( i >> ( v - 6 ) & 1 ) c += __builtin_popcountll( w[i] );
  return c;
}

// for all x with x_u = a1, x_v = b1:  t(x) == t(x with x_u = a2, x_v = b2)   (u != v)
static bool cof_equal( const TT& t, int u, int a1, int a2, int v, int b1, int b2 )
{
  const auto& w = t._bits;
  const int n = t.num_vars();
  uint64_t M = n < 6 ? ( ( uint64_t( 1 ) << ( 1 << n ) ) - 1 ) : ~0ull;  // positions selected inside a word
  size_t hiSel = 0, hiVal = 0, hiXor = 0;                                 // word-index selection and partner
  int lowVar[2], nLow = 0;
  const int var[2] = { u, v }, a[2] = { a1, b1 }, d[2] = { a1 ^ a2, b1 ^ b2 };
  for ( int k = 0; k < 2; k++ )
  {
    if ( var[k] < 6 )
    {
      M &= a[k] ? c_proj[var[k]] : ~c_proj[var[k]];
      if ( d[k] ) lowVar[nLow++] = var[k];
    }
    else
    {
      const size_t b = size_t( 1 ) << ( var[k] - 6 );
      hiSel |= b;
      if ( a[k] ) hiVal |= b;
      if ( d[k] ) hiXor |= b;
    }
  }
  for ( size_t i = 0; i < w.size(); i++ )
  {
    if ( ( i & hiSel ) != hiVal ) continue;
    uint64_t p = w[i ^ hiXor];
    for ( int q = 0; q < nLow; q++ )  // move the bit at position ^ 2^lowVar to position
    {
      const int s = 1 << lowVar[q];
      const uint64_t m1 = c_proj[lowVar[q]];
      p = ( ( p & m1 ) >> s ) | ( ( p & ~m1 ) << s );
    }
    if ( ( w[i] ^ p ) & M ) return false;
  }
  return true;
}

static const bool g_symCheck = getenv( "NPN_SYMCHECK" ) != nullptr;  // cross-check fast vs. copy-based tests

// Ablation switches (environment variable set and not "0"; read once).  Each one turns a single
// optimisation off and restores the earlier behaviour; the defaults are the full system.
static bool env_on( const char* v )
{
  const char* e = getenv( v );
  return e && *e && std::string( e ) != "0";
}
static const bool g_ablAlloc = env_on( "NPN_ABL_ALLOC" );      // fresh zeroed butterfly tables per function
static const bool g_ablBfly = env_on( "NPN_ABL_BFLY" );        // bit-by-bit load, one full-table pass per level
static const bool g_ablSym = env_on( "NPN_ABL_SYM" );          // copy-based symmetry tests, kitty cofactor counts
static const bool g_ablEnum = env_on( "NPN_ABL_ENUM" );        // candidate enumeration inside one thread
static const bool g_ablTaskCap = env_on( "NPN_ABL_TASKCAP" );  // one task per 16 candidates, no per-thread cap
static const bool g_ablLf = env_on( "NPN_ABL_LF" );            // recompute log2(d!) for every phase key
static const bool g_ablPrune = env_on( "NPN_ABL_PRUNE" );      // no pruning of repeated tied phases
static std::string abl_flags()
{
  std::string r;
  const std::pair<const char*, bool> f[] = { { "alloc", g_ablAlloc }, { "bfly", g_ablBfly }, { "sym", g_ablSym },
                                            { "enum", g_ablEnum }, { "taskcap", g_ablTaskCap }, { "lf", g_ablLf },
                                            { "prune", g_ablPrune } };
  for ( auto& x : f )
    if ( x.second ) r += ( r.empty() ? "" : "," ) + std::string( x.first );
  return r.empty() ? "none" : r;
}

static Atoms find_atoms( TT t )
{
  const int n = t.num_vars();
  const uint64_t N = uint64_t( 1 ) << n;
  const uint64_t nOnes = kitty::count_ones( t );
  std::vector<uint64_t> store( n );
  for ( int v = 0; v < n; v++ )
  {
    uint64_t c1 = g_ablSym ? kitty::count_ones( kitty::cofactor1( t, v ) ) / 2 : count_ones_pos( t, v );
    uint64_t c = nOnes - c1;  // c = ones in neg cofactor
    if ( g_symCheck && c1 != kitty::count_ones( kitty::cofactor1( t, v ) ) / 2 ) abort();
    if ( c < nOnes - c )
    {
      kitty::flip_inplace( t, v );
      c = nOnes - c;
    }
    store[v] = c;
  }
  (void)N;
  PROF_MARK( P_COF );
  std::vector<int> order( n );
  std::iota( order.begin(), order.end(), 0 );
  std::stable_sort( order.begin(), order.end(), [&]( int a, int b ) { return store[a] < store[b]; } );
  const bool fPhased = store[order[0]] * 2 != nOnes;
  std::vector<char> alive( n, 1 ), ph( n, 1 );
  Atoms A;
  if ( !fPhased )
    for ( int v = 0; v < n; v++ )
      if ( store[v] * 2 == nOnes && !kitty::has_var( t, v ) )
      {
        alive[v] = 0;
        A.dead.push_back( v );
      }
  std::vector<std::vector<int>> C;
  for ( int v : order )
    if ( alive[v] ) C.push_back( { v } );
  bool modified;
  bool tDirty = false;  // t changed by an E-flip (profiling only)
  (void)tDirty;
  PROF_COUNT( g_symCalls++ );
  do
  {
    PROF_COUNT( g_symRounds++ );
    modified = false;
    for ( size_t i = 0; i < C.size(); i++ )
    {
      if ( C[i].empty() ) continue;
      const int a0 = C[i][0];
      const bool group0 = !fPhased && store[a0] * 2 == nOnes;
      std::vector<int> stype( C.size(), 0 );
      for ( size_t j = i + 1; j < C.size(); j++ )
      {
        if ( C[j].empty() || C[j].size() != C[i].size() || store[C[j][0]] != store[a0] ) continue;
        PROF_COUNT( g_symChecks++ );
        PROF_COUNT( g_symSingleClean += ( C[i].size() == 1 && !tDirty ) );
        if ( !g_ablSym && C[i].size() == 1 && ph[C[i][0]] && ph[C[j][0]] )
        {
          // singleton pair: swap-symmetric iff f01 == f10; swap + flip both iff f00 == f11
          const int u = C[i][0], v = C[j][0];
          int rv = cof_equal( t, u, 0, 1, v, 1, 0 ) * 2;
          if ( group0 ) rv += cof_equal( t, u, 0, 1, v, 0, 1 );
          if ( g_symCheck )
          {
            TT sw = t;
            kitty::swap_inplace( sw, u, v );
            int r2 = ( sw == t ) * 2;
            if ( group0 )
            {
              kitty::flip_inplace( sw, u );
              kitty::flip_inplace( sw, v );
              r2 += ( sw == t );
            }
            if ( r2 != rv ) abort();
          }
          stype[j] = rv;
          continue;
        }
        TT sw = t;
        for ( size_t k = 0; k < C[i].size(); k++ ) kitty::swap_inplace( sw, C[i][k], C[j][k] );
        int rv = ( sw == t ) * 2;
        if ( group0 )
        {
          for ( size_t k = 0; k < C[i].size(); k++ )
          {
            if ( ph[C[i][k]] ) kitty::flip_inplace( sw, C[i][k] );
            if ( ph[C[j][k]] ) kitty::flip_inplace( sw, C[j][k] );
          }
          rv += ( sw == t );
        }
        stype[j] = rv;
      }
      for ( size_t j = i + 1; j < C.size(); j++ )
      {
        if ( !stype[j] ) continue;
        if ( stype[j] == 1 )
        {
          PROF_COUNT( g_symFlip++ );
          PROF_COUNT( tDirty = true );
          for ( int v : C[j] )
            if ( ph[v] ) kitty::flip_inplace( t, v );
        }
        else if ( stype[j] == 3 )
          for ( int v : C[j] ) ph[v] = 0;
        C[i].insert( C[i].end(), C[j].begin(), C[j].end() );
        C[j].clear();
        modified = true;
      }
    }
  } while ( modified );
  PROF_MARK( P_SYM );
  A.g = t;
  for ( auto& c : C )
  {
    if ( c.empty() ) continue;
    size_t mk = 0;
    for ( int v : c )
      if ( ph[v] ) mk |= size_t( 1 ) << v;
    A.atoms.push_back( c );
    A.mask.push_back( mk );
  }
  return A;
}

// Candidate enumeration.  For every tied phase X (ac = raw coefficient of each atom at X), all
// coefficient-sorted arrangements of atoms; keeps the lexicographically smallest truth table.
// A function with many candidates in total (>= ENUM_PAR) inside an OpenMP region lists all
// (tied phase, atom order) pairs and splits them into tasks (taskloop); threads idle at the end of
// the enclosing loop over functions pick them up.  Candidates are spread over the tied phases
// (the heaviest 20-input sample function has 12,288 candidates, few per phase), so the split is
// over the whole list, not per phase.
constexpr long ENUM_PAR = 64;
constexpr long ENUM_CHUNK = 16;
static long g_parEnum = 0;  // functions enumerated in parallel

struct Tied
{
  const Atoms* A;
  size_t X;
  std::vector<int64_t> ac;
};

static TT phase_flip( const Atoms& A, size_t X )
{
  TT h0 = A.g;
  for ( int v = 0; v < A.g.num_vars(); v++ )
    if ( X >> v & 1 ) kitty::flip_inplace( h0, v );
  return h0;
}

static void make_ord( const Atoms& A, const std::vector<int>& o, std::vector<int>& ord )
{
  ord.clear();
  for ( int c : o ) ord.insert( ord.end(), A.atoms[c].begin(), A.atoms[c].end() );
  ord.insert( ord.end(), A.dead.begin(), A.dead.end() );
}

// first atom order (sorted by coefficient) and the runs of equal coefficients; returns #orders
static long first_order( const Tied& t, std::vector<int>& ao, std::vector<std::pair<int, int>>& runs )
{
  const int m = t.A->atoms.size();
  ao.resize( m );
  std::iota( ao.begin(), ao.end(), 0 );
  std::stable_sort( ao.begin(), ao.end(), [&]( int a, int b ) { return t.ac[a] < t.ac[b]; } );
  runs.clear();
  long count = 1;
  for ( int i = 0; i < m; )
  {
    int j = i + 1;
    while ( j < m && t.ac[ao[j]] == t.ac[ao[i]] ) j++;
    if ( j - i > 1 ) runs.push_back( { i, j } );
    for ( int d = 2; d <= j - i; d++ ) count = count > ( 1l << 40 ) ? count : count * d;
    i = j;
  }
  return count;
}

// odometer over runs; false after the last order
static bool next_order( std::vector<int>& o, const std::vector<std::pair<int, int>>& runs )
{
  for ( auto& r : runs )
    if ( std::next_permutation( o.begin() + r.first, o.begin() + r.second ) ) return true;
  return false;
}

static void keep_min( const TT& h, TT& best, bool& have )
{
  if ( !have || cmp_tt( h, best ) < 0 )
  {
    best = h;
    have = true;
  }
}

static long g_pruned = 0;  // tied phases skipped by prune_tied (all functions)

// Group signature of a tied phase's candidate set: per run of equal coefficients, (first position,
// atom size, #atoms). The candidates of the phase are then exactly the orbit of its first candidate
// under the group G that permutes equal-size blocks inside these position intervals. Returns false
// when a run mixes atom sizes (no such group; the phase is then never pruned).
static bool run_signature( const Tied& t, const std::vector<int>& ao, const std::vector<std::pair<int, int>>& runs,
                           std::vector<int>& sig )
{
  const auto& at = t.A->atoms;
  std::vector<int> start( ao.size() + 1, 0 );
  for ( size_t i = 0; i < ao.size(); i++ ) start[i + 1] = start[i] + (int)at[ao[i]].size();
  sig.clear();
  for ( auto& r : runs )
  {
    const size_t sz = at[ao[r.first]].size();
    for ( int k = r.first + 1; k < r.second; k++ )
      if ( at[ao[k]].size() != sz ) return false;
    sig.insert( sig.end(), { start[r.first], (int)sz, r.second - r.first } );
  }
  return true;
}

// Exact pruning of repeated tied phases (paper: Lemma "Exact pruning").  Two phases with the same
// group signature have candidate sets that are orbits of the same group G (equal signatures are
// common because tied phases share the sorted coefficient vector, but the argument needs only the
// signature); orbits are equal or disjoint, so if the first candidate of phase j occurs among the
// candidates of phase i, all of j's candidates do and j can be skipped without changing the minimum.  Orbits are
// enumerated one at a time (each candidate stored as hash + atom order, a hash hit is confirmed by
// rebuilding the truth table) while they remove other phases; the first orbit that removes none
// ends the pass, and the remaining phases go to the normal (possibly task-parallel) enumeration.
// Typical case: barrel-shifter cuts, where flipping a select input and swapping data inputs leaves
// the function unchanged (768 tied phases, all with the same 576 candidates).
static void prune_tied( const std::vector<Tied>& tied, std::vector<Tied>& rest, TT& best, bool& have, long& done )
{
  constexpr long ORBIT_CAP = 1l << 16;  // do not store larger orbits
  std::unordered_multimap<uint64_t, std::pair<size_t, std::vector<int>>> seen;
  std::vector<char> gone( tied.size(), 0 );
  std::vector<int> ao, aj, ord, sig, sj;
  std::vector<std::pair<int, int>> runs, rj;
  long pruned = 0;
  for ( size_t i = 0; i < tied.size(); i++ )
  {
    if ( gone[i] ) continue;
    if ( first_order( tied[i], ao, runs ) > ORBIT_CAP || !run_signature( tied[i], ao, runs, sig ) ) break;
    seen.clear();
    const TT h0 = phase_flip( *tied[i].A, tied[i].X );
    do
    {
      make_ord( *tied[i].A, ao, ord );
      TT h = arrange( h0, ord );
      if ( g_debug ) g_distinct.insert( hash_tt( h ) );
      seen.emplace( hash_tt( h ), std::make_pair( i, ao ) );
      keep_min( h, best, have );
      done++;
    } while ( next_order( ao, runs ) );
    gone[i] = 1;
    long here = 0;
    for ( size_t j = i + 1; j < tied.size(); j++ )
    {
      if ( gone[j] ) continue;
      first_order( tied[j], aj, rj );
      if ( !run_signature( tied[j], aj, rj, sj ) || sj != sig ) continue;
      make_ord( *tied[j].A, aj, ord );
      const TT g = arrange( phase_flip( *tied[j].A, tied[j].X ), ord );
      done++;
      auto range = seen.equal_range( hash_tt( g ) );
      for ( auto it = range.first; it != range.second; ++it )
      {
        const Tied& ts = tied[it->second.first];
        make_ord( *ts.A, it->second.second, ord );
        if ( arrange( phase_flip( *ts.A, ts.X ), ord ) == g )
        {
          gone[j] = 1;
          here++;
          break;
        }
      }
    }
    pruned += here;
    if ( here == 0 ) break;
  }
  rest.clear();
  for ( size_t j = 0; j < tied.size(); j++ )
    if ( !gone[j] ) rest.push_back( tied[j] );
  if ( pruned )
  {
#pragma omp atomic
    g_pruned += pruned;
  }
}

static TT enum_all( const std::vector<Tied>& tiedIn, Stats* st )
{
  TT bestTT;
  bool haveTT = false;
  long pre = 0;  // candidates built by prune_tied
  std::vector<Tied> rest;
  if ( !g_ablPrune && tiedIn.size() > 1 ) prune_tied( tiedIn, rest, bestTT, haveTT, pre );
  const std::vector<Tied>& tied = ( !g_ablPrune && tiedIn.size() > 1 ) ? rest : tiedIn;
  if ( st ) st->candidates += pre;
  if ( tied.empty() ) return bestTT;
  std::vector<int> ao, ord;
  std::vector<std::pair<int, int>> runs;
  long total = 0;
  for ( auto& t : tied ) total += first_order( t, ao, runs );
  bool par = false;
#ifdef _OPENMP
  par = !g_ablEnum && total >= ENUM_PAR && omp_in_parallel() && omp_get_num_threads() > 1 && !g_debug;
#endif
  if ( g_debug )  // structure of the ties: atoms, tied phases, runs of equal coefficients
  {
    const Atoms& A = *tied[0].A;
    fprintf( stderr, "atoms m=%zu dead=%zu:", A.atoms.size(), A.dead.size() );
    for ( auto& a : A.atoms )
    {
      fprintf( stderr, " (" );
      for ( size_t k = 0; k < a.size(); k++ ) fprintf( stderr, "%s%d", k ? "," : "", a[k] );
      fprintf( stderr, ")" );
    }
    fprintf( stderr, "\ntied phases=%zu total orders=%ld\n", tied.size(), total );
    for ( size_t i = 0; i < tied.size() && i < 4; i++ )
    {
      long c = first_order( tied[i], ao, runs );
      fprintf( stderr, "  X=%zx orders=%ld runs:", tied[i].X, c );
      for ( auto& r : runs )
      {
        fprintf( stderr, " {" );
        for ( int k = r.first; k < r.second; k++ ) fprintf( stderr, "%s%d", k > r.first ? "," : "", ao[k] );
        fprintf( stderr, "}" );
      }
      fprintf( stderr, "\n" );
    }
  }
  if ( !par )
  {
    for ( auto& t : tied )
    {
      TT h0 = phase_flip( *t.A, t.X );
      first_order( t, ao, runs );
      do
      {
        make_ord( *t.A, ao, ord );
        TT h = arrange( h0, ord );
        if ( g_debug ) g_distinct.insert( hash_tt( h ) );
        keep_min( h, bestTT, haveTT );
      } while ( next_order( ao, runs ) );
      if ( g_debug && &t == &tied[0] ) fprintf( stderr, "distinct after first tied phase: %zu\n", g_distinct.size() );
    }
    if ( st ) st->candidates += total;
    return bestTT;
  }
  std::vector<int> owner;                // tied phase of each candidate (nondecreasing)
  std::vector<std::vector<int>> orders;  // atom order of each candidate
  owner.reserve( total );
  orders.reserve( total );
  for ( size_t ti = 0; ti < tied.size(); ti++ )
  {
    first_order( tied[ti], ao, runs );
    do
    {
      owner.push_back( ti );
      orders.push_back( ao );
    } while ( next_order( ao, runs ) );
  }
  // At most 8 tasks per thread: libgomp runs a new task immediately in the creating thread once
  // more than 64 per thread are queued, which serialised the 768 tasks of the heaviest 20-input
  // function at <= 8 threads.
  const long nCand = orders.size();
  long nTask = 1;
#ifdef _OPENMP
  nTask = ( nCand + ENUM_CHUNK - 1 ) / ENUM_CHUNK;
  if ( !g_ablTaskCap ) nTask = std::min( nTask, 8l * omp_get_num_threads() );
#endif
  const long per = ( nCand + nTask - 1 ) / nTask;
#pragma omp atomic
  g_parEnum++;
#pragma omp taskloop grainsize( 1 ) shared( tied, owner, orders, bestTT, haveTT )
  for ( long c = 0; c < nTask; c++ )
  {
    std::vector<int> o2;
    TT h0, lb;
    bool have = false;
    int cur = -1;
    for ( long q = c * per; q < std::min( nCand, ( c + 1 ) * per ); q++ )
    {
      const Tied& t = tied[owner[q]];
      if ( owner[q] != cur )
      {
        cur = owner[q];
        h0 = phase_flip( *t.A, t.X );
      }
      make_ord( *t.A, orders[q], o2 );
      keep_min( arrange( h0, o2 ), lb, have );
    }
#pragma omp critical( enum_merge )
    keep_min( lb, bestTT, haveTT );
  }
  if ( st ) st->candidates += nCand;
  return bestTT;
}

template <typename W>
static void build_table( const TT& g, W* T )
{
  const int n = g.num_vars();
  const size_t N = size_t( 1 ) << n;
  if ( g_ablBfly )  // bit-by-bit load, then one pass over the whole table per level
  {
    for ( size_t i = 0; i < N; i++ ) T[i] = kitty::get_bit( g, i );
    for ( int v = 0; v < n; v++ )
    {
      const size_t s = size_t( 1 ) << v;
      for ( size_t i = 0; i < N; i += 2 * s )
        for ( size_t j = i; j < i + s; j++ )
        {
          W a = T[j], b = T[j + s];
          T[j] = a + 2 * b;
          T[j + s] = 2 * a + b;
        }
    }
    return;
  }
  const int LB = std::min( n, 12 );
  const size_t B = size_t( 1 ) << LB;
  const uint64_t* bits = g._bits.data();
  for ( size_t base = 0; base < N; base += B )
  {
    W* t = T + base;
    for ( size_t i = 0; i < B; i++ ) t[i] = ( bits[( base + i ) >> 6] >> ( ( base + i ) & 63 ) ) & 1;
    for ( int v = 0; v < LB; v++ )
    {
      const size_t s = size_t( 1 ) << v;
      for ( size_t i = 0; i < B; i += 2 * s )
        for ( size_t j = i; j < i + s; j++ )
        {
          W a = t[j], b = t[j + s];
          t[j] = a + 2 * b;
          t[j + s] = 2 * a + b;
        }
    }
  }
  for ( int v = LB; v < n; v++ )
  {
    const size_t s = size_t( 1 ) << v;
    for ( size_t i = 0; i < N; i += 2 * s )
      for ( size_t j = i; j < i + s; j++ )
      {
        W a = T[j], b = T[j + s];
        T[j] = a + 2 * b;
        T[j + s] = 2 * a + b;
      }
  }
}

static const double* log2fact_table()  // lf[d] = log2fact(d), same values as log2fact
{
  static const std::vector<double> lf = [] {
    std::vector<double> t( 65 );
    for ( int d = 0; d <= 64; d++ ) t[d] = log2fact( d );
    return t;
  }();
  return lf.data();
}

template <typename W>
static TT canonicalize_abc_t( const TT& f0, Stats* st )
{
  const int n = f0.num_vars();
  const size_t N = size_t( 1 ) << n;
  const double* lf = log2fact_table();
  PROF_START();
  const uint64_t ones = kitty::count_ones( f0 );
  std::vector<Atoms> pols;
  if ( ones * 2 <= N ) pols.push_back( find_atoms( f0 ) );
  if ( ones * 2 >= N ) pols.push_back( find_atoms( ~f0 ) );
  PROF_MARK( P_SYM );  // atom bookkeeping after the last symmetry mark

  static thread_local std::vector<W> Tkeep[2];  // reused across functions (no per-function allocation)
  // NPN_ABL_ALLOC: the original per-function construction, kept verbatim (a zeroed temporary copied
  // into each polarity's table)
  std::vector<std::vector<W>> Tfresh;
  if ( g_ablAlloc ) Tfresh = std::vector<std::vector<W>>( pols.size(), std::vector<W>( N ) );
  std::vector<W>* Ts = g_ablAlloc ? Tfresh.data() : Tkeep;
  if ( !g_ablAlloc )
    for ( size_t pi = 0; pi < pols.size(); pi++ )
      if ( Ts[pi].size() < N ) Ts[pi].resize( N );
  PROF_MARK( P_ALLOC );
  Key best;
  bool haveBest = false;
  std::vector<std::pair<int, size_t>> tied;
  for ( int pi = 0; pi < (int)pols.size(); pi++ )
  {
    const Atoms& A = pols[pi];
    const W* T = Ts[pi].data();
    build_table( A.g, Ts[pi].data() );
    PROF_MARK( P_BFLY );  // includes loading the truth table (fused into the blocked levels)
    const int m = A.atoms.size();
    Key k;
    k.coefs.resize( m );
    size_t X = 0;
    for ( size_t i = 0;; i++ )
    {
      const int64_t T0 = T[X];
      for ( int c = 0; c < m; c++ ) k.coefs[c] = ( 2 * (int64_t)T[X ^ ( size_t( 1 ) << A.atoms[c][0] )] - T0 ) / 3;
      std::sort( k.coefs.begin(), k.coefs.end() );
      double cost = 0;
      int d = 1;
      for ( int c = 1; c <= m; c++ )
        if ( c < m && k.coefs[c] == k.coefs[c - 1] ) d++;
        else
        {
          cost += g_ablLf ? log2fact( d ) : lf[d];
          d = 1;
        }
      k.cost = (int64_t)std::llround( cost * 1000 );
      k.scc = T0;
      if ( st ) st->phaseReps++;
      if ( !haveBest || k < best )
      {
        best = k;
        haveBest = true;
        tied.clear();
      }
      if ( k == best ) tied.push_back( { pi, X } );
      if ( m == 0 || i + 1 == ( size_t( 1 ) << m ) ) break;
      X ^= A.mask[__builtin_ctzll( i + 1 )];  // gray code over atom flips
    }
    PROF_MARK( P_PHASE );
  }
  if ( st ) st->tiedPhases += tied.size();

  std::vector<Tied> tl;
  for ( auto& tp : tied )
  {
    const Atoms& A = pols[tp.first];
    const W* T = Ts[tp.first].data();
    const size_t X = tp.second;
    const int m = A.atoms.size();
    Tied t{ &A, X, std::vector<int64_t>( m ) };
    for ( int c = 0; c < m; c++ ) t.ac[c] = ( 2 * (int64_t)T[X ^ ( size_t( 1 ) << A.atoms[c][0] )] - (int64_t)T[X] ) / 3;
    tl.push_back( std::move( t ) );
  }
  TT bestTT = enum_all( tl, st );
  PROF_MARK( P_ENUM );
  return bestTT;
}

// int64 tables for n > 20: SCC can reach 3^n.  NPN_TABLE64=1 forces them (ablation).
static const bool g_table64 = getenv( "NPN_TABLE64" ) != nullptr;
static TT canonicalize_abc( const TT& f0, Stats* st = nullptr )
{
  if ( f0.num_vars() <= 20 && !g_table64 ) return canonicalize_abc_t<uint32_t>( f0, st );
  return canonicalize_abc_t<int64_t>( f0, st );
}

static double now();

#ifdef NPN_GPU
// Same canonical forms as canonicalize_abc, batched: per batch of functions, find_atoms on the CPU
// (OpenMP), butterfly and phase-key search on the GPU (npn_gpu.cu), then on the CPU (OpenMP) the
// full key comparison of the GPU's minimal-(cost, SCC) flips across polarities and the candidate
// enumeration.
#ifdef NPN_NVTX  // NVTX ranges on the main thread for nsys timelines (build with GPU_DEFS=-DNPN_NVTX)
#include <nvtx3/nvToolsExt.h>
struct NvtxRange
{
  explicit NvtxRange( const char* s ) { nvtxRangePushA( s ); }
  ~NvtxRange() { nvtxRangePop(); }
};
#else
struct NvtxRange
{
  explicit NvtxRange( const char* ) {}
};
#endif
static long g_gpuFallback = 0;  // functions redone on the CPU because the tie buffer overflowed
static double g_hostSec[2];     // find_atoms, finish (key comparison + enumeration)

// maxJobs from gpu_init; a batch holds maxJobs / 2 functions (two polarities each at most).
// Pipeline over batches b (slot b % 2): prep(b+1) runs while the GPU works on b, finish(b) while it
// works on b+1:   prep 0, submit 0 | prep 1, wait 0, submit 1, finish 0 | prep 2, wait 1, ...
static void run_gpu( const std::vector<TT>& fs, size_t maxJobs, std::vector<uint64_t>& hashes, std::vector<long>& cands,
                     Stats& tot )
{
  const int n = fs[0].num_vars();
  const size_t N = size_t( 1 ) << n, F = fs.size();
  size_t B = maxJobs / 2;
  if ( const char* e = getenv( "NPN_GPU_BATCH" ) )  // ablation: functions per batch
    B = std::max<size_t>( 1, std::min<size_t>( B, atol( e ) ) );
  const bool overlap = !( getenv( "NPN_GPU_OVERLAP" ) && std::string( getenv( "NPN_GPU_OVERLAP" ) ) == "0" );
  const size_t nBatch = ( F + B - 1 ) / B;
  const int chunk = n >= 18 ? 1 : 16;  // batches of 128-512 large functions: hand out one at a time
  struct Batch
  {
    size_t a = 0, nb = 0;
    std::vector<std::vector<Atoms>> pols;
    std::vector<GpuJob> jobs;
    std::vector<size_t> jobFirst;
    std::vector<uint64_t> minPack;
    std::vector<GpuTie> ties;
  };
  Batch bt[GPU_SLOTS];

  auto prep = [&]( size_t b ) {
    NvtxRange nv( "host: find_atoms + pack" );
    double t0 = now();
    Batch& X = bt[b % GPU_SLOTS];
    X.a = b * B;
    X.nb = std::min( F, X.a + B ) - X.a;
    X.pols.resize( X.nb );
#pragma omp parallel for schedule( dynamic, chunk )
    for ( size_t k = 0; k < X.nb; k++ )
    {
      const TT& f = fs[X.a + k];
      const uint64_t ones = kitty::count_ones( f );
      X.pols[k].clear();
      if ( ones * 2 <= N ) X.pols[k].push_back( find_atoms( f ) );
      if ( ones * 2 >= N ) X.pols[k].push_back( find_atoms( ~f ) );
    }
    X.jobs.clear();
    X.jobFirst.resize( X.nb + 1 );
    for ( size_t k = 0; k < X.nb; k++ )
    {
      X.jobFirst[k] = X.jobs.size();
      for ( const Atoms& A : X.pols[k] )
      {
        GpuJob J;
        J.words = A.g._bits.data();
        J.m = A.atoms.size();
        for ( int c = 0; c < J.m; c++ )
        {
          J.atom0[c] = A.atoms[c][0];
          J.mask[c] = A.mask[c];
        }
        X.jobs.push_back( J );
      }
    }
    X.jobFirst[X.nb] = X.jobs.size();
    g_hostSec[0] += now() - t0;
  };

  auto finish = [&]( size_t b, bool ok ) {
    NvtxRange nv( "host: finish (ties + enumeration)" );
    double t0 = now();
    Batch& X = bt[b % GPU_SLOTS];
    const size_t J = X.jobs.size();
    std::vector<uint32_t> tieStart( J + 1, 0 ), tieIdx( X.ties.size() );
    for ( auto& t : X.ties ) tieStart[t.job + 1]++;
    for ( size_t j = 0; j < J; j++ ) tieStart[j + 1] += tieStart[j];
    {
      std::vector<uint32_t> fill( tieStart.begin(), tieStart.end() - 1 );
      for ( size_t t = 0; t < X.ties.size(); t++ ) tieIdx[fill[X.ties[t].job]++] = t;
    }
    if ( !ok ) g_gpuFallback += X.nb;
#pragma omp parallel
    {
      Stats st;
#pragma omp for schedule( dynamic, chunk )
      for ( size_t k = 0; k < X.nb; k++ )
      {
        const long c0 = st.candidates;
        TT bestTT;
        if ( !ok )
          bestTT = canonicalize_abc( fs[X.a + k], &st );
        else
        {
          struct Ent
          {
            int pi;
            const GpuTie* t;
            Key k;
          };
          std::vector<Ent> ents;
          for ( int pi = 0; pi < (int)X.pols[k].size(); pi++ )
          {
            const size_t j = X.jobFirst[k] + pi;
            const int m = X.jobs[j].m;
            st.phaseReps += long( 1 ) << m;
            for ( uint32_t q = tieStart[j]; q < tieStart[j + 1]; q++ )
            {
              const GpuTie& t = X.ties[tieIdx[q]];
              Ent e{ pi, &t, Key() };
              e.k.cost = int64_t( X.minPack[j] >> 32 );
              e.k.scc = int64_t( X.minPack[j] & 0xffffffffu );
              e.k.coefs.assign( t.coefs, t.coefs + m );
              std::sort( e.k.coefs.begin(), e.k.coefs.end() );
              ents.push_back( std::move( e ) );
            }
          }
          const Key* best = nullptr;
          for ( auto& e : ents )
            if ( !best || e.k < *best ) best = &e.k;
          std::vector<Tied> tl;
          for ( auto& e : ents )
            if ( e.k == *best )
            {
              const int m = X.pols[k][e.pi].atoms.size();
              tl.push_back( Tied{ &X.pols[k][e.pi], e.t->X, std::vector<int64_t>( e.t->coefs, e.t->coefs + m ) } );
            }
          st.tiedPhases += tl.size();
          bestTT = enum_all( tl, &st );
        }
        cands[X.a + k] = st.candidates - c0;
        hashes[X.a + k] = hash_tt( bestTT );
      }
#pragma omp critical
      {
        tot.phaseReps += st.phaseReps;
        tot.tiedPhases += st.tiedPhases;
        tot.candidates += st.candidates;
      }
    }
    g_hostSec[1] += now() - t0;
  };

  if ( nBatch == 0 ) return;
  if ( !overlap )  // ablation NPN_GPU_OVERLAP=0: each batch runs host, GPU, host in turn
  {
    for ( size_t b = 0; b < nBatch; b++ )
    {
      prep( b );
      gpu_submit( b % GPU_SLOTS, bt[b % GPU_SLOTS].jobs );
      const bool ok = gpu_wait( b % GPU_SLOTS, bt[b % GPU_SLOTS].minPack, bt[b % GPU_SLOTS].ties );
      finish( b, ok );
    }
    return;
  }
  prep( 0 );
  gpu_submit( 0, bt[0].jobs );
  for ( size_t b = 0; b < nBatch; b++ )
  {
    const int s = b % GPU_SLOTS;
    if ( b + 1 < nBatch ) prep( b + 1 );  // overlaps GPU(b)
    bool ok;
    {
      NvtxRange nv( "host: wait for GPU" );
      ok = gpu_wait( s, bt[s].minPack, bt[s].ties );
    }
    if ( b + 1 < nBatch ) gpu_submit( ( b + 1 ) % GPU_SLOTS, bt[( b + 1 ) % GPU_SLOTS].jobs );
    finish( b, ok );  // overlaps GPU(b+1)
  }
}
#endif

static bool g_ne_mode = getenv( "NPN_MODE" ) && std::string( getenv( "NPN_MODE" ) ) == "ne";
static TT canonicalize( const TT& f, Stats* st = nullptr )
{
  return g_ne_mode ? canonicalize_ne( f, st ) : canonicalize_abc( f, st );
}

// Lazy Man's semi-canonical form (Yang et al. 2012, Fig. 2)
static TT semi_canonical( TT tt )
{
  const int n = tt.num_vars();
  const uint64_t N = uint64_t( 1 ) << n;
  uint64_t ones = kitty::count_ones( tt );
  if ( ones * 2 > N )
  {
    tt = ~tt;
    ones = N - ones;
  }
  std::vector<uint64_t> neg( n );
  for ( int v = 0; v < n; v++ )
  {
    uint64_t c1 = kitty::count_ones( kitty::cofactor1( tt, v ) ) / 2;
    uint64_t c0 = ones - c1;
    if ( c0 > c1 )
    {
      kitty::flip_inplace( tt, v );
      std::swap( c0, c1 );
    }
    neg[v] = c0;
  }
  std::vector<int> ord( n );
  std::iota( ord.begin(), ord.end(), 0 );
  std::stable_sort( ord.begin(), ord.end(), [&]( int a, int b ) { return neg[a] < neg[b]; } );
  return arrange( tt, ord );
}

static std::vector<TT> read_funcs( const std::string& path, long maxF )
{
  std::vector<TT> fs;
  if ( path.size() > 4 && path.substr( path.size() - 4 ) == ".bin" )
  {
    FILE* f = fopen( path.c_str(), "rb" );
    int32_t hdr[2];
    if ( fread( hdr, sizeof( hdr ), 1, f ) != 1 ) exit( 1 );
    for ( int i = 0; i < hdr[1] && ( maxF < 0 || i < maxF ); i++ )
    {
      TT t( hdr[0] );
      if ( fread( t._bits.data(), 8, t._bits.size(), f ) != t._bits.size() ) exit( 1 );
      fs.push_back( t );
    }
    fclose( f );
  }
  else
  {
    std::ifstream in( path );
    std::string line;
    while ( std::getline( in, line ) && ( maxF < 0 || (long)fs.size() < maxF ) )
    {
      if ( line.empty() ) continue;
      int n = 0;
      while ( ( size_t( 1 ) << n ) < line.size() * 4 ) n++;
      TT t( n );
      kitty::create_from_hex_string( t, line );
      fs.push_back( t );
    }
  }
  return fs;
}

static double now()
{
  return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count();
}

int main( int argc, char** argv )
{
  if ( argc < 2 )
  {
    fprintf( stderr, "usage: npn_canon [--test|--semi] FILE [max] [reps]\n" );
    return 2;
  }
  std::string mode = argv[1][0] == '-' ? argv[1] : "";
  int a = mode.empty() ? 1 : 2;
  std::string path = argv[a];
  long maxF = argc > a + 1 ? atol( argv[a + 1] ) : -1;
  auto fs = read_funcs( path, maxF );
  if ( fs.empty() ) return 1;
  if ( const char* smp = getenv( "NPN_SAMPLE" ) )  // "count,seed": random subset (weak scaling), not timed
  {
    size_t cnt = 0;
    unsigned long long seed = 0;
    if ( sscanf( smp, "%zu,%llu", &cnt, &seed ) != 2 || cnt > fs.size() )
    {
      fprintf( stderr, "NPN_SAMPLE=%s: need count,seed with count <= %zu\n", smp, fs.size() );
      return 2;
    }
    std::mt19937_64 rng( seed );
    for ( size_t i = 0; i < cnt; i++ ) std::swap( fs[i], fs[i + rng() % ( fs.size() - i )] );  // partial Fisher-Yates
    fs.resize( cnt );
  }
  const int n = fs[0].num_vars();

  if ( mode == "--debug" )
  {
    g_debug = true;
    Stats st;
    canonicalize( fs.back(), &st );
    fprintf( stderr, "candidates %ld distinct truth tables %zu\n", st.candidates, g_distinct.size() );
    return 0;
  }
  if ( mode == "--test" )
  {
    int reps = argc > a + 2 ? atoi( argv[a + 2] ) : 3;
    std::mt19937_64 rng( 2026 );
    long bad = 0;
    for ( size_t i = 0; i < fs.size(); i++ )
    {
      TT c = canonicalize( fs[i] );
      for ( int r = 0; r < reps; r++ )
      {
        TT g = fs[i];
        if ( rng() & 1 ) g = ~g;
        for ( int v = 0; v < n; v++ )
          if ( rng() & 1 ) kitty::flip_inplace( g, v );
        for ( int v = n - 1; v > 0; v-- )
        {
          int u = rng() % ( v + 1 );
          if ( u != v ) kitty::swap_inplace( g, u, v );
        }
        if ( !( canonicalize( g ) == c ) )
        {
          bad++;
          fprintf( stderr, "MISMATCH function %zu rep %d\n", i, r );
          break;
        }
      }
    }
    printf( "n=%d functions=%zu reps=%d mismatches=%ld\n", n, fs.size(), reps, bad );
    return bad != 0;
  }
  if ( mode == "--semi" )
  {
    double t0 = now();
    std::unordered_set<uint64_t> cl;
    for ( auto& f : fs ) cl.insert( hash_tt( semi_canonical( f ) ) );
    double t = now() - t0;
    printf( "semi n=%d functions=%zu classes=%zu total=%.3fs avg=%.1fus\n", n, fs.size(), cl.size(), t, t / fs.size() * 1e6 );
    return 0;
  }
  // parallel over functions (OpenMP, dynamic scheduling); per-function results kept in arrays
  const size_t F = fs.size();
  std::vector<uint64_t> hashes( F );
  std::vector<double> times( F );
  std::vector<long> cands( F );
  Stats tot_st;
  const char* sched = getenv( "NPN_SCHED" );  // "static" for the static-schedule ablation
  const bool fStatic = sched && std::string( sched ) == "static";
  const int schedChunk = getenv( "NPN_CHUNK" ) ? std::max( 1, atoi( getenv( "NPN_CHUNK" ) ) ) : 1;  // chunk-size ablation
#ifdef NPN_PROF
  FILE* g_profOut = getenv( "NPN_PROF_OUT" ) ? fopen( getenv( "NPN_PROF_OUT" ), "w" ) : nullptr;
  if ( g_profOut ) fprintf( g_profOut, "# idx cand total cofactor symmetry alloc load butterfly phase enum (seconds)\n" );
#endif
  bool useGpu = false;
#ifdef NPN_GPU
  useGpu = !g_ne_mode && n <= GPU_MAX_VARS;
  size_t maxJobs = 0;
  double initSec = now();
  if ( useGpu ) maxJobs = gpu_init( n, log2fact_table() );  // device buffers; not part of wall
  initSec = now() - initSec;
#endif
  double w0 = now();
#ifdef NPN_GPU
  if ( useGpu ) run_gpu( fs, maxJobs, hashes, cands, tot_st );
#endif
  if ( !useGpu )
#pragma omp parallel
  {
    Stats st;
    auto body = [&]( size_t i ) {
      long c0 = st.candidates;
#ifdef NPN_PROF
      double p0[P_NUM];
      std::copy( g_prof, g_prof + P_NUM, p0 );
#endif
      double t0 = now();
      TT c = canonicalize( fs[i], &st );
      times[i] = now() - t0;
#ifdef NPN_PROF
      if ( g_profOut )
      {
        fprintf( g_profOut, "%zu %ld %.9f", i, st.candidates - c0, times[i] );
        for ( int k = 0; k < P_NUM; k++ ) fprintf( g_profOut, " %.9f", g_prof[k] - p0[k] );
        fprintf( g_profOut, "\n" );
      }
#endif
      cands[i] = st.candidates - c0;
      hashes[i] = hash_tt( c );
    };
    if ( fStatic )
    {
#pragma omp for schedule( static )
      for ( size_t i = 0; i < F; i++ ) body( i );
    }
    else
    {
#pragma omp for schedule( dynamic, schedChunk )
      for ( size_t i = 0; i < F; i++ ) body( i );
    }
#pragma omp critical
    {
      tot_st.phaseReps += st.phaseReps;
      tot_st.tiedPhases += st.tiedPhases;
      tot_st.candidates += st.candidates;
    }
  }
  double wall = now() - w0;
  std::unordered_set<uint64_t> cl( hashes.begin(), hashes.end() );
  double tot = 0, mx = 0;
  long maxCand = 0;
  for ( size_t i = 0; i < F; i++ )
  {
    tot += times[i];
    mx = std::max( mx, times[i] );
    maxCand = std::max( maxCand, cands[i] );
    if ( getenv( "NPN_DUMP" ) ) fprintf( stderr, "%zu %ld %.6f\n", i, cands[i], times[i] );
  }
  if ( const char* ho = getenv( "NPN_HASH_OUT" ) )  // canonical-form hash per function, for cross-checks
  {
    FILE* f = fopen( ho, "w" );
    for ( size_t i = 0; i < F; i++ ) fprintf( f, "%016llx\n", (unsigned long long)hashes[i] );
    fclose( f );
  }
  int threads = 1;
#ifdef _OPENMP
  threads = omp_get_max_threads();
#endif
  printf( "exact n=%d functions=%zu classes=%zu threads=%d sched=%s wall=%.3fs cpu_sum=%.3fs avg=%.1fus max=%.1fms phaseReps/f=%.1f tied/f=%.2f cand/f=%.2f maxCand=%ld parEnum=%ld abl=%s pruned=%ld\n",
          n, F, cl.size(), threads, fStatic ? "static" : "dynamic", wall, tot, tot / F * 1e6, mx * 1e3,
          (double)tot_st.phaseReps / F, (double)tot_st.tiedPhases / F, (double)tot_st.candidates / F, maxCand, g_parEnum, abl_flags().c_str(), g_pruned );
#ifdef NPN_GPU
  if ( useGpu )
    printf( "gpu pipelined: overlap=%s batch=%s init=%.3fs (excluded) max batch=%zu functions; host: find_atoms=%.3fs pack=%.3fs finish=%.3fs blocked=%.3fs; gpu: upload=%.3fs butterfly=%.3fs keys+min=%.3fs ties=%.3fs; fallback=%ld (per-function times not measured)\n",
            getenv( "NPN_GPU_OVERLAP" ) ? getenv( "NPN_GPU_OVERLAP" ) : "1",
            getenv( "NPN_GPU_BATCH" ) ? getenv( "NPN_GPU_BATCH" ) : "max", initSec, maxJobs / 2, g_hostSec[0], g_gpuSec[0], g_hostSec[1], g_gpuSec[5], g_gpuSec[1], g_gpuSec[2],
            g_gpuSec[3], g_gpuSec[4], g_gpuFallback );
#endif
#ifdef NPN_PROF
  if ( g_profOut ) fclose( g_profOut );
  double ps = 0;
  for ( int k = 0; k < P_NUM; k++ ) ps += g_prof[k];
  printf( "symmetry: calls=%ld rounds/call=%.2f checks/call=%.1f singleton-clean=%.1f%% eflips/call=%.3f\n", g_symCalls,
          (double)g_symRounds / g_symCalls, (double)g_symChecks / g_symCalls, 100.0 * g_symSingleClean / g_symChecks,
          (double)g_symFlip / g_symCalls );
  printf( "profile (sum of stages %.3fs = %.1f%% of cpu_sum):", ps, 100 * ps / tot );
  for ( int k = 0; k < P_NUM; k++ ) printf( " %s=%.1f%%", g_profName[k], 100 * g_prof[k] / ps );
  printf( "\n" );
#endif
  return 0;
}
