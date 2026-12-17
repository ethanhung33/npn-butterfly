// Re-implementation (on truth tables) of the search of Abdollahi & Pedram, "Symmetry Detection
// and Boolean Matching Utilizing a Signature-Based Canonical Form of Boolean Functions",
// IEEE TCAD 27(6) 2008, Section III-B (compute_Cf, recursive_resolve).  Purpose: count how many
// candidate transformations (recursion leaves) and signature evaluations the algorithm needs on
// our EPFL functions; the paper evaluates signatures on BDDs (cost ~ BDD size), so
// time ~ signature evaluations x BDD size.
//   1. output phase: larger |f| (both if balanced)
//   2. input phase: |f_x| vs |f_x'|; equal -> undecided
//   3. symmetry classes: decided variables NE-symmetric (after phase assignment); undecided
//      variables symmetric only if symmetric independent of phase (NE and E)
//   4. classes ordered by first signature (non-increasing), grouped by equal first signature
//   5. recursive_resolve: walk groups in order; a resolved group (one class, decided phase) is
//      used to assign phases (|f_{c l}| vs |f_{c l'}|), order and split every later unresolved
//      group by second signatures; at the first unresolved group branch on every class (and both
//      phases if undecided) as the new singleton group, and recurse
// Leaves are candidate CP transformations; here the canonical form is the maximum truth table
// over the leaves (the paper compares signature vectors instead; any total order gives a valid
// canonical form as long as the leaf set is NPN-invariant, which the class-count check tests).
// Usage: abdollahi FILE(.txt hex | .bin) [max] [leafCap]
// Output per function: n leaves sigEvals capped seconds ; summary: classes
#include <kitty/kitty.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

using TT = kitty::dynamic_truth_table;
static const uint64_t Masks[6] = { 0xAAAAAAAAAAAAAAAAULL, 0xCCCCCCCCCCCCCCCCULL, 0xF0F0F0F0F0F0F0F0ULL,
                                   0xFF00FF00FF00FF00ULL, 0xFFFF0000FFFF0000ULL, 0xFFFFFFFF00000000ULL };

static long g_sig = 0;

// ones of t with literal constraints (var, value) applied (cofactor count)
static uint64_t cof_count( const TT& t, const std::vector<std::pair<int, int>>& lits )
{
  g_sig++;
  const int n = t.num_vars();
  uint64_t lowMask = n >= 6 ? ~0ULL : ( ( 1ULL << ( 1 << n ) ) - 1 );
  std::vector<std::pair<int, int>> hi;
  for ( auto [v, b] : lits )
    if ( v < 6 )
      lowMask &= b ? Masks[v] : ~Masks[v];
    else
      hi.push_back( { v - 6, b } );
  uint64_t c = 0;
  const auto& w = t._bits;
  for ( size_t i = 0; i < w.size(); i++ )
  {
    bool ok = true;
    for ( auto [v, b] : hi )
      if ( ( ( i >> v ) & 1 ) != (size_t)b )
      {
        ok = false;
        break;
      }
    if ( ok ) c += __builtin_popcountll( w[i] & lowMask );
  }
  return c;
}

struct Cls
{
  std::vector<int> vars;  // members (all positive literals after phase assignment)
  int phase;              // +1, -1 (flip whole class), 0 undecided
};

struct Search
{
  TT g;  // function after output phase and decided input phases
  std::vector<Cls> cls;
  long leaves = 0, cap;
  bool capped = false;
  TT best;
  bool haveBest = false;
  int n;

  // literal value for "class c in phase p is 1": representative var, value (p>0 ? 1 : 0)
  std::pair<int, int> lit( int c, int p ) const { return { cls[c].vars[0], p > 0 ? 1 : 0 }; }

  void leaf( const std::vector<std::vector<int>>& groups, const std::vector<int>& ph )
  {
    leaves++;
    if ( leaves > cap )
    {
      capped = true;
      return;
    }
    // transformation: flip negative classes, order classes as in groups (first = most significant)
    TT h = g;
    std::vector<int> ord;
    for ( auto& G : groups )
      for ( int c : G )
      {
        if ( ph[c] < 0 )
        {
          // undecided classes are multiform (f depends on x xor y ...): toggling every member
          // may leave f unchanged, so the class phase toggles one member (as ABC's symPhase)
          if ( cls[c].phase == 0 && cls[c].vars.size() > 1 )
            kitty::flip_inplace( h, cls[c].vars[0] );
          else
            for ( int v : cls[c].vars ) kitty::flip_inplace( h, v );
        }
        for ( int v : cls[c].vars ) ord.push_back( v );
      }
    // ord[0] gets the top position (n-1)
    std::vector<int> target( n );
    for ( int p = 0; p < n; p++ ) target[n - 1 - p] = ord[p];
    std::vector<int> cur( n ), where( n );
    std::iota( cur.begin(), cur.end(), 0 );
    std::iota( where.begin(), where.end(), 0 );
    for ( int p = 0; p < n; p++ )
    {
      int q = where[target[p]];
      if ( q == p ) continue;
      kitty::swap_inplace( h, p, q );
      std::swap( cur[p], cur[q] );
      where[cur[p]] = p;
      where[cur[q]] = q;
    }
    if ( !haveBest || best < h )
    {
      best = h;
      haveBest = true;
    }
  }

  void resolve( std::vector<std::vector<int>> groups, std::vector<int> ph )
  {
    if ( capped ) return;
    size_t i = 0;
    while ( i < groups.size() )
    {
      bool resolved = groups[i].size() == 1 && ph[groups[i][0]] != 0;
      if ( resolved )
      {
        int c = groups[i][0];
        auto lc = lit( c, ph[c] );
        std::vector<std::vector<int>> out( groups.begin(), groups.begin() + i + 1 );
        for ( size_t j = i + 1; j < groups.size(); j++ )
        {
          auto& G = groups[j];
          bool unres = G.size() > 1 || ph[G[0]] == 0;
          if ( !unres )
          {
            out.push_back( G );
            continue;
          }
          std::vector<std::pair<uint64_t, int>> val;
          for ( int l : G )
          {
            if ( ph[l] == 0 )
            {
              uint64_t a = cof_count( g, { lc, lit( l, +1 ) } ), b = cof_count( g, { lc, lit( l, -1 ) } );
              if ( a > b ) ph[l] = +1;
              else if ( a < b ) ph[l] = -1;
              val.push_back( { std::max( a, b ), l } );
            }
            else
              val.push_back( { cof_count( g, { lc, lit( l, ph[l] ) } ), l } );
          }
          std::stable_sort( val.begin(), val.end(), []( auto& x, auto& y ) { return x.first > y.first; } );
          for ( size_t a = 0; a < val.size(); )
          {
            size_t b = a + 1;
            while ( b < val.size() && val[b].first == val[a].first ) b++;
            std::vector<int> NG;
            for ( size_t k = a; k < b; k++ ) NG.push_back( val[k].second );
            out.push_back( NG );
            a = b;
          }
        }
        groups.swap( out );
        i++;
      }
      else
      {
        auto G = groups[i];
        for ( size_t k = 0; k < G.size(); k++ )
        {
          int c = G[k];
          std::vector<int> phases = ph[c] == 0 ? std::vector<int>{ +1, -1 } : std::vector<int>{ ph[c] };
          for ( int p : phases )
          {
            auto g2 = groups;
            auto ph2 = ph;
            ph2[c] = p;
            std::vector<int> rest;
            for ( size_t q = 0; q < G.size(); q++ )
              if ( q != k ) rest.push_back( G[q] );
            g2[i] = { c };
            if ( !rest.empty() ) g2.insert( g2.begin() + i + 1, rest );
            resolve( g2, ph2 );
            if ( capped ) return;
          }
        }
        return;
      }
    }
    leaf( groups, ph );
  }
};

static void run_phase( const TT& f, long cap, Search& S )
{
  const int n = f.num_vars();
  const uint64_t ones = kitty::count_ones( f );
  TT g = f;
  std::vector<int> dec( n );
  for ( int v = 0; v < n; v++ )
  {
    uint64_t p = cof_count( g, { { v, 1 } } ), q = ones - p;
    if ( p > q ) dec[v] = +1;
    else if ( p < q )
    {
      dec[v] = +1;  // after flipping, positive
      kitty::flip_inplace( g, v );
    }
    else dec[v] = 0;
  }
  std::vector<uint64_t> s1( n );
  for ( int v = 0; v < n; v++ ) s1[v] = cof_count( g, { { v, 1 } } );
  // symmetry classes
  std::vector<int> cl( n, -1 );
  std::vector<Cls> C;
  for ( int i = 0; i < n; i++ )
  {
    if ( cl[i] >= 0 ) continue;
    cl[i] = C.size();
    C.push_back( { { i }, dec[i] } );
    for ( int j = i + 1; j < n; j++ )
    {
      if ( cl[j] >= 0 || s1[j] != s1[i] || dec[j] != dec[i] ) continue;
      TT s = g;
      kitty::swap_inplace( s, i, j );
      bool ne = ( s == g ), sym;
      if ( dec[i] != 0 )
        sym = ne;
      else
      {
        kitty::flip_inplace( s, i );
        kitty::flip_inplace( s, j );
        sym = ne && ( s == g );
      }
      if ( sym )
      {
        cl[j] = cl[i];
        C[cl[i]].vars.push_back( j );
      }
    }
  }
  std::vector<int> order( C.size() );
  std::iota( order.begin(), order.end(), 0 );
  std::stable_sort( order.begin(), order.end(), [&]( int a, int b ) { return s1[C[a].vars[0]] > s1[C[b].vars[0]]; } );
  std::vector<std::vector<int>> groups;
  for ( size_t a = 0; a < order.size(); )
  {
    size_t b = a + 1;
    while ( b < order.size() && s1[C[order[b]].vars[0]] == s1[C[order[a]].vars[0]] ) b++;
    groups.push_back( std::vector<int>( order.begin() + a, order.begin() + b ) );
    a = b;
  }
  S.g = g;
  S.cls = C;
  S.n = n;
  S.cap = cap;
  std::vector<int> ph( C.size() );
  for ( size_t c = 0; c < C.size(); c++ ) ph[c] = C[c].phase;
  S.resolve( groups, ph );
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

int main( int argc, char** argv )
{
  if ( argc < 2 )
  {
    fprintf( stderr, "usage: abdollahi FILE [max] [leafCap]\n" );
    return 2;
  }
  bool test = std::string( argv[1] ) == "--test";
  int a0 = test ? 2 : 1;
  std::string path = argv[a0];
  long maxF = argc > a0 + 1 ? atol( argv[a0 + 1] ) : -1;
  long cap = argc > a0 + 2 ? atol( argv[a0 + 2] ) : 1000000;
  std::vector<TT> fs;
  if ( path.size() > 4 && path.substr( path.size() - 4 ) == ".bin" )
  {
    FILE* f = fopen( path.c_str(), "rb" );
    int32_t hdr[2];
    if ( fread( hdr, sizeof( hdr ), 1, f ) != 1 ) return 1;
    for ( int i = 0; i < hdr[1] && ( maxF < 0 || i < maxF ); i++ )
    {
      TT t( hdr[0] );
      if ( fread( t._bits.data(), 8, t._bits.size(), f ) != t._bits.size() ) return 1;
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
  auto canon = [&]( const TT& f, long& leaves, bool& capped ) {
    const uint64_t N = uint64_t( 1 ) << f.num_vars(), ones = kitty::count_ones( f );
    leaves = 0;
    capped = false;
    TT best;
    bool have = false;
    std::vector<TT> pols;
    if ( ones * 2 >= N ) pols.push_back( f );   // canonical form has |F| >= |F'|
    if ( ones * 2 <= N ) pols.push_back( ~f );
    for ( auto& p : pols )
    {
      Search S;
      run_phase( p, cap - leaves, S );
      leaves += S.leaves;
      capped |= S.capped;
      if ( S.haveBest && ( !have || best < S.best ) )
      {
        best = S.best;
        have = true;
      }
    }
    return best;
  };
  if ( test )
  {
    std::mt19937_64 rng( 1 );
    long bad = 0;
    for ( auto& f : fs )
    {
      long l;
      bool c;
      TT a = canon( f, l, c );
      if ( c ) continue;
      int n = f.num_vars();
      TT g = f;
      if ( rng() & 1 ) g = ~g;
      for ( int v = 0; v < n; v++ )
        if ( rng() & 1 ) kitty::flip_inplace( g, v );
      for ( int v = n - 1; v > 0; v-- )
      {
        int u = rng() % ( v + 1 );
        if ( u != v ) kitty::swap_inplace( g, u, v );
      }
      TT b = canon( g, l, c );
      if ( !c && !( a == b ) )
      {
        if ( bad < 5 ) printf( "MISMATCH f=%s g=%s canon_f=%s canon_g=%s\n", kitty::to_hex( f ).c_str(), kitty::to_hex( g ).c_str(), kitty::to_hex( a ).c_str(), kitty::to_hex( b ).c_str() );
        bad++;
      }
    }
    printf( "functions=%zu mismatches=%ld\n", fs.size(), bad );
    return 0;
  }
  std::unordered_set<uint64_t> classes;
  long cappedCount = 0;
  printf( "# n leaves sigEvals capped seconds\n" );
  for ( auto& f : fs )
  {
    auto t0 = std::chrono::steady_clock::now();
    g_sig = 0;
    long leaves;
    bool capped;
    TT best = canon( f, leaves, capped );
    double sec = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    cappedCount += capped;
    if ( !capped ) classes.insert( hash_tt( best ) );
    printf( "%d %ld %ld %d %.6f\n", f.num_vars(), leaves, g_sig, (int)capped, sec );
    fflush( stdout );
  }
  fprintf( stderr, "functions=%zu classes(uncapped)=%zu capped=%ld\n", fs.size(), classes.size(), cappedCount );
  return 0;
}
