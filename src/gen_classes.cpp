// How much NPN reuse is there among K-input cut functions?  For every cut (with multiplicity)
// of the given circuits (same cuts as gen_tt / gen_big) this records
//   exact:  64-bit hash of the truth table                      -> unique functions
//   lower:  NPN-invariant hash: multiset of (popcount(u), |W(u)|) over the Walsh spectrum W
//           (input negation flips signs, permutation keeps popcount, output negation flips all
//           signs), so different values => different NPN classes; #distinct <= #NPN classes
//   upper:  hash of the semi-canonical form of Lazy Man's Logic Synthesis (Yang et al. 2012,
//           Fig. 2): each function maps to an NPN-equivalent representative, but equivalent
//           functions may map to different ones; #distinct >= #NPN classes
// Output: summary on stdout; per unique function "count lower upper" on OUT.tsv.
// Usage: gen_classes K OUT.tsv circuit1.aig [circuit2.aig ...]
#include "cut.hpp"

#include <kitty/kitty.hpp>
#include <mockturtle/algorithms/simulation.hpp>
#include <mockturtle/views/topo_view.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <unordered_map>

static inline uint64_t mix( uint64_t x )
{
  x += 0x9e3779b97f4a7c15ULL;
  x = ( x ^ ( x >> 30 ) ) * 0xbf58476d1ce4e5b9ULL;
  x = ( x ^ ( x >> 27 ) ) * 0x94d049bb133111ebULL;
  return x ^ ( x >> 31 );
}

static uint64_t hash_tt( kitty::dynamic_truth_table const& tt )
{
  uint64_t h = 0x12345678ULL;
  for ( auto it = tt.cbegin(); it != tt.cend(); ++it ) h = mix( h ^ *it );
  return h;
}

// multiset hash of (popcount(u), |W(u)|), W = Walsh spectrum of (-1)^f
static uint64_t walsh_invariant( kitty::dynamic_truth_table const& tt, std::vector<int32_t>& W )
{
  const int n = tt.num_vars();
  const size_t N = size_t( 1 ) << n;
  W.resize( N );
  for ( size_t i = 0; i < N; i++ ) W[i] = kitty::get_bit( tt, i ) ? -1 : 1;
  for ( int v = 0; v < n; v++ )
  {
    const size_t s = size_t( 1 ) << v;
    for ( size_t i = 0; i < N; i += 2 * s )
      for ( size_t j = i; j < i + s; j++ )
      {
        int32_t a = W[j], b = W[j + s];
        W[j] = a + b;
        W[j + s] = a - b;
      }
  }
  uint64_t h = 0;
  for ( size_t u = 0; u < N; u++ )
    h += mix( ( uint64_t( __builtin_popcountll( u ) ) << 32 ) | uint32_t( std::abs( W[u] ) ) );
  return h;
}

// Lazy Man's semi-canonical form (Fig. 2)
static uint64_t semi_canonical( kitty::dynamic_truth_table tt )
{
  const int n = tt.num_vars();
  const uint64_t N = uint64_t( 1 ) << n;
  if ( kitty::count_ones( tt ) * 2 > N ) tt = ~tt;
  std::vector<uint64_t> neg( n );
  for ( int v = 0; v < n; v++ )
  {
    uint64_t ones = kitty::count_ones( tt );
    uint64_t c0 = kitty::count_ones( kitty::cofactor0( tt, v ) ) / 2;  // cofactor0 duplicates the half
    if ( c0 > ones - c0 )
    {
      kitty::flip_inplace( tt, v );
      c0 = ones - c0;
    }
    neg[v] = c0;
  }
  std::vector<int> ord( n );
  std::iota( ord.begin(), ord.end(), 0 );
  std::stable_sort( ord.begin(), ord.end(), [&]( int a, int b ) { return neg[a] < neg[b]; } );
  std::vector<int> cur( n ), where( n );  // cur[pos] = original var at pos
  std::iota( cur.begin(), cur.end(), 0 );
  std::iota( where.begin(), where.end(), 0 );
  for ( int p = 0; p < n; p++ )
  {
    int q = where[ord[p]];
    if ( q == p ) continue;
    kitty::swap_inplace( tt, p, q );
    std::swap( cur[p], cur[q] );
    where[cur[p]] = p;
    where[cur[q]] = q;
  }
  return hash_tt( tt );
}

struct Info
{
  uint64_t count, lower, upper;
};

// number of classes needed to cover `frac` of all cuts, given counts per class
static size_t classes_for_coverage( std::unordered_map<uint64_t, uint64_t> const& m, uint64_t total, double frac )
{
  std::vector<uint64_t> c;
  for ( auto& kv : m ) c.push_back( kv.second );
  std::sort( c.rbegin(), c.rend() );
  uint64_t acc = 0;
  for ( size_t i = 0; i < c.size(); i++ )
  {
    acc += c[i];
    if ( acc >= frac * total ) return i + 1;
  }
  return c.size();
}

int main( int argc, char** argv )
{
  if ( argc < 4 )
  {
    std::cerr << "usage: gen_classes K OUT.tsv circuit.aig...\n";
    return 2;
  }
  const int k = std::stoi( argv[1] );
  std::unordered_map<uint64_t, Info> funcs;
  std::vector<int32_t> W;
  uint64_t cuts = 0;
  auto t0 = std::chrono::steady_clock::now();
  for ( int i = 3; i < argc; i++ )
  {
    auto aig = load_aig( argv[i] );
    uint64_t here = 0;
    aig.foreach_gate( [&]( auto const& pivot ) {
      if ( aig.fanout_size( pivot ) == 0u ) return;
      auto sub = make_subproblem( aig, pivot, k );
      if ( sub.num_pis() == 0u ) return;
      here++;
      mockturtle::topo_view topo{ sub };
      mockturtle::default_simulator<kitty::dynamic_truth_table> sim( sub.num_pis() );
      auto tt = mockturtle::simulate<kitty::dynamic_truth_table>( topo, sim )[0];
      uint64_t h = hash_tt( tt );
      auto it = funcs.find( h );
      if ( it != funcs.end() )
      {
        it->second.count++;
        return;
      }
      funcs.emplace( h, Info{ 1, walsh_invariant( tt, W ), semi_canonical( tt ) } );
    } );
    cuts += here;
    double s = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    std::cerr << argv[i] << ": " << here << " cuts, " << funcs.size() << " unique so far, " << s << " s\n";
  }
  std::unordered_map<uint64_t, uint64_t> byExact, byLower, byUpper;
  FILE* f = fopen( argv[2], "w" );
  for ( auto& kv : funcs )
  {
    byExact[kv.first] += kv.second.count;
    byLower[kv.second.lower] += kv.second.count;
    byUpper[kv.second.upper] += kv.second.count;
    fprintf( f, "%llu %016llx %016llx\n", (unsigned long long)kv.second.count, (unsigned long long)kv.second.lower,
             (unsigned long long)kv.second.upper );
  }
  fclose( f );
  printf( "K=%d cuts=%llu unique=%zu npn_lower=%zu npn_upper=%zu\n", k, (unsigned long long)cuts, funcs.size(),
          byLower.size(), byUpper.size() );
  for ( double fr : { 0.5, 0.75, 0.9 } )
    printf( "K=%d cover%.0f%%: exact=%zu lower=%zu upper=%zu\n", k, fr * 100, classes_for_coverage( byExact, cuts, fr ),
            classes_for_coverage( byLower, cuts, fr ), classes_for_coverage( byUpper, cuts, fr ) );
  return 0;
}
