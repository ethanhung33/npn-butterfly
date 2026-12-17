// Like gen_tt.cpp, but for K > 16: hex files would be huge (K=20: 256 KB per function), so this
// deduplicates by a 64-bit hash, keeps a reservoir sample of unique functions, and writes them in
// binary: int32 K, int32 count, then count * 2^(K-6) uint64 words.
// Usage: gen_big K SAMPLE OUT.bin circuit1.aig [circuit2.aig ...]
// GEN_BIG_COUNTS=FILE: when SAMPLE >= #unique (no sampling), also write, per function in OUT.bin
// order, the number of cuts with that function (for exact NPN coverage; see npn_coverage.py).
#include "cut.hpp"

#include <mockturtle/algorithms/simulation.hpp>
#include <mockturtle/views/topo_view.hpp>

#include <chrono>
#include <cstdio>
#include <iostream>
#include <random>
#include <unordered_map>
#include <unordered_set>

static uint64_t hash_words( std::vector<uint64_t> const& w )
{
  uint64_t h = 1469598103934665603ULL;
  for ( auto x : w )
  {
    h ^= x + 0x9e3779b97f4a7c15ULL + ( h << 6 ) + ( h >> 2 );
    h *= 1099511628211ULL;
  }
  return h;
}

int main( int argc, char** argv )
{
  if ( argc < 5 )
  {
    std::cerr << "usage: gen_big K SAMPLE OUT.bin circuit.aig...\n";
    return 2;
  }
  const int k = std::stoi( argv[1] );
  const size_t cap = std::stoul( argv[2] );
  std::unordered_map<uint64_t, size_t> seen;  // hash -> index in sample (valid while no eviction)
  std::vector<uint64_t> counts;
  std::vector<std::vector<uint64_t>> sample;
  std::mt19937_64 rng( 12345 );
  uint64_t cuts = 0, uniq = 0;
  auto t0 = std::chrono::steady_clock::now();
  for ( int i = 4; i < argc; i++ )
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
      std::vector<uint64_t> w( tt.cbegin(), tt.cend() );
      auto [it, fresh] = seen.emplace( hash_words( w ), sample.size() );
      if ( !fresh )
      {
        if ( it->second < counts.size() ) counts[it->second]++;
        return;
      }
      uniq++;
      if ( sample.size() < cap )
        sample.push_back( std::move( w ) ), counts.push_back( 1 );
      else
      {
        uint64_t r = rng() % uniq;
        if ( r < cap ) sample[r] = std::move( w );
      }
    } );
    cuts += here;
    double s = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    std::cerr << argv[i] << ": " << here << " cuts, " << uniq << " unique so far, " << s << " s\n";
  }
  FILE* f = fopen( argv[3], "wb" );
  int32_t hdr[2] = { k, (int32_t)sample.size() };
  fwrite( hdr, sizeof( hdr ), 1, f );
  for ( auto const& w : sample ) fwrite( w.data(), 8, w.size(), f );
  fclose( f );
  if ( const char* cf = getenv( "GEN_BIG_COUNTS" ) )
  {
    if ( sample.size() != uniq )
      std::cerr << "GEN_BIG_COUNTS ignored: sampling was active\n";
    else
    {
      FILE* c = fopen( cf, "w" );
      for ( auto n : counts ) fprintf( c, "%llu\n", (unsigned long long)n );
      fclose( c );
    }
  }
  std::cout << "K=" << k << " cuts=" << cuts << " unique=" << uniq << " sampled=" << sample.size() << "\n";
  return 0;
}
