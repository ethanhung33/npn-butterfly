// ROBDD node count of each function, computed directly from the truth table (no BDD package):
// with variable order x_{n-1} (top) ... x_0, a node labelled x_{k-1} exists for every distinct
// subtable of size 2^k whose two halves differ.  Subtables are identified bottom-up by hashes
// (exact bits up to 64 entries, 64-bit mixing above; collisions are negligible).
// BDD size depends on the variable order: we report the natural order and the minimum over
// the natural, reversed and R random orders (an upper bound on the optimum; real packages use
// sifting and may do better).  Purpose: would a BDD-based canonicaliser (Abdollahi & Pedram,
// TCAD 2008, cost ~ BDD size) be fast on our EPFL cut functions?
// Usage: bdd_size FILE(.bin from gen_big | .txt hex) [max] [R]
// Output per function: n natural_size min_size
#include <kitty/kitty.hpp>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

using TT = kitty::dynamic_truth_table;

static inline uint64_t mix( uint64_t a, uint64_t b )
{
  uint64_t x = a * 0x9e3779b97f4a7c15ULL ^ ( b + 0x632be59bd9b4e019ULL + ( a << 6 ) + ( a >> 2 ) );
  x = ( x ^ ( x >> 30 ) ) * 0xbf58476d1ce4e5b9ULL;
  x = ( x ^ ( x >> 27 ) ) * 0x94d049bb133111ebULL;
  return x ^ ( x >> 31 );
}

static long bdd_nodes( const TT& t )
{
  const int n = t.num_vars();
  long nodes = 0;
  // level k = 1..min(n,6): subtables of 2^k bits inside words, exact ids
  std::vector<uint64_t> cur;  // ids of subtables of size 2^k, in order
  const auto& w = t._bits;
  for ( int k = 1; k <= std::min( n, 6 ); k++ )
  {
    const int sz = 1 << k, half = sz / 2;
    const uint64_t mk = sz == 64 ? ~0ULL : ( ( 1ULL << sz ) - 1 ), mh = ( 1ULL << half ) - 1;
    std::unordered_set<uint64_t> seen;
    for ( uint64_t word : w )
      for ( int off = 0; off < 64 && off < ( 1 << n ); off += sz )
      {
        uint64_t s = ( word >> off ) & mk;
        if ( ( s & mh ) != ( s >> half ) ) seen.insert( s );  // depends on x_{k-1}
      }
    nodes += seen.size();
  }
  if ( n <= 6 ) return nodes + 2;
  // level 7..n: ids built from child ids
  cur.assign( w.begin(), w.end() );  // ids of 64-bit subtables (exact)
  for ( int k = 7; k <= n; k++ )
  {
    std::vector<uint64_t> nxt( cur.size() / 2 );
    std::unordered_set<uint64_t> seen;
    for ( size_t i = 0; i < nxt.size(); i++ )
    {
      uint64_t lo = cur[2 * i], hi = cur[2 * i + 1];
      // a subtable that does not depend on x_{k-1} keeps its child's id (same function)
      nxt[i] = lo == hi ? lo : mix( lo, hi );
      if ( lo != hi ) seen.insert( nxt[i] );
    }
    nodes += seen.size();
    cur.swap( nxt );
  }
  return nodes + 2;
}

static TT permute( TT t, const std::vector<int>& ord )  // position p gets variable ord[p]
{
  int n = t.num_vars();
  std::vector<int> cur( n ), where( n );
  std::iota( cur.begin(), cur.end(), 0 );
  std::iota( where.begin(), where.end(), 0 );
  for ( int p = 0; p < n; p++ )
  {
    int q = where[ord[p]];
    if ( q == p ) continue;
    kitty::swap_inplace( t, p, q );
    std::swap( cur[p], cur[q] );
    where[cur[p]] = p;
    where[cur[q]] = q;
  }
  return t;
}

int main( int argc, char** argv )
{
  if ( argc < 2 )
  {
    fprintf( stderr, "usage: bdd_size FILE [max] [R]\n" );
    return 2;
  }
  std::string path = argv[1];
  long maxF = argc > 2 ? atol( argv[2] ) : -1;
  int R = argc > 3 ? atoi( argv[3] ) : 10;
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
  std::mt19937 rng( 7 );
  printf( "# n natural min_over_%d_orders\n", R + 2 );
  for ( auto& t : fs )
  {
    const int n = t.num_vars();
    long nat = bdd_nodes( t ), best = nat;
    std::vector<int> ord( n );
    std::iota( ord.begin(), ord.end(), 0 );
    std::reverse( ord.begin(), ord.end() );
    best = std::min( best, bdd_nodes( permute( t, ord ) ) );
    for ( int r = 0; r < R; r++ )
    {
      std::shuffle( ord.begin(), ord.end(), rng );
      best = std::min( best, bdd_nodes( permute( t, ord ) ) );
    }
    printf( "%d %ld %ld\n", n, nat, best );
  }
  return 0;
}
