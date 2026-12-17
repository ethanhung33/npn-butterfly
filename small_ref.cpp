// small_ref.cpp: reference classes for small input counts, for checking npn_canon below 6 inputs.
// Usage: small_ref N COUNT SEED TT_OUT REF_OUT
//   COUNT = 0: all 2^(2^N) functions (N <= 4); otherwise COUNT random functions (seed SEED).
//   TT_OUT:  one hex truth table per line (npn_canon input format).
//   REF_OUT: kitty::exact_npn_canonization (exhaustive over all 2^(N+1) N! transformations) per line.
// Build: g++ -O3 -std=c++17 -I<mockturtle>/lib/kitty small_ref.cpp -o small_ref
#include <kitty/kitty.hpp>

#include <cstdio>
#include <random>
#include <string>

int main( int argc, char** argv )
{
  if ( argc != 6 ) { std::fprintf( stderr, "usage: small_ref N COUNT SEED TT_OUT REF_OUT\n" ); return 2; }
  const int n = std::stoi( argv[1] );
  const uint64_t count = std::stoull( argv[2] );
  std::mt19937_64 rng( std::stoull( argv[3] ) );
  FILE* ft = std::fopen( argv[4], "w" );
  FILE* fr = std::fopen( argv[5], "w" );
  const uint64_t all = count ? count : ( uint64_t( 1 ) << ( 1u << n ) );
  const uint64_t mask = ( n == 6 ) ? ~0ULL : ( ( 1ULL << ( 1u << n ) ) - 1 );
  kitty::dynamic_truth_table tt( n );
  for ( uint64_t i = 0; i < all; i++ )
  {
    const uint64_t bits = count ? ( rng() & mask ) : i;
    kitty::create_from_words( tt, &bits, &bits + 1 );
    const auto canon = std::get<0>( kitty::exact_npn_canonization( tt ) );
    std::fprintf( ft, "%s\n", kitty::to_hex( tt ).c_str() );
    std::fprintf( fr, "%s\n", kitty::to_hex( canon ).c_str() );
  }
  std::fclose( ft );
  std::fclose( fr );
  return 0;
}
