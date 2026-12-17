// Estimate how many candidates ABC's cost-aware exact NPN (kappa_t, i.e. NPN_FORCE_CA=1) would
// enumerate, for functions of any size (ABC itself stops at 16 inputs).  Mirrors the steps of
// Abc_TtCanonicizeCA in src/opt/dau/dauCanon.c, simplified:
//   1. output polarity: complement if more than half ones
//   2. input phase normalisation by cofactor counts, groups = equal cofactor counts
//   3. first-order symmetry inside each group (NE always, E only in the unphased group 0);
//      ABC also merges higher-order symmetric groups (fHigh), which this skips, so the estimate
//      can only be larger than ABC's when ABC finds extra symmetry
//   4. kappa_t: all symmetric classes get free phase (Abc_TgResetGroup); for every one of the
//      2^m phase assignments X compute (perm cost, SCC(X), sorted per-class SCC coefficients) via
//      the butterfly table T, keep the lexicographic minimum and count ties
//   5. candidates = ties * prod(d!) over runs of equal coefficients
// Input: hex file (one truth table per line, as for ABC testnpn) or binary from gen_big.
// Output per function: nVars nClasses nTies permProd candidates log2cand seconds
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

typedef uint64_t word;
static const word Masks[6] = { 0xAAAAAAAAAAAAAAAAULL, 0xCCCCCCCCCCCCCCCCULL, 0xF0F0F0F0F0F0F0F0ULL,
                               0xFF00FF00FF00FF00ULL, 0xFFFF0000FFFF0000ULL, 0xFFFFFFFF00000000ULL };

static int bit( const std::vector<word>& t, long i ) { return ( t[i >> 6] >> ( i & 63 ) ) & 1; }

static void flip( std::vector<word>& t, int n, int v )
{
  if ( v < 6 )
  {
    int s = 1 << v;
    for ( auto& w : t ) w = ( ( w & Masks[v] ) >> s ) | ( ( w & ~Masks[v] ) << s );
  }
  else
  {
    long step = 1L << ( v - 6 );
    for ( long i = 0; i < (long)t.size(); i += 2 * step )
      for ( long j = 0; j < step; j++ ) std::swap( t[i + j], t[i + step + j] );
  }
}

// generic (slow but simple) swap of variables i and j: bitwise over minterms
static std::vector<word> swapped( const std::vector<word>& t, int n, int a, int b )
{
  std::vector<word> r( t.size(), 0 );
  long N = 1L << n;
  for ( long m = 0; m < N; m++ )
  {
    if ( !bit( t, m ) ) continue;
    long ba = ( m >> a ) & 1, bb = ( m >> b ) & 1;
    long m2 = m & ~( ( 1L << a ) | ( 1L << b ) );
    m2 |= ( bb << a ) | ( ba << b );
    r[m2 >> 6] |= 1ULL << ( m2 & 63 );
  }
  return r;
}

static long ones_in_neg_cof( const std::vector<word>& t, int n, int v )
{
  long c = 0, N = 1L << n;
  if ( v < 6 )
  {
    for ( auto w : t ) c += __builtin_popcountll( w & ~Masks[v] );
  }
  else
  {
    long step = 1L << ( v - 6 );
    for ( long i = 0; i < (long)t.size(); i += 2 * step )
      for ( long j = 0; j < step; j++ ) c += __builtin_popcountll( t[i + j] );
  }
  (void)N;
  return c;
}

static bool has_var( const std::vector<word>& t, int n, int v )
{
  std::vector<word> u = t;
  flip( u, n, v );
  return u != t;
}

static double log2fact( int d )
{
  double s = 0;
  for ( int i = 2; i <= d; i++ ) s += std::log2( (double)i );
  return s;
}

struct Result
{
  int n, m;
  long ties;
  double permProd, cand;
  double sec;
  int outBal;
};

static Result analyse( std::vector<word> t, int n )
{
  auto t0 = std::chrono::steady_clock::now();
  Result R{};
  R.n = n;
  long N = 1L << n, nOnes = 0;
  for ( auto w : t ) nOnes += __builtin_popcountll( w );
  if ( nOnes > N / 2 )
  {
    for ( auto& w : t ) w = ~w;
    nOnes = N - nOnes;
  }
  R.outBal = ( nOnes * 2 == N );
  // phase normalisation + groups by cofactor count
  std::vector<long> store( n );
  for ( int v = 0; v < n; v++ )
  {
    long c = ones_in_neg_cof( t, n, v );
    if ( c < nOnes - c )
    {
      flip( t, n, v );
      c = nOnes - c;
    }
    store[v] = c;
  }
  std::vector<int> order( n );
  std::iota( order.begin(), order.end(), 0 );
  std::stable_sort( order.begin(), order.end(), [&]( int a, int b ) { return store[a] < store[b]; } );
  bool fPhased = store[order[0]] * 2 != nOnes;
  // symmetric classes, following Abc_TgGroupSymmetry with fHigh = 1: classes are ordered member
  // chains; two classes of equal size in the same group are compared by swapping members pairwise
  std::vector<char> alive( n, 1 ), ph( n, 1 );  // ph = ABC symPhase != 0 (member flips with its class)
  if ( !fPhased )
    for ( int v = 0; v < n; v++ )
      if ( store[v] * 2 == nOnes && !has_var( t, n, v ) ) alive[v] = 0;
  std::vector<std::vector<int>> C;  // in group order
  for ( int v : order )
    if ( alive[v] ) C.push_back( { v } );
  bool modified;
  do
  {
    modified = false;
    for ( size_t i = 0; i < C.size(); i++ )
    {
      if ( C[i].empty() ) continue;
      int a0 = C[i][0];
      bool group0 = !fPhased && store[a0] * 2 == nOnes;
      std::vector<int> stype( C.size(), 0 );
      for ( size_t j = i + 1; j < C.size(); j++ )
      {
        if ( C[j].empty() || C[j].size() != C[i].size() || store[C[j][0]] != store[a0] ) continue;
        auto sw = t;
        for ( size_t k = 0; k < C[i].size(); k++ ) sw = swapped( sw, n, C[i][k], C[j][k] );
        int rv = ( sw == t ) * 2;
        if ( group0 )
        {
          for ( size_t k = 0; k < C[i].size(); k++ )
          {
            if ( ph[C[i][k]] ) flip( sw, n, C[i][k] );
            if ( ph[C[j][k]] ) flip( sw, n, C[j][k] );
          }
          rv += ( sw == t );
        }
        stype[j] = rv;
      }
      for ( size_t j = i + 1; j < C.size(); j++ )
      {
        if ( !stype[j] ) continue;
        if ( stype[j] == 1 )  // E-symmetry: flip j's class in the function (Abc_TgFlipSymGroupByVar)
        {
          for ( int v : C[j] )
            if ( ph[v] ) flip( t, n, v );
        }
        else if ( stype[j] == 3 )  // multiform: Abc_TgClearSymGroupPhase
          for ( int v : C[j] ) ph[v] = 0;
        C[i].insert( C[i].end(), C[j].begin(), C[j].end() );
        C[j].clear();
        modified = true;
      }
    }
  } while ( modified );
  std::vector<int> rep;            // one representative per class
  std::vector<long> mask;          // minterm XOR mask of flipping the whole class
  for ( auto& c : C )
  {
    if ( c.empty() ) continue;
    rep.push_back( c[0] );
    long mk = 0;
    for ( int v : c )
      if ( ph[v] ) mk |= 1L << v;
    mask.push_back( mk );
  }
  int m = rep.size();
  R.m = m;
  // butterfly
  std::vector<int64_t> T( N );
  for ( long i = 0; i < N; i++ ) T[i] = bit( t, i );
  for ( int v = 0; v < n; v++ )
    for ( long i = 0; i < N; i++ )
      if ( !( i & ( 1L << v ) ) )
      {
        int64_t a = T[i], b = T[i | ( 1L << v )];
        T[i] = a + 2 * b;
        T[i | ( 1L << v )] = 2 * a + b;
      }
  std::vector<int64_t> key( m + 2 ), best( m + 2 );
  std::vector<int> bestRuns;
  auto make_key = [&]( long X, std::vector<int64_t>& k ) {
    for ( int c = 0; c < m; c++ ) k[2 + c] = ( 2 * T[X ^ ( 1L << rep[c] )] - T[X] ) / 3;
    std::sort( k.begin() + 2, k.end() );
    int64_t cost = 0;
    int d = 1;
    for ( int c = 1; c <= m; c++ )
      if ( c < m && k[2 + c] == k[2 + c - 1] ) d++;
      else
      {
        cost += (int64_t)( 100 * log2fact( d ) );
        d = 1;
      }
    k[0] = cost;
    k[1] = T[X];
  };
  long X = 0;
  make_key( X, best );
  long ties = 1;
  for ( long i = 0; i + 1 < ( 1L << m ); i++ )
  {
    int j = __builtin_ctzl( i + 1 );  // gray code flip
    X ^= mask[j];
    make_key( X, key );
    if ( key < best )
    {
      best = key;
      ties = 1;
    }
    else if ( key == best )
      ties++;
  }
  double prod = 1;
  {
    int d = 1;
    for ( int c = 1; c <= m; c++ )
      if ( c < m && best[2 + c] == best[2 + c - 1] ) d++;
      else
      {
        prod *= std::tgamma( d + 1.0 );
        d = 1;
      }
  }
  R.ties = ties;
  R.permProd = prod;
  R.cand = ties * prod * ( R.outBal ? 2 : 1 );  // ABC canonicises both polarities of balanced functions
  R.sec = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
  return R;
}

static std::vector<word> parse_hex( const std::string& s, int& n )
{
  long nChars = s.size();
  n = 0;
  while ( ( 1L << n ) < nChars * 4 ) n++;
  std::vector<word> t( n >= 6 ? ( 1L << ( n - 6 ) ) : 1, 0 );
  for ( long k = 0; k < nChars; k++ )
  {
    char ch = s[nChars - 1 - k];
    int d = isdigit( ch ) ? ch - '0' : ( tolower( ch ) - 'a' + 10 );
    t[( k * 4 ) >> 6] |= (word)d << ( ( k * 4 ) & 63 );
  }
  return t;
}

int main( int argc, char** argv )
{
  if ( argc < 2 )
  {
    fprintf( stderr, "usage: npn_ties FILE(.txt hex | .bin) [max]\n" );
    return 2;
  }
  std::string path = argv[1];
  long maxF = argc > 2 ? atol( argv[2] ) : -1;
  printf( "# n m ties permProd cand log2cand outBal sec\n" );
  auto emit = [&]( const Result& R ) {
    printf( "%d %d %ld %.0f %.0f %.2f %d %.4f\n", R.n, R.m, R.ties, R.permProd, R.cand, std::log2( R.cand ), R.outBal, R.sec );
  };
  long cnt = 0;
  if ( path.size() > 4 && path.substr( path.size() - 4 ) == ".bin" )
  {
    FILE* f = fopen( path.c_str(), "rb" );
    int32_t hdr[2];
    if ( fread( hdr, sizeof( hdr ), 1, f ) != 1 ) return 1;
    int n = hdr[0];
    std::vector<word> t( 1L << ( n - 6 ) );
    for ( int i = 0; i < hdr[1] && ( maxF < 0 || cnt < maxF ); i++, cnt++ )
    {
      if ( fread( t.data(), 8, t.size(), f ) != t.size() ) return 1;
      emit( analyse( t, n ) );
      fflush( stdout );
    }
  }
  else
  {
    std::ifstream in( path );
    std::string line;
    while ( std::getline( in, line ) && ( maxF < 0 || cnt < maxF ) )
    {
      if ( line.empty() ) continue;
      int n;
      auto t = parse_hex( line, n );
      emit( analyse( t, n ) );
      cnt++;
    }
  }
  return 0;
}
