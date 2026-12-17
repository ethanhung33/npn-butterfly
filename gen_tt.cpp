// Generate the GNN-NPN (ICCAD'26) benchmark functions without the Python/PyTorch stack:
// reconvergence-driven cuts with exactly K leaves from each EPFL circuit (same code path as
// GNN-NPN's wrapper/cut.hpp), simulated to truth tables, deduplicated across circuits.
// Output: one hex truth table per line (ABC `testnpn` input format).
// Usage: gen_tt K OUT.txt circuit1.aig [circuit2.aig ...]
#include "cut.hpp" // GNN-NPN wrapper: make_subproblem(), load_aig(), simulate_aig()

#include <cstdio>
#include <fstream>
#include <iostream>
#include <unordered_set>

int main( int argc, char** argv )
{
  if ( argc < 4 )
  {
    std::cerr << "usage: gen_tt K OUT.txt circuit.aig...\n";
    return 2;
  }
  const int k = std::stoi( argv[1] );
  std::unordered_set<std::string> seen;
  std::ofstream out( argv[2] );
  uint64_t cuts = 0;
  for ( int i = 3; i < argc; i++ )
  {
    auto aig = load_aig( argv[i] );
    uint64_t here = 0;
    aig.foreach_gate( [&]( auto const& pivot ) {
      if ( aig.fanout_size( pivot ) == 0u ) return;
      auto sub = make_subproblem( aig, pivot, k );
      if ( sub.num_pis() == 0u ) return;
      here++;
      auto tt = simulate_aig( sub );
      if ( seen.insert( tt ).second ) out << tt << '\n';
    } );
    cuts += here;
    std::cerr << argv[i] << ": " << here << " cuts, " << seen.size() << " unique so far\n";
  }
  std::cout << "K=" << k << " cuts=" << cuts << " unique=" << seen.size() << "\n";
  return 0;
}
