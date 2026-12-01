#ifndef PDP_NSGA2_H
#define PDP_NSGA2_H
#include "pdp_search.h"
#include "pdp_tabu_main.h"
#include <array>
#include <vector>

// Bi-objective: f1 = C_max, f2 = total drone flight minutes (both minimized).
using Objectives = std::array<double, 2>;

struct ParetoPoint {
    VRPSolution routes;
    SolutionEncoding encoding;
    Objectives f{};
};

bool dominates(const Objectives& a, const Objectives& b);
// Fast non-dominated sort (Deb et al. 2002); fronts[0] is the Pareto front.
std::vector<std::vector<int>> nondominatedSort(const std::vector<Objectives>& f);
// Crowding distance of each member of `front`, aligned with `front`.
std::vector<double> crowdingDistance(const std::vector<Objectives>& f, const std::vector<int>& front);
double droneFlightMinutes(const PDPSolution& solution, const PDPData& data);

struct NSGA2Config {
    int population = 40;
    double crossover_rate = 0.9;
    double mutation_rate = 0.3;
    double local_search_share = 0.5;          // fraction of wall time given to Tabu refinement
    double local_search_call_fraction = 0.05; // one Tabu call = this fraction of the total budget...
    double local_search_min_seconds = 3.0;    // ...but at least this many seconds
    double init_lsp_seconds = 0.5;            // CP-SAT cap while screening the initial population
    int phenotypes_per_routing = 4; // drone-pruned variants decoded per evaluated routing
    // Ablation: drop f2 (set it to 0) so selection ranks by C_max alone. The loop
    // becomes an elitist (mu+lambda) single-objective GA with the same operators,
    // Tabu share and budget; each routing keeps only its best-C_max phenotype.
    bool single_objective = false;
    bool verbose = true;
};

// Memetic NSGA-II over truck routings. Each routing is decoded into several
// loading phenotypes (CP-SAT min-C_max loading, progressively drone-pruned
// variants, all-depot loading) so one genotype can contribute trade-off points.
std::vector<ParetoPoint> nsga2Search(const PDPData& data, const std::vector<SolutionEncoding>& initial,
                                     SearchContext& context, TSConfig tabu, NSGA2Config config, int seed);
#endif
