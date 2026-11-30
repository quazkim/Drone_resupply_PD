/**
 * @file main.cpp
 * @brief Entry point for TS-ALNS-LSP solver (3-layer architecture).
 *
 * Layer 0: GA init population → best SolutionEncoding → extractVRPSolution
 * Layer 1: Tabu Search on VRPSolution (routing only), ALNS escape
 * Layer 2: CP-SAT LSP evaluates each candidate routing (loading)
 *
 * Usage: ./pdp_solver <instance_file> [options]
 *   --depot 0|1|2   depot mode (1=border default for bundled instances)
 *   --iter N        optional TS iteration cap (default INT_MAX; time limit binds)
 *   --lsp T         CP-SAT time limit per call in seconds (default 3.0)
 *   --run K         run number / random seed
 *   --time T        total time limit in seconds
 *   --truck-cap Q   override truck capacity for experiments
 *   --drones D      override the number of available drones
 *   --check-diverse  evaluate the built-in U_10 multi-trip test fixture
 */

#include <chrono>
#include <cmath>
#include <thread>
#include <filesystem>
#include "pdp_memetic.h"
#include "pdp_nsga2.h"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>

#include "pdp_ga.h"         // extractCustomerRoutes
#include "pdp_init.h"       // initStructuredPopulationPDP
#include "pdp_reader.h"
#include "pdp_tabu_main.h"  // tabuSearch, TSConfig, TSResult
#include "pdp_types.h"
#include "pdp_utils.h"
#include "pdp_validation.h"
#include "pdp_fitness.h"    // decode_solution, print_decoded_routes

using namespace std;

static void writeEncodingFile(const string& path, const PDPSolution& sol) {
    SolutionEncoding encoded = sol.encoded_routes;
    // Canonical per-drone sortie numbers, derived purely from chronological
    // order so the text format is reproducible regardless of how an upstream
    // search layer happened to label trips internally. A bounded 2-leg chain
    // (two events sharing the same drone_id + trip_id) must get ONE shared
    // number, not two, or the chain linkage would be lost on write-out.
    map<pair<int,int>, vector<int>> grouped; // (drone_id, trip key) -> event indices
    for (int e = 0; e < (int)sol.resupply_events.size(); ++e) {
        const auto& ev = sol.resupply_events[e];
        const int tripKey = ev.trip_id >= 0 ? ev.trip_id : -(e + 1); // unknown trip_id: own group
        grouped[{ev.drone_id, tripKey}].push_back(e);
    }
    struct Group { int drone_id; double depart; vector<int> events; };
    vector<Group> groups;
    for (auto& kv : grouped) {
        double d = numeric_limits<double>::infinity();
        for (int e : kv.second) d = min(d, sol.resupply_events[e].drone_depart_time);
        groups.push_back({kv.first.first, d, kv.second});
    }
    sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) {
        if (a.drone_id != b.drone_id) return a.drone_id < b.drone_id;
        return a.depart < b.depart;
    });
    vector<int> sortie(sol.resupply_events.size(), 0);
    {
        map<int,int> counter;
        for (auto& g : groups) {
            const int n = ++counter[g.drone_id];
            for (int e : g.events) sortie[e] = n;
        }
    }
    for (int e = 0; e < (int)sol.resupply_events.size(); ++e) {
        const auto& ev = sol.resupply_events[e];
        for (auto& st : encoded[ev.truck_id]) {
            if (st.node == ev.resupply_point && st.packages == ev.customer_ids &&
                st.fixed_drone_id < 0) {
                st.fixed_drone_id = ev.drone_id;
                st.fixed_drone_trip = sortie[e];
                st.drone_leg = ev.leg_index;
                st.fixed_drone_depart = ev.drone_depart_time;
                st.fixed_drone_arrive = ev.drone_arrive_time;
                st.fixed_drone_return = ev.drone_return_time;
                break;
            }
        }
    }

    ofstream out(path);
    out << fixed << setprecision(12) << "HEURISTIC_CMAX " << sol.totalCost << "\n";
    for (int k = 0; k < (int)encoded.size(); ++k) {
        out << "ROUTE " << k << "\n";
        for (const auto& st : encoded[k]) {
            out << "STOP " << st.node;
            for (int pkg : st.packages) out << " " << pkg;
            if (st.fixed_drone_id >= 0) {
                out << " DRONE " << st.fixed_drone_id << " " << st.fixed_drone_trip
                    << " " << (st.drone_leg > 0 ? st.drone_leg : 1)
                    << " " << st.fixed_drone_depart << " " << st.fixed_drone_arrive
                    << " " << st.fixed_drone_return;
            }
            out << "\n";
        }
        out << "END_ROUTE\n";
    }
}

static SolutionEncoding diverseU10Fixture() {
    return {
        {
            RouteStop(0),
            RouteStop(4, {3}),
            RouteStop(3),
            RouteStop(0, {5, 1}),
            RouteStop(10),
            RouteStop(5),
            RouteStop(1, {2}),
            RouteStop(2),
            RouteStop(0),
        },
        {
            RouteStop(0, {9}),
            RouteStop(9),
            RouteStop(0, {6}),
            RouteStop(6),
            RouteStop(7, {7, 8}),
            RouteStop(8),
            RouteStop(0),
        },
    };
}

int main(int argc, char* argv[]) {
    auto t_start = chrono::steady_clock::now();

    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " <instance_file> [--depot 0|1|2]"
             << " [--iter N] [--lsp T] [--run K] [--time T]\n";
        return 1;
    }

    const string instanceFile = argv[1];
    int depotMode    = 1;
    int maxIter      = std::numeric_limits<int>::max();
    double lspCutoff = 3.0;
    int runNumber    = 1;
    double timeLimit = -1.0;
    int truckCapacityOverride = -1;
    int numDronesOverride = -1;
    string encodingOutput;
    bool checkDiverse = false;
    int droneCapacityOverride = 0;
    int workers = std::max(1, int(std::thread::hardware_concurrency()));
    double certificateBound = -1;
    string algorithm = "adaptive", historyOutput, paretoOutput;

    for (int i = 2; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--check-diverse") {
            checkDiverse = true;
            continue;
        }
        if ((arg == "--depot" || arg == "--iter" || arg == "--lsp" ||
             arg == "--run"   || arg == "--time" || arg == "--truck-cap" ||
             arg == "--drones" || arg == "--encoding-output" || arg == "--algorithm" ||
             arg == "--history-output" || arg == "--threads" || arg == "--drone-cap" ||
             arg == "--certificate-bound" || arg == "--pareto-output") && i + 1 < argc) {
            istringstream ss(argv[++i]);
            if      (arg == "--depot") ss >> depotMode;
            else if (arg == "--iter")  ss >> maxIter;
            else if (arg == "--lsp")   ss >> lspCutoff;
            else if (arg == "--run")   ss >> runNumber;
            else if (arg == "--time")  ss >> timeLimit;
            else if (arg == "--truck-cap") ss >> truckCapacityOverride;
            else if (arg == "--drones") ss >> numDronesOverride;
            else if (arg == "--encoding-output") encodingOutput = argv[i];
            else if (arg == "--history-output") historyOutput = argv[i];
            else if (arg == "--algorithm") algorithm = argv[i];
            else if (arg == "--pareto-output") paretoOutput = argv[i];
            else if (arg == "--threads") ss >> workers;
            else if (arg == "--drone-cap") ss >> droneCapacityOverride;
            else if (arg == "--certificate-bound") ss >> certificateBound;
        } else {
            cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    if (algorithm != "corrected" && algorithm != "adaptive" && algorithm != "memetic" && algorithm != "full" &&
        algorithm != "nsga2") {
        cerr << "--algorithm must be corrected, adaptive, memetic, full or nsga2\n"; return 1;
    }
    if (workers < 1 || droneCapacityOverride < 0) { cerr << "Invalid resource setting\n"; return 1; }
    if (depotMode < 0 || depotMode > 2) {
        cerr << "Invalid --depot value: " << depotMode << " (expected 0, 1, or 2)\n";
        return 1;
    }

    // ---- Load instance ----
    PDPData data;
    data.depotMode = depotMode;
    if (!readPDPFile(instanceFile, data)) {
        cerr << "Error: cannot read " << instanceFile << "\n";
        return 1;
    }
    if (truckCapacityOverride > 0) data.truckCapacity = truckCapacityOverride;
    // Match MILP.py's automatic choice: unrestricted C1 carry is the
    // delivery-only/nonbinding-capacity benchmark policy. The extended
    // positional PDP policy requires C1 delivery before the next depot visit.
    data.allowC1CarryAcrossDepot = data.truckCapacity >= data.numCustomers &&
        all_of(data.nodeTypes.begin()+1,data.nodeTypes.end(),[](const string& type) { return type=="D"; });
    if (numDronesOverride >= 0) data.numDrones = numDronesOverride;
    data.droneCapacity = droneCapacityOverride;
    data.lspWorkers = workers;
    showPDPInfo(data);

    if (checkDiverse) {
        if (data.numNodes != 11) {
            cerr << "--check-diverse requires the bundled 10-customer instance\n";
            return 1;
        }
        SolutionEncoding fixture = diverseU10Fixture();
        PDPSolution checked = decode_solution(fixture, data, false);
        printEncodedSolution(fixture);
        print_decoded_routes(checked, data);
        bool valid = validateSolution(checked, data, true);
        cout << "DIVERSE_FIXTURE_OBJECTIVE=" << fixed << setprecision(6)
             << checked.totalCost << "\n";
        return valid ? 0 : 2;
    }

    bool isSmall = (data.numCustomers <= 20);
    if (timeLimit < 0) timeLimit = isSmall ? 150.0 : 3600.0;

    const string depotNames[] = {"center", "border", "outside"};
    cout << "\n+========================================================+\n"
         << "|        PDP SOLVER -- TS-ALNS-LSP (CP-SAT)             |\n"
         << "+========================================================+\n"
         << "Instance : " << instanceFile << "\n"
         << "Depot    : " << depotNames[depotMode] << "\n"
         << "TS iters : " << maxIter << "\n"
         << "LSP cut  : " << lspCutoff << " s\n"
         << "Time lim : " << timeLimit << " s\n\n";

    // ============================================================
    // Layer 0: Init population → extract best VRPSolution
    // ============================================================
    const int POP_SIZE = isSmall ? 40 : 60;  // [Vidal HGS 2022] μ=25, μ+λ=65
    cout << "[L0] Building init population (size=" << POP_SIZE << ")...\n";
    vector<SolutionEncoding> population =
        initStructuredPopulationPDP(POP_SIZE, data, runNumber);

    // Pick best individual from population using greedy decode
    SolutionEncoding best_init_enc;
    double best_init_cost = numeric_limits<double>::infinity();
    for (const auto& enc : population) {
        PDPSolution sol = decode_solution(enc, data, /*throw=*/false);
        if (sol.isFeasible && sol.totalCost < best_init_cost) {
            best_init_cost = sol.totalCost;
            best_init_enc  = enc;
        }
    }
    if (best_init_enc.empty()) {
        // Fallback: take first individual
        best_init_enc = greedyLoading(data, extractVRPSolution(population[0]));
        auto fallback = decode_solution(best_init_enc, data, false);
        if (!fallback.isFeasible) { cerr << "No feasible initial solution\n"; return 2; }
        best_init_cost = fallback.totalCost;
    }

    VRPSolution init_vrp = extractVRPSolution(best_init_enc);
    cout << "[L0] Best init C_max=" << fixed << setprecision(2)
         << best_init_cost << "\n\n";

    // ============================================================
    // Layer 1+2: Tabu Search + CP-SAT LSP
    // ============================================================
    TSConfig cfg;
    cfg.lsp_cutoff = lspCutoff;
    cfg.seed       = runNumber * 137;
    cfg.verbose    = true;

    // [V3] Adaptive parameters based on problem size
    cfg.eta_max = isSmall ? 150 : 200;
    if (data.numCustomers >= 18 && cfg.lsp_cutoff < 5.0)
        cfg.lsp_cutoff = 5.0;

    SearchOptions options;
    options.cache = options.warm = options.adaptive = algorithm != "corrected";
    options.critical = algorithm == "full";
    options.lsp_seconds = cfg.lsp_cutoff;
    options.certificate_bound = certificateBound;
    SearchContext context(data, options, t_start, timeLimit);
    if (std::isfinite(best_init_cost)) {
        LSPResult initial;
        initial.feasible = true; initial.objective = best_init_cost;
        initial.encoding = best_init_enc; initial.status = "INITIAL_VERIFIED";
        context.consider(initial);
    }
    cfg.context = &context;
    cfg.time_limit_sec = context.remaining();
    cfg.max_iter = maxIter;
    TSResult ts;
    ts.iterations_done = 0;
    std::vector<ParetoPoint> pareto;
    if (algorithm == "nsga2") {
        cout << "[SEARCH] Memetic NSGA-II (f1=C_max, f2=drone flight minutes)\n";
        NSGA2Config nsga;
        nsga.population = POP_SIZE;
        pareto = nsga2Search(data, population, context, cfg, nsga, runNumber * 137);
    } else if (algorithm == "memetic" || algorithm == "full") {
        cout << "[SEARCH] Memetic GA + shared Tabu/LSP evaluator\n";
        memeticSearch(data, population, context, cfg, runNumber * 137);
    } else {
        cout << "[SEARCH] Tabu/LSP algorithm=" << algorithm << "\n";
        ts = tabuSearch(data, init_vrp, cfg);
    }
    ts.best_lsp = context.best;
    if (!pareto.empty()) {
        // Front members are already validated; its min-C_max end is the single-objective answer.
        ts.best_lsp.feasible = true;
        ts.best_lsp.objective = pareto.front().f[0];
        ts.best_lsp.encoding = pareto.front().encoding;
    }
    ts.best_obj = ts.best_lsp.objective;
    if (!historyOutput.empty() && context.checkpoint_best.feasible) {
        auto checkpoint_path = std::filesystem::path(historyOutput).parent_path() / "checkpoint_150_encoding.txt";
        writeEncodingFile(checkpoint_path.string(), decode_solution(context.checkpoint_best.encoding, data, false));
    }
    if (!historyOutput.empty()) {
        ofstream out(historyOutput);
        out << std::setprecision(12);
        double checkpoint = std::numeric_limits<double>::infinity();
        for (const auto& h : context.history) if (h.first <= 150.0) checkpoint = h.second;
        out << "{\"algorithm\":\"" << algorithm << "\",\"time_limit_seconds\":" << timeLimit
            << ",\"elapsed_seconds\":" << context.elapsed()
            << ",\"checkpoint_seconds\":150,\"checkpoint_objective\":";
        if (std::isfinite(checkpoint)) out << checkpoint; else out << "null";
        out << ",\"objective\":";
        if (std::isfinite(ts.best_obj)) out << ts.best_obj; else out << "null";
        out << ",\"evaluations\":" << context.evaluations << ",\"cp_calls\":" << context.cp_calls
            << ",\"cache_hits\":" << context.cache_hits << ",\"fallbacks\":" << context.fallbacks
            << ",\"warm_reuses\":" << context.warm_reuses
            << ",\"adaptive_refinements\":" << context.adaptive_refinements
            << ",\"waiting_escapes\":" << context.waiting_escapes
            << ",\"threads\":" << workers << ",\"drone_capacity\":" << data.getDroneCapacity()
            << ",\"certificate_bound\":" << certificateBound
            << ",\"certified_stop\":" << (certificateBound >= 0 && ts.best_obj <= certificateBound + 1e-6 ? "true" : "false")
            << ",\"history\":[";
        bool first = true;
        for (const auto& h : context.history) {
            if (!first) out << ','; first = false;
            out << '[' << h.first << ',' << h.second << ']';
        }
        out << "]}\n";
    }

    if (algorithm == "nsga2") {
        cout << "\n[PARETO FRONT] " << pareto.size() << " non-dominated solutions\n"
             << "  C_max        drone_minutes\n";
        for (const auto& p : pareto)
            cout << "  " << fixed << setprecision(4) << setw(11) << p.f[0] << "  " << setw(12) << p.f[1] << "\n";
        if (!paretoOutput.empty()) {
            ofstream out(paretoOutput);
            out << "cmax,drone_minutes,encoding\n" << std::setprecision(10);
            for (const auto& p : pareto) {
                out << p.f[0] << ',' << p.f[1] << ",\"";
                for (int v = 0; v < int(p.encoding.size()); ++v) {
                    if (v) out << " | ";
                    for (const auto& st : p.encoding[v]) {
                        out << st.node;
                        if (!st.packages.empty()) {
                            out << '[';
                            for (size_t k = 0; k < st.packages.size(); ++k) out << (k ? " " : "") << st.packages[k];
                            out << ']';
                        }
                        out << ' ';
                    }
                }
                out << "\"\n";
            }
        }
    }

    // ============================================================
    // Results
    // ============================================================
    cout << "\n+========================================================+\n"
         << "|               TS-ALNS-LSP RESULT                      |\n"
         << "+========================================================+\n"
         << "TS iterations  : " << ts.iterations_done << "\n";

    if (ts.best_lsp.feasible && !ts.best_lsp.encoding.empty()) {
        PDPSolution final_sol = decode_solution(ts.best_lsp.encoding, data, false);
        bool valid = validateSolution(final_sol, data, /*verbose=*/true);
        double final_obj = valid ? final_sol.totalCost : numeric_limits<double>::infinity();

        cout << "C_max (verified): " << fixed << setprecision(2) << final_obj << " min\n";
        cout << "Feasible       : " << (final_sol.isFeasible ? "YES" : "NO") << "\n";
        cout << "Penalty        : " << final_sol.totalPenalty << "\n";

        if (!valid) {
            cout << "No verified feasible solution found.\n";
            double elapsed = chrono::duration<double>(
                chrono::steady_clock::now() - t_start).count();
            cout << "\n[RUNTIME] " << fixed << setprecision(2) << elapsed << " s\n";
            return 2;
        }

        cout << "\n[ENCODING]\n";
        printEncodedSolution(ts.best_lsp.encoding);

        cout << "\n[SOLUTION DETAIL]\n";
        print_decoded_routes(final_sol, data);
        printSolution(final_sol, data);
        printSolutionSummary(final_sol, best_init_cost, final_obj);
        if (!encodingOutput.empty()) writeEncodingFile(encodingOutput, final_sol);
    } else {
        cout << "No feasible solution found.\n";
    }

    double elapsed = chrono::duration<double>(
        chrono::steady_clock::now() - t_start).count();
    cout << "\n[RUNTIME] " << fixed << setprecision(2) << elapsed << " s\n";

    return 0;
}
