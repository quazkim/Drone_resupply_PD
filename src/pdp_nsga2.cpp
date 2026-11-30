#include "pdp_nsga2.h"
#include "pdp_fitness.h"
#include "pdp_ga.h"
#include "pdp_lsp.h"
#include "pdp_validation.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>

bool dominates(const Objectives& a, const Objectives& b) {
    constexpr double eps = 1e-6;
    bool strictly = false;
    for (int m = 0; m < 2; ++m) {
        if (a[m] > b[m] + eps) return false;
        if (a[m] < b[m] - eps) strictly = true;
    }
    return strictly;
}

std::vector<std::vector<int>> nondominatedSort(const std::vector<Objectives>& f) {
    const int n = int(f.size());
    std::vector<std::vector<int>> dominated(n), fronts(1);
    std::vector<int> count(n, 0);
    for (int p = 0; p < n; ++p) {
        for (int q = 0; q < n; ++q) {
            if (p == q) continue;
            if (dominates(f[p], f[q])) dominated[p].push_back(q);
            else if (dominates(f[q], f[p])) ++count[p];
        }
        if (count[p] == 0) fronts[0].push_back(p);
    }
    for (int i = 0; !fronts[i].empty(); ++i) {
        std::vector<int> next;
        for (int p : fronts[i])
            for (int q : dominated[p])
                if (--count[q] == 0) next.push_back(q);
        fronts.push_back(next);
    }
    fronts.pop_back();
    return fronts;
}

std::vector<double> crowdingDistance(const std::vector<Objectives>& f, const std::vector<int>& front) {
    const int k = int(front.size());
    std::vector<double> distance(k, 0.0);
    if (k <= 2) { std::fill(distance.begin(), distance.end(), INFINITY); return distance; }
    std::vector<int> order(k);
    for (int m = 0; m < 2; ++m) {
        for (int i = 0; i < k; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return f[front[a]][m] < f[front[b]][m]; });
        const double lo = f[front[order.front()]][m], hi = f[front[order.back()]][m];
        distance[order.front()] = distance[order.back()] = INFINITY;
        if (hi - lo < 1e-12) continue;
        for (int i = 1; i + 1 < k; ++i)
            distance[order[i]] += (f[front[order[i + 1]]][m] - f[front[order[i - 1]]][m]) / (hi - lo);
    }
    return distance;
}

double droneFlightMinutes(const PDPSolution& s, const PDPData& d) {
    // Pure flying time per physical flight: depot->h->depot, or depot->h1->h2->depot for a 2-leg chain.
    std::map<std::pair<int,int>, std::vector<const ResupplyEvent*>> trips;
    double total = 0.0;
    for (const auto& ev : s.resupply_events) {
        if (ev.trip_id >= 0) trips[{ev.drone_id, ev.trip_id}].push_back(&ev);
        else total += d.droneDistMatrix[0][ev.resupply_point] + d.droneDistMatrix[ev.resupply_point][0];
    }
    for (auto& [key, legs] : trips) {
        std::sort(legs.begin(), legs.end(), [](auto a, auto b) { return a->leg_index < b->leg_index; });
        int at = 0;
        for (const auto* leg : legs) { total += d.droneDistMatrix[at][leg->resupply_point]; at = leg->resupply_point; }
        total += d.droneDistMatrix[at][0];
    }
    return total;
}

namespace {
struct Individual {
    VRPSolution routes;
    SolutionEncoding encoding;
    Objectives f{};
    int rank = 0;
    double crowding = 0.0;
};

void stripDroneMetadata(SolutionEncoding& enc) {
    for (auto& route : enc)
        for (auto& st : route) {
            st.fixed_drone_id = st.fixed_drone_trip = st.drone_leg = -1;
            st.fixed_drone_depart = st.fixed_drone_arrive = st.fixed_drone_return = -1.0;
        }
}

bool phenotype(const PDPData& data, const VRPSolution& routes, const SolutionEncoding& enc,
               std::vector<Individual>& out) {
    PDPSolution sol = decode_solution(enc, data, false);
    if (!sol.isFeasible) return false;
    out.push_back({routes, enc, {sol.totalCost, droneFlightMinutes(sol, data)}});
    return true;
}

// Genotype -> several phenotypes: the min-C_max loading, then the same loading with
// the farthest drone resupplies moved back to the initial depot load, then all-depot.
void decodeVariants(const PDPData& data, const VRPSolution& routes, const LSPResult& lsp,
                    int variants, std::vector<Individual>& out) {
    if (lsp.feasible && !lsp.encoding.empty()) {
        phenotype(data, routes, lsp.encoding, out);
        SolutionEncoding pruned = lsp.encoding;
        stripDroneMetadata(pruned);
        std::vector<std::pair<double, std::pair<int,int>>> resupplies;
        for (int v = 0; v < int(pruned.size()); ++v)
            for (int k = 1; k < int(pruned[v].size()); ++k)
                if (pruned[v][k].node > 0 && !pruned[v][k].packages.empty())
                    resupplies.push_back({data.droneDistMatrix[0][pruned[v][k].node], {v, k}});
        std::sort(resupplies.rbegin(), resupplies.rend());
        for (int j = 0; j < int(resupplies.size()) && j + 1 < variants; ++j) {
            auto [v, k] = resupplies[j].second;
            auto& depot = pruned[v][0].packages;
            depot.insert(depot.end(), pruned[v][k].packages.begin(), pruned[v][k].packages.end());
            pruned[v][k].packages.clear();
            phenotype(data, routes, pruned, out);
        }
    }
    phenotype(data, routes, greedyLoading(data, routes), out);
}

void mutate(VRPSolution& r, std::mt19937& rng) {
    std::vector<int> nonempty;
    for (int v = 0; v < int(r.size()); ++v) if (!r[v].empty()) nonempty.push_back(v);
    if (nonempty.empty()) return;
    int v = nonempty[rng() % nonempty.size()];
    switch (rng() % 3) {
    case 0: { // relocate
        int at = rng() % r[v].size(), node = r[v][at];
        r[v].erase(r[v].begin() + at);
        int w = rng() % r.size();
        r[w].insert(r[w].begin() + rng() % (r[w].size() + 1), node);
        break;
    }
    case 1: { // swap (possibly across trucks)
        int w = nonempty[rng() % nonempty.size()];
        std::swap(r[v][rng() % r[v].size()], r[w][rng() % r[w].size()]);
        break;
    }
    default: { // 2-opt segment reversal
        int a = rng() % r[v].size(), b = rng() % r[v].size();
        if (a > b) std::swap(a, b);
        std::reverse(r[v].begin() + a, r[v].begin() + b + 1);
    }
    }
}

VRPSolution crossover(const VRPSolution& p1, const VRPSolution& p2, int nodes, std::mt19937& rng) {
    // Route-segment crossover: keep a segment of one truck from p1, fill the rest in p2's order.
    VRPSolution child(p1.size());
    std::vector<bool> used(nodes, false);
    int v = rng() % p1.size();
    if (!p1[v].empty()) {
        int a = rng() % p1[v].size(), b = rng() % p1[v].size();
        if (a > b) std::swap(a, b);
        for (int k = a; k <= b; ++k) { child[v].push_back(p1[v][k]); used[p1[v][k]] = true; }
    }
    for (int w = 0; w < int(p2.size()); ++w)
        for (int n : p2[w]) if (!used[n]) { child[w].push_back(n); used[n] = true; }
    return child;
}

std::string objectiveKey(const Objectives& f) {
    return std::to_string(std::llround(f[0] * 1e4)) + ':' + std::to_string(std::llround(f[1] * 1e4));
}

// (mu+lambda) environmental selection by non-dominated rank, then crowding distance.
std::vector<Individual> environmentalSelection(std::vector<Individual> pool, int n) {
    std::set<std::string> seen;
    std::vector<Individual> unique;
    for (auto& ind : pool) if (seen.insert(objectiveKey(ind.f)).second) unique.push_back(std::move(ind));
    std::vector<Objectives> f;
    for (const auto& ind : unique) f.push_back(ind.f);
    auto fronts = nondominatedSort(f);
    std::vector<Individual> next;
    for (int r = 0; r < int(fronts.size()) && int(next.size()) < n; ++r) {
        auto crowd = crowdingDistance(f, fronts[r]);
        std::vector<int> order(fronts[r].size());
        for (int i = 0; i < int(order.size()); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return crowd[a] > crowd[b]; });
        for (int i : order) {
            if (int(next.size()) >= n) break;
            Individual ind = unique[fronts[r][i]];
            ind.rank = r; ind.crowding = crowd[i];
            next.push_back(std::move(ind));
        }
    }
    return next;
}

void archiveInsert(std::vector<ParetoPoint>& archive, const Individual& ind) {
    for (const auto& p : archive)
        if (dominates(p.f, ind.f) || objectiveKey(p.f) == objectiveKey(ind.f)) return;
    archive.erase(std::remove_if(archive.begin(), archive.end(),
                                 [&](const ParetoPoint& p) { return dominates(ind.f, p.f); }),
                  archive.end());
    archive.push_back({ind.routes, ind.encoding, ind.f});
}

double hypervolume(std::vector<ParetoPoint> front, const Objectives& ref) {
    std::sort(front.begin(), front.end(), [](const auto& a, const auto& b) { return a.f[0] < b.f[0]; });
    double hv = 0.0, prev_f2 = ref[1];
    for (const auto& p : front) {
        if (p.f[0] >= ref[0] || p.f[1] >= prev_f2) continue;
        hv += (ref[0] - p.f[0]) * (prev_f2 - p.f[1]);
        prev_f2 = p.f[1];
    }
    return hv;
}
} // namespace

std::vector<ParetoPoint> nsga2Search(const PDPData& data, const std::vector<SolutionEncoding>& initial,
                                     SearchContext& context, TSConfig tabu, NSGA2Config config, int seed) {
    std::mt19937 rng(seed);
    std::vector<ParetoPoint> archive;
    std::vector<Individual> pool;
    auto absorb = [&](std::vector<Individual>& batch) {
        for (auto& ind : batch) { archiveInsert(archive, ind); pool.push_back(std::move(ind)); }
        batch.clear();
    };

    std::vector<Individual> batch;
    std::set<std::string> routings;
    for (const auto& enc : initial) {
        if (context.done()) break;
        auto routes = extractVRPSolution(enc);
        if (!validRouting(data, routes) || !routings.insert(routingKey(routes)).second) continue;
        phenotype(data, routes, enc, batch);
        decodeVariants(data, routes, context.evaluate(routes, &enc), config.phenotypes_per_routing, batch);
        absorb(batch);
    }
    if (pool.empty()) return archive;

    Objectives ref{0.0, 0.0};
    for (const auto& ind : pool) for (int m = 0; m < 2; ++m) ref[m] = std::max(ref[m], ind.f[m]);
    ref = {ref[0] * 1.1 + 1.0, ref[1] * 1.1 + 1.0};
    auto population = environmentalSelection(std::move(pool), config.population);

    auto tournament = [&]() -> const Individual& {
        const auto& a = population[rng() % population.size()];
        const auto& b = population[rng() % population.size()];
        if (a.rank != b.rank) return a.rank < b.rank ? a : b;
        return a.crowding >= b.crowding ? a : b;
    };
    std::uniform_real_distribution<double> coin(0.0, 1.0);

    for (int generation = 1; !context.done(); ++generation) {
        pool = population;
        int produced = 0, attempts = 0;
        while (produced < config.population && attempts < 20 * config.population && !context.done()) {
            ++attempts;
            const Individual& p1 = tournament();
            const Individual& p2 = tournament();
            VRPSolution child = coin(rng) < config.crossover_rate
                ? crossover(p1.routes, p2.routes, data.numNodes, rng) : p1.routes;
            if (coin(rng) < config.mutation_rate) mutate(child, rng);
            repairC2Pairs(child, data);
            if (!validRouting(data, child)) continue;
            decodeVariants(data, child, context.evaluate(child, &p1.encoding), config.phenotypes_per_routing, batch);
            absorb(batch);
            ++produced;
        }
        if (config.local_search_every > 0 && generation % config.local_search_every == 0) {
            std::vector<int> elite;
            for (int i = 0; i < int(population.size()); ++i) if (population[i].rank == 0) elite.push_back(i);
            std::shuffle(elite.begin(), elite.end(), rng);
            // Always refine the min-C_max extreme: Tabu is single-objective (f1), so it pushes that end.
            auto extreme = std::min_element(elite.begin(), elite.end(), [&](int a, int b) {
                return population[a].f[0] < population[b].f[0];
            });
            if (extreme != elite.end()) std::iter_swap(elite.begin(), extreme);
            for (int j = 0; j < int(elite.size()) && j < config.local_search_count && !context.done(); ++j) {
                tabu.context = &context; tabu.verbose = false; tabu.seed = seed + generation * 31 + j;
                tabu.time_limit_sec = std::min(2.0, context.remaining());
                tabu.max_iter = 15;
                auto improved = tabuSearch(data, population[elite[j]].routes, tabu);
                decodeVariants(data, improved.best_vrp, improved.best_lsp, config.phenotypes_per_routing, batch);
                absorb(batch);
            }
        }
        population = environmentalSelection(std::move(pool), config.population);
        if (config.verbose) {
            double best_f1 = INFINITY, best_f2 = INFINITY;
            for (const auto& p : archive) { best_f1 = std::min(best_f1, p.f[0]); best_f2 = std::min(best_f2, p.f[1]); }
            std::cout << "[NSGA2] gen=" << generation << " elapsed=" << std::fixed << std::setprecision(2)
                      << context.elapsed() << " front=" << archive.size() << " min_Cmax=" << best_f1
                      << " min_drone=" << best_f2 << " HV=" << hypervolume(archive, ref) << '\n';
        }
    }

    std::vector<ParetoPoint> verified;
    for (auto& p : archive)
        if (validateSolution(decode_solution(p.encoding, data, false), data, false)) verified.push_back(std::move(p));
    std::sort(verified.begin(), verified.end(), [](const auto& a, const auto& b) { return a.f[0] < b.f[0]; });
    return verified;
}
