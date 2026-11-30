#include "pdp_fitness.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <tuple>
#include <vector>

bool retimeFixedDroneSchedule(SolutionEncoding& enc, const PDPData& data) {
    struct Edge { int from, to; double lag; };
    // leg: 1 or 2 within a bounded 2-leg multi-rendezvous trip (1 = standalone/first).
    // fly: this leg's own incoming flight distance (depot->node for leg 1,
    // leg1's node->leg2's node for leg 2) -- reused for both the within-trip
    // chaining edge and the final depot-return math below.
    struct Sortie { int event, node, truck, stop, order, leg; double fly; };
    std::vector<Edge> edges;
    std::vector<double> earliest(1, 0.0);
    auto variable = [&]() { earliest.push_back(0.0); return int(earliest.size()) - 1; };
    auto edge = [&](int a, int b, double lag) { edges.push_back({a, b, lag}); };
    std::map<int, std::vector<Sortie>> drones;
    std::vector<Sortie> all;

    // Leg 1's rendezvous node for each (drone_id, trip), needed so a leg-2
    // stop can fly in directly from leg 1's node instead of from the depot.
    std::map<std::pair<int,int>, int> legOneNode;
    for (const auto& route : enc)
        for (const auto& stop : route) {
            if (stop.fixed_drone_id < 0 || stop.fixed_drone_trip < 1 || stop.packages.empty()) continue;
            if (stop.drone_leg != 2) legOneNode[{stop.fixed_drone_id, stop.fixed_drone_trip}] = stop.node;
        }

    for (int v = 0; v < int(enc.size()); ++v) {
        if (enc[v].empty() || enc[v].front().node != 0 || enc[v].back().node != 0)
            return false;
        int previous = 0, previous_node = 0;
        for (int k = 0; k < int(enc[v].size()); ++k) {
            auto& stop = enc[v][k];
            const int n = stop.node;
            if (n < 0 || n >= data.numNodes) return false;
            const int depart = variable();
            const double travel = data.truckDistMatrix[previous_node][n];
            if (n == 0) {
                const bool intermediate = k > 0 && k + 1 < int(enc[v].size());
                edge(previous, depart, travel + (intermediate ? data.depotReceiveTime : 0.0));
                for (int pkg : stop.packages) {
                    if (!data.isCustomer(pkg)) return false;
                    edge(0, depart, data.readyTimes[pkg]);
                }
            } else if (stop.packages.empty()) {
                edge(previous, depart, travel + data.truckServiceTime);
            } else {
                if (stop.fixed_drone_id < 0 || stop.fixed_drone_id >= data.numDrones ||
                    stop.fixed_drone_trip < 1) return false;
                const bool own = std::find(stop.packages.begin(), stop.packages.end(), n)
                                   != stop.packages.end();
                const int leg = stop.drone_leg == 2 ? 2 : 1;
                double fly;
                if (leg == 2) {
                    auto it = legOneNode.find({stop.fixed_drone_id, stop.fixed_drone_trip});
                    if (it == legOneNode.end() || it->second == n) return false; // no valid leg-1 partner
                    fly = data.droneDistMatrix[it->second][n];
                } else {
                    fly = data.droneDistMatrix[0][n];
                }
                const int launch = variable();
                // Dispatch just in time: no hovering and service before handover
                // whenever the rendezvous customer's package is already onboard.
                edge(previous, launch, travel + (own ? 0.0 : data.truckServiceTime) - fly);
                for (int pkg : stop.packages) {
                    if (!data.isCustomer(pkg)) return false;
                    edge(0, launch, data.readyTimes[pkg]);
                }
                edge(launch, depart, fly + data.resupplyTime + (own ? data.truckServiceTime : 0.0));
                Sortie sortie{launch, n, v, k, stop.fixed_drone_trip, leg, fly};
                drones[stop.fixed_drone_id].push_back(sortie);
                all.push_back(sortie);
            }
            previous = depart; previous_node = n;
        }
    }
    // (truck, stop) of every leg-1 entry that turned out to have a leg-2
    // partner -- used below to tell a true chain leg 1 apart from a plain
    // standalone sortie when stamping the final timing fields.
    std::set<std::pair<int,int>> chainLeg1Keys;
    for (auto& item : drones) {
        auto& sorties = item.second;
        std::sort(sorties.begin(), sorties.end(), [](const Sortie& a, const Sortie& b) {
            if (a.order != b.order) return a.order < b.order;
            return a.leg < b.leg; // leg 1 before leg 2 within the same trip
        });
        int expectedOrder = 1;
        const Sortie* prevTripLast = nullptr;
        for (size_t i = 0; i < sorties.size(); ) {
            size_t j = i;
            while (j < sorties.size() && sorties[j].order == sorties[i].order) ++j;
            const size_t groupSize = j - i;
            if (sorties[i].order != expectedOrder) return false;
            if (groupSize == 1) {
                if (sorties[i].leg != 1) return false;
            } else if (groupSize == 2) {
                if (sorties[i].leg != 1 || sorties[i + 1].leg != 2) return false;
                // Within-trip chaining: leg 2 departs directly after leg 1's
                // handover finishes -- no depot return, no reload in between.
                edge(sorties[i].event, sorties[i + 1].event,
                     sorties[i].fly + data.resupplyTime);
                // Both payloads are loaded at the depot before leg 1 takes off,
                // so leg 2's release dates also bound leg 1's launch.
                for (int pkg : enc[sorties[i + 1].truck][sorties[i + 1].stop].packages)
                    edge(0, sorties[i].event, data.readyTimes[pkg]);
                chainLeg1Keys.insert({sorties[i].truck, sorties[i].stop});
            } else {
                return false; // bounded to at most 2 legs per trip
            }
            if (prevTripLast != nullptr) {
                // Time for the drone to finish its previous trip's last leg,
                // fly home, and reload before this trip's first leg launches.
                edge(prevTripLast->event, sorties[i].event,
                     prevTripLast->fly + data.resupplyTime +
                     data.droneDistMatrix[prevTripLast->node][0] + data.depotDroneLoadTime);
            }
            prevTripLast = &sorties[j - 1];
            expectedOrder++;
            i = j;
        }
    }
    // Difference constraints. Unlike a greedy truck-by-truck allocation, this
    // accounts for all shared drones and both truck routes simultaneously.
    for (int pass = 0; pass < int(earliest.size()); ++pass) {
        bool changed = false;
        for (const auto& e : edges) {
            if (earliest[e.to] + 1e-9 < earliest[e.from] + e.lag) {
                if (e.to == 0) return false;
                earliest[e.to] = earliest[e.from] + e.lag;
                changed = true;
            }
        }
        if (!changed) {
            for (const auto& s : all) {
                auto& stop = enc[s.truck][s.stop];
                stop.drone_leg = s.leg;
                stop.fixed_drone_depart = earliest[s.event];
                stop.fixed_drone_arrive = earliest[s.event] + s.fly;
                // Leg 1 of a chain does not fly home -- it heads to leg 2 right
                // after handover; only a standalone sortie or a trip's last leg
                // actually returns to the depot.
                const bool isChainLeg1 = chainLeg1Keys.count({s.truck, s.stop}) > 0;
                stop.fixed_drone_return = isChainLeg1
                    ? stop.fixed_drone_arrive + data.resupplyTime
                    : stop.fixed_drone_arrive + data.resupplyTime + data.droneDistMatrix[s.node][0];
            }
            return true;
        }
    }
    return false;
}
