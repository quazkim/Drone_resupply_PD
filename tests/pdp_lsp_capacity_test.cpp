#include "pdp_lsp.h"
#include "pdp_fitness.h"
#include "pdp_validation.h"
#include <cmath>
#include <cstdlib>
#include <iostream>

// Two different trucks each need one package resupplied by the single
// available drone. Packages belong to different trucks, so (unlike a single
// truck's own route) they cannot be combined by simply handing both to the
// truck at an earlier stop -- the only ways to serve both are two
// independent round trips, or one drone chaining truck 0's rendezvous then
// truck 1's rendezvous in a single flight. Chaining finishes truck 1's
// handover well before a second independent trip could (no reload gap
// in between), which should make the optimizer prefer it.
static PDPData chainData() {
    PDPData data;
    data.numCustomers = 2; data.numNodes = 3;
    data.numTrucks = 2; data.numDrones = 1; data.truckCapacity = 5;
    data.droneCapacity = 2; data.droneEndurance = 20;
    data.resupplyTime = 1; data.depotDroneLoadTime = 1;
    data.truckServiceTime = 0; data.allowedWait = 999999.0;
    data.lspWorkers = 1;
    data.nodeTypes = {"D", "D", "D"};
    // Both packages only release at t=100 -- loading them at the depot (then
    // waiting there until release) is deliberately made far worse than
    // resupplying them by drone, by making each truck's own travel distance
    // much larger than the drone's round trip.
    data.readyTimes = {0, 100, 100}; data.pairIds = {0, 0, 0}; data.demands = {0, 1, 1};
    data.truckDistMatrix = {{0, 50, 51}, {50, 0, 1}, {51, 1, 0}};
    data.droneDistMatrix = {{0, 3, 3}, {3, 0, 1}, {3, 1, 0}};
    return data;
}

static const SolutionEncoding chainWarm{
    {RouteStop(0, {}), RouteStop(1, {1}), RouteStop(0)},
    {RouteStop(0, {}), RouteStop(2, {2}), RouteStop(0)},
};

// Opt-in extension (maxRendezvousPerTrip = 2): chaining is allowed and preferred.
static int test_chain_preferred_when_faster() {
    PDPData data = chainData();
    data.maxRendezvousPerTrip = 2;
    SolutionEncoding warm{
        {RouteStop(0, {}), RouteStop(1, {1}), RouteStop(0)},
        {RouteStop(0, {}), RouteStop(2, {2}), RouteStop(0)},
    };
    auto result = solveLSP(data, VRPSolution{{1}, {2}}, warm, 10.0);
    if (!result.feasible) {
        std::cerr << "Chain-preferred instance expected feasible: " << result.status << '\n';
        return 1;
    }
    bool usedChain = false;
    for (const auto& route : result.encoding)
        for (const auto& st : route)
            if (st.drone_leg == 2) usedChain = true;
    if (!usedChain) {
        std::cerr << "Expected the optimizer to chain the two rendezvous into one "
                     "flight (objective=" << result.objective << ", used_fallback="
                  << result.used_fallback << ", status=" << result.status << "), but no "
                     "drone_leg==2 stop was found in the returned encoding.\n";
        for (const auto& route : result.encoding)
            for (const auto& st : route)
                std::cerr << "  stop node=" << st.node << " pkgs=" << st.packages.size()
                          << " drone_id=" << st.fixed_drone_id << " trip=" << st.fixed_drone_trip
                          << " leg=" << st.drone_leg << '\n';
        return 1;
    }
    // Chained: truck 1's handover finishes at ~106, so its return (+51) gives
    // C_max ~157. Two independent trips must wait out an extra reload gap
    // before the second trip can even launch, pushing truck 1's handover to
    // ~112 and C_max to ~163. Depot-loading (wait for release, then drive)
    // is far worse still (~200+), dominated by each truck's own long travel.
    if (result.objective > 160.0) {
        std::cerr << "Chained objective higher than expected: " << result.objective << '\n';
        return 1;
    }
    if (!validateSolution(decode_solution(result.encoding, data, false), data, false)) {
        std::cerr << "Independent validator rejected the chained solution\n";
        return 1;
    }
    // Under the problem statement (one truck per drone trip) the same chained
    // solution must be rejected by the validator.
    PDPData strict = chainData();
    if (validateSolution(decode_solution(result.encoding, strict, false), strict, false)) {
        std::cerr << "Validator accepted a drone trip that meets two trucks\n";
        return 1;
    }
    return 0;
}

// Default rules: every drone trip meets exactly one truck, so two round trips are used.
static int test_single_rendezvous_by_default() {
    PDPData data = chainData();
    auto result = solveLSP(data, VRPSolution{{1}, {2}}, chainWarm, 10.0);
    if (!result.feasible) { std::cerr << "Single-rendezvous instance expected feasible\n"; return 1; }
    for (const auto& route : result.encoding)
        for (const auto& st : route)
            if (st.drone_leg == 2) { std::cerr << "Chain produced although maxRendezvousPerTrip=1\n"; return 1; }
    if (!validateSolution(decode_solution(result.encoding, data, false), data, false)) {
        std::cerr << "Validator rejected the single-rendezvous solution\n";
        return 1;
    }
    return 0;
}

int main() {
    if (test_chain_preferred_when_faster() != 0) return 1;
    if (test_single_rendezvous_by_default() != 0) return 1;

    PDPData data;
    data.numCustomers=2; data.numNodes=3;
    data.numTrucks=1; data.numDrones=1; data.truckCapacity=1;
    data.droneCapacity=2; data.droneEndurance=7;
    data.lspWorkers=1;
    data.nodeTypes={"D","D","D"};
    data.readyTimes={0,0,0}; data.pairIds={0,0,0};data.demands={0,1,1};
    data.truckDistMatrix={{0,2,4},{2,0,2},{4,2,0}};
    data.droneDistMatrix={{0,1,2},{1,0,1},{2,1,0}};
    // Only node 1 is within drone endurance. Its own package is already
    // onboard, so service frees capacity before parcel 2 is handed over.
    SolutionEncoding warm{{RouteStop(0,{1}),RouteStop(1,{2}),RouteStop(2),RouteStop(0)}};
    auto warm_decoded=decode_solution(warm,data,false);
    auto result=solveLSP(data,VRPSolution{{1,2}},warm,3.0);
    auto decoded=decode_solution(result.encoding,data,false);
    if (!warm_decoded.isFeasible || !result.feasible || !decoded.isFeasible ||
        std::abs(result.objective-19.0)>1e-6 || std::abs(result.model_objective-19.0)>1e-6) {
        std::cerr<<"Capacity must follow service/handover chronology: "
                 <<result.status<<" model="<<result.model_objective<<" physical="<<result.objective<<'\n';
        return 1;
    }
    return 0;
}
