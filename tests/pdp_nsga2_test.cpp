#undef NDEBUG
#include "pdp_nsga2.h"
#include <cassert>
#include <cmath>
#include <iostream>

static void test_dominance_and_sort() {
    std::vector<Objectives> f = {{1, 5}, {2, 3}, {4, 1}, {3, 4}, {5, 5}, {2, 3}};
    assert(dominates(f[1], f[3]));
    assert(!dominates(f[0], f[1]) && !dominates(f[1], f[0]));
    assert(!dominates(f[1], f[5]));
    auto fronts = nondominatedSort(f);
    assert(fronts.size() == 3);
    assert(fronts[0].size() == 4); // {1,5},{2,3},{4,1},{2,3}
    assert(fronts[1].size() == 1 && fronts[1][0] == 3);
    assert(fronts[2].size() == 1 && fronts[2][0] == 4);
}

static void test_crowding() {
    std::vector<Objectives> f = {{0, 10}, {1, 6}, {5, 5}, {10, 0}};
    auto d = crowdingDistance(f, {0, 1, 2, 3});
    assert(std::isinf(d[0]) && std::isinf(d[3]));
    // Interior point 2 has wider neighbours than point 1, so it is less crowded.
    assert(std::abs(d[1] - (5.0 / 10 + 5.0 / 10)) < 1e-9);
    assert(std::abs(d[2] - (9.0 / 10 + 6.0 / 10)) < 1e-9);
    assert(d[2] > d[1]);
}

static void test_drone_flight_minutes() {
    PDPData d;
    d.numNodes = 3;
    d.droneDistMatrix = {{0, 2, 3}, {2, 0, 4}, {3, 4, 0}};
    PDPSolution s;
    ResupplyEvent standalone{};
    standalone.resupply_point = 1; standalone.drone_id = 0; standalone.trip_id = -1;
    ResupplyEvent leg1{}, leg2{};
    leg1.resupply_point = 1; leg1.drone_id = 0; leg1.trip_id = 2; leg1.leg_index = 1;
    leg2.resupply_point = 2; leg2.drone_id = 0; leg2.trip_id = 2; leg2.leg_index = 2;
    s.resupply_events = {standalone, leg2, leg1};
    // standalone 2+2, chain 0->1->2->0 = 2+4+3
    assert(std::abs(droneFlightMinutes(s, d) - 13.0) < 1e-9);
}

int main() {
    test_dominance_and_sort();
    test_crowding();
    test_drone_flight_minutes();
    std::cout << "pdp_nsga2_test OK\n";
}
