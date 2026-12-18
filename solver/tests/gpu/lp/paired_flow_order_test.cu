// Test the distribution and its adjoint directly on an analytic branching DAG.
#include "../../../src/lp/state/model.cuh"

#include "../../../src/lp/structured/paired_flows/distribution.cuh"
#include <array>
#include <cstdio>
#include <vector>

namespace {
using namespace ihpr_star;
using namespace ihpr_star::branching;

template <class T> void upload(ihpr_device::Buffer<T, true> &x, const std::vector<T> &host) {
    x.allocate(host.size());
    checked(cudaMemcpy(x.p, host.data(), sizeof(T) * host.size(), cudaMemcpyHostToDevice));
}

void require(bool ok) {
    if (!ok) throw std::runtime_error("paired-flow distribution mismatch");
}

void near(double x, double expected) {
    require(std::abs(x - expected) < 1.e-12);
}

// Simulate components arriving in a noncanonical order at one source.
// The sink map must follow the component bits after ranking.
void check_labels() {
    Network g;
    g.a.n = 4;
    upload<int>(g.dim, {4, 0, 0, 0});
    upload<int>(g.sinks, {3, 1, 2, 0});
    upload<int>(g.eq_id, {3, 0, 2, 1});
    upload<int>(g.joint, {0, 1, 2, 3, 4, 5, 6, 7});
    upload<Meta>(g.demand, {{1, 0, 3, 0}, {1, 0, 2, 0}, {1, 0, 1, 0}, {1, 0, 0, 0}});
    g.bit.allocate(4);
    g.a.eq_id = g.eq_id.p;
    g.p.dim = g.dim.p;
    g.p.sinks = g.sinks.p;
    g.p.bit = g.bit.p;
    g.p.joint = g.joint.p;
    g.p.demand = g.demand.p;
    order::rows(g.eq_id.p, 4);
    order_commodities<<<1, nt>>>(g.a, g.p);
    std::array<int, 4> bits{}, sinks{};
    checked(cudaMemcpy(bits.data(), g.bit.p, sizeof(bits), cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(sinks.data(), g.sinks.p, sizeof(sinks), cudaMemcpyDeviceToHost));
    require(bits == std::array<int, 4>{1, 2, 4, 8});
    require(sinks == std::array<int, 4>{6, 4, 2, 0});
}

// Two terminals. Split at the source, select one of 65 parallel arcs for
// the first terminal and take the sole arc to the second. All arcs use
// resource 0. Exactly 32 also use resource 1. Resource 2 is unreferenced.
std::array<double, 4> evaluate(bool reversed) {
    constexpr int choices = 65, m = choices + 1;
    Network g;
    g.report.vertices = 3;
    g.report.arcs = m;
    g.report.classes = 1;
    g.report.demands = 2;
    g.a.n = 1;
    g.a.nc = 3;
    upload<int>(g.dim, {2});
    upload<int>(g.source, {0});
    upload<int>(g.sinks, {1, 2, -1, -1});
    upload<int>(g.node, {0, 1, 2});
    g.p.dim = g.dim.p;
    g.p.source = g.source.p;
    g.p.sinks = g.sinks.p;
    g.p.node = g.node.p;
    upload<Node>(g.nodes2, {{0, 3}, {0, 1}, {0, 2}});
    std::vector<Edge> edges;
    std::vector<order::Key> keys;
    std::vector<int> ids;
    for (int j = 0; j < m; ++j) {
        int paid = reversed ? m - 1 - j : j;
        int sink = paid == choices ? 2 : 1;
        edges.push_back({0, sink, sink, 0, paid < 32 ? 1 : -1, paid});
        keys.push_back(paid);
        ids.push_back(j);
    }
    upload(g.edges2, edges);
    ihpr_device::Buffer<order::Key, true> input;
    ihpr_device::Buffer<int, true> perm;
    upload(input, keys);
    upload(perm, ids);
    g.outgoing.allocate(m);
    order::permutation(input.p, perm.p, g.outgoing.p, m);

    Bounds bounds;
    Layout layout;
    Distribution x;
    require(bounds.init(g, 0));
    require(layout.init(g, bounds));
    x.init(g, bounds, layout);
    std::array<double, 4> result{};
    // A large price underflows selected probabilities to zero. Returning
    // to the original price must not retain a contribution from any pass.
    constexpr double temperature = .025;
    std::array<double, 4> first{};
    int pass = 0;
    for (double price : {.05, 20., .05}) {
        checked(cudaMemcpy(x.x.price + 1, &price, sizeof(price), cudaMemcpyHostToDevice));
        require(x.evaluate(layout, temperature));
        checked(cudaMemcpy(result.data(), x.x.grad, 3 * sizeof(double), cudaMemcpyDeviceToHost));
        result[3] = x.stats.smooth;
        double mass = 32. * std::exp(-price / temperature);
        near(result[0], -1.);
        near(result[1], 1. - mass / (33. + mass));
        near(result[2], 1.);
        near(result[3], 2. - price - temperature * std::log(33. + mass));
        near(x.stats.ends, 2.);
        near(x.stats.traversals, 2.);
        if (pass == 0) first = result;
        if (pass == 2) require(result == first);
        ++pass;
    }
    return result;
}
} // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    try {
        check_labels();
        auto a = evaluate(false);
        require(a == evaluate(true));
        checked(cudaDeviceSynchronize());
        checked(cudaGetLastError());
        std::puts("PAIRED_FLOW_ORDER PASS");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "PAIRED_FLOW_ORDER FAIL %s\n", e.what());
        return 1;
    }
}
