#include <cstdlib>
// Exercise the actual GPU observer, not the host policy with supplied counts.
// Input projections are synthetic normal-check outputs; no solver is run.
#include "../../../src/lp/state/model.cuh"
#include "../../../src/lp/kernels/cuda_check.h"
#include "../../../src/lp/hpr/sieving/sieving_dispatch.cuh"
#include "../../../src/lp/state/utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Direction = HPRLP_sieving_direction;
using Snapshot = HPRLP_sieving_dispatch_snapshot;

void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

void expect_same_snapshot(const Snapshot &actual, const Snapshot &expected,
                          const std::string &message) {
    // Compare fields rather than padding; NaN is an intentional residual input.
    const bool same_residual = actual.residual == expected.residual ||
        (std::isnan(actual.residual) && std::isnan(expected.residual));
    require(actual.valid == expected.valid &&
        actual.residual_valid == expected.residual_valid &&
        actual.iteration == expected.iteration &&
        actual.observations == expected.observations &&
        actual.columns == expected.columns && actual.rows == expected.rows &&
        actual.column_free == expected.column_free &&
        actual.row_retained == expected.row_retained &&
        actual.column_changes == expected.column_changes &&
        actual.row_changes == expected.row_changes &&
        actual.column_stable_checks == expected.column_stable_checks &&
        actual.row_stable_checks == expected.row_stable_checks &&
        actual.column_ratio == expected.column_ratio &&
        actual.row_ratio == expected.row_ratio && same_residual &&
        actual.column_ready == expected.column_ready &&
        actual.row_ready == expected.row_ready, message);
}

template<class T> struct DeviceBuffer {
    T *pointer = nullptr;
    explicit DeviceBuffer(std::size_t count) {
        if (count) CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&pointer),
                                        count * sizeof(T)));
    }
    ~DeviceBuffer() { if (pointer) cudaFree(pointer); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};

template<class T> struct PinnedBuffer {
    T *pointer = nullptr;
    explicit PinnedBuffer(std::size_t count) {
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(&pointer),
                                  count * sizeof(T)));
    }
    ~PinnedBuffer() { if (pointer) cudaFreeHost(pointer); }
    PinnedBuffer(const PinnedBuffer &) = delete;
    PinnedBuffer &operator=(const PinnedBuffer &) = delete;
};

struct Fixture {
    HPRLP_workspace_gpu workspace{};
    std::vector<double> lower, upper, xbar, ybar;
    DeviceBuffer<double> device_lower, device_upper, device_xbar, device_ybar;
    DeviceBuffer<int> device_k{1};
    DeviceBuffer<HPRLP_FLOAT> device_reduction_scalars{14};
    PinnedBuffer<HPRLP_FLOAT> host_reduction_scalars{14};
    HPRLP_sieving_dispatch_state *state = nullptr;

    Fixture(int n, int m)
        : lower(n, 0.0), upper(n, 1.0), xbar(n, 0.0), ybar(m, 0.0),
          device_lower(n), device_upper(n), device_xbar(n), device_ybar(m) {
        workspace.n = n; workspace.m = m;
        workspace.l = device_lower.pointer; workspace.u = device_upper.pointer;
        workspace.x_bar = device_xbar.pointer; workspace.y_bar = device_ybar.pointer;
        // The observer must not read or change solver metric/counter state.
        workspace.sigma = 2.0; workspace.lambda_max = 4.0;
        workspace.iteration_lambda = 3.0; workspace.sieved_lambda_engaged = true;
        workspace.halpern_inner = device_k.pointer;
        workspace.reduction_scalars = device_reduction_scalars.pointer;
        workspace.reduction_scalars_host = host_reduction_scalars.pointer;
        CUDA_CHECK(cudaStreamCreateWithFlags(&workspace.stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaMemsetAsync(workspace.reduction_scalars, 0,
                                  14 * sizeof(HPRLP_FLOAT), workspace.stream));
        const int k = 17;
        CUDA_CHECK(cudaMemcpy(device_k.pointer, &k, sizeof(k), cudaMemcpyHostToDevice));
        state = hprlp_create_sieving_dispatch(&workspace);
    }
    ~Fixture() {
        if (state) {
            try { hprlp_destroy_sieving_dispatch(state, &workspace); }
            catch (...) {} // Preserve the original test failure during unwinding.
        }
        cudaStreamDestroy(workspace.stream);
    }
    void upload() {
        const auto copy = [&](double *target, const std::vector<double> &source) {
            if (!source.empty()) CUDA_CHECK(cudaMemcpyAsync(target, source.data(),
                source.size() * sizeof(double), cudaMemcpyHostToDevice, workspace.stream));
        };
        copy(workspace.l, lower); copy(workspace.u, upper);
        copy(workspace.x_bar, xbar); copy(workspace.y_bar, ybar);
    }
    Snapshot observe(long long iteration, double residual = 1e-3) {
        upload();
        require(hprlp_observe_sieving_dispatch(state, &workspace, residual, iteration),
                "fresh observer call rejected");
        return hprlp_get_sieving_dispatch_snapshot(state);
    }
    Snapshot observe_async(long long iteration, double residual = 1e-3) {
        const auto before = hprlp_get_sieving_dispatch_snapshot(state);
        upload();
        require(hprlp_queue_sieving_dispatch(state, &workspace, iteration),
                "fresh asynchronous observer call rejected");
        expect_same_snapshot(hprlp_get_sieving_dispatch_snapshot(state), before,
                             "queue committed a snapshot before finalization");
        // Use the real synchronization boundary from compute_residuals, with
        // no separate direction sync. The fixture supplies its 14 reduction
        // slots but does not need a complete LP or residual SpMV operators.
        fetch_reduction_scalars(&workspace);
        expect_same_snapshot(hprlp_get_sieving_dispatch_snapshot(state), before,
                             "GPU completion committed an unfinalized snapshot");
        require(hprlp_finalize_sieving_dispatch(state, &workspace, residual, iteration),
                "matching pending observation was not finalized");
        return hprlp_get_sieving_dispatch_snapshot(state);
    }
    void membership(std::initializer_list<int> free_columns,
                    std::initializer_list<int> retained_rows) {
        std::fill(xbar.begin(), xbar.end(), 0.0);
        std::fill(ybar.begin(), ybar.end(), 0.0);
        for (int j : free_columns) xbar.at(j) = 0.5;
        for (int i : retained_rows) ybar.at(i) = 1.0;
    }
    void prefix(int free_columns, int retained_rows) {
        std::fill(xbar.begin(), xbar.end(), 0.0);
        std::fill(ybar.begin(), ybar.end(), 0.0);
        std::fill_n(xbar.begin(), free_columns, 0.5);
        std::fill_n(ybar.begin(), retained_rows, 1.0);
    }
    void unchanged() const {
        const auto compare = [&](const double *device, const std::vector<double> &expected) {
            std::vector<double> actual(expected.size());
            if (!actual.empty()) {
                CUDA_CHECK(cudaMemcpy(actual.data(), device,
                    actual.size() * sizeof(double), cudaMemcpyDeviceToHost));
                require(std::memcmp(actual.data(), expected.data(),
                    actual.size() * sizeof(double)) == 0, "observer changed projection/bounds");
            }
        };
        compare(workspace.l, lower); compare(workspace.u, upper);
        compare(workspace.x_bar, xbar); compare(workspace.y_bar, ybar);
        int k = 0;
        CUDA_CHECK(cudaMemcpy(&k, device_k.pointer, sizeof(k), cudaMemcpyDeviceToHost));
        require(k == 17 && workspace.sigma == 2.0 && workspace.lambda_max == 4.0 &&
            workspace.iteration_lambda == 3.0 && workspace.sieved_lambda_engaged,
            "observer mutated solver metric or logical iteration");
    }
};

void expect_counts(const Snapshot &s, int free, int retained,
                   int changed_columns, int changed_rows) {
    require(s.column_free == free && s.row_retained == retained,
            "incorrect GPU candidate counts");
    require(s.column_changes == changed_columns && s.row_changes == changed_rows,
            "incorrect GPU changed-membership counts");
}

void asynchronous_observation_equivalence() {
    Fixture synchronous(20, 20), asynchronous(20, 20);
    const auto sample = [&](long long iteration, double residual = 1e-3) {
        asynchronous.xbar = synchronous.xbar;
        asynchronous.ybar = synchronous.ybar;
        const auto expected = synchronous.observe(iteration, residual);
        const auto actual = asynchronous.observe_async(iteration, residual);
        expect_same_snapshot(actual, expected,
                             "asynchronous observation differs from synchronous wrapper");
        for (Direction previous : {Direction::Columns, Direction::Rows}) {
            require(hprlp_choose_sieving_direction(asynchronous.state, previous) ==
                    hprlp_choose_sieving_direction(synchronous.state, previous),
                    "asynchronous observation changed direction selection");
        }
        return actual;
    };
    synchronous.membership({0,1,2,3,4,5,6,7}, {0,1,2,3,4,5});
    for (int iteration = 10; iteration <= 13; ++iteration) sample(iteration);
    synchronous.membership({0,1,2,3,4,5,6,8}, {0,1,2,3,4,6});
    auto s = sample(14);
    expect_counts(s, 8, 6, 2, 2);
    require(s.column_stable_checks == 0 && s.row_stable_checks == 0,
            "queued equal-cardinality replacement preserved stability");
    hprlp_invalidate_sieving_dispatch(synchronous.state);
    hprlp_invalidate_sieving_dispatch(asynchronous.state);
    for (int iteration = 15; iteration <= 17; ++iteration) s = sample(iteration);
    require(s.column_stable_checks == 3 && s.row_stable_checks == 3 &&
            s.column_ready && s.row_ready,
            "queued observations lost membership history after invalidation");
    sample(18, std::numeric_limits<double>::quiet_NaN());
    sample(19, std::numeric_limits<double>::infinity());
    sample(20, 1e-2);
    sample(21, std::nextafter(1e-2, 0.0));
    synchronous.unchanged();
    asynchronous.unchanged();
}

void pending_observation_contract() {
    Fixture f(20, 20);
    f.membership({0,1,2,3,4,5,6,7}, {0,1,2,3,4,5});
    const auto before = f.observe(10);
    require(!hprlp_finalize_sieving_dispatch(f.state, &f.workspace, 1e-3, 11),
            "finalization without a pending observation succeeded");
    f.membership({0,1,2,3,4,5,6,8}, {0,1,2,3,4,6});
    f.upload();
    require(hprlp_queue_sieving_dispatch(f.state, &f.workspace, 13),
            "first pending observation rejected");

    // Change the queued device inputs afterward. Rejected calls must neither
    // overwrite the pending counts nor advance its membership history.
    // Keep both H2D source sets alive and unchanged until the shared fetch.
    auto next_xbar = f.xbar, next_ybar = f.ybar;
    next_xbar[6] = 0.0; next_xbar[9] = 0.5;
    next_ybar[4] = 0.0; next_ybar[7] = 1.0;
    CUDA_CHECK(cudaMemcpyAsync(f.workspace.x_bar, next_xbar.data(),
        next_xbar.size() * sizeof(double), cudaMemcpyHostToDevice, f.workspace.stream));
    CUDA_CHECK(cudaMemcpyAsync(f.workspace.y_bar, next_ybar.data(),
        next_ybar.size() * sizeof(double), cudaMemcpyHostToDevice, f.workspace.stream));
    double *xbar = f.workspace.x_bar, *ybar = f.workspace.y_bar;
    f.workspace.x_bar = f.workspace.y_bar = nullptr;
    for (long long iteration : {-1LL, 9LL, 10LL, 11LL, 12LL, 13LL}) {
        require(!hprlp_queue_sieving_dispatch(f.state, &f.workspace, iteration),
                "stale or duplicate pending observation was queued");
    }
    bool overwrite_rejected = false;
    try {
        hprlp_queue_sieving_dispatch(f.state, &f.workspace, 14);
    } catch (const std::invalid_argument &) {
        throw std::runtime_error("pending overwrite checked projection pointers first");
    } catch (const std::logic_error &) {
        overwrite_rejected = true;
    }
    require(overwrite_rejected, "a second observation overwrote pending work");
    f.workspace.x_bar = xbar; f.workspace.y_bar = ybar;
    fetch_reduction_scalars(&f.workspace);
    f.xbar = next_xbar; f.ybar = next_ybar;
    expect_same_snapshot(hprlp_get_sieving_dispatch_snapshot(f.state), before,
                         "pending/rejected calls changed the committed snapshot");
    bool mismatch_rejected = false;
    try {
        hprlp_finalize_sieving_dispatch(f.state, &f.workspace, 1e-3, 14);
    } catch (const std::invalid_argument &) {
        mismatch_rejected = true;
    }
    require(mismatch_rejected, "finalization accepted the wrong iteration");
    expect_same_snapshot(hprlp_get_sieving_dispatch_snapshot(f.state), before,
                         "mismatched finalization consumed the pending snapshot");
    require(hprlp_finalize_sieving_dispatch(f.state, &f.workspace, 1e-3, 13),
            "mismatched finalization discarded the valid pending sample");
    auto s = hprlp_get_sieving_dispatch_snapshot(f.state);
    expect_counts(s, 8, 6, 2, 2);
    require(s.iteration == 13 && s.observations == before.observations + 1,
            "pending observation did not commit exactly once");
    require(!hprlp_finalize_sieving_dispatch(f.state, &f.workspace, 1e-3, 13),
            "pending observation finalized twice");
    expect_same_snapshot(hprlp_get_sieving_dispatch_snapshot(f.state), s,
                         "double finalization changed the snapshot");

    hprlp_invalidate_sieving_dispatch(f.state);
    const auto invalidated = hprlp_get_sieving_dispatch_snapshot(f.state);
    f.workspace.x_bar = f.workspace.y_bar = nullptr;
    for (long long iteration : {-1LL, 10LL, 12LL, 13LL}) {
        require(!hprlp_queue_sieving_dispatch(f.state, &f.workspace, iteration),
                "invalidation allowed a stale observation to be queued");
    }
    f.workspace.x_bar = xbar; f.workspace.y_bar = ybar;
    expect_same_snapshot(hprlp_get_sieving_dispatch_snapshot(f.state), invalidated,
                         "rejected queue refreshed an invalidated snapshot");
    s = f.observe_async(14);
    expect_counts(s, 8, 6, 2, 2);
    require(s.valid && s.column_stable_checks == 0 && s.row_stable_checks == 0,
            "rejected queues corrupted subsequent membership changes");
    f.unchanged();
}

void destroy_terminal_pending_observation() {
    Fixture f(1025, 513);
    f.prefix(10, 10);
    f.upload();
    const auto before = hprlp_get_sieving_dispatch_snapshot(f.state);
    require(hprlp_queue_sieving_dispatch(f.state, &f.workspace, 1),
            "terminal pending observation rejected");
    expect_same_snapshot(hprlp_get_sieving_dispatch_snapshot(f.state), before,
                         "terminal observation was committed before finalization");
    // A converged/error exit may discard the final queued observation. Destroy
    // must finish its D2H before freeing pinned storage, without a caller sync.
    hprlp_destroy_sieving_dispatch(f.state, &f.workspace);
    f.state = nullptr;
    CUDA_CHECK(cudaStreamQuery(f.workspace.stream));
    f.unchanged();
}

void membership_stability_and_freshness() {
    Fixture f(20, 20);
    f.membership({0,1,2,3,4,5,6,7}, {0,1,2,3,4,5});
    auto s = f.observe(10);
    expect_counts(s, 8, 6, 20, 20);
    require(s.column_stable_checks == 0 && s.row_stable_checks == 0 &&
            !s.column_ready && !s.row_ready, "first sample incorrectly stable");
    for (int stable = 1; stable <= 3; ++stable) {
        s = f.observe(10 + stable);
        expect_counts(s, 8, 6, 0, 0);
        require(s.column_stable_checks == stable && s.row_stable_checks == stable,
                "unchanged GPU membership not counted as stable");
        require(s.column_ready == (stable == 3) && s.row_ready == (stable == 3),
                "slow admission before three stable checks");
    }
    require(hprlp_choose_sieving_direction(f.state) == Direction::Rows,
            "smaller retained row fraction did not win");
    // Bound side changes are not free-set membership changes.
    f.xbar[8] = 1.0;
    s = f.observe(14);
    expect_counts(s, 8, 6, 0, 0);
    require(s.column_stable_checks == 4, "bound side flip reset free-set stability");

    // Same cardinality but different membership must reset both counters.
    f.membership({0,1,2,3,4,5,6,8}, {0,1,2,3,4,6});
    s = f.observe(15);
    expect_counts(s, 8, 6, 2, 2);
    require(s.column_stable_checks == 0 && s.row_stable_checks == 0 &&
            !s.column_ready && !s.row_ready, "same-count replacement stayed stable");

    // Upload a different set, then submit duplicate/backward IDs with NULL bar
    // pointers. Successful rejection before validation demonstrates no input
    // access; the next valid sample also proves mask history was not updated.
    f.membership({0,1,2,3,4,5,8,9}, {0,1,2,3,6,7});
    f.upload();
    double *xbar = f.workspace.x_bar, *ybar = f.workspace.y_bar;
    f.workspace.x_bar = f.workspace.y_bar = nullptr;
    require(!hprlp_observe_sieving_dispatch(f.state, &f.workspace, 0.0, 15) &&
            !hprlp_observe_sieving_dispatch(f.state, &f.workspace, 0.0, 14),
            "duplicate/backward observation was accepted");
    auto duplicate = hprlp_get_sieving_dispatch_snapshot(f.state);
    require(duplicate.observations == s.observations && duplicate.iteration == 15 &&
            duplicate.column_stable_checks == 0 && duplicate.row_stable_checks == 0,
            "duplicate observation modified host history");
    f.workspace.x_bar = xbar; f.workspace.y_bar = ybar;
    s = f.observe(16);
    expect_counts(s, 8, 6, 2, 2);

    hprlp_invalidate_sieving_dispatch(f.state);
    require(!hprlp_get_sieving_dispatch_snapshot(f.state).valid &&
            hprlp_choose_sieving_direction(f.state, Direction::Rows) == Direction::Rows,
            "invalid snapshot did not preserve the previous direction");
    require(!hprlp_observe_sieving_dispatch(f.state, &f.workspace, 0.0, 16),
            "invalidation allowed a duplicate observation");
    require(!hprlp_get_sieving_dispatch_snapshot(f.state).valid,
            "duplicate made invalidated snapshot fresh");
    for (int stable = 1; stable <= 3; ++stable) {
        s = f.observe(16 + stable);
        expect_counts(s, 8, 6, 0, 0);
        require(s.valid && s.column_stable_checks == stable &&
                s.row_stable_checks == stable, "invalidation erased membership history");
    }
    require(s.column_ready && s.row_ready, "fresh stable sample did not restore admission");
    s = f.observe(20, std::numeric_limits<double>::quiet_NaN());
    require(!s.residual_valid && !s.column_ready && !s.row_ready,
            "NaN residual admitted a GPU candidate");
    s = f.observe(21, 1e-2);
    require(!s.column_ready && !s.row_ready, "residual equality passed strict gate");
    s = f.observe(22, std::nextafter(1e-2, 0.0));
    require(s.column_ready && s.row_ready, "residual below threshold was rejected");
    f.unchanged();
}

void ratio_boundaries() {
    {
        Fixture near(100, 100);
        near.prefix(29, 29);
        auto q = near.observe(1);
        require(q.column_ready && q.row_ready, "29 percent must bypass stability");
        near.prefix(30, 30); q = near.observe(2);
        require(!q.column_ready && !q.row_ready, "30 percent must wait for stability");
        for (int stable = 1; stable <= 3; ++stable) {
            q = near.observe(2 + stable);
            require(q.column_ready == (stable == 3) && q.row_ready == (stable == 3),
                    "30 percent must require three unchanged checks");
        }
        near.prefix(25, 25); q = near.observe(6);
        require(q.column_ready && q.row_ready, "25 percent must now bypass stability");
        near.unchanged();
    }
    Fixture f(20, 20);
    f.prefix(6, 6);
    auto s = f.observe(1);
    require(!s.column_ready && !s.row_ready, "thirty-percent equality passed fast gate");
    for (int iteration = 2; iteration <= 4; ++iteration) s = f.observe(iteration);
    require(s.column_ready && s.row_ready &&
        hprlp_choose_sieving_direction(f.state, Direction::Rows) == Direction::Columns,
        "stable equal fractions did not prefer columns");
    f.prefix(10, 10);
    for (int iteration = 5; iteration <= 8; ++iteration) s = f.observe(iteration);
    expect_counts(s, 10, 10, 0, 0);
    require(!s.column_ready && !s.row_ready, "0.5/0.5 equality passed admission");
    require(hprlp_choose_sieving_direction(f.state, Direction::Rows) == Direction::Rows,
            "no ready direction did not preserve previous");
    f.prefix(10, 9);
    for (int iteration = 9; iteration <= 12; ++iteration) s = f.observe(iteration);
    require(!s.column_ready && s.row_ready &&
        hprlp_choose_sieving_direction(f.state) == Direction::Rows,
        "45 percent row-only admission failed");
    f.prefix(0, 0); s = f.observe(13);
    require(s.column_ready && !s.row_ready, "zero retained rows must not win direction");
    f.prefix(10, 1); s = f.observe(14);
    require(!s.column_ready && s.row_ready &&
        hprlp_choose_sieving_direction(f.state) == Direction::Rows,
        "fast row-only candidate not selected");
    f.prefix(1, 1); s = f.observe(15);
    require(s.column_ready && s.row_ready &&
        hprlp_choose_sieving_direction(f.state, Direction::Rows) == Direction::Columns,
        "fast equal fractions did not prefer columns");
    f.unchanged();
}

void finite_bounds_and_zero_membership() {
    Fixture f(8, 8);
    const double inf = std::numeric_limits<double>::infinity();
    f.lower = {0, 0, -inf, -inf, -2, 0, 2, -inf};
    f.upper = {1, 1, inf, 3, inf, 1, 2, inf};
    f.xbar = {0, 1, 0, 3, -2, std::nextafter(0.0, 1.0), 2, 2};
    f.ybar = {0, -0.0, 1, -1, 0, 0, 0, 0};
    auto s = f.observe(1);
    // Free coordinates are exactly {2,5,7}; nonzero rows are exactly {2,3}.
    expect_counts(s, 3, 2, 8, 8);
    f.ybar[2] = -2; f.ybar[3] = 2;
    f.xbar[0] = 1; f.xbar[1] = 0;
    s = f.observe(2);
    expect_counts(s, 3, 2, 0, 0);
    require(s.column_stable_checks == 1 && s.row_stable_checks == 1,
            "value changes with identical memberships reset stability");
    f.unchanged();
}

void multi_block_and_grid_stride() {
    // More than 4096*256 columns forces the capped grid to take another stride;
    // odd row and column lengths also exercise partial blocks and warps.
    constexpr int n = 4096 * 256 + 37, m = 513;
    Fixture f(n, m);
    for (int j = 0; j < n; j += 7) f.xbar[j] = 0.5;
    for (int i = 0; i < m; i += 11) f.ybar[i] = -1.0;
    auto s = f.observe(1);
    expect_counts(s, (n + 6) / 7, (m + 10) / 11, n, m);
    require(s.column_ready && s.row_ready, "large GPU reductions lost fast admission");
    f.xbar[0] = 0.0; f.xbar[1] = 0.5;
    f.ybar[0] = 0.0; f.ybar[1] = 1.0;
    s = f.observe(2);
    expect_counts(s, (n + 6) / 7, (m + 10) / 11, 2, 2);
    require(s.column_stable_checks == 0 && s.row_stable_checks == 0,
            "large same-count membership replacement stayed stable");
    f.unchanged();
}

void empty_dimensions() {
    for (const auto dimensions : {std::pair<int,int>{0,0}, {0,5}, {5,0}}) {
        Fixture f(dimensions.first, dimensions.second);
        auto s = f.observe(1);
        expect_counts(s, 0, 0, dimensions.first, dimensions.second);
        require(!s.row_ready && s.column_ready == (dimensions.first > 0),
                "empty-dimension admission mismatch");
        if (dimensions.first == 0) require(s.column_ratio == 1.0, "empty column ratio");
        if (dimensions.second == 0) require(s.row_ratio == 1.0, "empty row ratio");
        s = f.observe(2);
        expect_counts(s, 0, 0, 0, 0);
        if (dimensions.second) {
            f.ybar[0] = 1.0; s = f.observe(3);
            require(s.row_ready && !s.column_ready, "row candidate with no columns");
        }
        f.unchanged();
    }
}
} // namespace

int main(int argc, char **argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "sieving_dispatch_gpu_test: SKIP (no usable CUDA device)\n";
        return 77;
    }
    try {
        CUDA_CHECK(cudaSetDevice(argc > 1 ? std::atoi(argv[1]) : 0));
        asynchronous_observation_equivalence();
        pending_observation_contract();
        destroy_terminal_pending_observation();
        membership_stability_and_freshness();
        ratio_boundaries();
        finite_bounds_and_zero_membership();
        multi_block_and_grid_stride();
        empty_dimensions();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::cout << "sieving_dispatch_gpu_test: PASS\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "sieving_dispatch_gpu_test: FAIL: " << error.what() << '\n';
        return 1;
    }
}
