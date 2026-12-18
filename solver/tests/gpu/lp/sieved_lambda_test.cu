#include "../../../src/lp/hpr/sieving/sieved_lambda.cuh"
#include "../../../src/lp/kernels/cuda_check.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

struct DeviceMatrix {
    sparseMatrix matrix{};
    DeviceMatrix(int rows, int cols, const std::vector<int> &offsets,
                 const std::vector<int> &indices, const std::vector<double> &values) {
        matrix.row = rows;
        matrix.col = cols;
        matrix.numElements = static_cast<int>(values.size());
        CUDA_CHECK(cudaMalloc(&matrix.rowPtr, offsets.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(matrix.rowPtr, offsets.data(), offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
        if (!values.empty()) {
            CUDA_CHECK(cudaMalloc(&matrix.colIndex, indices.size() * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&matrix.value, values.size() * sizeof(double)));
            CUDA_CHECK(cudaMemcpy(matrix.colIndex, indices.data(), indices.size() * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(matrix.value, values.data(), values.size() * sizeof(double), cudaMemcpyHostToDevice));
        }
    }
    ~DeviceMatrix() {
        cudaFree(matrix.rowPtr);
        cudaFree(matrix.rowPtr64);
        cudaFree(matrix.colIndex);
        cudaFree(matrix.colIndex64);
        cudaFree(matrix.value);
    }
    void widen(const std::vector<int> &offsets, const std::vector<int> &indices,
               bool widen_columns) {
        const std::vector<std::int64_t> wide_offsets(offsets.begin(), offsets.end());
        CUDA_CHECK(cudaMalloc(&matrix.rowPtr64, wide_offsets.size() * sizeof(std::int64_t)));
        CUDA_CHECK(cudaMemcpy(matrix.rowPtr64, wide_offsets.data(),
            wide_offsets.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaFree(matrix.rowPtr)); matrix.rowPtr = nullptr;
        if (widen_columns) {
            const std::vector<std::int64_t> wide_indices(indices.begin(), indices.end());
            CUDA_CHECK(cudaMalloc(&matrix.colIndex64, wide_indices.size() * sizeof(std::int64_t)));
            CUDA_CHECK(cudaMemcpy(matrix.colIndex64, wide_indices.data(),
                wide_indices.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaFree(matrix.colIndex)); matrix.colIndex = nullptr;
        }
    }
};

static void check_value(const HPRLP_sieved_lambda_estimate &r, double expected) {
    require(r.status == HPRLP_sieved_lambda_status::Converged, "estimate did not converge");
    require(std::abs(r.value - expected) < 1e-8 * std::max(1e-20, expected),
            "incorrect eigenvalue (including delta or small-norm operator)");
}

// Section 3 of sieved_lambda_rho_analysis: full KKT residual, including the
// eliminated coordinate's stationarity equation, for the two-variable LP.
static double counterexample_residual(double lambda) {
    double x = 0, y = -1, residual = 0;
    for (int k = 0; k < 10000; ++k) {
        const double xbar = x + y;
        const double ybar = y - (2 * xbar - x) / lambda;
        const double zbar_fixed = 2 - y;
        require(y < 2, "counterexample no longer retains the fixed coordinate");
        residual = std::max(std::abs(xbar),
            std::max(std::abs(ybar), std::abs(2 - ybar - zbar_fixed)));
        x = (k + 1.0) * (2 * xbar - x) / (k + 2.0);
        y = (-1 + (k + 1.0) * (2 * ybar - y)) / (k + 2.0);
    }
    return residual;
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    require(HPRLP_parameters{}.sieved_lambda_min_drop == 0.3,
            "default spectral threshold changed");
    require(HPRLP_parameters{}.sieved_lambda_rho == 0.95,
            "default rho must use the Note's sieved-weight convention");
    require(hprlp_sieved_lambda_rejection_still_applies(8, 10, 0.3),
            "rejected lower bound should survive column additions");
    require(!hprlp_sieved_lambda_rejection_still_applies(8, 12, 0.3),
            "larger global reference must allow re-estimation");
    require(!hprlp_sieved_lambda_rejection_still_applies(8, 10, 0.1),
            "relaxed threshold must allow re-estimation");
    require(!hprlp_sieved_lambda_rejection_still_applies(7, 10, 0.3),
            "equality is allowed for entry and cannot prove rejection");
    require(!hprlp_sieved_lambda_rejection_still_applies(NAN, 10, 0.3),
            "cleared rejection cache must not skip estimation");
    require(hprlp_sieved_lambda_meets_min_drop(7, 10, 0.3), "threshold equality rejected");
    require(hprlp_sieved_lambda_meets_min_drop(std::nextafter(7.0, 0.0), 10, 0.3),
            "decrease above threshold rejected");
    require(!hprlp_sieved_lambda_meets_min_drop(std::nextafter(7.0, INFINITY), 10, 0.3),
            "decrease below threshold accepted");
    require(hprlp_sieved_lambda_meets_min_drop(10, 10, 0), "zero threshold compatibility");
    require(hprlp_sieved_lambda_meets_min_drop(0, 10, 1), "zero spectrum at unit threshold");
    require(!hprlp_sieved_lambda_meets_min_drop(1e-12, 10, 1), "unit threshold accepted positive spectrum");
    for (double invalid : {-0.1, 1.1, double(NAN), double(INFINITY)})
        require(!hprlp_sieved_lambda_meets_min_drop(1, 10, invalid), "invalid threshold accepted");
    for (double invalid : {-1.0, 11.0, double(NAN), double(INFINITY)})
        require(!hprlp_sieved_lambda_meets_min_drop(invalid, 10, 0), "invalid sieved spectrum accepted");
    for (double invalid : {0.0, -1.0, double(NAN), double(INFINITY)})
        require(!hprlp_sieved_lambda_meets_min_drop(0, invalid, 0), "invalid global spectrum accepted");
    require(std::abs(hprlp_blend_sieved_lambda(20, 101, 0.1) - 92.9) < 1e-12,
            "rho must weight the sieved contribution, including the existing global margin");
    require(std::abs(hprlp_blend_sieved_lambda(20, 101, 0.9) - 28.1) < 1e-12,
            "complemented rho must preserve the former numerical blend");
    require(hprlp_blend_sieved_lambda(0, 8, 0.875) == 1,
            "zero sieved spectrum blend with exactly representable weights");
    require(hprlp_blend_sieved_lambda(2, 10, 0) == 10, "rho=0 global control");
    for (double rho : {-0.1, 1.0, 1.1, double(NAN), double(INFINITY)})
        require(std::isnan(hprlp_blend_sieved_lambda(1, 2, rho)), "invalid rho accepted");
    const double near_one = std::nextafter(1.0, 0.0);
    const double near_one_zero = hprlp_blend_sieved_lambda(0, 10, near_one);
    require(std::isfinite(near_one_zero) && near_one_zero > 0 && near_one_zero < 10,
            "rho just below one must remain valid and positive with zero sieved spectrum");
    double previous_blend = 0;
    for (double sieved : {0.0, 1.0, 2.0, 10.0}) {
        const double blend = hprlp_blend_sieved_lambda(sieved, 10, near_one);
        require(std::isfinite(blend) && blend >= sieved && blend >= previous_blend && blend <= 10,
                "near-one rho violated interval or monotonicity");
        previous_blend = blend;
    }
    for (double sieved : {-1.0, 3.0, double(NAN), double(INFINITY)})
        require(std::isnan(hprlp_blend_sieved_lambda(sieved, 2, 0.1)), "invalid spectrum accepted");
    require(std::abs(hprlp_blend_sieved_lambda_estimate(20, 101, 0.1) - 92.92) < 1e-12,
            "sieved margin must precede rho mixing without inflating global");
    require(std::abs(hprlp_blend_sieved_lambda_estimate(20, 101, 0.9) - 28.28) < 1e-12,
            "sieved margin must be applied exactly once, before the blend");
    require(hprlp_sieved_lambda_meets_min_drop(7, 10, 0.3) &&
            !hprlp_sieved_lambda_meets_min_drop(7 * 1.01, 10, 0.3) &&
            std::abs(hprlp_blend_sieved_lambda_estimate(7, 10, 0.95) - 7.2165) < 1e-12,
            "threshold equality must use the raw estimate, not its margin");
    require(!hprlp_sieved_lambda_rejection_still_applies(7, 10, 0.3),
            "the sieved margin must not turn raw cutoff equality into early rejection");
    require(hprlp_blend_sieved_lambda_estimate(9.95, 10, 0.95) == 10 &&
            hprlp_blend_sieved_lambda_estimate(10, 10, 0.95) == 10,
            "the sieved numerical margin must be capped at global");
    require(hprlp_blend_sieved_lambda_estimate(0, 8, 0.875) == 1 &&
            hprlp_blend_sieved_lambda_estimate(2, 10, 0) == 10,
            "sieved margin changed the zero-spectrum or global endpoint");
    const double largest = std::numeric_limits<double>::max();
    require(hprlp_blend_sieved_lambda_estimate(largest, largest, 0.95) == largest,
            "capping a finite near-limit estimate must avoid an infinite metric");
    double previous_margined_blend = 0;
    for (double sieved : {0.0, 1.0, 2.0, 9.95, 10.0}) {
        const double blend = hprlp_blend_sieved_lambda_estimate(sieved, 10, near_one);
        require(std::isfinite(blend) && blend > 0 && blend >= sieved &&
                blend >= previous_margined_blend && blend <= 10,
                "margined sieved estimate violated interval or monotonicity");
        previous_margined_blend = blend;
    }
    for (double sieved : {-1.0, 3.0, double(NAN), double(INFINITY)})
        require(std::isnan(hprlp_blend_sieved_lambda_estimate(sieved, 2, 0.1)),
                "the margin must not make an invalid raw estimate usable");
    for (double global : {0.0, -1.0, double(NAN), double(INFINITY)})
        require(std::isnan(hprlp_blend_sieved_lambda_estimate(0, global, 0.1)),
                "the margin accepted an invalid global reference");
    for (double rho : {-0.1, 1.0, 1.1, double(NAN), double(INFINITY)})
        require(std::isnan(hprlp_blend_sieved_lambda_estimate(1, 2, rho)),
                "the margin accepted an invalid rho");
    require(counterexample_residual(1) >= 1 - 1e-9, "direct sieved threshold should fail full KKT");
    require(counterexample_residual(hprlp_blend_sieved_lambda_estimate(1, 2, 0.9)) < 1e-3,
            "blended lambda should reduce the full counterexample residual");
    require(!hprlp_sieved_lambda_eligible(false, 1e-8, 1e-8, 1e-8), "reduction gate");
    require(hprlp_sieved_lambda_eligible(true, 1e-8, 1e-8, 1e-8), "eligible gate");
    require(HPRLP_parameters{}.sieved_lambda_activation_tol == HPRLP_SIEVED_LAMBDA_ACTIVATION_TOL,
            "default activation tolerance changed");
    require(hprlp_sieved_lambda_eligible(true, 5e-4, 5e-4, -5e-4),
            "default tolerance did not accept the configured residuals");
    require(!hprlp_sieved_lambda_eligible(true, 5e-4, 5e-4, -5e-4, 1e-4),
            "explicit old tolerance did not restore the stricter gate");
    require(!hprlp_sieved_lambda_eligible(false, 5e-4, 5e-4, 5e-4, 1e-3),
            "custom tolerance bypassed reduction gate");
    for (double invalid : {0.0, -1.0, double(NAN), double(INFINITY)})
        require(!hprlp_sieved_lambda_eligible(true, 0, 0, 0, invalid),
                "invalid activation tolerance accepted");
    for (int k = 0; k < 3; ++k) {
        double r[] = {0.0, 0.0, 0.0};
        r[k] = 1e-3;
        require(!hprlp_sieved_lambda_eligible(true, r[0], r[1], r[2], 1e-3),
                "activation threshold must be strict for every residual");
        r[k] = std::nextafter(1e-3, 0.0);
        require(hprlp_sieved_lambda_eligible(true, r[0], r[1], r[2], 1e-3),
                "residual immediately below threshold rejected");
    }
    for (int k = 0; k < 3; ++k) {
        for (double invalid : {1e-3, 2e-3, double(INFINITY), double(NAN)}) {
            double r[] = {1e-8, 1e-8, 1e-8};
            r[k] = invalid;
            require(!hprlp_sieved_lambda_eligible(true, r[0], r[1], r[2]), "residual gate");
        }
    }
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    auto *workspace = hprlp_create_sieved_lambda_workspace(stream);
    {
        DeviceMatrix base(2, 2, {0, 1, 2}, {0, 1}, {3, 4});
        const auto rejected = hprlp_estimate_sieved_lambda(
            workspace, base.matrix, nullptr, 1, 1e-10, 8);
        require(rejected.status == HPRLP_sieved_lambda_status::Rejected &&
                rejected.iterations == 1, "power iteration did not reject before convergence");
        require(std::isnan(rejected.value) && rejected.rejection_lower_bound > 8 &&
                rejected.rejection_lower_bound <= 16, "rejection published an invalid lower bound");
        // Relaxing the cutoff must permit a full estimate with the retained direction.
        check_value(hprlp_estimate_sieved_lambda(workspace, base.matrix, nullptr, 5000, 1e-10, 20), 16);
        // The default cutoff also preserves complete estimation for engaged updates.
        check_value(hprlp_estimate_sieved_lambda(workspace, base.matrix, nullptr, 5000, 1e-10), 16);
        DeviceMatrix scalar(1, 1, {0, 1}, {0}, {2});
        check_value(hprlp_estimate_sieved_lambda(workspace, scalar.matrix, nullptr, 5000, 1e-10, 4), 4);
        check_value(hprlp_estimate_sieved_lambda(workspace, scalar.matrix, nullptr, 5000, 1e-10,
                    std::nextafter(4.0, 0.0)), 4);
        const auto zero_cutoff = hprlp_estimate_sieved_lambda(
            workspace, scalar.matrix, nullptr, 5000, 1e-10, 0);
        require(zero_cutoff.status == HPRLP_sieved_lambda_status::Rejected,
                "positive spectrum not rejected at zero cutoff");
        DeviceMatrix empty(0, 1, {0}, {}, {});
        check_value(hprlp_estimate_sieved_lambda(workspace, empty.matrix, nullptr, 5000, 1e-10, 0), 0);
        DeviceMatrix delta(1, 1, {0, 1}, {0}, {3});
        const auto expanded = hprlp_estimate_sieved_lambda(
            workspace, scalar.matrix, &delta.matrix, 5000, 1e-10, 10);
        require(expanded.status == HPRLP_sieved_lambda_status::Rejected &&
                expanded.rejection_lower_bound > 10 && expanded.rejection_lower_bound <= 13,
                "early rejection omitted the delta block");
        check_value(hprlp_estimate_sieved_lambda(workspace, scalar.matrix, nullptr, 5000, 1e-10, 10), 4);
        for (double cutoff : {-1.0, double(NAN), -double(INFINITY)})
            require(hprlp_estimate_sieved_lambda(workspace, scalar.matrix, nullptr, 5000, 1e-10, cutoff).status ==
                    HPRLP_sieved_lambda_status::Invalid, "invalid rejection cutoff accepted");
    }
    {
        // Sieved AT in column mode, or sieved A in row mode. Both use M^T M.
        DeviceMatrix base(2, 2, {0, 1, 2}, {0, 1}, {3, 1});
        DeviceMatrix delta(1, 2, {0, 1}, {1}, {4});
        check_value(hprlp_estimate_sieved_lambda(workspace, base.matrix, nullptr, 5000, 1e-10), 9);
        check_value(hprlp_estimate_sieved_lambda(workspace, base.matrix, &delta.matrix, 5000, 1e-10), 17);
        // Contraction after an expansion must not retain the previous eigenvalue.
        check_value(hprlp_estimate_sieved_lambda(workspace, base.matrix, nullptr, 5000, 1e-10), 9);
        DeviceMatrix empty(0, 2, {0}, {}, {});
        check_value(hprlp_estimate_sieved_lambda(workspace, empty.matrix, &delta.matrix, 5000, 1e-10), 16);
        check_value(hprlp_estimate_sieved_lambda(workspace, empty.matrix), 0);
        const auto limited = hprlp_estimate_sieved_lambda(workspace, base.matrix, nullptr, 1, 1e-15);
        require(limited.status == HPRLP_sieved_lambda_status::IterationLimit &&
                std::isnan(limited.value), "unfinished estimate was published");
        double values[2];
        CUDA_CHECK(cudaMemcpy(values, base.matrix.value, sizeof(values), cudaMemcpyDeviceToHost));
        require(values[0] == 3 && values[1] == 1, "borrowed matrix was changed");
    }
    {
        // Non-diagonal reference: eigenvalues of [[17,2],[2,13]].
        DeviceMatrix base(2, 2, {0, 2, 3}, {0, 1, 1}, {1, 2, 3});
        DeviceMatrix delta(1, 2, {0, 1}, {0}, {4});
        check_value(hprlp_estimate_sieved_lambda(workspace, base.matrix, &delta.matrix, 5000, 1e-10),
                    15 + std::sqrt(8.0));
        DeviceMatrix small(2, 2, {0, 1, 2}, {0, 1}, {3e-6, 1e-6});
        check_value(hprlp_estimate_sieved_lambda(workspace, small.matrix, nullptr, 5000, 1e-8), 9e-12);
        DeviceMatrix changed_dimension(1, 3, {0, 3}, {0, 1, 2}, {1, 2, 3});
        check_value(hprlp_estimate_sieved_lambda(workspace, changed_dimension.matrix), 14);
        require(hprlp_estimate_sieved_lambda(workspace, base.matrix, &changed_dimension.matrix).status ==
                HPRLP_sieved_lambda_status::Invalid, "incompatible delta was accepted");
        DeviceMatrix invalid(1, 2, {0, 1}, {0}, {NAN});
        require(hprlp_estimate_sieved_lambda(workspace, invalid.matrix).status ==
                HPRLP_sieved_lambda_status::Invalid, "nonfinite operator was accepted");
    }
    {
        // A known diagonal spectrum distinguishes the old 50-step cap from
        // the 100-step candidate without benefiting from a previous estimate.
        DeviceMatrix close(2, 2, {0, 1, 2}, {0, 1}, {1.0, std::sqrt(0.95)});
        auto *cold = hprlp_create_sieved_lambda_workspace(stream);
        const auto limited = hprlp_estimate_sieved_lambda(
            cold, close.matrix, nullptr, 50, 1e-4);
        require(limited.status == HPRLP_sieved_lambda_status::IterationLimit &&
                limited.iterations == 50 && std::isnan(limited.value),
                "50-step budget published an unfinished spectrum");
        hprlp_free_sieved_lambda_workspace(cold);
        cold = hprlp_create_sieved_lambda_workspace(stream);
        const auto resolved = hprlp_estimate_sieved_lambda(
            cold, close.matrix, nullptr, 100, 1e-4);
        require(resolved.status == HPRLP_sieved_lambda_status::Converged &&
                resolved.iterations > 50 && resolved.iterations <= 100 &&
                std::abs(resolved.value - 1.0) < 1e-5,
                "100-step budget did not resolve the known spectrum from cold start");
        hprlp_free_sieved_lambda_workspace(cold);
    }
    {
        // A small spectral gap can need more than 100 iterations even for a
        // finite, well-conditioned operator. An unfinished estimate must not
        // become a metric; the reference budget can resolve the same support.
        DeviceMatrix close(2, 2, {0, 1, 2}, {0, 1}, {1.0, std::sqrt(0.99)});
        auto *slow = hprlp_create_sieved_lambda_workspace(stream);
        const auto limited = hprlp_estimate_sieved_lambda(
            slow, close.matrix, nullptr, 100, 1e-4);
        require(limited.status == HPRLP_sieved_lambda_status::IterationLimit &&
                limited.iterations == 100 && std::isnan(limited.value),
                "100-step limit must not publish an unfinished small-gap estimate");
        const auto resolved = hprlp_estimate_sieved_lambda(
            slow, close.matrix, nullptr, 5000, 1e-4);
        require(resolved.status == HPRLP_sieved_lambda_status::Converged &&
                std::abs(resolved.value - 1.0) < 1e-5,
                "reference power budget did not resolve the small-gap spectrum");
        hprlp_free_sieved_lambda_workspace(slow);
    }
    for (bool wide_columns : {false, true}) {
        DeviceMatrix base(2, 2, {0, 2, 3}, {0, 1, 1}, {1, 2, 3});
        DeviceMatrix delta(1, 2, {0, 1}, {0}, {4});
        base.widen({0, 2, 3}, {0, 1, 1}, wide_columns);
        delta.widen({0, 1}, {0}, wide_columns);
        check_value(hprlp_estimate_sieved_lambda(workspace, base.matrix, &delta.matrix, 5000, 1e-10),
                    15 + std::sqrt(8.0));
    }
    hprlp_free_sieved_lambda_workspace(workspace);
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::cout << "sieved lambda tests passed\n";
}
