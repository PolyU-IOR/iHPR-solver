#include "poisson_test_fixture.hpp"
#include "../../../src/lp/state/solver.hpp"
#include "../../../src/lp/presolve/poisson_presolve.h"
#include "../../../src/lp/presolve/gpu_presolver_variants.h"
#include "../../../src/lp/presolve/row_sparsify_device.h"
#include "../../../src/lp/state/preprocessing/preprocess.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <thread>
#include <vector>

namespace rs = hprlp::row_sparsify;
namespace pp = hprlp::poisson;
using Host = std::unique_ptr<LP_info_cpu, rs::ModelDeleter>;

void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

void check(cudaError_t e) {
    require(e == cudaSuccess, cudaGetErrorString(e));
}

struct Device {
    LP_info_gpu model{};

    ~Device() { free_lp_info_on_error(&model); }
};

template <class T> std::vector<T> download(const T *p, std::size_t n) {
    std::vector<T> out(n);
    check(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

using hprlp_test::poisson::Fixture;
using hprlp_test::poisson::temperature;
using hprlp_test::poisson::inverse_entry;

double *host_copy(const std::vector<double> &x) {
    auto *p = static_cast<double *>(std::malloc(x.size() * sizeof(double)));
    require(p, "malloc");
    std::copy(x.begin(), x.end(), p);
    return p;
}

void release(HPRLP_results &r) {
    std::free(r.x);
    std::free(r.y);
    std::free(r.z);
    r.x = r.y = r.z = nullptr;
}

void reference_and_postsolve() {
    for (int q : {1, 2, 4, 5})
        for (bool wide : {false, true}) {
            Fixture f(q, wide);
            Device original, reduced;
            rs::upload_raw_device(f.host.get(), &original.model);
            rs::prepare_resident_model(&original.model);
            auto before = download(original.model.A->value, 8 * f.m);
            auto state = pp::presolve(&original.model, &reduced.model);
            require(bool(state), "eligible fixture rejected");
            require(reduced.model.m == int(f.obs.size()) && reduced.model.n == int(f.src.size()),
                    "reduced dimensions");
            auto values = download(reduced.model.A->value, f.response.size());
            for (std::size_t i = 0; i < values.size(); ++i)
                require(std::abs(values[i] - f.response[i]) < 1e-14,
                        "Green response differs from finite sine inverse");
            require(reduced.model.obj_constant == 3.5, "objective constant lost");
            HPRLP_results r{};
            r.x = host_copy(f.x);
            r.y = host_copy(f.y);
            r.z = host_copy(f.z);
            require(pp::postsolve(*state, &original.model, &r), "postsolve failed");
            auto kkt = rs::validate_original(f.host.get(), r);
            require(kkt.passed(1e-10), "independent original CPU KKT failed");
            require(rs::validate_host_vectors_on_device_model(&original.model, r).passed(1e-10),
                    "raw GPU KKT failed");
            for (int i = 0; i < f.m; ++i) {
                double t = 0, y = 0;
                for (int j = 0; j < int(f.src.size()); ++j)
                    t += inverse_entry(i, f.src[j], q, f.scale) * f.x[j];
                for (int j = 0; j < int(f.obs.size()); ++j)
                    y += inverse_entry(i, f.obs[j], q, f.scale) * f.y[j];
                require(std::abs(r.x[temperature(i, q)] - t) < 1e-13, "primal inverse mismatch");
                require(std::abs(r.y[i] - y) < 1e-13, "dual inverse mismatch");
            }
            r.x[temperature(f.obs[0], q)] += 0.1;
            require(!rs::validate_host_vectors_on_device_model(&original.model, r).passed(1e-6),
                    "corrupted candidate was certified");
            require(download(original.model.A->value, 8 * f.m) == before, "input mutated");
            release(r);
        }
    std::cout << "POISSON_REFERENCE_POSTSOLVE_32_64 PASS\n";
}

void gates() {
    for (int which = 0; which < 10; ++which) {
        Fixture f(4);
        if (which == 0) f.host->A->value[0] += 1e-10;
        if (which == 1) f.host->c[temperature(2, 4)] = 1e-30;
        if (which == 2) f.host->l[0] = f.host->u[0] = 1;
        if (which == 3) f.host->l[temperature(3, 4)] = 0;
        if (which == 4) f.host->AL[5] = f.host->AU[5] = 1;
        if (which == 5) f.host->l[f.nt + 2] = f.host->u[f.nt + 2] = 1;
        if (which == 6) f.host->A->colIndex[1] = f.host->A->colIndex[2];
        if (which == 7) f.host->c[f.nt] = NAN;
        if (which == 8) setenv("HPRLP_POISSON_PRESOLVE", "0", 1);
        if (which == 9)
            for (int i : f.obs) {
                f.host->l[temperature(i, 4)] = -INFINITY;
                f.host->u[temperature(i, 4)] = INFINITY;
            }
        Device original, reduced;
        rs::upload_raw_device(f.host.get(), &original.model);
        auto state = pp::presolve(&original.model, &reduced.model);
        require(!state && !reduced.model.A, "ineligible/off stage changed output");
        unsetenv("HPRLP_POISSON_PRESOLVE");
    }
    std::cout << "POISSON_STRUCTURAL_GATES PASS\n";
}

void reloaded_adapter() {
    Fixture f(4, false, true);
    HPRLP_parameters p;
    p.stop_tol = 1e-6;
    for (bool folding_enabled : {false, true})
        for (bool csr_only : {false, true})
            for (const auto *backend :
                 {&hprlp_gpu_presolver_backend32(), &hprlp_gpu_presolver_backend64()}) {
                p.enable_gpu_folding = folding_enabled;
                Device reduced;
                void *handle = nullptr;
                bool applied = false;
                double seconds = 0, folding = 0;
                require(backend->device(f.host.get(), &p, &reduced.model, &handle, &seconds, &folding,
                                        nullptr, csr_only, &applied, nullptr, nullptr, nullptr),
                        "adapter device reduction failed");
                std::unique_ptr<void, decltype(backend->release)> owner(handle, backend->release);
                require(applied && seconds > 0 && folding == 0,
                        "successful Poisson Startup must continue Main without folding");
                const auto released = backend->evict_original(handle, f.host.get());
                require((csr_only ? released == 0 : released > 0) &&
                            backend->evict_original(handle, f.host.get()) == 0,
                        "native early/late eviction lifetime");
                const auto &d = reduced.model;
                auto ptr = download(d.A->rowPtr, d.m + 1), ids = download(d.A->colIndex, d.A->numElements);
                auto a = download(d.A->value, d.A->numElements), al = download(d.AL, d.m),
                     au = download(d.AU, d.m);
                auto l = download(d.l, d.n), u = download(d.u, d.n), c = download(d.c, d.n);
                Host reduced_host(create_model_from_arrays_with_obj_constant(
                    d.m, d.n, a.size(), ptr.data(), ids.data(), a.data(), al.data(), au.data(), l.data(),
                    u.data(), c.data(), d.obj_constant, false));
                free_lp_info(&reduced.model);
                reduced.model = {};
                HPRLP_parameters inner = p;
                inner.use_presolve = false;
                inner.presolver = HPRLP_PRESOLVER_NONE;
                inner.time_limit = 10;
                inner.print_debug_info = false;
                auto r = solve(reduced_host.get(), &inner);
                require(!std::strcmp(r.status, "OPTIMAL"), "response solve failed");
                rs::Validation validation;
                require(backend->validate_device(&r, f.host.get(), handle, &p, &validation),
                        "reloaded native postsolve failed");
                require(validation.passed(p.stop_tol), "reloaded native raw KKT failed");
                require(rs::validate_original(f.host.get(), r).passed(p.stop_tol),
                        "reloaded independent original KKT failed");
                release(r);
            }
    std::cout << "POISSON_STARTUP_MAIN_FOLDING_RELOAD_32_64 PASS\n";
}

void tiny_response_coefficients() {
    Fixture f(4, false, true, 7.25e9, 1e8);
    HPRLP_parameters p;
    p.stop_tol = 1e-6;
    require(*std::max_element(f.response.begin(), f.response.end()) < 1e-10,
            "tiny Green coefficient fixture is not below the ordinary zero threshold");
    for (bool folding_enabled : {false, true})
        for (const auto *backend : {&hprlp_gpu_presolver_backend32(), &hprlp_gpu_presolver_backend64()}) {
            p.enable_gpu_folding = folding_enabled;
            Device reduced;
            void *handle = nullptr;
            bool applied = false;
            double seconds = 0, folding = 0;
            require(backend->device(f.host.get(), &p, &reduced.model, &handle, &seconds, &folding, nullptr,
                                    true, &applied, nullptr, nullptr, nullptr),
                    "nonzero Green coefficients were dropped and a feasible response was rejected");
            std::unique_ptr<void, decltype(backend->release)> owner(handle, backend->release);
            require(applied && reduced.model.A->numElements > 0, "tiny response lost its coefficients");
        }
    std::cout << "POISSON_TINY_COEFFICIENT_MAIN_FOLDING_32_64 PASS\n";
}

void empty_response_fallback() {
    Fixture f(4);
    HPRLP_parameters p;
    p.stop_tol = 1e-6;
    for (const auto *backend : {&hprlp_gpu_presolver_backend32(), &hprlp_gpu_presolver_backend64()}) {
        Device reduced;
        void *handle = nullptr;
        bool applied = true;
        double seconds = 0, folding = 0;
        require(!backend->device(f.host.get(), &p, &reduced.model, &handle, &seconds, &folding, nullptr,
                                 true, &applied, nullptr, nullptr, nullptr),
                "fully eliminated response should follow existing empty-model fallback");
        require(!handle && !applied, "failed handoff retained a Poisson applied flag or handle");
    }
    std::cout << "POISSON_EMPTY_RESPONSE_FALLBACK PASS\n";
}

void solve_pipeline() {
    Fixture f(4, false, true);
    HPRLP_parameters p;
    p.stop_tol = 1e-6;
    p.time_limit = 30;
    p.print_debug_info = false;
    for (bool on : {true, false}) {
        if (!on) setenv("HPRLP_POISSON_PRESOLVE", "0", 1);
        auto r = solve(f.host.get(), &p);
        const bool passed = rs::validate_original(f.host.get(), r).passed(p.stop_tol);
        if (on) {
            require(!std::strcmp(r.status, "OPTIMAL"), "native solve did not converge");
            require(passed, "solve original KKT");
        } else {
            // Recovery can amplify the stopping error without changing the
            // inner status. Check the original KKT separately.
            require(!std::strcmp(r.status, "OPTIMAL"), "off path changed the inner status");
            std::cout << "POISSON_OFF_BASELINE_STATUS " << r.status << " original_kkt_pass=" << passed
                      << '\n';
        }
        release(r);
        unsetenv("HPRLP_POISSON_PRESOLVE");
    }
    // A truncated reduced solve still reconstructs correctly sized original vectors.
    p.max_iter = 0;
    auto r = solve(f.host.get(), &p);
    require(std::strcmp(r.status, "OPTIMAL"), "iteration limit mislabeled");
    require(r.x && r.y && r.z, "iteration limit lost postsolve vectors");
    release(r);
    p.max_iter = 10000;
    p.use_presolve = false;
    p.presolver = HPRLP_PRESOLVER_NONE;
    p.CUSPARSE_spmv = true;
    r = solve(f.host.get(), &p);
    require(!std::strcmp(r.status, "OPTIMAL") && rs::validate_original(f.host.get(), r).passed(p.stop_tol),
            "original no-presolve cuSPARSE comparison failed");
    release(r);
    // A positive finite sigma whose reciprocal overflows must stop before
    // launching an invalid pair and return the generic error status.
    p.fixed_sigma = std::numeric_limits<double>::denorm_min();
    r = solve(f.host.get(), &p);
    require(!std::strcmp(r.status, "ERROR") && r.iter == 0 && !r.x && !r.y && !r.z,
            "invalid numerical metric did not return ERROR without solution vectors");
    release(r);
    std::cout << "NATIVE_NUMERICAL_STATUS_PASS status=ERROR\n";
    std::cout << "POISSON_DEFAULT_OFF_LIMIT_PIPELINE PASS\n";
}

void capacity_fallback() {
    Fixture f(32);
    Device original, reduced;
    rs::upload_raw_device(f.host.get(), &original.model);
    check(cudaDeviceSynchronize());
    std::size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total));
    require(free > 64 * 1024 * 1024, "insufficient capacity for isolated OOM test");
    void *reserve = nullptr;
    check(cudaMalloc(&reserve, free - 2 * 1024 * 1024));
    auto *original_values = original.model.A->value;
    auto state = pp::presolve(&original.model, &reduced.model);
    check(cudaFree(reserve));
    require(!state && !reduced.model.A && original.model.A->value == original_values,
            "capacity fallback changed input/output");
    check(cudaDeviceSynchronize());
    state = pp::presolve(&original.model, &reduced.model);
    require(bool(state), "stage did not recover after capacity returned");
    std::cout << "POISSON_CAPACITY_ROLLBACK_AND_RETRY PASS\n";
}

void certificate_failure_returns_directly(bool cpu_rows=false) {
    if (cpu_rows) setenv("HPRLP_ROW_SPARSIFY","cpu",1);
    Fixture f(4, false, true);
    // Large primal magnitudes make absolute original-row/box error visible
    // even when the scaled one-row reduced LP reaches its stopping tolerance.
    // This is a numerical stress case, not an injected production failure.
    for (int j = 0; j < f.n; ++j) {
        if (std::isfinite(f.host->l[j])) f.host->l[j] *= 1e12;
        if (std::isfinite(f.host->u[j])) f.host->u[j] *= 1e12;
    }
    HPRLP_parameters p;
    p.stop_tol = 1e-6;
    p.time_limit = 30;
    p.max_iter = 10000;
    p.print_debug_info = true; // This check inspects detailed pipeline diagnostics.
    static constexpr char warning[] = "Warning: raw GPU original KKT check failed";

    struct PostsolveLogBuffer : std::stringbuf {
        bool delayed = false;

        std::streamsize xsputn(const char *data, std::streamsize size) override {
            if (!delayed &&
                std::string(data, static_cast<std::size_t>(size)).find(warning) != std::string::npos) {
                delayed = true;
                // Make postsolve latency larger than the summary's rounding
                // quantum without changing solver work or production hooks.
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            return std::stringbuf::xsputn(data, size);
        }
    } buffer;

    std::ostream log(&buffer);

    struct Capture {
        std::streambuf *old;

        explicit Capture(std::ostream &output) : old(std::cout.rdbuf(output.rdbuf())) {}

        ~Capture() { std::cout.rdbuf(old); }
    };

    HPRLP_results r{};
    {
        Capture capture(log);
        r = solve(f.host.get(), &p);
    }
    const auto output = buffer.str();
    std::cout << output;
    if (cpu_rows) {
        const auto first=output.find("POISSON_GPU applied=1");
        require(output.find("ROW_SPARSIFY backend=cpu")!=std::string::npos &&
                output.find("changed_rows=0")!=std::string::npos &&
                first!=std::string::npos && output.find("POISSON_GPU applied=1",first+1)==std::string::npos,
                "expected one Poisson reduction after the CPU screen found no rows");
        require(!std::strcmp(r.status,"POSTSOLVE_FAILED") && r.x && r.y && r.z &&
                !rs::validate_original(f.host.get(),r).passed(p.stop_tol),
                "CPU screen bypassed the original-model check or lost the point");
        release(r);
        std::cout << "CPU_SCREEN_CERTIFICATE_FAILURE PASS\n";
        return;
    }
    const std::string entry = "GPU presolve input: CSR only;";
    const auto first = output.find(entry);
    require(first != std::string::npos && output.find(entry, first + entry.size()) == std::string::npos,
            "certificate failure started another presolve");
    require(output.find("POISSON_GPU applied=1") != std::string::npos,
            "certificate failure fixture did not use Poisson");
    require(output.find("fallback=postsolve_certificate") == std::string::npos,
            "certificate failure triggered a retry");
    require(!std::strcmp(r.status, "POSTSOLVE_FAILED") && r.x && r.y && r.z &&
                !rs::validate_original(f.host.get(), r).passed(p.stop_tol),
            "failed original certificate did not reject optimality or lost diagnostic vectors");
    const auto summary = output.find("=== Solution Summary ===");
    const auto validation = output.find(warning);
    require(summary != std::string::npos && validation != std::string::npos && summary < validation &&
                output.find("=== Solution Summary ===", summary + 1) == std::string::npos,
            "summary must be printed once before original-model validation");
    require(r.timing.total_time >= r.timing.solve_time, "invalid solve timing");
    std::ostringstream expected_time;
    expected_time << "Total Time: " << std::fixed << std::setprecision(2) << r.timing.total_time
                  << " seconds\n";
    require(buffer.delayed, "postsolve timing fixture did not reach original KKT validation");
    require(output.find(expected_time.str(), summary) != std::string::npos,
            "returned total_time includes work after the printed termination checkpoint");
    std::cout << "NATIVE_SUMMARY_TOTAL_TIME_PASS postsolve_delay_ms=50 api_total=" << std::setprecision(17)
              << r.timing.total_time << '\n';
    release(r);
    std::cout << "POISSON_CERTIFICATE_FAILURE_NO_RETRY PASS\n";
}

int main(int argc, char **argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    try {
        unsetenv("HPRLP_POISSON_PRESOLVE");
        if (argc == 2 && !std::strcmp(argv[1], "--capacity"))
            capacity_fallback();
        else if (argc == 2 && !std::strcmp(argv[1], "--certificate-failure"))
            certificate_failure_returns_directly();
        else if (argc == 2 && !std::strcmp(argv[1], "--cpu-certificate-failure"))
            certificate_failure_returns_directly(true);
        else if (argc == 2 && !std::strcmp(argv[1], "--algebra-only")) {
            reference_and_postsolve();
            gates();
            reloaded_adapter();
            tiny_response_coefficients();
            empty_response_fallback();
        } else {
            reference_and_postsolve();
            gates();
            reloaded_adapter();
            tiny_response_coefficients();
            empty_response_fallback();
            solve_pipeline();
            certificate_failure_returns_directly();
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
