#include "../../../src/lp/state/solver.hpp"
#include "../../../src/lp/presolve/gpu_presolver_variants.h"
#include "../../../src/lp/state/preprocessing/preprocess.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

struct Capture {
    std::ostringstream log;
    std::streambuf *old;

    Capture() : old(std::cout.rdbuf(log.rdbuf())) {}

    ~Capture() { std::cout.rdbuf(old); }
};

void check_unconfirmed_unbounded(const HPRLP_parameters &settings) {
    // An empty improving column stops Cleanup after its fixed-column commit;
    // a coupled bounded block remains nonempty and must be handed to HPR.
    const int ptr[] = {0, 4, 8}, col[] = {0, 1, 2, 3, 0, 1, 2, 3};
    const double a[] = {1, 2, 3, 1, 2, 3, 4, -1}, al[] = {.25, -.5}, au[] = {.5, -.25},
                 l[] = {-1, -1, -1, .375, 0}, u[] = {1, 1, 1, .375, INFINITY}, c[] = {1, 2, 3, 2, -1};
    std::unique_ptr<LP_info_cpu, decltype(&free_model)> model(
        create_model_from_arrays(2, 5, 8, ptr, col, a, al, au, l, u, c), free_model);
    require(bool(model), "unbounded-direction model creation");
    auto p = settings;
    p.max_iter = 0;
    for (const auto *backend : {&hprlp_gpu_presolver_backend32(), &hprlp_gpu_presolver_backend64()}) {
        for (bool device : {false, true}) {
            HprlpGpuPresolveStatus status = HprlpGpuPresolveStatus::Reduced;
            void *handle = nullptr;
            double seconds = 0, fold = 0;
            LP_info_gpu d{};
            LP_info_cpu h{};
            const bool ok =
                device ? backend->device(model.get(), &p, &d, &handle, &seconds, &fold, nullptr, true,
                                         nullptr, &status, nullptr, nullptr)
                       : backend->host(model.get(), &p, &h, &handle, &seconds, &fold, &status, nullptr);
            require(ok && status == HprlpGpuPresolveStatus::Reduced && handle,
                    "unverified direction did not retain a reduced-model handoff");
            if (device) {
                require(d.m == 2 && d.n == 4 && d.A->numElements == 6 && d.obj_constant == .75,
                        "retained device model empty");
                free_lp_info(&d);
            } else {
                require(h.m == 2 && h.n == 4 && h.A->numElements == 6 && h.obj_constant == .75,
                        "retained host model empty");
                free_lp_info_cpu(&h);
            }
            backend->release(handle);
        }
    }
    HPRLP_results r{};
    std::string log;
    {
        Capture capture;
        r = solve(model.get(), &p);
        log = capture.log.str();
    }
    const bool retained = std::strcmp(r.status, "ITER_LIMIT") == 0 && r.x && r.y && r.z && r.x[3] == .375 &&
                          log.find("retaining committed presolved model") != std::string::npos &&
                          log.find("original-model fallback") == std::string::npos;
    std::free(r.x);
    std::free(r.y);
    std::free(r.z);
    require(retained, "unverified direction did not solve the retained model");
}

// The box optimum already satisfies all rows. The original upload can
// be released before returning, while the host model and point stay valid.
void check_original_certificate(const HPRLP_parameters &settings) {
    constexpr int n = 1024;
    std::vector<int> ptr(n + 1), col(n);
    std::iota(ptr.begin(), ptr.end(), 0);
    std::iota(col.begin(), col.end(), 0);
    std::vector<double> a(n, 1.), lower(n, 0.), upper(n, 1.), cost(n, 0.);
    cost[0] = -1.;
    std::unique_ptr<LP_info_cpu, decltype(&free_model)> model(
        create_model_from_arrays(n, n, n, ptr.data(), col.data(), a.data(), lower.data(), upper.data(),
                                 lower.data(), upper.data(), cost.data()),
        free_model);
    require(bool(model), "certificate model creation");
    for (int pass = 0; pass < 2; ++pass) {
        Capture capture;
        auto result = solve(model.get(), &settings);
        bool valid = !std::strcmp(result.status, "OPTIMAL") && result.iter == 0 &&
                     result.timing.setup_time == 0 && result.x && result.y && result.z &&
                     result.primal_obj == -1. && result.residuals <= settings.stop_tol &&
                     capture.log.str().find("box segment certificate") != std::string::npos;
        for (int j = 0; valid && j < n; ++j)
            valid = result.x[j] == (j == 0 ? 1. : 0.) && result.y[j] == 0. && result.z[j] == cost[j];
        std::free(result.x);
        std::free(result.y);
        std::free(result.z);
        require(valid && cudaGetLastError() == cudaSuccess, "original certificate or repeated solve failed");
    }
}

void check_eliminated(const HPRLP_parameters &settings) {
    const int ptr[] = {0, 1}, col[] = {0};
    const double a[] = {1}, al[] = {.375}, au[] = {.375}, l[] = {.375}, u[] = {.375}, c[] = {2};
    std::unique_ptr<LP_info_cpu, decltype(&free_model)> model(
        create_model_from_arrays_with_obj_constant(1, 1, 1, ptr, col, a, al, au, l, u, c, .125),
        free_model);
    require(bool(model), "eliminated model creation");
    for (const auto *backend : {&hprlp_gpu_presolver_backend32(), &hprlp_gpu_presolver_backend64()}) {
        for (bool device : {false, true}) {
            HprlpGpuPresolveStatus status = HprlpGpuPresolveStatus::Failed;
            HprlpGpuPresolveTerminal terminal;
            void *handle = nullptr;
            double seconds = 0, fold = 0;
            LP_info_gpu d{};
            LP_info_cpu h{};
            const bool ok = device ? backend->device(model.get(), &settings, &d, &handle, &seconds, &fold,
                                                     nullptr, true, nullptr, &status, &terminal, nullptr)
                                   : backend->host(model.get(), &settings, &h, &handle, &seconds, &fold,
                                                   &status, &terminal);
            auto &r = terminal.result;
            const bool valid =
                !ok && !handle && !d.A && !h.A && status == HprlpGpuPresolveStatus::Optimal &&
                !std::strcmp(r.status, "OPTIMAL") && r.iter == 0 && r.x && r.y && r.z && r.x[0] == .375 &&
                r.primal_obj == .875 && terminal.summary.valid && r.residuals <= settings.stop_tol;
            std::free(r.x);
            std::free(r.y);
            std::free(r.z);
            require(valid, "eliminated LP did not recover a certified original optimum");
        }
    }
    HPRLP_results r = solve(model.get(), &settings);
    const bool valid = !std::strcmp(r.status, "OPTIMAL") && r.iter == 0 && r.x && r.x[0] == .375 &&
                       r.primal_obj == .875 && r.timing.setup_time == 0 && r.timing.solve_time == 0;
    std::free(r.x);
    std::free(r.y);
    std::free(r.z);
    require(valid, "eliminated LP launched core solve");
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    try {
        const int ptr[] = {0, 1}, col[] = {0};
        const double a[] = {1}, al[] = {2}, au[] = {INFINITY}, l[] = {0}, u[] = {1}, c[] = {0};
        std::unique_ptr<LP_info_cpu, decltype(&free_model)> model(
            create_model_from_arrays(1, 1, 1, ptr, col, a, al, au, l, u, c), free_model);
        require(bool(model), "model creation");
        HPRLP_parameters p;
        p.print_debug_info = true;
        check_original_certificate(p);
        for (bool folding : {false, true}) {
            p.enable_gpu_folding = folding;
            for (const auto *backend :
                 {&hprlp_gpu_presolver_backend32(), &hprlp_gpu_presolver_backend64()}) {
                for (bool device : {false, true}) {
                    HprlpGpuPresolveStatus status = HprlpGpuPresolveStatus::Reduced;
                    void *handle = nullptr;
                    double seconds = 0, fold = 0;
                    LP_info_gpu d{};
                    LP_info_cpu h{};
                    bool ok = device ? backend->device(model.get(), &p, &d, &handle, &seconds, &fold,
                                                       nullptr, true, nullptr, &status, nullptr, nullptr)
                                     : backend->host(model.get(), &p, &h, &handle, &seconds, &fold, &status,
                                                     nullptr);
                    require(!ok && status == HprlpGpuPresolveStatus::Infeasible && !handle && !d.A && !h.A,
                            "terminal status lost or allocated a handoff");
                }
            }
            HPRLP_results r{};
            std::string log;
            {
                Capture capture;
                r = solve(model.get(), &p);
                log = capture.log.str();
            }
            require(!std::strcmp(r.status, "INFEASIBLE") && r.iter == 0 && !r.x && !r.y && !r.z,
                    "solver did not terminate on infeasibility");
            require(r.timing.setup_time == 0 && r.timing.power_iteration_time == 0 &&
                        r.timing.solve_time == 0,
                    "terminal presolve launched core solve");
            require(log.find("Status: INFEASIBLE") != std::string::npos &&
                        log.find("original-model fallback") == std::string::npos,
                    "terminal reporting fell back");
            check_unconfirmed_unbounded(p);
            check_eliminated(p);
        }
        HprlpGpuPresolveStatus status = HprlpGpuPresolveStatus::Infeasible;
        LP_info_gpu d{};
        void *handle = nullptr;
        double seconds = 0, fold = 0;
        require(!run_embedded_gpu_presolve_device(nullptr, &p, &d, &handle, &seconds, &fold, nullptr, false,
                                                  nullptr, &status, nullptr) &&
                    status == HprlpGpuPresolveStatus::Failed,
                "invalid input confused with infeasibility");
        std::cout << "GPU_PRESOLVE_TERMINAL_STATUS_32_64 PASS\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
