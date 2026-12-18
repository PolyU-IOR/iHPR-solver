#include "gpu_presolver_variants.h"

#include <iostream>
#include <limits>
#include <memory>
#include <new>

namespace {
struct DispatchHandle {
    const HprlpGpuPresolverBackend *backend;
    void *implementation = nullptr;
    ~DispatchHandle() { if (implementation) backend->release(implementation); }
};

const HprlpGpuPresolverBackend& select_backend(const LP_info_cpu *model) {
    return embedded_gpu_presolver_index_bits(model) == 64
        ? hprlp_gpu_presolver_backend64() : hprlp_gpu_presolver_backend32();
}

template<class Run>
bool dispatch(const LP_info_cpu *model, void **handle_out, Run run) {
    if (handle_out) *handle_out = nullptr;
    if (!handle_out || embedded_gpu_presolver_index_bits(model) == 0) return false;
    const auto& backend = select_backend(model);
    std::unique_ptr<DispatchHandle> owner(new (std::nothrow) DispatchHandle{&backend});
    if (!owner) return false;
    std::cout << "GPU-Preprocessor automatic index width: int" << backend.index_bits
              << " (original nnz=" << model->A->numElements << ")\n";
    if (!run(backend, &owner->implementation)) return false;
    *handle_out = owner.release();
    return true;
}
}

bool embedded_gpu_presolver_supports_wide() { return true; }

int embedded_gpu_presolver_index_bits(const LP_info_cpu *model) {
    if (!model || !model->A || model->A->numElements < 0) return 0;
    return model->A->numElements > std::numeric_limits<std::int32_t>::max() ? 64 : 32;
}

bool run_embedded_gpu_presolve(const LP_info_cpu *model,
                               const HPRLP_parameters *param,
                               LP_info_cpu *reduced_model,
                               void **handle_out,
                               HPRLP_FLOAT *presolve_time,
                               HPRLP_FLOAT *folding_time,
                               HprlpGpuPresolveStatus *status,
                               HprlpGpuPresolveTerminal *terminal) {
    if (status) *status = HprlpGpuPresolveStatus::Failed;
    if (presolve_time) *presolve_time = 0;
    if (folding_time) *folding_time = 0;
    return dispatch(model, handle_out, [&](const auto& backend, void **implementation) {
        return backend.host(model, param, reduced_model, implementation, presolve_time, folding_time, status, terminal);
    });
}

bool run_embedded_gpu_presolve_device(const LP_info_cpu *model,
                                      const HPRLP_parameters *param,
                                      LP_info_gpu *reduced_model,
                                      void **handle_out,
                                      HPRLP_FLOAT *presolve_time,
                                      HPRLP_FLOAT *folding_time,
                                      std::chrono::steady_clock::time_point *first_device_ready,
                                      bool defer_device_preparation,
                                      bool *poisson_applied,
                                      HprlpGpuPresolveStatus *status,
                                      HprlpGpuPresolveTerminal *terminal) {
    return hprlp_run_with_certificate(model, param, reduced_model, handle_out, presolve_time, folding_time,
                                      first_device_ready, defer_device_preparation, poisson_applied, status,
                                      terminal, nullptr);
}

bool hprlp_run_with_certificate(const LP_info_cpu *model, const HPRLP_parameters *param,
                                LP_info_gpu *reduced_model, void **handle_out, HPRLP_FLOAT *presolve_time,
                                HPRLP_FLOAT *folding_time,
                                std::chrono::steady_clock::time_point *first_device_ready,
                                bool defer_device_preparation, bool *poisson_applied,
                                HprlpGpuPresolveStatus *status, HprlpGpuPresolveTerminal *terminal,
                                HprlpCertificateAttempt attempt) {
    if (status) *status = HprlpGpuPresolveStatus::Failed;
    if (presolve_time) *presolve_time = 0;
    if (folding_time) *folding_time = 0;
    if (first_device_ready) *first_device_ready = {};
    if (poisson_applied) *poisson_applied = false;
    return dispatch(model, handle_out, [&](const auto &backend, void **implementation) {
        return backend.device(model, param, reduced_model, implementation, presolve_time, folding_time,
                              first_device_ready, defer_device_preparation, poisson_applied, status,
                              terminal, attempt);
    });
}

bool apply_embedded_gpu_postsolve(HPRLP_results *result, void *handle, int m, int n) {
    if (!handle) return false;
    auto& owner = *static_cast<DispatchHandle*>(handle);
    return owner.backend->postsolve(result, owner.implementation, m, n);
}

bool gpu_postsolve_and_validate_original_kkt(HPRLP_results *result,
                                             const LP_info_cpu *original,
                                             void *handle,
                                             const HPRLP_parameters *param,
                                             HPRLP_solution_summary *summary) {
    if (!handle) return false;
    auto& owner = *static_cast<DispatchHandle*>(handle);
    return owner.backend->validate(result, original, owner.implementation, param, summary);
}

bool gpu_postsolve_and_validate_device_kkt(HPRLP_results* result,const LP_info_cpu* original,void* handle,
                                           const HPRLP_parameters* param,hprlp::row_sparsify::Validation* output) {
    if(!handle) return false;
    auto& owner=*static_cast<DispatchHandle*>(handle);
    return owner.backend->validate_device(result,original,owner.implementation,param,output);
}

bool hprlp_check_pair(const HprlpBorrowedPair& pair, void* handle, const LP_info_cpu* model,
                      HPRLP_results* result, hprlp::row_sparsify::Validation* check) {
    if (!handle) return false;
    auto& owner=*static_cast<DispatchHandle*>(handle);
    return owner.backend->check_pair(pair,owner.implementation,model,result,check);
}

void free_embedded_gpu_presolver(void *handle) { delete static_cast<DispatchHandle*>(handle); }

std::size_t evict_embedded_gpu_presolve_original(void *handle,
                                                const LP_info_cpu *original_model) {
    if (!handle) return 0;
    auto& owner = *static_cast<DispatchHandle*>(handle);
    return owner.backend->evict_original(owner.implementation, original_model);
}
