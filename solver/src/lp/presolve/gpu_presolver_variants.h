#pragma once
#include "gpu_presolver_integration.h"

// Optional speculative solve owned by this thread's solve() call. The source
// model remains immutable. A rejected trial reruns on the unmodified upload.
struct HprlpFaceHook {
    void *context;
    void (*prepare)(void *, const LP_info_gpu &);
    hprlp::row_sparsify::Validation (*restore)(void *, const LP_info_gpu *, double *, double *, double *);
    bool active = false;
    bool keep_reduced = false;
    double *x = nullptr, *y = nullptr, *z = nullptr;
};

inline thread_local HprlpFaceHook *hprlp_face_hook = nullptr;

inline bool hprlp_active_face() {
    return hprlp_face_hook && hprlp_face_hook->active;
}

// Internal optional terminal certificate on the original, read-only CSR.
// Failure must leave the ordinary presolver input and output untouched.
using HprlpCertificateAttempt = bool (*)(const LP_info_cpu *, const LP_info_gpu &, const HPRLP_parameters *,
                                         HprlpGpuPresolveTerminal &);
bool hprlp_run_with_certificate(const LP_info_cpu *model, const HPRLP_parameters *param,
                                LP_info_gpu *reduced_model, void **handle_out, HPRLP_FLOAT *presolve_time,
                                HPRLP_FLOAT *folding_time,
                                std::chrono::steady_clock::time_point *first_device_ready,
                                bool defer_device_preparation, bool *poisson_applied,
                                HprlpGpuPresolveStatus *status, HprlpGpuPresolveTerminal *terminal,
                                HprlpCertificateAttempt attempt);

// Borrow a normal pair without handing the presolver the iteration buffers.
// False requests the existing terminal path, e.g. for a one-use recovery.
struct HprlpBorrowedPair {
    double *x, *y, *z;
    void *context = nullptr;
    bool (*keep)(void*, const HPRLP_solution_summary&) = nullptr;
};
bool hprlp_check_pair(const HprlpBorrowedPair&, void*, const LP_info_cpu*,
                      HPRLP_results*, hprlp::row_sparsify::Validation*);

// No dependency-owned structures cross this boundary. Postsolve and release
// always use the function table that created the opaque implementation handle.
struct HprlpGpuPresolverBackend {
    int index_bits;
    decltype(&run_embedded_gpu_presolve) host;
    decltype(&hprlp_run_with_certificate) device;
    decltype(&apply_embedded_gpu_postsolve) postsolve;
    decltype(&gpu_postsolve_and_validate_original_kkt) validate;
    decltype(&free_embedded_gpu_presolver) release;
    decltype(&evict_embedded_gpu_presolve_original) evict_original;
    decltype(&gpu_postsolve_and_validate_device_kkt) validate_device;
    decltype(&hprlp_check_pair) check_pair;
};

const HprlpGpuPresolverBackend &hprlp_gpu_presolver_backend32();
const HprlpGpuPresolverBackend &hprlp_gpu_presolver_backend64();
