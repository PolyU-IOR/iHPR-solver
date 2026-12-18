#ifndef HPRLP_ROW_SPARSIFY_DEVICE_H
#define HPRLP_ROW_SPARSIFY_DEVICE_H
#include "row_sparsify.h"

namespace hprlp { namespace row_sparsify {
struct DeviceState;
struct DeviceReport {
    std::string reason = "off";
    std::int64_t old_nnz=0,new_nnz=0;
    int eligible_rows=0,candidate_pairs=0,changed_rows=0,max_depth=0;
    bool gpu_used=false;
    double screen_seconds=0,validation_seconds=0,materialize_seconds=0,total_seconds=0;
};
struct DeviceStage {
    std::shared_ptr<DeviceState> state;
    DeviceReport report;
    bool changed() const {return bool(state);}
};
// Upload CSR positions and certify monotonicity/range on the GPU; no host scan.
// Returned allocation uses cudaMalloc and is released with cudaFree[Async].
void* upload_checked_offsets(const sparseMatrix*,int target_bytes);
// Raw input upload, without CPU transpose or CPU structural metadata scans.
void upload_raw_device(const LP_info_cpu*,LP_info_gpu*);
// Fill absent transpose/metadata using only device arrays.
void prepare_resident_model(LP_info_gpu*);
// Internal transaction seam for optional GPU metadata builders/failure tests.
void prepare_resident_model_with_builders(LP_info_gpu*,bool (*)(LP_info_gpu*),bool (*)(LP_info_gpu*));
// Transactional: unchanged pointer/arrays on every skip or recoverable failure.
DeviceStage presolve_device(LP_info_gpu*,const Options&);
void print_device_stage(const DeviceStage&);
// All pointers below are unscaled DEVICE solution vectors. Restores y in place.
Validation postsolve_device(const DeviceStage&,const double* x,double* y,const double* z);
Validation check_device_candidate(const DeviceStage&,const HPRLP_workspace_gpu*,const Scaling_info*);
Validation validate_scaled(const LP_info_gpu&, const HPRLP_workspace_gpu&, const Scaling_info&);
Validation validate_device(const LP_info_gpu*,const double* x,const double* y,const double* z);
// For final composition with an older presolver whose returned vectors are host-owned.
Validation validate_host_vectors_on_device_model(const LP_info_gpu*,const HPRLP_results&);
Validation validate_host_on_gpu(const LP_info_cpu*,const HPRLP_results&,int device);
// Explicit diagnostics/reference adapters only; never called by production solve.
LP_info_cpu* download_resident_model(const LP_info_gpu*);
void download_device_edges(const DeviceStage&,std::vector<Edge>&);
}}
namespace ihpr_zero_price {
// A committed candidate still needs the ordinary postsolve check.
bool reconstruct(const LP_info_gpu&,double*,double*,double*,
                 hprlp::row_sparsify::Validation&,double);
}
#endif
