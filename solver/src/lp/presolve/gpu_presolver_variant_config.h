#pragma once

// Force-include only for an embedded dependency variant and its adapter.
// Every dependency type/function (including global inline helpers whose
// return type is absent from the mangled name) must have a distinct identity.
// Standalone upstream builds do not include this integration-only header.
#ifndef GPUPREPROCESSOR_USE_INT64_NNZ
#error "Select the embedded presolver ABI for this translation unit"
#endif
#if GPUPREPROCESSOR_USE_INT64_NNZ
#define THRUST_CUB_WRAPPED_NAMESPACE hprlp_presolve_cccl64
#define gpu_preprocessor hprlp_gpu_preprocessor64
#define checked_nnz_offset hprlp_checked_nnz_offset64
#define checked_nnz_bytes hprlp_checked_nnz_bytes64
#define create_cusparse_index_view hprlp_create_cusparse_index_view64
#define convert_sparse_indices hprlp_convert_sparse_indices64
#define HPRLP_GPU_PRESOLVE_VARIANT hprlp_gpu_adapter64
#define HPRLP_GPU_PRESOLVE_BACKEND_FUNCTION hprlp_gpu_presolver_backend64
#else
#define THRUST_CUB_WRAPPED_NAMESPACE hprlp_presolve_cccl32
#define gpu_preprocessor hprlp_gpu_preprocessor32
#define checked_nnz_offset hprlp_checked_nnz_offset32
#define checked_nnz_bytes hprlp_checked_nnz_bytes32
#define create_cusparse_index_view hprlp_create_cusparse_index_view32
#define convert_sparse_indices hprlp_convert_sparse_indices32
#define HPRLP_GPU_PRESOLVE_VARIANT hprlp_gpu_adapter32
#define HPRLP_GPU_PRESOLVE_BACKEND_FUNCTION hprlp_gpu_presolver_backend32
#endif

// Dependency namespaces alone do not isolate instantiated CUB/Thrust CUDA
// entry points from the other variant or the core. Give both libraries the
// same per-variant wrapper before their headers are parsed. Keep existing
// qualified call sites without changing the standalone dependency sources.
namespace THRUST_CUB_WRAPPED_NAMESPACE {
namespace cub {}
namespace thrust {}
}
namespace cub = THRUST_CUB_WRAPPED_NAMESPACE::cub;
namespace thrust = THRUST_CUB_WRAPPED_NAMESPACE::thrust;
