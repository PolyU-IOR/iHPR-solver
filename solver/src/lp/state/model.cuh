#ifndef HPRLP_STRUCTS_H
#define HPRLP_STRUCTS_H

#include <cstdint>
#include <cstdlib>
#include <cublas_v2.h>
#include "../../../include/ihpr/lp_types.h"
#include <limits>
#include <string>
#include <vector>

#include "spmvop.h"
#include "preprocessing/operators/structured/grid_slack_laplacian_operator.h"
#include "preprocessing/operators/structured/windowed_stencil_operator.h"

enum HPRLP_x_bar_mask : std::uint8_t {
    HPRLP_XBAR_AT_LOWER = 1,
    HPRLP_XBAR_AT_UPPER = 2,
    HPRLP_XBAR_INTERIOR = 3
};

struct HPRLP_sieved_matrix_state;
struct HPRLP_pair_observation;

struct HPRLP_structured_operator_gpu {
    int coefficient_bias = 0;
    bool coefficient_has_escape = false;
    int coefficient_escape_value = 0;

    int dense_row_count = 0;
    int dense_col_count = 0;
    uint16_t *dense_rows = nullptr;
    uint16_t *dense_cols = nullptr;
    uint16_t *dense_local_cols = nullptr;
    uint16_t *dense_A_values_u16 = nullptr;
    uint16_t *dense_AT_values_u16 = nullptr;

    int sparse_row_count = 0;
    uint16_t *sparse_rows = nullptr;
    uint16_t *sparse_col0 = nullptr;
    uint16_t *sparse_col1 = nullptr;
    int8_t *sparse_second_sign = nullptr;

    int short_AT_output_count = 0;
    int short_AT_nonzeros = 0;
    uint16_t *short_AT_output_cols = nullptr;
    int *short_AT_row_ptr = nullptr;
    uint16_t *short_AT_rows = nullptr;
    uint16_t *short_AT_values_u16 = nullptr;
};

struct HPRLP_unit_coltile_gpu {
    int rows = 0;
    int columns = 0;
    int tile_cols = 0;
    int tile_count = 0;
    int *row_tile_offsets = nullptr;
    uint16_t *local_cols = nullptr;
};

struct HPRLP_signed_unit_operator_gpu {
    bool A_uses_u16 = false;
    bool AT_uses_u16 = false;
    bool A_split_u16_ready = false;
    bool AT_split_u16_ready = false;
    uint16_t *A_entries_u16 = nullptr;
    uint32_t *A_entries_u32 = nullptr;
    uint16_t *AT_entries_u16 = nullptr;
    uint32_t *AT_entries_u32 = nullptr;
    uint16_t *A_split_indices_u16 = nullptr;
    uint8_t *A_split_negative_u8 = nullptr;
    uint16_t *AT_split_indices_u16 = nullptr;
    uint8_t *AT_split_negative_u8 = nullptr;
    int A_degree2_run_row_begin = 0;
    int A_degree2_run_row_count = 0;
    int A_degree2_run_entry_begin = 0;
    int AT_degree3_run_row_begin = 0;
    int AT_degree3_run_row_count = 0;
    int AT_degree3_run_entry_begin = 0;
};

struct HPRLP_row_template_matrix_gpu {
    int row_count = 0;
    int template_count = 0;
    int encoded_row_count = 0;
    int maximum_row_degree = 0;
    std::uint8_t *row_template_ids = nullptr;
    int *row_bases = nullptr;
    int *template_ptr = nullptr;
    int *template_offsets = nullptr;
    HPRLP_FLOAT *template_values = nullptr;
    int fallback_short_count = 0;
    int fallback_warp_count = 0;
    int fallback_block_count = 0;
    int *fallback_short_rows = nullptr;
    int *fallback_warp_rows = nullptr;
    int *fallback_block_rows = nullptr;
    int *fallback_row_ptr = nullptr;
    int *fallback_col_indices = nullptr;
    HPRLP_FLOAT *fallback_values = nullptr;
};

struct HPRLP_row_template_operator_gpu {
    HPRLP_row_template_matrix_gpu A;
    HPRLP_row_template_matrix_gpu AT;
};

struct HPRLP_affine_block_matrix_gpu {
    int row_count = 0;
    int block_count = 0;
    int encoded_row_count = 0;
    int maximum_row_degree = 0;
    int *block_row_begin = nullptr;
    int *block_row_count = nullptr;
    int *block_entry_ptr = nullptr;
    int *entry_base_columns = nullptr;
    int *entry_column_strides = nullptr;
    HPRLP_FLOAT *entry_values = nullptr;
    int fallback_short_count = 0;
    int fallback_warp_count = 0;
    int fallback_block_count = 0;
    int *fallback_short_rows = nullptr;
    int *fallback_warp_rows = nullptr;
    int *fallback_block_rows = nullptr;
    int *fallback_row_ptr = nullptr;
    int *fallback_col_indices = nullptr;
    HPRLP_FLOAT *fallback_values = nullptr;
};

struct HPRLP_affine_block_operator_gpu {
    HPRLP_affine_block_matrix_gpu A;
    HPRLP_affine_block_matrix_gpu AT;
};

// Exact, lossless records for the static vectors consumed by the specialized
// observation/stencil normal kernels.  Each model entry stores one byte; the
// small record tables retain the original binary64 values verbatim.
struct HPRLP_factorized_x_static_record {
    HPRLP_FLOAT lower;
    HPRLP_FLOAT upper;
    HPRLP_FLOAT objective;
    std::uint8_t bound_type;
    std::uint8_t padding[7] = {};
};

struct HPRLP_factorized_y_static_record {
    HPRLP_FLOAT lower;
    HPRLP_FLOAT upper;
    std::uint8_t bound_type;
    std::uint8_t padding[7] = {};
};

enum class HPRLPPackedDictionaryStorage : uint8_t {
    None,
    PackedU32,
    SeparateU16U8,
    SeparateU16U16,
    SeparateU32U8,
    SeparateU32U16
};

struct HPRLPPackedStatePlan {
    int x_zero_lower_boxed_begin = 0;
    int x_zero_lower_boxed_count = 0;
    int x_objective_zero_begin = 0;
    int x_objective_zero_count = 0;
    int y_lower_only_begin = 0;
    int y_lower_only_count = 0;
    int y_upper_only_begin = 0;
    int y_upper_only_count = 0;
    int y_equality_begin = 0;
    int y_equality_count = 0;
};

constexpr int HPRLP_FIXED_DEGREE_MAX_RUNS = 8;

struct HPRLPFixedDegreeRun {
    int row_begin = 0;
    int row_count = 0;
    int entry_begin = 0;
    int degree = 0;
    std::uint32_t *packed_entries_soa = nullptr;
};

// A matrix-derived plan for long contiguous runs whose rows all have the
// same small degree.  The run kernels derive each CSR entry range from four
// scalars, so normal iterations do not read row pointers or row-id arrays for
// the covered rows.  The three fallback lists form an exact disjoint cover of
// every row not represented by a run.
struct HPRLPFixedDegreeRunPlan {
    bool ready = false;
    int threads = 256;
    int run_count = 0;
    HPRLPFixedDegreeRun runs[HPRLP_FIXED_DEGREE_MAX_RUNS]{};
    long long covered_rows = 0;
    long long covered_nnz = 0;
    int fallback_short_count = 0;
    int fallback_warp_count = 0;
    int fallback_block_count = 0;
    int *fallback_short_rows = nullptr;
    int *fallback_warp_rows = nullptr;
    int *fallback_block_rows = nullptr;
};

enum class HPRLPXBackend : uint8_t {
    ScaledCusparse,
    GenericFused,
    UnitFactorized,
    SignedUnitPacked,
    SignedUnitSplitU16,
    PackedDictionary,
    FixedDegreePackedDictionary,
    StructuredOriginal,
    FactorizedStencil,
    GridSlackLaplacian,
    RowTemplate,
    AffineBlock
};

enum class HPRLPYBackend : uint8_t {
    ScaledCusparse,
    GenericFused,
    SegmentedFused,
    UnitFactorized,
    SignedUnitPacked,
    SignedUnitPackedCombined,
    StructuredOriginal,
    FactorizedStencil,
    UnitColTile,
    UnitColTileZeroBitset,
    UnitActiveScatter,
    GridSlackLaplacian,
    PackedDictionary,
    FixedDegreePackedDictionary,
    RowTemplate,
    AffineBlock
};

struct CUSPARSE_spmvop_A {
    cusparseHandle_t cusparseHandle;
    HPRLP_FLOAT alpha;
    HPRLP_FLOAT beta;
    cusparseSpMatDescr_t A_cusparseDescr;
    cusparseDnVecDescr_t x_hat_cusparseDescr;
    cusparseDnVecDescr_t x_bar_cusparseDescr;
    cusparseDnVecDescr_t x_temp_cusparseDescr;
    cusparseDnVecDescr_t Ax_cusparseDescr;
    cudaDataType_t computeType;
    HPRLP_spmvop operation;
    cusparseSpMatDescr_t unit_A_cusparseDescr = nullptr;
    cusparseDnVecDescr_t unit_x_hat_cusparseDescr = nullptr;
    HPRLP_spmvop unit_operation;
};

struct CUSPARSE_spmvop_AT {
    cusparseHandle_t cusparseHandle;
    HPRLP_FLOAT alpha;
    HPRLP_FLOAT beta;
    cusparseSpMatDescr_t AT_cusparseDescr;
    cusparseDnVecDescr_t y_bar_cusparseDescr;
    cusparseDnVecDescr_t y_cusparseDescr;
    cusparseDnVecDescr_t ATy_cusparseDescr;
    cudaDataType_t computeType;
    HPRLP_spmvop operation;
};

// struct for GPU workspace
struct HPRLP_workspace_gpu {
    int m, n;
    HPRLP_FLOAT *x, *y, *z;
    HPRLP_FLOAT *last_x, *last_y;
    HPRLP_FLOAT *x_temp, *y_temp;
    HPRLP_FLOAT *x_bar, *y_bar, *z_bar;
    HPRLP_FLOAT *x_hat, *y_hat;
    HPRLP_FLOAT *y_obj;        // The vector y_obj, used for computing the dual objective function variable
    sparseMatrix *A, *AT;
    CUSPARSE_spmvop_A *spmv_A;
    CUSPARSE_spmvop_AT *spmv_AT;
    HPRLP_FLOAT *AL;
    HPRLP_FLOAT *AU;
    HPRLP_FLOAT *c;
    HPRLP_FLOAT *l;
    HPRLP_FLOAT *u;

    HPRLP_FLOAT sigma;
    HPRLP_FLOAT lambda_max;    // The value of λ_max(AA^T), the maximum eigenvalue of the matrix AA^T
    // lambda_max remains the global reference for restart/progress/sigma controls.
    HPRLP_FLOAT iteration_lambda = std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    bool sieved_lambda_engaged = false;
    int sieved_lambda_epoch = 0;

    HPRLP_FLOAT *Rd;           // The vector Rp, normally used to store the vector b-Ax
    HPRLP_FLOAT *Rp;           // The vector Rd, normally used to store the vector c-A^Ty-z

    HPRLP_FLOAT *Ax;
    HPRLP_FLOAT *ATy;

    // Dynamic scalar parameters for GPU kernels:
    // [sigma, iteration_lambda*sigma, 1/(iteration_lambda*sigma), 1/sigma]
    HPRLP_FLOAT *Halpern_params = nullptr;

    // Device-side Halpern iteration state.
    int *halpern_inner = nullptr;
    HPRLP_FLOAT *halpern_factors = nullptr;
    HPRLP_FLOAT *halpern_factor_batch = nullptr;
    // Graph capture snapshots kernel arguments. The batched graph points each
    // update pair at a precomputed factor pair, so it suppresses the ordinary
    // per-iteration factor-advance kernel during capture.

    // Pinned host mirrors used for lazy scalar uploads.
    HPRLP_FLOAT *iter_params_host = nullptr;
    int *halpern_inner_host = nullptr;
    HPRLP_FLOAT *halpern_factors_host = nullptr;

    // Track the last uploaded runtime scalars to avoid redundant H2D copies.
    HPRLP_FLOAT uploaded_sigma = std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    HPRLP_FLOAT uploaded_iteration_lambda = std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();

    cudaGraph_t graph;            // CUDA Graph for capturing the main iteration
    cudaGraphExec_t graph_exec;
    cudaGraph_t graph_batch;
    cudaGraphExec_t graph_exec_batch;
    bool graph_initialized=false;
    // The canonical full-state check update always uses the same cuSPARSE
    // operators and vector storage.  Keep a separate graph so sieved-mode
    // checkpoints do not repeatedly submit the same five operations.
    cudaGraph_t check_graph;
    cudaGraphExec_t check_graph_exec;
    bool check_graph_initialized=false;

    cudaStream_t stream;

    bool check;                 // Normally used to indicate whether the termination conditions should be checked

    HPRLPXBackend x_backend = HPRLPXBackend::ScaledCusparse;
    HPRLPYBackend y_backend = HPRLPYBackend::ScaledCusparse;
    // Sieved iterations choose between their generic fused and
    // cuSPARSE implementations independently of the full-state backend.
    bool sieved_use_fused_x = false;
    bool sieved_use_fused_y = false;
    bool sieved_backend_autotune_done = false;

    uint8_t *x_bound_type = nullptr;
    uint8_t *y_bound_type = nullptr;

    int *A_rows_short = nullptr;
    int *A_rows_medium = nullptr;
    int *A_rows_long = nullptr;
    int *AT_rows_short = nullptr;
    int *AT_rows_medium = nullptr;
    int *AT_rows_long = nullptr;

    int num_A_rows_short = 0;
    int num_A_rows_medium = 0;
    int num_A_rows_long = 0;
    int num_AT_rows_short = 0;
    int num_AT_rows_medium = 0;
    int num_AT_rows_long = 0;
    int max_A_row_nnz = 0;
    int max_AT_row_nnz = 0;

    // General load-balancing plan for highly skewed A rows.  Rows are
    // admitted only from their CSR lengths; model names and fingerprints are
    // never consulted.  Each admitted row is split into fixed, disjoint CSR
    // segments, reduced to deterministic partial sums, then finalized in a
    // second kernel.  Other long rows retain the ordinary one-block path.
    bool segmented_A_ready = false;
    int segmented_A_threshold = 0;
    int segmented_A_tile_entries = 0;
    int segmented_A_threads = 0;
    int segmented_A_row_count = 0;
    int segmented_A_tile_count = 0;
    int segmented_A_fallback_long_count = 0;
    long long segmented_A_nnz = 0;
    int *segmented_A_rows = nullptr;
    int *segmented_A_row_tile_ptr = nullptr;
    int *segmented_A_tile_begin = nullptr;
    int *segmented_A_tile_end = nullptr;
    int *segmented_A_fallback_long_rows = nullptr;
    HPRLP_FLOAT *segmented_A_partials = nullptr;

    bool segmented_AT_ready = false;
    int segmented_AT_threshold = 0;
    int segmented_AT_tile_entries = 0;
    int segmented_AT_threads = 0;
    int segmented_AT_row_count = 0;
    int segmented_AT_tile_count = 0;
    int segmented_AT_fallback_long_count = 0;
    long long segmented_AT_nnz = 0;
    int *segmented_AT_rows = nullptr;
    int *segmented_AT_row_tile_ptr = nullptr;
    int *segmented_AT_tile_begin = nullptr;
    int *segmented_AT_tile_end = nullptr;
    int *segmented_AT_fallback_long_rows = nullptr;
    HPRLP_FLOAT *segmented_AT_partials = nullptr;

    HPRLPFixedDegreeRunPlan fixed_degree_A_plan{};
    HPRLPFixedDegreeRunPlan fixed_degree_AT_plan{};

    bool all_positive_unit_coefficients = false;
    int8_t uniform_unit_sign = 0;
    bool wide_signed_unit_ready = false;
    bool all_zero_lower_unbounded_variables = false;
    bool unit_operator_x_ready = false;
    bool unit_operator_y_ready = false;
    bool signed_unit_operator_ready = false;
    // Runtime-certified state specialization for large signed-unit models.
    // The plan is valid only when every x variable is boxed with raw +0
    // lower bound, c has a long raw +0 run, and a long y-row run is
    // upper-bounded by raw +0.  Normal signed kernels may then omit the
    // corresponding redundant vector reads; canonical check kernels remain
    // unchanged.
    bool signed_state_plan_ready = false;
    bool signed_state_specialization_enabled = false;
    int signed_x_zero_objective_run_begin = 0;
    int signed_x_zero_objective_run_count = 0;
    int signed_y_upper_zero_run_begin = 0;
    int signed_y_upper_zero_run_count = 0;
    // Selected signed/signed normal iterations produce the transformed
    // x-hat cache consumed by signed Y directly.  In that mode the ordinary
    // x_hat array is reconstructed only by the canonical check path.
    bool signed_single_state_enabled = false;
    bool signed_zero_skip_monitor_enabled = false;
    bool signed_zero_skip_enabled = false;
    bool unit_coltile_ready = false;
    bool dictionary_operator_x_ready = false;
    bool dictionary_operator_y_ready = false;
    bool structured_operator_ready = false;
    bool row_template_operator_ready = false;
    bool affine_block_operator_ready = false;
    bool windowed_stencil_operator_ready = false;
    HPRLPWindowedStencilShape windowed_stencil_shape{};
    // Certified only from the scaled bound/objective arrays and the inferred
    // windowed-stencil partition.  It permits a branch-free normal kernel;
    // model names, paths, and fingerprints are not inputs.
    bool windowed_stencil_state_ready = false;
    std::uint8_t windowed_observation_first_bound_type = 0;
    std::uint8_t windowed_observation_second_bound_type = 0;
    bool grid_slack_laplacian_operator_ready = false;
    HPRLPGridSlackLaplacianShape grid_slack_laplacian_shape{};
    HPRLP_structured_operator_gpu *structured_operator = nullptr;
    HPRLP_row_template_operator_gpu *row_template_operator = nullptr;
    HPRLP_affine_block_operator_gpu *affine_block_operator = nullptr;
    HPRLP_unit_coltile_gpu *unit_coltile = nullptr;
    HPRLP_signed_unit_operator_gpu *signed_unit_operator = nullptr;
    int coefficient_dictionary_size = 0;
    HPRLP_FLOAT *coefficient_dictionary = nullptr;
    uint8_t *AT_value_codes = nullptr;
    HPRLPPackedDictionaryStorage packed_dictionary_storage =
        HPRLPPackedDictionaryStorage::None;
    unsigned packed_dictionary_index_bits = 0;
    unsigned packed_dictionary_code_bits = 0;
    uint32_t *AT_dictionary_packed_u32 = nullptr;
    uint16_t *AT_dictionary_indices_u16 = nullptr;
    uint32_t *AT_dictionary_indices_u32 = nullptr;
    uint8_t *AT_dictionary_codes_u8 = nullptr;
    uint16_t *AT_dictionary_codes_u16 = nullptr;
    int A_coefficient_dictionary_size = 0;
    HPRLP_FLOAT *A_coefficient_dictionary = nullptr;
    HPRLPPackedDictionaryStorage A_packed_dictionary_storage =
        HPRLPPackedDictionaryStorage::None;
    unsigned A_packed_dictionary_code_bits = 0;
    uint32_t *A_dictionary_packed_u32 = nullptr;
    uint32_t *A_dictionary_indices_u32 = nullptr;
    uint16_t *A_dictionary_codes_u16 = nullptr;
    HPRLPPackedStatePlan packed_state_plan{};
    uint16_t *unit_AT_col_index_u16 = nullptr;
    uint16_t *A_col_index_u16 = nullptr;
    HPRLP_FLOAT *inverse_row_norm = nullptr;
    HPRLP_FLOAT *inverse_col_norm = nullptr;
    HPRLP_FLOAT *factor_row_norm = nullptr;
    HPRLP_FLOAT *factor_col_norm = nullptr;
    HPRLP_FLOAT *unit_scaled_y = nullptr;
    HPRLP_FLOAT *unit_A_values = nullptr;
    HPRLP_FLOAT *unit_scaled_x_hat = nullptr;
    HPRLP_FLOAT *factorized_stencil_dense_partials = nullptr;
    unsigned int *factorized_stencil_dense_counter = nullptr;
    bool factorized_last_block_enabled = false;
    bool factorized_static_records_ready = false;
    int factorized_x_static_record_count = 0;
    int factorized_y_static_record_count = 0;
    std::uint8_t *factorized_x_static_codes = nullptr;
    std::uint8_t *factorized_y_static_codes = nullptr;
    HPRLP_factorized_x_static_record *factorized_x_static_records = nullptr;
    HPRLP_factorized_y_static_record *factorized_y_static_records = nullptr;
    std::uint32_t *unit_scaled_x_zero_bits = nullptr;
    unsigned long long *unit_scaled_x_positive_zero_count = nullptr;
    // 1 means the transformed value is not raw +0.  Raw -0 is deliberately
    // active so zero skipping cannot erase its sign semantics.
    uint8_t *unit_scaled_x_hat_nonzero = nullptr;
    unsigned long long *signed_xhat_positive_zero_count = nullptr;
    unsigned long long *signed_xhat_positive_zero_count_host = nullptr;

    cublasHandle_t cublasHandle;

    // 14 slots (0-indexed):
    //  0: dot(Ax, y_temp) — used by compute_weighted_norm and compute_residuals gap
    //  1: dot(y_temp, y_temp) — same
    //  2: dot(x_temp, x_temp) — same
    //  3: Rd nrm2
    //  4: Rp nrm2
    //  5: restart-gap dot(A*x_temp, y_temp)  [compute_residuals compute_gap path]
    //  6: restart-gap dot(y_temp, y_temp)
    //  7: restart-gap dot(x_temp, x_temp)
    //  8: movement nrm2(x_temp)  [for sigma update]
    //  9: movement nrm2(y_temp)  [for sigma update]
    // 10: progress dot(dx_k, dx_(k-1))
    // 11: progress dot(dy_k, dy_(k-1))
    // 12: progress dot(dx_k, dx_k)
    // 13: progress dot(dy_k, dy_k)
    HPRLP_FLOAT *reduction_scalars = nullptr;       // device buffer, 14 elements
    HPRLP_FLOAT *reduction_scalars_host = nullptr;  // pinned host buffer, 14 elements

    // CUBLAS handle configured with CUBLAS_POINTER_MODE_DEVICE for async queued ops.
    cublasHandle_t cublasHandle_device = nullptr;

    // Allocated only when the runtime sieved-column path is enabled.
    HPRLP_sieved_matrix_state *sieved_matrix = nullptr;
    // Internal storage for the last completed pair, including graph batches.
    HPRLP_pair_observation *pair_observation = nullptr;
};

struct HPRLP_restart {
    int restart_flag;           // indicate which restart condition is satisfied, 1: sufficient, 2: necessary, 3: long
    bool first_restart = true;
    // Edge-trigger the feasibility-converged diagnostic once per region.
    bool sigma_feasibility_skip_reported = false;
    HPRLP_FLOAT last_gap = std::numeric_limits<HPRLP_FLOAT>::infinity();
    HPRLP_FLOAT current_gap = std::numeric_limits<HPRLP_FLOAT>::infinity();
    HPRLP_FLOAT save_gap = std::numeric_limits<HPRLP_FLOAT>::infinity();
    HPRLP_FLOAT best_gap = std::numeric_limits<HPRLP_FLOAT>::infinity();
    HPRLP_FLOAT best_sigma;
    int inner = 0;
    int sufficient = 0;
    int necessary = 0;
    int _long = 0;
    int times = 0;
};

struct LP_info_gpu {
    int m, n;
    sparseMatrix *A, *AT;
    HPRLP_FLOAT *AL;
    HPRLP_FLOAT *AU;
    HPRLP_FLOAT *c;
    HPRLP_FLOAT *l;
    HPRLP_FLOAT *u;
    HPRLP_FLOAT obj_constant;
    bool all_positive_unit_coefficients = false;
    int8_t uniform_unit_sign = 0;
    bool mixed_signed_unit_coefficients = false;
    bool all_zero_lower_unbounded_variables = false;
    bool signed_state_plan_ready = false;
    int signed_x_zero_objective_run_begin = 0;
    int signed_x_zero_objective_run_count = 0;
    int signed_y_upper_zero_run_begin = 0;
    int signed_y_upper_zero_run_count = 0;
    bool has_original_coefficient_dictionary = false;
    int coefficient_dictionary_size = 0;
    HPRLP_FLOAT *coefficient_dictionary = nullptr;
    uint8_t *AT_value_codes = nullptr;
    HPRLPPackedDictionaryStorage packed_dictionary_storage =
        HPRLPPackedDictionaryStorage::None;
    unsigned packed_dictionary_index_bits = 0;
    unsigned packed_dictionary_code_bits = 0;
    uint32_t *AT_dictionary_packed_u32 = nullptr;
    uint16_t *AT_dictionary_indices_u16 = nullptr;
    uint32_t *AT_dictionary_indices_u32 = nullptr;
    uint8_t *AT_dictionary_codes_u8 = nullptr;
    uint16_t *AT_dictionary_codes_u16 = nullptr;
    int A_coefficient_dictionary_size = 0;
    HPRLP_FLOAT *A_coefficient_dictionary = nullptr;
    HPRLPPackedDictionaryStorage A_packed_dictionary_storage =
        HPRLPPackedDictionaryStorage::None;
    unsigned A_packed_dictionary_code_bits = 0;
    uint32_t *A_dictionary_packed_u32 = nullptr;
    uint32_t *A_dictionary_indices_u32 = nullptr;
    uint16_t *A_dictionary_codes_u16 = nullptr;
    HPRLPPackedStatePlan packed_state_plan{};
    HPRLP_structured_operator_gpu *structured_operator = nullptr;
    HPRLP_row_template_operator_gpu *row_template_operator = nullptr;
    HPRLP_affine_block_operator_gpu *affine_block_operator = nullptr;
    bool windowed_stencil_operator = false;
    HPRLPWindowedStencilShape windowed_stencil_shape{};
    bool grid_slack_laplacian_operator = false;
    HPRLPGridSlackLaplacianShape grid_slack_laplacian_shape{};
    HPRLP_unit_coltile_gpu *unit_coltile = nullptr;
    HPRLP_signed_unit_operator_gpu *signed_unit_operator = nullptr;
};

struct HPRLP_residuals {
    HPRLP_FLOAT err_Rp_org_bar;
    HPRLP_FLOAT err_Rd_org_bar;
    HPRLP_FLOAT primal_obj_bar;
    HPRLP_FLOAT dual_obj_bar;
    HPRLP_FLOAT rel_gap_bar;
    bool is_updated;
    HPRLP_FLOAT KKTx_and_gap_org_bar;
};

struct Scaling_info {
    HPRLP_FLOAT *l_org;
    HPRLP_FLOAT *u_org;
    HPRLP_FLOAT *row_norm;
    HPRLP_FLOAT *col_norm;
    HPRLP_FLOAT b_scale;
    HPRLP_FLOAT c_scale;
    HPRLP_FLOAT norm_b;
    HPRLP_FLOAT norm_c;
    HPRLP_FLOAT norm_b_org;
    HPRLP_FLOAT norm_c_org;
};

#endif
