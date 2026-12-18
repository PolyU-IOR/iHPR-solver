#ifndef HPRQP_TYPES_H
#define HPRQP_TYPES_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum HPRQPStatus {
    HPRQP_STATUS_OK = 0,
    HPRQP_STATUS_INVALID_ARGUMENT = 1,
    HPRQP_STATUS_ALLOCATION_FAILED = 2,
    HPRQP_STATUS_NOT_IMPLEMENTED = 3,
    HPRQP_STATUS_MAX_ITER = 4,
    HPRQP_STATUS_TIME_LIMIT = 5,
    HPRQP_STATUS_OPTIMAL = 6,
    HPRQP_STATUS_CONTINUE = 7,
    HPRQP_STATUS_PRIMAL_INFEASIBLE = 8,
    HPRQP_STATUS_DUAL_INFEASIBLE = 9,
    HPRQP_STATUS_PRIMAL_DUAL_INFEASIBLE = 10,
    HPRQP_STATUS_POSTSOLVE_FAILED = 11
} HPRQPStatus;

typedef struct HPRQPMatrixCSR {
    size_t nrow;
    size_t ncol;
    size_t nnz;
    size_t *row_ptr;
    size_t *col_ind;
    double *values;
    int owns_data;
} HPRQPMatrixCSR;

/*
 * Convex quadratic constraints
 *
 *   0.5 x' Q_i x + c_i' x + d_i <= 0,  i = 0, ..., count - 1.
 *
 * Each Q_i is diagonal positive semidefinite.  `linear` stores the c_i rows
 * and `diagonal` stores diag(Q_i), both as count-by-n CSR matrices.  The
 * rotated-cone representation uses one copy of the data,
 *
 *   (1, -c_i' x - d_i, sqrt(Q_i) x) in Q_r.
 *
 * `cone_ptr` indexes the flattened cone vectors; block i has dimension
 * 2 + nnz(diagonal row i).
 */
typedef struct HPRQPQuadraticConstraints {
    size_t count;
    size_t cone_dim;
    HPRQPMatrixCSR linear;
    HPRQPMatrixCSR diagonal;
    double *offset;
    size_t *cone_ptr;
    int disjoint_quadratic_support;
    int lifted_from_diagonal;
} HPRQPQuadraticConstraints;

typedef struct HPRQPModel {
    HPRQPMatrixCSR Q;
    HPRQPMatrixCSR A;
    HPRQPMatrixCSR AT;
    double *c;
    double *AL;
    double *AU;
    double *l;
    double *u;
    double obj_constant;
    int owns_data;
    size_t num_var_cones;
    size_t *var_cone_offsets;
    size_t num_row_cones;
    size_t *row_cone_offsets;
    double *soc_rhs;
    HPRQPQuadraticConstraints qc;
} HPRQPModel;

#ifdef __cplusplus
}
#endif

#endif
