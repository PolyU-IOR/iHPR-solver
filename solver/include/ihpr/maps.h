#ifndef CCONV_DEVICE_MAPS_H
#define CCONV_DEVICE_MAPS_H
#include "api.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct CCGPU CCGPU;
typedef enum {
    CC_MAP_AUTO = 0,      /* Equilibrated primal-dual resolvent. */
    CC_MAP_D1 = 1,        /* z | (y,w), range majorization. */
    CC_MAP_D2 = 2,        /* y | (w,z), range majorization. */
    CC_MAP_P1 = 3,        /* x | s, primal slack. */
    CC_MAP_D2_SGS = 4,    /* y | (w,z), symmetric w-z-w sweep. */
    CC_MAP_D1_SGS = 5,    /* z | (y,w), symmetric w-y-w sweep. */
    CC_MAP_D1_BLOCK = 6,  /* w-y-w with exact isolated Q blocks. */
    CC_MAP_D1_SCALED = 7, /* Block sweep in diagonally scaled coordinates. */
    CC_MAP_METRIC = 8,    /* Affine and cone reflectors in a changing metric. */
    CC_MAP_HPR = 9        /* Work- and progress-controlled HPR. */
} CCMethod;

typedef enum {
    CC_OP_Q = 0, CC_OP_A = 1, CC_OP_AT = 2, CC_OP_PROX = 3,
    CC_OP_PROJECT = 4, CC_OP_UPDATE = 5, CC_OP_COUNT = 6
} CCOperation;
typedef struct {
    /* Optional stream-event telemetry for the unfused study formulations.
     * Zero counts or timed == 0 indicate no measurement. */
    int timed;
    size_t calls[CC_OP_COUNT];
    double seconds[CC_OP_COUNT];
} CCOperationProfile;

enum {
    CC_ORACLE_BOX_VALUE = 1u << 0,
    CC_ORACLE_DIAGONAL_PROX = 1u << 1,
    CC_ORACLE_SHIFTED_SOLVE = 1u << 2,
    CC_ORACLE_DERIVATIVES = 1u << 3,
    CC_ORACLE_TRANSLATED_CONES = 1u << 4
};
/* Matrices and x/y arrays are all in original coordinates. The host sees
 * lengths only. Vector arguments and the output of phi_value are CUDA
 * device pointers, on the handle's current device. Null means zero length.
 * Input and output of a product must not overlap. The box/row projections
 * may be in place. Calls enqueue on stream zero, cc_gpu_sync checks completion.
 * The file interface supports phi as a box indicator only. Its proximal
 * mapping is independent of every positive scalar/diagonal step size. */
HPRQPStatus cc_gpu_require(const CCGPU *g, unsigned optional);
HPRQPStatus cc_gpu_shape(const CCGPU *g, size_t *n, size_t *m);
HPRQPStatus cc_gpu_apply_Q(const CCGPU *g, const double *x, double *out);
HPRQPStatus cc_gpu_apply_A(const CCGPU *g, const double *x, double *out);
HPRQPStatus cc_gpu_apply_AT(const CCGPU *g, const double *y, double *out);
HPRQPStatus cc_gpu_prox_phi(const CCGPU *g, const double *v, double step, double *out);
HPRQPStatus cc_gpu_project_K(const CCGPU *g, const double *v, double *out);
HPRQPStatus cc_gpu_phi_value(const CCGPU *g, const double *x, double *device_value);
HPRQPStatus cc_gpu_sync(const CCGPU *g);
#ifdef __cplusplus
}
#endif
#endif
