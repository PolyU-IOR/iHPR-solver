#ifndef CCONV_DEVICE_API_H
#define CCONV_DEVICE_API_H
#include "types.h"
#ifdef __cplusplus
extern "C" {
#endif

/* CUDA work and storage counters. */
typedef struct {
    size_t steps, factors, solves, a_calls, at_calls, q_calls;
    size_t projections, kernel_launches, device_bytes;
    /* Trials include predictor/corrector directions or search proposals.
       steps includes correction updates. corrected is nonzero only if one
       finished the solve. See report.route for the method. */
    size_t trials, corrections, corrected;
} CCDeviceStats;
#ifdef __cplusplus
}
#endif
#endif
