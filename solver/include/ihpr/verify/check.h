#ifndef CCONV_VERIFY_CHECK_H
#define CCONV_VERIFY_CHECK_H

#include "../types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Original units, no scaling or internal solver state. primal and dual omit
 * the MPS offset. objective includes it. Only stop is a numerical gate.
 * The driver must also enforce the solver exit code and time budget. */
typedef struct {
    double primal, dual, eta_gap, eta_p, eta_d, stop;
    double eta_qc, eta_comp, objective;
} CCCheck;

#ifdef __cplusplus
}
#endif
#endif
