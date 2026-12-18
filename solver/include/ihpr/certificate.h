#ifndef IHPR_CERTIFICATE_H
#define IHPR_CERTIFICATE_H
#include <stddef.h>
/* Sparse unit witnesses on original (unlifted) coordinates. A zero value
 * means that side was not established. All omitted components are zero. */
typedef struct {
    size_t n,m,row,column;
    int multiplier,direction;
    double gap_lower,cost,tolerance;
} IHPRCertificate;
#endif
