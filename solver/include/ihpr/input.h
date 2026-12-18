#ifndef CCONV_DEVICE_INPUT_H
#define CCONV_DEVICE_INPUT_H
#include "types.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* The CPU reader translates names, numeric fields, signs specified by the MPS
 * format, RHS/RANGES and bound defaults. No Q expansion, QC lift, scaling,
 * matrix transpose, numerical filtering or solver work occurs in this mode. */
typedef struct { uint32_t row, col; double value; } CCCard;
typedef struct {
    HPRQPModel cards; /* only AT (literal COLUMNS), c, l, u, AL, AU, constant */
    size_t nq, nd;
    CCCard *Q,*D;
    int full;
} CCFile;
int cc_file_read(const char *file,CCFile *out);
void cc_file_release(CCFile *p);
#ifdef __cplusplus
}
#endif
#endif
