/* This file is also a minimal C client of libccgpu.a.
 * It only consumes return codes and device pointer handles.
 * All numerical tests are inside the CUDA monitor and confirmation. */
#include "../../include/ihpr/solver.h"
#include <stdio.h>
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    CCGPU *s = NULL;
    CCGPUSettings params = {1.e-6, 40., 1000000, 1};
    CCGPUReport report = {0};
    const double *x = NULL, *y = NULL, *z = NULL;
    HPRQPStatus code = cc_gpu_open(argv[1], &s);
    int bad = 0;
    if (code != HPRQP_STATUS_OK || !s) bad = 1;
    else if (cc_gpu_device_point(s,&x,&y,&z) != HPRQP_STATUS_INVALID_ARGUMENT) bad = 2;
    else {
        code = cc_gpu_solve(s,&params,&report);
        if (code != HPRQP_STATUS_OPTIMAL || !report.checked ||
            report.confirmations <= report.unconfirmed) bad = 3;
        else if (cc_gpu_device_point(s,&x,&y,&z) != HPRQP_STATUS_OK ||
                 !x || !z || (report.m && !y)) bad = 4;
        else {
            /* A rejected call may never leave a stale solution available. */
            if (cc_gpu_solve(s,NULL,&report) != HPRQP_STATUS_INVALID_ARGUMENT ||
                report.checked || cc_gpu_device_point(s,&x,&y,&z) != HPRQP_STATUS_INVALID_ARGUMENT ||
                x || y || z) bad = 5;
        }
    }
    printf("{\"mode\":\"c-api\",\"bad\":%d,\"status\":%d}\n",bad,(int)code);
    cc_gpu_close(s);
    return bad != 0;
}
