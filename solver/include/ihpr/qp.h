#ifndef CCONV_DEVICE_SOLVER_H
#define CCONV_DEVICE_SOLVER_H
#include "maps.h"
#include "certificate.h"
#include "verify/check.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Public C API. Host duties include parsing, symbolic graph work, CUDA calls and reporting.
 * The result arrays remain on the device until explicit output or release. */
typedef struct {
    double tol,seconds;
    int max_iterations;
    int adaptive; /* cc_gpu_solve uses 0 for fixed HPR, 1 for adaptive HPR. */
} CCGPUSettings;
typedef struct {
    HPRQPStatus code;
    const char *route;
    size_t n,m,qc,input_bytes,model_bytes,monitor_bytes,output_bytes;
    size_t audit_count,restarts;
    int checked;
    CCDeviceStats hpr;
    CCCheck lifted,direct;
    double change_inf,r_phi_inf,r_k_inf;
    double load_s,setup_s,hpr_s,audit_s,solve_s,call_s;
    size_t confirmations,unconfirmed;
    double confirmation_s;
    CCOperationProfile oracles;
    int has_w;
    double qw_qx_inf,dual_equality_inf;
    /* Cold file solve, from initial upload completion to the recovered device point. */
    double upload_s,device_s;
    double read_s,context_s,read_overlap_s;
    long long recovered_ns;
    IHPRCertificate certificate;
} CCGPUReport;
HPRQPStatus cc_gpu_open(const char *file,CCGPU **out);
HPRQPStatus cc_gpu_solve(CCGPU *gpu,const CCGPUSettings *settings,CCGPUReport *report);
/* The explicit D1/D2/P1 formulations use a fixed sigma > 0 and 64-step
 * restarts. CC_MAP_HPR uses work and progress to choose HPR updates.
 * profile != 0 records CUDA event timings and excludes the run from scoring. */
HPRQPStatus cc_gpu_solve_map(CCGPU *gpu,const CCGPUSettings *settings,
                             CCMethod method,double sigma,int profile,CCGPUReport *report);
HPRQPStatus cc_gpu_device_point(const CCGPU *gpu,const double **x,const double **y,const double **z);
HPRQPStatus cc_gpu_save(const CCGPU *gpu,const char *output);
void cc_gpu_close(CCGPU *gpu);
#ifdef __cplusplus
}
#endif
#endif
