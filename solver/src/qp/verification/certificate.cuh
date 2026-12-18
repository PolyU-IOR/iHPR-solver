#ifndef CCONV_DEVICE_CERTIFICATE_CUH
#define CCONV_DEVICE_CERTIFICATE_CUH
#include "../state/model.cuh"
#include "../../../include/ihpr/verify/check.h"   // CCCheck layout only. No CPU checker is linked.
namespace gd {
struct Grade{
    CCCheck lifted,direct;
    double recovery,r_phi,r_k;
    int valid,accepted;
};
struct Monitor{
    const Problem &problem;
    Pool work;
    Grade *out;
    size_t items;
    void *first,*second;
    double *change;
    int *bad;
    size_t calls=0;
    explicit Monitor(const Problem &m);
    // A progress observer may request the grade in the same decision copy.
    bool evaluate(Point p,double tol,Grade *snapshot=nullptr);
};
}
#endif
