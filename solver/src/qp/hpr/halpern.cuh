#ifndef CCONV_DEVICE_HALPERN_CUH
#define CCONV_DEVICE_HALPERN_CUH
#include "../verification/certificate.cuh"
namespace gd {
struct Metric {
    double *diag,*off,*mass,*row;
    double *ratio;
};
struct Iterate {
    Point origin;
    double *current,*next,*reflected,*y;
};
struct Halpern {
    Pool memory;
    const Problem &problem;
    CCDeviceStats &stats;
    Metric metric;
    Iterate state;
    int *bad;
    explicit Halpern(const Problem &,CCDeviceStats &,bool);
    bool prefix(Point trial,int steps);   // next complete restart segment
    void restart(Point trial,const Grade *feedback,bool adapt);
};
}
#endif
