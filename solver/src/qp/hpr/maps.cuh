#ifndef CCONV_DEVICE_MAPS_CUH
#define CCONV_DEVICE_MAPS_CUH
#include "../../../include/ihpr/maps.h"
#include "../state/model.cuh"
#include <memory>
namespace gd::maps {
const Model &view(const CCGPU *g);
struct Engine {
    struct Work;
    std::unique_ptr<Work> workspace;
    Engine(const Model &, CCMethod, double sigma, CCDeviceStats &, CCOperationProfile &, bool);
    ~Engine();
    const char *name() const;
    bool segment(Point trial,int steps);
    // Two original-coordinate infinity norms for reporting after a dual map.
    void dual_diagnostics(Point trial,double *out) const;
};
}
#endif
