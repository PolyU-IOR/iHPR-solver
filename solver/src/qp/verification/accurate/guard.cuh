#ifndef CCONV_DEVICE_ACCURATE_GUARD_CUH
#define CCONV_DEVICE_ACCURATE_GUARD_CUH

#include "../../state/model.cuh"

namespace gd::accurate {

// Optional, read-only confirmation of the recovered public point.
// Model, CSR, transpose, offsets and allocation lengths must be trusted.
// This only checks the box/support domains and the three primary tests.
// A false return also covers insufficient precision to prove a pass.
bool confirm(const Model &model, Point point, double tolerance);

// Alternate interface for callers keeping the verdict on the device.
// Use a fresh scratch pool that lives until both kernels have finished.
// verdict must point to a device int. A confirmed point writes 1, else 0.
void enqueue(const Model &model, Point point, double tolerance,
             int *verdict, Pool &scratch);

} // namespace gd::accurate
#endif
