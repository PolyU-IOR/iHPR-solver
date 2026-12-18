#pragma once
#include "../state/solver.hpp"
#include <cufft.h>
#include <cstddef>

namespace hprlp { namespace poisson { namespace kernels {
// Counts are [invalid, observations, active sources]. All outputs on device.
void certify(const LP_info_gpu&, int q, double* scale, int* counts);
void maps(const LP_info_gpu&, int q, int* observations, int* sources);
void spectrum(cufftDoubleComplex*, int side, double scale, bool multiply);
void response(const double* green, int q, const int* observations,
              const int* sources, LP_info_gpu&, const LP_info_gpu&, int* invalid);
void odd_rhs(double*, int q, const int* locations, const double* values,
             int count, bool temperature_ids);
void extract(const double*, int q, double* output, bool temperature_layout);
void scatter_sources(int nt, const int*, const double*, int count, double* x);
void recover_z(const LP_info_gpu&, const double* y, double* z);
void scatter_z(int nt, const int*, const double*, int count, double* z);
}}}
