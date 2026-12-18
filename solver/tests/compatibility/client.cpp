// Compile as a client. The headers must not rely on solver-private -I flags.
#ifdef IHPR_COMPAT
#include "lp.hpp"
#include "HPRLP.h"
#include "batch/batched_solver.h"
#include "io/bqp/bqp.h"
#else
#include <ihpr/file.hpp>
#include <ihpr/lp.h>
#include <ihpr/qp.h>
#include <ihpr/conic.h>
#include <ihpr/bqp.h>
#endif
#include <cstdio>
#include <cstddef>
int main() {
    std::printf("settings %zu report %zu work %zu certificate %zu lp %zu parameters %zu result %zu file %zu\n",
        sizeof(CCGPUSettings), sizeof(CCGPUReport), sizeof(CCDeviceStats),
        sizeof(IHPRCertificate), sizeof(LP_info_cpu), sizeof(HPRLP_parameters),
        sizeof(HPRLP_results), sizeof(ihpr::FileSolution));
}
