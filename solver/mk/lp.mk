LP_LINK := -L$(CUDA_ROOT)/lib64 -lcublas -lcufft -lcusolver -lcusparse -lcurand \
           -lcuda -lz -ldl -lpthread -lgomp -L$(CUDSS_LIB_DIR) -lcudss \
           -Xlinker -rpath-link -Xlinker "$(NVRTC_LIB_DIR)" \
           -Xlinker --disable-new-dtags -Xlinker -rpath -Xlinker '$$ORIGIN/lib' \
           -Xlinker -rpath -Xlinker $(abspath $(CUDSS_LIB_DIR)) \
           -Xlinker -rpath -Xlinker $(CUDA_ROOT)/lib64 $(EXTRA_LINK)
LP_SOURCES := \
	src/lp/presolve/row_sparsify_device.cu \
	src/lp/presolve/poisson_presolve.cu \
	src/lp/kernels/poisson_kernels.cu \
	src/lp/presolve/row_sparsify.cpp \
	src/lp/presolve/row_sparsify_policy.cpp \
	src/lp/kernels/row_sparsify_kernels.cu \
	src/lp/presolve/pslp_integration.cpp \
	src/lp/presolve/gpu_presolver_integration.cpp \
	src/lp/presolve/gpu_presolver_copy.cu \
	src/io/lp/mps_reader.cpp \
	src/api/lp/bqp_model.cpp \
	src/io/lp/bqp/bqp.c \
	src/io/lp/bqp/zstd_dyn.c \
	src/gpu/memory/compressible_memory.cu \
	src/lp/state/cuda_utils.cu \
	src/lp/scaling/scaling.cu \
	src/lp/state/preprocessing/preprocess.cu \
	src/lp/scaling/power_iteration.cu \
	src/lp/hpr/sieving/sieved_lambda.cu \
	src/lp/hpr/sieving/sieving_metric.cu \
	src/lp/hpr/sieving/pair_observation.cu \
	src/lp/hpr/restart/restart_control.cpp \
	src/lp/hpr/monitor/progress_monitor.cu \
	src/lp/hpr/sieving/col_sieving.cu \
	src/lp/hpr/sieving/row_sieving.cu \
	src/lp/hpr/sieving/sieving_dispatch.cu \
	src/lp/kernels/row_sieving_kernels.cu \
	src/lp/kernels/sieving_dispatch_kernels.cu \
	src/lp/hpr/iteration/main_iterate.cu \
	src/reporting/lp/solver_output.cpp \
	src/lp/hpr/graph/cuda_graph.cu \
	src/lp/solve.cu \
	src/api/lp/model.cpp \
	src/lp/batch/batched_solver.cu \
	src/lp/kernels/shared/vector_kernels.cu \
	src/lp/kernels/shared/scaling_kernels.cu \
	src/lp/kernels/shared/ruiz_kernels.cu \
	src/lp/kernels/shared/residual_kernels.cu \
	src/lp/kernels/shared/halpern_kernels.cu \
	src/lp/kernels/backends/simple/simple_update_kernels.cu \
	src/lp/kernels/backends/generic/generic_fused_kernels.cu \
	src/lp/kernels/backends/unit/unit_kernels.cu \
	src/lp/kernels/backends/unit/signed_unit_kernels.cu \
	src/lp/kernels/backends/dictionary/dictionary_kernels.cu \
	src/lp/kernels/backends/structured/structured_kernels.cu \
	src/lp/kernels/backends/structured/factorized_stencil_kernels.cu \
	src/lp/kernels/backends/structured/grid_slack_laplacian_kernels.cu
LP_KERNELS := \
	src/lp/kernels/poisson_kernels.cu \
	src/lp/kernels/row_sparsify_kernels.cu \
	src/lp/kernels/row_sieving_kernels.cu \
	src/lp/kernels/sieving_dispatch_kernels.cu \
	src/lp/kernels/shared/vector_kernels.cu \
	src/lp/kernels/shared/scaling_kernels.cu \
	src/lp/kernels/shared/ruiz_kernels.cu \
	src/lp/kernels/shared/residual_kernels.cu \
	src/lp/kernels/shared/halpern_kernels.cu \
	src/lp/kernels/backends/simple/simple_update_kernels.cu \
	src/lp/kernels/backends/generic/generic_fused_kernels.cu \
	src/lp/kernels/backends/unit/unit_kernels.cu \
	src/lp/kernels/backends/unit/signed_unit_kernels.cu \
	src/lp/kernels/backends/dictionary/dictionary_kernels.cu \
	src/lp/kernels/backends/structured/structured_kernels.cu \
	src/lp/kernels/backends/structured/factorized_stencil_kernels.cu \
	src/lp/kernels/backends/structured/grid_slack_laplacian_kernels.cu

LP_C := $(filter %.c,$(LP_SOURCES))
LP_CPP := $(filter %.cpp,$(LP_SOURCES))
LP_CU := $(filter %.cu,$(LP_SOURCES))
LP_BASE := $(LP_CUDA) -MMD -MP $(LP_INC) -I$(CUDA_ROOT)/include $(PSLP_INCLUDES)
LP_CORE := $(LP_BASE) -DHPRLP_HAS_GPU_PRESOLVER=1
LP_SOLVE := src/lp/solve.cu
$(eval $(call compile,lp,$(LP_C),$(CC) -O3 -std=c11 -fPIC -Wall -Wextra -MMD -MP -Iinclude/ihpr))
$(eval $(call compile,lp,$(LP_KERNELS),$(NVCC) $(LP_BASE)))
$(eval $(call compile,lp,$(filter-out $(LP_KERNELS) $(LP_SOLVE),$(LP_CPP) $(LP_CU)),$(NVCC) $(LP_CORE)))
$(eval $(call compile,lp,$(LP_SOLVE),$(NVCC) $(LP_CUDA) -I"$(abspath $(CUDSS_INCLUDE_DIR))" -MMD -MP $(LP_INC) -I$(CUDA_ROOT)/include $(PSLP_INCLUDES) -DHPRLP_HAS_GPU_PRESOLVER=1))
LP_O := $(call objects,lp,$(LP_C) $(LP_CPP) $(LP_CU))
$(D)/libhprlp.a: $(LP_O) $(PSLP_O) $(PRESOLVER_O) $(RULES)
	$(archive)

LP_ADAPTER := src/driver/file.cpp src/io/lp_format.cpp
$(eval $(call compile,adapter,$(MAIN) $(LP_ADAPTER),$(CXX) $(LP_FLAGS)))
$(D)/libcclp.a: $(call objects,adapter,$(LP_ADAPTER)) $(RULES)
	$(archive)
$(D)/solve_gpu_lp: $(call objects,adapter,$(MAIN)) $(D)/libcclp.a $(D)/libccgpu.a $(D)/libhprlp.a
	$(NV) -arch=sm_$(SM) -o $@ $^ $(LP_LINK)
PRODUCTS += libcclp.a libhprlp.a solve_gpu_lp

# The old library path is an output only. No recursive project lives there.
LP_ARCHIVE := $(OUTPUT_PREFIX)hpr_lp/build/ihpr/lib/libhprlp.a
$(LP_ARCHIVE): $(D)/libhprlp.a select-config
	$(publish)
.PHONY: cc-device-lp cc-hpr-lp check-adapters
cc-device-lp: $(GOUT)/solve_gpu_lp $(GOUT)/libcclp.a $(GOUT)/libccgpu.a cc-hpr-lp
cc-hpr-lp: $(LP_ARCHIVE) $(GOUT)/libhprlp.a
check-adapters: $(D)/libhprlp.a
	@test "$$($(AR) t $< | grep -cx adapter.o)" = 2
	@nm --defined-only -C "$<" | grep -F 'hprlp_gpu_presolver_backend32('
	@nm --defined-only -C "$<" | grep -F 'hprlp_gpu_presolver_backend64('
