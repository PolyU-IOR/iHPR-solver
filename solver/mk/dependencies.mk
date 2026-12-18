PSLP_DIR := third_party/PSLP
GPU_PRESOLVER_DIR := third_party/GPU-Preprocessor/lp
PSLP_INCLUDES := $(addprefix -I$(PSLP_DIR)/include/,PSLP core data_structures explorers)
PSLP_DEFINES := -DPSLP_VERSION=\"0.0.8\" -D_POSIX_C_SOURCE=200809L -DNDEBUG
GPU_PRESOLVER_INCLUDES := -I$(GPU_PRESOLVER_DIR)/include
GPU_PRESOLVER_VARIANT_FLAGS := -include src/lp/presolve/gpu_presolver_variant_config.h
PSLP_SOURCES := $(wildcard $(PSLP_DIR)/src/core/*.c) $(wildcard $(PSLP_DIR)/src/explorers/*.c)
GPU_PRESOLVER_SOURCES := \
	$(GPU_PRESOLVER_DIR)/src/folding/folding.cu \
	$(GPU_PRESOLVER_DIR)/src/folding/folding_kernels.cu \
	$(GPU_PRESOLVER_DIR)/src/folding/folding_map.cu \
	$(GPU_PRESOLVER_DIR)/src/folding/folding_reduce.cu \
	$(GPU_PRESOLVER_DIR)/src/folding/folding_refinement.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_poisson.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/transpose64.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/device_recovery.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/identity_plan.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/fixed_col_tape.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/gpu_postsolve.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/fixed_variable_tape.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/postsolve/postsolve_piecewise_linear_reformulation_absolute_value.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/postsolve/postsolve_piecewise_linear_reformulation_variable_pair.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/postsolve/postsolve_row_sparsification.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/gpu_presolve.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_row_sparsification.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/gpu_presolve_kernels.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/presolve_structs.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/piecewise_linear/shifted_antipodal.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_two_row_variable_elimination.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_column_domination.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_infeasible_and_fixed_variables.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_infeasible_and_redundant_rows.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_doubleton_equations.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_dual_fix.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_empty_columns.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_empty_rows.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/piecewise_linear/epigraph.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_parallel_columns.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_parallel_rows.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_zero_cost_product_variables.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_bound_strengthening.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_redundant_variable_bounds.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_singleton_columns.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/rule_singleton_rows.cu \
	$(GPU_PRESOLVER_DIR)/src/presolve/rules/piecewise_linear/absolute_value.cu

PSLP_O := $(call objects,pslp,$(PSLP_SOURCES))
$(eval $(call compile,pslp,$(PSLP_SOURCES),$(CC) -O3 -fPIC -MMD -MP $(PSLP_INCLUDES) $(PSLP_DEFINES)))
PRESOLVE_FLAGS := $(LP_CUDA) -MMD -MP $(LP_INC) -I$(CUDA_ROOT)/include $(GPU_PRESOLVER_INCLUDES) $(GPU_PRESOLVER_VARIANT_FLAGS)
# The force-included header isolates both implementation namespaces and CCCL.
define variant
$(call compile,int$(1),$(GPU_PRESOLVER_SOURCES),$(NVCC) $(PRESOLVE_FLAGS) -DGPUPREPROCESSOR_USE_INT64_NNZ=$(2))
$(D)/int$(1)/adapter.o: src/lp/presolve/detail/gpu_presolver_variant.cpp $(RULES)
	@mkdir -p "$$(@D)"
	$(NVCC) $(PRESOLVE_FLAGS) -DGPUPREPROCESSOR_USE_INT64_NNZ=$(2) -c $$< -o $$@
OBJS += $(D)/int$(1)/adapter.o
PRESOLVER_O += $(call objects,int$(1),$(GPU_PRESOLVER_SOURCES)) $(D)/int$(1)/adapter.o
endef
PRESOLVER_O :=
$(eval $(call variant,32,0))
$(eval $(call variant,64,1))
