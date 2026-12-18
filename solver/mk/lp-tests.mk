LP_HOST_TESTS := runtime_defaults restart_control cr_scaling_policy \
                 scaling_safety_policy sieving_dispatch_policy
LP_DEVICE_TESTS := gpu_presolve_terminal row_sparsify row_sparsify_device \
                   poisson_presolve_gpu paired_flow_order sieved_lambda sieving_epoch_gpu \
                   ruiz_scaling_gpu sieving_dispatch_gpu row_col_sieving_gpu \
                   pair_primal_postsolve32 pair_primal_postsolve64
LP_CHECKS := $(LP_HOST_TESTS) $(LP_DEVICE_TESTS)
LP_PAIR_FLAGS := $(GPU_PRESOLVER_INCLUDES) $(GPU_PRESOLVER_VARIANT_FLAGS)
PRODUCTS += $(addprefix test_lp_,$(LP_CHECKS))
LP_HOST_BINS := $(addprefix $(GOUT)/test_lp_,$(LP_HOST_TESTS))
LP_DEVICE_BINS := $(addprefix $(GOUT)/test_lp_,$(LP_DEVICE_TESTS))
.PHONY: cc-lp-tests test-lp-host test-lp-device
cc-lp-tests: $(LP_HOST_BINS) $(LP_DEVICE_BINS)

define lp_test
$(call compile,tests/$(1),$(2),$(NV) $(LP_TEST_FLAGS) $(3))
$(D)/test_lp_$(1): $(call objects,tests/$(1),$(2)) $(D)/libhprlp.a
	$$(NV) -arch=sm_$$(SM) -o $$@ $$^ $$(LP_LINK)
endef
$(eval $(call lp_test,runtime_defaults,tests/unit/lp/runtime_defaults_test.cpp))
$(eval $(call lp_test,restart_control,tests/unit/lp/restart_control_test.cpp))
$(eval $(call lp_test,cr_scaling_policy,tests/unit/lp/cr_scaling_policy_test.cpp))
$(eval $(call lp_test,scaling_safety_policy,tests/unit/lp/scaling_safety_policy_test.cpp))
$(eval $(call lp_test,sieving_dispatch_policy,tests/unit/lp/sieving_dispatch_policy_test.cpp))
$(eval $(call lp_test,gpu_presolve_terminal,tests/gpu/lp/gpu_presolve_terminal_test.cpp))
$(eval $(call lp_test,row_sparsify,tests/gpu/lp/row_sparsify_test.cpp))
$(eval $(call lp_test,row_sparsify_device,tests/gpu/lp/row_sparsify_device_test.cpp))
$(eval $(call lp_test,poisson_presolve_gpu,tests/gpu/lp/poisson_presolve_gpu_test.cpp))
$(eval $(call lp_test,paired_flow_order,tests/gpu/lp/paired_flow_order_test.cu))
$(eval $(call lp_test,sieved_lambda,tests/gpu/lp/sieved_lambda_test.cu))
$(eval $(call lp_test,sieving_epoch_gpu,tests/gpu/lp/sieving_epoch_gpu_test.cu))
$(eval $(call lp_test,ruiz_scaling_gpu,tests/gpu/lp/ruiz_scaling_gpu_test.cu))
$(eval $(call lp_test,sieving_dispatch_gpu,tests/gpu/lp/sieving_dispatch_gpu_test.cu))
$(eval $(call lp_test,row_col_sieving_gpu,tests/gpu/lp/row_col_sieving_gpu_test.cu))
$(eval $(call lp_test,pair_primal_postsolve32,tests/gpu/lp/pair_primal_postsolve_gpu_test.cpp,$(LP_PAIR_FLAGS) -DGPUPREPROCESSOR_USE_INT64_NNZ=0))
$(eval $(call lp_test,pair_primal_postsolve64,tests/gpu/lp/pair_primal_postsolve_gpu_test.cpp,$(LP_PAIR_FLAGS) -DGPUPREPROCESSOR_USE_INT64_NNZ=1))

# These host tests require the CUDA toolkit but do not need a GPU.
test-lp-host: $(LP_HOST_BINS)
	@set -e; export CUDA_VISIBLE_DEVICES=""; \
	for test in $(LP_HOST_BINS); do echo "Running $$test"; "$$test"; done

test-lp-device: $(LP_DEVICE_BINS)
	@set -e; case "$$CUDA_VISIBLE_DEVICES" in ""|*,*) echo "Select one GPU" >&2; exit 2;; esac; \
	for test in $(LP_DEVICE_BINS); do echo "Running $$test"; "$$test"; done
