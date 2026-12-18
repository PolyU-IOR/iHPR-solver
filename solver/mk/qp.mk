QP_CORE := src/qp/lifting/input.cu src/qp/hpr/halpern.cu src/qp/verification/certificate.cu
GUARD := src/qp/verification/accurate/guard.cu
QP_TAIL := src/qp/solve.cu src/qp/hpr/maps.cu
MAIN := app/mps.cpp
CARDS := src/io/fast_mps.cpp
$(eval $(call compile,qp,$(QP_CORE) $(QP_TAIL),$(NV) $(G_INC) $(G_FLAGS) $(G_TUNE)))
$(eval $(call compile,qp,$(GUARD) tests/gpu/test_guard.cu,$(NV) $(G_INC) $(G_FLAGS) $(G_TUNE) --ftz=false --fmad=false))
$(eval $(call compile,general,$(MAIN) $(CARDS),$(CXX) $(G_INC) $(G_HOST) -MMD -MP))
QP_O := $(call objects,qp,$(QP_CORE) $(GUARD) $(QP_TAIL))
ifneq ($(strip $(CUDSS_ROOT)),)
BRIDGE := src/qp/conic_bridge/qp.cu
CONTROL := src/qp/corrections/control.cu
$(eval $(call compile,qp,$(BRIDGE),$(NV) $(G_INC) $(G_FLAGS) -Xcompiler -fopenmp))
$(eval $(call compile,qp,$(CONTROL),$(NV) $(G_INC) $(G_FLAGS) $(G_TUNE)))
QP_O += $(call objects,qp,$(BRIDGE) $(CONTROL))
endif
CARD_O := $(call objects,general,$(CARDS))
$(D)/libccgpu.a: $(QP_O) $(CARD_O) $(RULES)
	$(archive)
$(D)/solve_gpu: $(call objects,general,$(MAIN)) $(D)/libccgpu.a
	$(NV) -arch=sm_$(SM) -o $@ $^ $(G_LIBS)

$(eval $(call compile,api,tests/compatibility/api_test.c,$(CC) $(G_INC) -std=c11 -O2 -Wall -Wextra -MMD -MP))
$(eval $(call compile,maps,tests/gpu/map_tests.cu,$(NV) $(G_INC) $(G_FLAGS) $(G_TUNE)))
$(D)/test_api: $(call objects,api,tests/compatibility/api_test.c) $(D)/libccgpu.a
$(D)/test_maps: $(call objects,maps,tests/gpu/map_tests.cu) $(D)/libccgpu.a
$(D)/test_api $(D)/test_maps:
	$(NV) -arch=sm_$(SM) -o $@ $^ $(G_LIBS)
$(D)/test_guard: $(call objects,qp,$(GUARD) tests/gpu/test_guard.cu)
	$(NV) -arch=sm_$(SM) -o $@ $^ -lcudart $(EXTRA_LINK)
PRODUCTS += solve_gpu libccgpu.a test_api test_maps test_guard
