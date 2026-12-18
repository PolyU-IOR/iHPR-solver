LINK_CONE := -L$(CUDSS_ROOT)/lib -lcudss -lcublas -lcusolver -lgomp -lpthread -Xlinker -rpath -Xlinker $(abspath $(CUDSS_ROOT))/lib \
             -Xlinker -rpath -Xlinker $(CUDA_ROOT)/lib64 $(EXTRA_LINK)
CBF := src/io/cbf.cpp
RAY := src/conic/verification/ray.cpp
CONE := src/conic/solve.cu
$(eval $(call compile,cone,$(CONE),$(NVCC) $(NVCOMMON) $(CFLAGS_CONE) -Xcompiler -fopenmp -MMD -MP))
$(eval $(call compile,cone,$(CBF),$(CXX) -O3 -std=c++17 -Wall -Wextra -fopenmp -MMD -MP))
$(eval $(call compile,cone,$(RAY),$(CXX) -O3 -std=c++17 -Wall -Wextra -ffp-contract=off -MMD -MP))
.PHONY: cone
cone: $(BIN)/solve_cone
$(D)/solve_cone: $(call objects,cone,$(CONE) $(CBF) $(RAY))
	$(NVCC) $(NVCOMMON) -o $@ $^ $(LINK_CONE)
PRODUCTS += solve_cone
