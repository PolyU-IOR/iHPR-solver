REPLAY := tools/verify/replay.cu
$(eval $(call compile,replay-objects,$(REPLAY),$(NV) $(G_INC) $(filter-out -DNDEBUG,$(G_FLAGS)) --ftz=false --fmad=false))
$(D)/replay: $(call objects,replay-objects,$(REPLAY)) $(call objects,qp,src/qp/lifting/input.cu) $(CARD_O)
	$(NV) -arch=sm_$(SM) -o $@ $^ -lcudart -lgomp -lpthread $(EXTRA_LINK)
PRODUCTS += replay

ifneq ($(strip $(CUDSS_ROOT)),)
$(eval $(call compile,verify,tools/verify/check_ray.cpp,$(CXX) -std=c++17 -O3 -fopenmp -ffp-contract=off -MMD -MP))
$(eval $(call compile,verify,tools/verify/direct_ray.cpp,$(CXX) -std=c++17 -O3 -ffp-contract=off -MMD -MP))
$(eval $(call compile,verify,tools/verify/check_cone.cpp,$(CXX) -O3 -std=c++17 -Wall -Wextra -ffp-contract=off -MMD -MP))
$(D)/check_ray: $(call objects,verify,tools/verify/check_ray.cpp) $(call objects,cone,src/io/cbf.cpp src/conic/verification/ray.cpp)
	$(CXX) -std=c++17 -O3 -fopenmp -ffp-contract=off $^ -o $@
$(D)/direct_ray: $(call objects,verify,tools/verify/direct_ray.cpp)
	$(CXX) -std=c++17 -O3 -ffp-contract=off $< -o $@
$(D)/check_cone: $(call objects,verify,tools/verify/check_cone.cpp)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -ffp-contract=off $< -o $@
$(eval $(call compile,verify,tools/verify/check_lp.cpp,$(CXX) $(LP_FLAGS)))
$(D)/check_lp: $(call objects,verify,tools/verify/check_lp.cpp) $(D)/libhprlp.a
	$(NV) -arch=sm_$(SM) -o $@ $^ $(LP_LINK)
PRODUCTS += check_ray direct_ray check_cone check_lp
endif
