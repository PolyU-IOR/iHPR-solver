# Optional C++ file API. Default solver products keep their existing link sets.
API_FLAGS := $(G_INC) $(G_HOST) -D_GLIBCXX_USE_CXX11_ABI=0 -DIHPR_FILE_API -MMD -MP
API_LIBS := libccgpu.a
API_LINK := $(G_LIBS)
ifneq ($(strip $(CUDSS_ROOT)),)
API_FLAGS += $(LP_INC) -DCC_WITH_HPRLP
API_LIBS := libcclp.a libccgpu.a libhprlp.a libihpr_conic.so
API_LINK := $(LP_LINK) -Xlinker -rpath -Xlinker '$$ORIGIN'
# Keep the CBF kernels in their own link unit. The QP bridge also instantiates
# conic templates. Only the synchronous file entry crosses this boundary.
CBF_FLAGS := -D_GLIBCXX_USE_CXX11_ABI=0 -DIHPR_FILE_API -MMD -MP
$(eval $(call compile,cbf_api,$(CONE),$(NVCC) $(NVCOMMON) $(CFLAGS_CONE) $(CBF_FLAGS) -Xcompiler -fopenmp -Xcompiler -fPIC))
$(eval $(call compile,cbf_api,$(CBF),$(CXX) -O3 -std=c++17 -Wall -Wextra -fopenmp -fPIC $(CBF_FLAGS)))
$(eval $(call compile,cbf_api,$(RAY),$(CXX) -O3 -std=c++17 -Wall -Wextra -ffp-contract=off -fPIC $(CBF_FLAGS)))
$(D)/libihpr_conic.so: $(call objects,cbf_api,$(CONE) $(CBF) $(RAY)) mk/conic.map
	$(NVCC) $(NVCOMMON) -shared -o $@ $(filter %.o,$^) $(LINK_CONE) \
	    -Xlinker -soname -Xlinker libihpr_conic.so -Xlinker --version-script=mk/conic.map
PRODUCTS += libihpr_conic.so
endif

API_SOURCES := src/api/solve.cpp $(MAIN)
$(eval $(call compile,file_api,$(API_SOURCES),$(CXX) $(API_FLAGS)))
$(D)/libihpr.a: $(call objects,file_api,$(API_SOURCES)) $(RULES)
	$(archive)
PRODUCTS += libihpr.a example
CLIENT_FLAGS := -std=c++17 -O2 -Wall -Wextra -D_GLIBCXX_USE_CXX11_ABI=0 -Iinclude
$(eval $(call compile,example_obj,app/example.cpp,$(CXX) $(CLIENT_FLAGS) -MMD -MP))
$(D)/example: $(call objects,example_obj,app/example.cpp) $(addprefix $(D)/,libihpr.a $(API_LIBS))
	$(NV) -arch=sm_$(SM) -o $@ $^ $(API_LINK)

.PHONY: api client
api: $(addprefix $(GOUT)/,libihpr.a $(API_LIBS) example)
# Link a standalone translation unit next to its libraries.
client: api
	@test -n "$(IHPR_CLIENT)" || { echo "Set IHPR_CLIENT to a C++ source file" >&2; exit 2; }
	$(CXX) $(CLIENT_FLAGS) -c "$(IHPR_CLIENT)" -o "$(D)/client.o"
	$(NV) -arch=sm_$(SM) -o "$(GOUT)/client" "$(D)/client.o" $(addprefix $(GOUT)/,libihpr.a $(API_LIBS)) $(API_LINK)
