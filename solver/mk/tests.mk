HOST_TESTS := test_lp_format test_lp_policy test_free_rows test_lp_extended test_density
PRODUCTS += $(HOST_TESTS)
.PHONY: test-host
test-host: $(addprefix $(GOUT)/,$(HOST_TESTS))
	OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE $(GOUT)/test_lp_format
	$(GOUT)/test_lp_policy
	$(GOUT)/test_free_rows
	$(GOUT)/test_lp_extended
	$(GOUT)/test_density

HOST_CXX := $(CXX) -std=c++17 -O2 -Wall -Wextra -MMD -MP
FORMAT_TEST := tests/unit/lp_format_test.cpp src/io/lp_format.cpp
$(eval $(call compile,host,$(FORMAT_TEST),$(CXX) $(G_HOST) -Iinclude/ihpr -MMD -MP))
$(eval $(call compile,host,tests/unit/lp_policy_test.cpp,$(HOST_CXX) -Isrc/lp))
$(eval $(call compile,host,tests/unit/free_rows.cpp,$(CXX) $(G_INC) $(filter-out -DNDEBUG,$(G_HOST)) -MMD -MP))
$(eval $(call compile,host,tests/unit/lp_extended_test.cpp,$(HOST_CXX) -ffp-contract=off -Iinclude/ihpr))
$(eval $(call compile,host,tests/unit/density.cpp,$(HOST_CXX) -Iinclude))
$(D)/test_lp_format: $(call objects,host,$(FORMAT_TEST))
$(D)/test_lp_policy: $(call objects,host,tests/unit/lp_policy_test.cpp)
$(D)/test_free_rows: $(call objects,host,tests/unit/free_rows.cpp) $(CARD_O)
$(D)/test_lp_extended: $(call objects,host,tests/unit/lp_extended_test.cpp)
$(D)/test_density: $(call objects,host,tests/unit/density.cpp)
$(addprefix $(D)/,$(HOST_TESTS)):
	$(CXX) $^ -fopenmp -o $@

.PHONY: test-layout test-clients
test-layout:
	python3 -B tests/regression/layout.py
	python3 -B tests/compatibility/commands.py
	python3 -B tests/unit/paths.py
	python3 -B tests/regression/console_cadence.py

# Compilation only. These clients require toolkit headers but no device.
test-clients:
	$(CC) -std=c11 -Iinclude -fsyntax-only tests/compatibility/api_test.c
	$(CXX) -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 -Iinclude -I$(CUDA_ROOT)/include -fsyntax-only tests/compatibility/client.cpp
	python3 -B tests/compatibility/headers.py $(CXX) -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 -I$(CUDA_ROOT)/include

# Compatibility for scripts that supply the original public example paths.
FIXTURE_OUT := $(OUTPUT_PREFIX)cconv/device/fixtures
MPS_EXAMPLES := $(patsubst tests/fixtures/mps/%,$(FIXTURE_OUT)/%,$(wildcard tests/fixtures/mps/*.mps.txt))
ifneq ($(MPS_EXAMPLES),)
$(MPS_EXAMPLES): $(FIXTURE_OUT)/%: tests/fixtures/mps/%
	@mkdir -p "$(@D)"
	@cp -p "$<" "$@"
$(GOUT)/ihpr: $(MPS_EXAMPLES)
endif
