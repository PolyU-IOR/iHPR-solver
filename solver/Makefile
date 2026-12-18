# One nonrecursive GNU Make graph. Use distinct public outputs for each mode.
.DEFAULT_GOAL := all
.DELETE_ON_ERROR:
include mk/config.mk
include mk/rules.mk
include mk/qp.mk
include mk/verify.mk
include mk/tests.mk

# Packaging only. Do not feed aliases into compilation or link prerequisites.
.PHONY: compat
compat:
	@sh mk/compat.sh

.PHONY: all tests check cc-device cc-device-tests cc-replay
all: cc-device cc-replay $(GOUT)/ihpr
cc-device: $(GOUT)/solve_gpu $(GOUT)/libccgpu.a
cc-replay: $(GOUT)/replay
cc-device-tests: $(GOUT)/test_guard $(GOUT)/test_api $(GOUT)/test_maps
tests: all cc-device-tests
check: tests
	python3 -B tests/regression/smoke.py "$(GOUT)"

ifneq ($(strip $(CUDSS_ROOT)),)
include mk/conic.mk
include mk/dependencies.mk
include mk/lp.mk
include mk/lp-tests.mk
all: cc-device-lp cone $(addprefix $(GOUT)/,check_cone check_ray direct_ray)
tests: cc-lp-tests $(GOUT)/check_lp
check: check-lp
.PHONY: check-lp
check-lp: all test-host test-lp-host test-lp-device
	IHPR_BIN="$(abspath $(GOUT))" python3 -B -m tests.regression.lp_smoke
	IHPR_BIN="$(abspath $(GOUT))" python3 -B tests/regression/structured_smoke.py
	python3 -B tests/regression/proof_smoke.py "$(GOUT)"
endif

$(D)/launch: app/launch.cpp $(RULES)
	@mkdir -p "$(@D)"
	$(CXX) -O2 -std=c++17 -Wall -Wextra -MMD -MP $< -o $@
$(D)/ihpr.sh: app/options.sh src/driver/modes.sh app/exec.sh
	@mkdir -p "$(@D)"
	cat $^ > "$@"
$(GOUT)/ihpr: $(D)/ihpr.sh $(GOUT)/launch select-config
	@mkdir -p "$(@D)"
	@if ! cmp -s "$<" "$@" || ! test -x "$@"; then install -m 755 "$<" "$@"; fi

include mk/interface.mk

# A linker output must never double as an object directory.
OBJECT_DIRS := $(sort $(foreach f,$(patsubst $(D)/%,%,$(OBJS)),$(firstword $(subst /, ,$(f)))))
ifneq ($(strip $(filter $(PRODUCTS) ihpr.sh launch,$(OBJECT_DIRS))),)
$(error An object directory conflicts with a product)
endif

# Select the right products on A -> B -> A without relinking clean objects.
.PHONY: select-config
$(addprefix $(GOUT)/,$(PRODUCTS) launch): $(GOUT)/%: $(D)/% select-config
	$(publish)
-include $(OBJS:.o=.d) $(D)/launch.d
