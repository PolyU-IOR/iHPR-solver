# Keep the target role, source path and suffix in each object key.
objects = $(addprefix $(D)/$(1)/,$(addsuffix .o,$(2)))
define compile
$(call objects,$(1),$(2)): $(D)/$(1)/%.o: % $(RULES)
	@mkdir -p "$$(@D)"
	$(3) -c $$< -o $$@
OBJS += $(call objects,$(1),$(2))
endef

# Build each archive from scratch. Keep both adapter.o members in one ar.
define archive
	@mkdir -p "$(@D)"
	@set -e; tmp="$@.new.$$$$"; $(AR) rcs "$$tmp" $(filter %.o,$^) && mv -f "$$tmp" "$@"
endef
define publish
	@mkdir -p "$(@D)"
	@if ! cmp -s "$<" "$@"; then cp -p "$<" "$@.new.$$$$" && mv -f "$@.new.$$$$" "$@"; fi
endef
OBJS :=
PRODUCTS :=
