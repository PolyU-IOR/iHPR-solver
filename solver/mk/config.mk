CUDA_ROOT ?= /usr/local/cuda
CUDSS_ROOT ?= $(if $(wildcard $(CUDA_ROOT)/include/cudss.h),$(CUDA_ROOT))
SM ?= 90
# Keep the traditional paths by default. A build root relocates all products,
# including the LP archive and copies of the example files.
OUTPUT_PREFIX := $(if $(strip $(IHPR_BUILD_ROOT)),$(patsubst %/,%,$(IHPR_BUILD_ROOT))/)
GOUT ?= $(OUTPUT_PREFIX)cconv/$(if $(CUDSS_ROOT),gpu,qp)
BIN := $(GOUT)
CUDSS_INCLUDE_DIR ?= $(CUDSS_ROOT)/include
CUDSS_LIB_DIR ?= $(CUDSS_ROOT)/lib
NVRTC_LIB_DIR ?= $(CUDA_ROOT)/lib64
HOST_COMPILER ?= $(CXX)
NV := $(CUDA_ROOT)/bin/nvcc
NVCC := $(CUDA_ROOT)/bin/nvcc
G_TUNE ?=
MTLIB := $(abspath $(CUDSS_ROOT))/lib/libcudss_mtlayer_gomp.so
G_INC := -Iinclude -Isrc -Iinclude/ihpr -I$(CUDA_ROOT)/include
G_HOST := -std=c++17 -O3 -Wall -Wextra -DNDEBUG -ffp-contract=off -fopenmp
G_FLAGS := -std=c++17 -O3 -arch=sm_$(SM) -lineinfo -DNDEBUG -Xcompiler=-fPIC -MMD -MP
G_LIBS := -lcudart -lgomp -lpthread
NVCOMMON := -std=c++17 -O3 -arch=sm_$(SM) -lineinfo -DNDEBUG
CFLAGS_CONE := -Iinclude -Iinclude/ihpr -I$(CUDSS_ROOT)/include
ifneq ($(strip $(CUDSS_ROOT)),)
G_INC += -DCC_DIRECT -I$(CUDSS_ROOT)/include
G_LIBS += -L$(CUDSS_ROOT)/lib -lcudss -lcublas -lcusolver -Xlinker -rpath -Xlinker $(abspath $(CUDSS_ROOT))/lib -Xlinker -rpath -Xlinker $(CUDA_ROOT)/lib64 $(EXTRA_LINK)
ifneq (,$(wildcard $(MTLIB)))
CFLAGS_CONE += -DCC_CUDSS_MT=\"$(MTLIB)\"
G_INC += -DCC_CUDSS_MT=\"$(MTLIB)\"
endif
endif
LP_INC := -Iinclude/ihpr -Isrc/lp/kernels
LP_FLAGS := $(G_INC) $(LP_INC) $(G_HOST) -DCC_WITH_HPRLP -D_GLIBCXX_USE_CXX11_ABI=0 -MMD -MP
LP_CUDA := -O2 --std=c++17 -arch=sm_$(SM) -Xcompiler -fPIC \
           -D_GLIBCXX_USE_CXX11_ABI=0 -DCUSPARSE_ENABLE_EXPERIMENTAL_API -ccbin $(HOST_COMPILER)
LP_TEST_FLAGS := -std=c++17 -O2 -arch=sm_$(SM) $(LP_INC) -D_GLIBCXX_USE_CXX11_ABI=0 \
                 -DCUSPARSE_ENABLE_EXPERIMENTAL_API -MMD -MP
RULES := Makefile $(sort $(wildcard mk/*.mk))
quote = '$(subst ','"'"',$(1))'
key_fields := CUDA_ROOT CUDSS_ROOT CUDSS_INCLUDE_DIR CUDSS_LIB_DIR NVRTC_LIB_DIR SM \
    CC CXX AR HOST_COMPILER NV NVCC G_INC G_HOST G_FLAGS G_TUNE G_LIBS EXTRA_LINK \
    NVCOMMON CFLAGS_CONE LP_INC LP_FLAGS LP_CUDA LP_TEST_FLAGS
CONFIG := $(word 1,$(shell printf '%s\n' $(foreach v,$(key_fields),$(call quote,$(v)=$($(v)))) | sha256sum))
ifeq ($(CONFIG),)
$(error Cannot compute build key. Install sha256sum)
endif
D := $(GOUT)/.obj/$(CONFIG)
