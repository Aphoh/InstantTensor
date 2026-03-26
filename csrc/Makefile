# Makefile for building libinstanttensor.so (C API shared library)
#
# Usage:
#   make                    # Build libinstanttensor.so
#   make DEBUG=1            # Build with debug symbols
#   make clean              # Remove build artifacts
#
# The resulting library does NOT depend on Python or pybind11.

CSRC_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT_DIR := $(abspath $(CSRC_DIR)/..)
THIRD_PARTY := $(CSRC_DIR)/third_party

# libaio
LIBAIO_DIR := $(THIRD_PARTY)/libaio
LIBAIO_SRC := $(LIBAIO_DIR)/src
LIBAIO_SONAME := libinstanttensor_aio.so.1
LIBAIO_SO_FILENAME := libinstanttensor_aio.so.1.0.2
LIBAIO_SO_LINKNAME := libinstanttensor_aio.so
LIBAIO_LINK_SHORT := instanttensor_aio

# Boost header-only includes
BOOST_LIBS := $(THIRD_PARTY)/boost/libs
BOOST_INCLUDES := $(wildcard $(BOOST_LIBS)/*/include)
BOOST_INCLUDES := $(foreach d,$(BOOST_INCLUDES),-I$(d))

# Include dirs
INCLUDES := -I$(CSRC_DIR) \
            -I$(THIRD_PARTY)/dlpack/include \
            -I$(LIBAIO_SRC) \
            $(BOOST_INCLUDES)

# Compiler settings
CXX := g++
CXXFLAGS := -std=c++17 -fPIC $(INCLUDES)
LDFLAGS := -shared -Wl,-rpath,'$$ORIGIN' -L$(LIBAIO_SRC) -ldl -l$(LIBAIO_LINK_SHORT)

ifdef DEBUG
CXXFLAGS += -O0 -g
else
CXXFLAGS += -O2
endif

# Output
BUILD_DIR := $(ROOT_DIR)/build/capi
LIB_NAME := libinstanttensor.so
TARGET := $(BUILD_DIR)/$(LIB_NAME)

# Sources
SRCS := $(CSRC_DIR)/main.cpp $(CSRC_DIR)/instant_tensor_c_api.cpp
OBJS := $(BUILD_DIR)/main.o $(BUILD_DIR)/instant_tensor_c_api.o

.PHONY: all clean libaio

all: libaio $(TARGET)
	@# Copy libaio soname next to our lib so rpath $ORIGIN works
	@cp $(LIBAIO_SRC)/$(LIBAIO_SO_FILENAME) $(BUILD_DIR)/$(LIBAIO_SONAME)

libaio:
	@make --silent -B -C $(LIBAIO_DIR) soname=$(LIBAIO_SONAME)
	@ln -sf $(LIBAIO_SO_FILENAME) $(LIBAIO_SRC)/$(LIBAIO_SO_LINKNAME)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# main.cpp compiled WITHOUT INSTANTTENSOR_PYTHON_BINDINGS -> no pybind11 dependency
$(BUILD_DIR)/main.o: $(CSRC_DIR)/main.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(BUILD_DIR)/instant_tensor_c_api.o: $(CSRC_DIR)/instant_tensor_c_api.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(TARGET): $(OBJS)
	$(CXX) -o $@ $^ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)
