CXX      ?= c++
CXXFLAGS ?= -std=c++17 -Wall -Wextra -Werror
LDFLAGS  ?= -pthread
PYTHON   ?= python3

BUILD_DIR ?= build
SHIM_DIR  := $(BUILD_DIR)/larcoreobj_shim
SHIM_HDR  := $(SHIM_DIR)/larcoreobj/SimpleTypesAndConstants/geo_types.h
OBJ_DIR   := $(BUILD_DIR)/obj
PYCACHE   := $(BUILD_DIR)/pycache
TEST_BIN  := $(BUILD_DIR)/test_standalone_cpp

STANDALONE_SRCS := \
	ImagePipeline/ImageFeaturesValidation.cc \
	ImagePipeline/InferencePlaneTriplet.cc \
	ImagePipeline/InferenceProtocol.cc \
	ImagePipeline/InferenceProcess.cc

STANDALONE_OBJS := $(patsubst ImagePipeline/%.cc,$(OBJ_DIR)/%.o,$(STANDALONE_SRCS))
PYTHON_SRCS     := $(sort $(wildcard runtime/inference/*.py))
SHELL_SCRIPTS   := describe-definitions.sh $(sort $(wildcard scripts/*.sh runtime/scripts/*.sh))
CAMPAIGN_XMLS   := $(sort $(wildcard xml/*.xml))

.PHONY: all help build test test-cpp test-python check-shell check-xml check clean

all: check

help:
	@printf '%s\n' \
		'Targets for standalone checks (no CVMFS/LArSoft required):' \
		'  make build        Compile standalone C++17 sources and test binary' \
		'  make test-cpp     Run C++17 unit tests and C++/Python protocol round-trip' \
		'  make test-python  Compile-check runtime/inference/*.py and run Python unit tests' \
		'  make test         Run test-cpp and test-python' \
		'  make check-shell  Syntax-check shell scripts with bash -n' \
		'  make check-xml    Validate xml/*.xml well-formedness with xmllint' \
		'  make check        Run build, test, check-shell, and check-xml (default)' \
		'  make clean        Remove $(BUILD_DIR)/' \
		'' \
		'Note: Full ubana/LArSoft builds still require MRB inside the MicroBooNE' \
		'container (see INSTALL.md).'

$(SHIM_HDR):
	@mkdir -p $(dir $@)
	@printf '%s\n' \
		'#ifndef GEO_TYPES_SHIM_H' \
		'#define GEO_TYPES_SHIM_H' \
		'namespace geo {' \
		'enum View_t { kU = 0, kV = 1, kW = 2, kUnknown = -1 };' \
		'}' \
		'#endif' > $@

$(OBJ_DIR)/%.o: ImagePipeline/%.cc $(SHIM_HDR)
	@mkdir -p $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -I. -I$(SHIM_DIR) -c $< -o $@

$(TEST_BIN): tests/test_standalone_cpp.cc $(STANDALONE_OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -I. -I$(SHIM_DIR) $< $(STANDALONE_OBJS) -o $@

build: $(TEST_BIN)

test-cpp: build
	./$(TEST_BIN)
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/test_protocol_roundtrip.py ./$(TEST_BIN)

test-python:
	@mkdir -p $(PYCACHE)
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -c \
		'import os, py_compile, sys; out = sys.argv[1]; [py_compile.compile(p, cfile=os.path.join(out, os.path.basename(p) + "c"), doraise=True) for p in sys.argv[2:]]' \
		$(PYCACHE) $(PYTHON_SRCS)
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest discover -s tests -p 'test_runtime_*.py' -v

test: test-cpp test-python

check-shell:
	bash -n $(SHELL_SCRIPTS)

check-xml:
	xmllint --noout $(CAMPAIGN_XMLS)

check: build test check-shell check-xml

clean:
	rm -rf $(BUILD_DIR)
