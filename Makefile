CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic
.PHONY: test
test: build/test_model
	./build/test_model

build/test_model: src/test_model.cpp src/neuron.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@
