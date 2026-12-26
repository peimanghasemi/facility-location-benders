CXX ?= g++
CXXFLAGS ?= -O3 -march=native -shared -fPIC -std=c++17

cpp/libufl_cuts.so: cpp/ufl_cuts.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test: cpp/libufl_cuts.so
	pytest -q

bench: cpp/libufl_cuts.so
	python benchmarks/run_benchmark.py

clean:
	rm -f cpp/libufl_cuts.so
