// Closed-form Benders separation for uncapacitated facility location.
//
// For every customer j the facilities are sorted by assignment cost and filled
// greedily with capacity y_i until one unit is assigned. The cost of the
// facility at which this happens (the critical facility) defines the cut
//     w_j >= c_kj - sum_i max(c_kj - c_ij, 0) y_i.
//
// Build: g++ -O3 -march=native -shared -fPIC -o libufl_cuts.so ufl_cuts.cpp
// The matrix c is row-major with shape (n facilities, m customers).

#include <algorithm>
#include <numeric>
#include <vector>

extern "C" void ufl_separate(const double* c, const double* y, int n, int m, double* ck, double* phi) {
    const double tol = 1e-9;
    std::vector<int> order(n);
    for (int j = 0; j < m; ++j) {
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return c[a * m + j] < c[b * m + j]; });
        double acc = 0.0, val = 0.0;
        bool done = false;
        for (int idx = 0; idx < n; ++idx) {
            const int i = order[idx];
            const double take = std::min(y[i], 1.0 - acc);
            if (take > tol) {
                val += take * c[i * m + j];
                acc += take;
            }
            if (acc >= 1.0 - tol) {
                ck[j] = c[i * m + j];
                done = true;
                break;
            }
        }
        if (!done) ck[j] = c[order[n - 1] * m + j];
        phi[j] = val;
    }
}
