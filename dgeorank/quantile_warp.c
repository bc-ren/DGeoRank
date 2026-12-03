#include <stddef.h>
#include <stdint.h>

/* Each coordinate is sorted once. The knot sweep has the same right-closed
 * search rule and linear tails as numpy.searchsorted(..., side="right"). */
void warp_sorted(size_t rows, size_t dims, size_t knots,
                 const double *sorted, const int64_t *order,
                 const double *quantiles, const double *grid,
                 const double *slopes, const double *logs,
                 double *transformed, double *log_jacobian) {
    for (size_t j = 0; j < dims; ++j) {
        const double *x = sorted + j * rows;
        const int64_t *indices = order + j * rows;
        const double *q = quantiles + j * knots;
        const double *slope = slopes + j * (knots - 1);
        const double *log_slope = logs + j * (knots - 1);
        double *out = transformed + j * rows;
        size_t segment = 0;
        for (size_t i = 0; i < rows; ++i) {
            while (segment + 2 < knots && x[i] >= q[segment + 1]) {
                ++segment;
            }
            size_t original = (size_t)indices[i];
            out[original] = grid[segment] + (x[i] - q[segment]) / slope[segment];
            log_jacobian[original] += log_slope[segment];
        }
    }
}
