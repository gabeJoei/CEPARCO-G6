
#ifndef CONVEX_HULL_LP_H
#define CONVEX_HULL_LP_H

#include <stddef.h>

typedef enum {
    LP_ERROR = -1,
    LP_INFEASIBLE = 0,
    LP_FEASIBLE = 1
} LPResult;

typedef struct {
    LPResult problem11;
    LPResult problem12;
    LPResult problem13;
} ConvexHullResult;

LPResult solve_problem11(
    const float *x,
    const float *S1, size_t m,
    const float *S2, size_t n,
    size_t features
);

LPResult solve_problem12(
    const float *x,
    const float *S1, size_t m,
    size_t features
);

LPResult solve_problem13(
    const float *x,
    const float *S2, size_t n,
    size_t features
);

ConvexHullResult classify_point(
    const float *x,
    const float *S1, size_t m,
    const float *S2, size_t n,
    size_t features
);

#endif
