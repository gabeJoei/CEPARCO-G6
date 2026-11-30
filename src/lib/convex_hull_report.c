#include <stdio.h>
#include "convex_hull_lp.h"
#include "convex_hull_report.h"

void run_convex_hull_report(const float *S1, size_t m, const float *S2, size_t n, size_t features)
{
    size_t intersection_count = 0;
    size_t S1_only_count = 0;
    size_t S2_only_count = 0;
    size_t outside_count = 0;
    size_t error_count = 0;

    printf("\n======== PROBLEMS 11-13 RESULTS ========\n");

    for (size_t i = 0; i < m + n; i++)
    {
        const float *x = i < m
            ? &S1[i * features]
            : &S2[(i - m) * features];

        ConvexHullResult result = classify_point(x, S1, m, S2, n, features);

        if (result.problem11 == LP_ERROR ||
            result.problem12 == LP_ERROR ||
            result.problem13 == LP_ERROR)
        {
            error_count++;
            printf("Point %zu: LP ERROR\n", i + 1);
            continue;
        }

        int p11 = result.problem11 == LP_FEASIBLE;
        int p12 = result.problem12 == LP_FEASIBLE;
        int p13 = result.problem13 == LP_FEASIBLE;

        if (p11 && p12 && p13)
            intersection_count++;
        else if (!p11 && p12 && !p13)
            S1_only_count++;
        else if (!p11 && !p12 && p13)
            S2_only_count++;
        else if (!p11 && !p12 && !p13)
            outside_count++;
        else
            error_count++;
    }

    printf("\n======== CONVEX HULL SUMMARY ========\n");
    printf("Intersection: %zu\n", intersection_count);
    printf("Conv(S1) only: %zu\n", S1_only_count);
    printf("Conv(S2) only: %zu\n", S2_only_count);
    printf("Outside both: %zu\n", outside_count);
    printf("Errors/Inconsistent results: %zu\n", error_count);
    printf("Total tested: %zu\n", m + n);
}
