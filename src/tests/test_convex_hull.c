#include <stdio.h>
#include "convex_hull_lp.h"
#include "test_suite.h"

static int check_lp_result(const char *name, LPResult actual, LPResult expected)
{
    int passed = actual == expected;
    printf("Convex hull - %s: %s\n", name, passed ? "PASS" : "FAIL");
    return passed ? 0 : 1;
}

int run_convex_hull_unit_tests(void)
{
    int failures = 0;
    const size_t features = 5;

    const float S1[10] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
    const float S2[10] = {
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
        3.0f, 3.0f, 3.0f, 3.0f, 3.0f};

    const float shared_point[5] = {
        1.5f, 1.5f, 1.5f, 1.5f, 1.5f};
    ConvexHullResult shared = classify_point(
        shared_point, S1, 2, S2, 2, features);

    failures += check_lp_result(
        "point in both hulls (Problem 11)", shared.problem11, LP_FEASIBLE);
    failures += check_lp_result(
        "point in S1 hull (Problem 12)", shared.problem12, LP_FEASIBLE);
    failures += check_lp_result(
        "point in S2 hull (Problem 13)", shared.problem13, LP_FEASIBLE);

    const float outside_point[5] = {
        10.0f, 10.0f, 10.0f, 10.0f, 10.0f};
    ConvexHullResult outside = classify_point(
        outside_point, S1, 2, S2, 2, features);

    failures += check_lp_result(
        "point outside S1 hull", outside.problem12, LP_INFEASIBLE);
    failures += check_lp_result(
        "point outside S2 hull", outside.problem13, LP_INFEASIBLE);

    failures += check_lp_result(
        "invalid input", solve_problem12(NULL, S1, 2, features), LP_ERROR);

    return failures;
}
