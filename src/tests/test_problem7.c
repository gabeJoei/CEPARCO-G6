#include <stdio.h>
#include "problem.h"
#include "test_suite.h"

static int check_result(const char *name, int actual, int expected)
{
    int passed = actual == expected;
    printf("Problem 7 - %s: %s\n", name, passed ? "PASS" : "FAIL");
    return passed ? 0 : 1;
}

int run_problem7_unit_tests(void)
{
    int failures = 0;

    const float separable_S1[10] = {
        10.0f, 10.0f, 10.0f, 10.0f, 10.0f,
        11.0f, 10.0f, 10.0f, 10.0f, 10.0f};
    const float separable_S2[10] = {
        -10.0f, -10.0f, -10.0f, -10.0f, -10.0f,
        -11.0f, -10.0f, -10.0f, -10.0f, -10.0f};

    failures += check_result(
        "separable sets",
        solve_problem_7(separable_S1, 2, separable_S2, 2),
        1);

    const float overlapping_S1[10] = {
        -5.0f, -5.0f, -5.0f, -5.0f, -5.0f,
         5.0f,  5.0f,  5.0f,  5.0f,  5.0f};
    const float overlapping_S2[5] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    failures += check_result(
        "overlapping sets",
        solve_problem_7(overlapping_S1, 2, overlapping_S2, 1),
        0);

    return failures;
}
