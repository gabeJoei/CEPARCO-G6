#include <stdio.h>
#include "test_suite.h"

int main(void)
{
    int failures = 0;

    printf("======== UNIT TESTS ========\n");
    failures += run_problem7_unit_tests();
    failures += run_convex_hull_unit_tests();

    printf("============================\n");
    if (failures == 0)
    {
        printf("All unit tests passed.\n");
        return 0;
    }

    printf("%d unit test(s) failed.\n", failures);
    return 1;
}
