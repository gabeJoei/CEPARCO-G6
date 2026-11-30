#include <stdio.h>
#include "comparison_helpers.h"

void correctnessCheckCriteria(const float *X, const float *Y, size_t rows, size_t features)
{
    size_t mismatchCount = 0;

    for (size_t i = 0; i < rows; i++)
    {
        for (size_t j = 0; j < features; j++)
        {
            if (X[i * features + j] != Y[i * features + j])
            {
                mismatchCount++;
                printf("Mismatch at row %zu, feature %zu: X = %.2f, Y = %.2f\n",
                       i, j, X[i * features + j], Y[i * features + j]);
            }
        }
    }

    if (mismatchCount > 0)
        printf("Total mismatches: %zu\n", mismatchCount);
    else
        printf("All values match between X and Y.\n");
}

void correctnessCheckEquations(const float *barycenterC, const float *barycenterASM, size_t features)
{
    size_t mismatchCount = 0;

    for (size_t i = 0; i < features; i++)
    {
        if (barycenterC[i] != barycenterASM[i])
        {
            mismatchCount++;
            printf("Mismatch at feature %zu: C = %.4f, ASM = %.4f\n",
                   i, barycenterC[i], barycenterASM[i]);
        }
    }

    if (mismatchCount > 0)
        printf("Total mismatches in barycenter calculations: %zu\n", mismatchCount);
    else
        printf("All barycenter values match between C and ASM implementations.\n");
}
