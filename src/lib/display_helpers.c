#include <stdio.h>
#include "display_helpers.h"

void printVals(const float *X, size_t rows, size_t features)
{
    for (size_t i = 0; i < rows; i++)
    {
        printf("Row %zu: x1 = %.2f, x2 = %.2f, x3 = %.2f, x4 = %.2f, x5 = %f\n",
               i,
               X[i * features + 0],
               X[i * features + 1],
               X[i * features + 2],
               X[i * features + 3],
               X[i * features + 4]);
    }
}

void printCalculatedBarycenter(const float *barycenter, size_t features)
{
    printf("Barycenter Vector:\n[ ");
    for (size_t i = 0; i < features; i++)
        printf("%.4f ", barycenter[i]);
    printf("]\n");
}
