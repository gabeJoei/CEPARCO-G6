#ifndef COMPARISON_HELPERS_H
#define COMPARISON_HELPERS_H

#include <stddef.h>

void correctnessCheckCriteria(const float *X, const float *Y, size_t rows, size_t features);
void correctnessCheckEquations(const float *barycenterC, const float *barycenterASM, size_t features);

#endif
