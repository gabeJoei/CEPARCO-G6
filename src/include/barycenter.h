#ifndef BARYCENTER_H
#define BARYCENTER_H

#include <stddef.h>

// ASM version of the barycenter calculation function
void calculate_barycenter(size_t features, size_t rows, float *X, float *out_barycenter);
size_t calculate_barycenter_criteria(float *classPos1, float *classNeg1, float *X, float *filtered, size_t numFeatures, size_t rows);

// C version of the barycenter criteria function
void compute_barycenter(size_t features, size_t rows, float *X, float *out_barycenter);
size_t calculate_barycenter_criteria_c(size_t features, size_t rows, float *X, float *own_barycenter, float *opposite_barycenter, float *filtered);

#endif