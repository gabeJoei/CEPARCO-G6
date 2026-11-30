#ifndef DISPLAY_HELPERS_H
#define DISPLAY_HELPERS_H

#include <stddef.h>

void printVals(const float *X, size_t rows, size_t features);
void printCalculatedBarycenter(const float *barycenter, size_t features);

#endif
