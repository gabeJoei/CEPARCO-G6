#ifndef BARYCENTER_H
#define BARYCENTER_H
void compute_barycenter(size_t features, size_t rows, float *X, float *out_barycenter);
size_t calculate_barycenter_criteria_c(size_t features, size_t rows, float *X, float *own_barycenter, float *opposite_barycenter, float *filtered);
#endif