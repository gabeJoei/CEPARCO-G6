#ifndef PROBLEM_H
#define PROBLEM_H

#include <stddef.h>

float dotProduct5D(float vec1[][5], float vec2[][5], int i, int j);

float alphaWeight(float *rowWeight, float X[][5], int i, int *class,
                  int size);

void BalanceViaShifting(float *rowWeight, int size, int *class);

void calculatingSlope(float *rowWeights, int *class, float X[][5],
                      float w[1][5], int size);

void calculatingBias(float *rowWeights, int *class, float X[][5],
                     float w[1][5], float *b, int size);

int hardMargin2(const float *filtered_pos1, const float *filtered_neg1,
                size_t pos_count, size_t neg_count, float w[5], float *b,
                int size);

float alphaWeightWithBounds(float *rowWeight, float X[][5], int i,
                            int *class, int size, float learningRate, float C);

void BalanceViaShiftingWithBounds(float *rowWeight, int size, int *class,
                                  float C);

void calculatingBiasSoft(float *rowWeights, int *class, float X[][5],
                         float w[1][5], float *b, int size, float C);

int softMargin4(const float *filtered_pos1, const float *filtered_neg1,
                size_t pos_count, size_t neg_count, float w[5], float *b,
                int size, float C);

#endif
