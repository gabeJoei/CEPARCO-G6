#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

float dotProduct5D( float vec1[][5], float vec2[][5], int i, int j)
{
    return vec1[i][0] * vec2[j][0]
            + vec1[i][1] * vec2[j][1]
            + vec1[i][2] * vec2[j][2]
            + vec1[i][3] * vec2[j][3]
            + vec1[i][4] * vec2[j][4];
}

float alphaWeightWithBounds(
    float *rowWeight,
    float X[][5],
    int i,
    int *class,
    int size,
    float learningRate,
    float C)
{
    float sum = 0.0;

    for (int j = 0; j < size; j++){
        sum += rowWeight[j] * class[j] *
               dotProduct5D(X, X, i, j);
    }

    float adjust = 1.0 - class[i] * sum;

    rowWeight[i] += learningRate * adjust;

    if (rowWeight[i] < 0.0){
        rowWeight[i] = 0.0;
    }

    if (rowWeight[i] > C){
        rowWeight[i] = C;
    }

    return rowWeight[i];
}

void BalanceViaShiftingWithBounds(
    float *rowWeight,
    int size,
    int *class,
    float C
){
    for (int k = 0; k < 100; k++){
        float residual = 0.0;
        float denominator = 0.0;

        for (int i = 0; i < size; i++){
            residual += rowWeight[i] * class[i];

            if (rowWeight[i] > 0.0 && rowWeight[i] < C){
                denominator++;
            }
        }

        if (fabs(residual) < 1e-6 || denominator == 0){
            break;
        }

        float shift = residual / denominator;

        for (int i = 0; i < size; i++){
            if (rowWeight[i] > 0.0 && rowWeight[i] < C){
                rowWeight[i] -= shift * class[i];

                if (rowWeight[i] < 0.0){
                    rowWeight[i] = 0.0;
                }

                if (rowWeight[i] > C){
                    rowWeight[i] = C;
                }
            }
        }
    }
}

void calculatingBiasSoft(
    float *rowWeights,
    int *class,
    float X[][5],
    float w[1][5],
    float *b,
    int size,
    float C
){
    float sum = 0.0;
    int supportVectorCount = 0;

    const float epsilon = 1e-5;

    for (int i = 0; i < size; i++){

        if (rowWeights[i] > epsilon &&
            rowWeights[i] < C - epsilon){

            sum += class[i] - dotProduct5D(w, X, 0, i);
            supportVectorCount++;
        }
    }

    if (supportVectorCount > 0){
        *b = sum / supportVectorCount;
    } else {
        *b = 0.0;
    }
}

void calculatingSlope(float *rowWeights, int *class, float X[][5], float w[1][5],int size){
    for (int i = 0; i < size; i++){
        if (rowWeights[i] > 0.0){
            float coeff = rowWeights[i] * class[i];
            for (int j = 0; j < 5; j++){
                w[0][j] += coeff * X[i][j];
            }
        }
    }
}

int softMargin4(
    const float *filtered_pos1,
    const float *filtered_neg1,
    size_t pos_count,
    size_t neg_count,
    float w[5],
    float *b,
    int size,
    float C
){
    if (size <= 0 || C <= 0.0 ||
        pos_count + neg_count != (size_t)size)
        return 0;

    float (*X)[5] = malloc(size * sizeof(*X));
    int *class = malloc(size * sizeof(int));
    float *rowWeights = calloc(size, sizeof(float));

    if (X == NULL || class == NULL || rowWeights == NULL){
        fprintf(stderr, "Memory allocation failed.\n");
        free(X);
        free(class);
        free(rowWeights);
        return 0;
    }

    float w_c[1][5] = {{0.0}};

    float maxNorm = 1.0;

    const int maxIterations = 5000;
    const float tolerance = 1e-6;

    int index = 0;

    // Copy positive samples
    for (int i = 0; i < pos_count; i++){
        for (int j = 0; j < 5; j++)
            X[index][j] = filtered_pos1[i * 5 + j];

        class[index] = 1;
        index++;
    }

    // Copy negative samples
    for (int i = 0; i < neg_count; i++){
        for (int j = 0; j < 5; j++)
            X[index][j] = filtered_neg1[i * 5 + j];

        class[index] = -1;
        index++;
    }

    // Calculate maximum norm
    for (int i = 0; i < size; i++){
        float norm = dotProduct5D(X, X, i, i);

        if (norm > maxNorm)
            maxNorm = norm;
    }

    float learningRate = 0.5 / maxNorm;

    // Optimize alpha values
    for (int iter = 0; iter < maxIterations; iter++){

        float maxWeightChange = 0.0;

        for (int i = 0; i < size; i++){

            float oldWeight = rowWeights[i];

            float newWeight = alphaWeightWithBounds(
                rowWeights, X, i, class,
                size, learningRate, C
            );

            float difference = fabs(newWeight - oldWeight);

            if (difference > maxWeightChange)
                maxWeightChange = difference;
        }

        BalanceViaShiftingWithBounds(rowWeights, size, class, C);

        if (maxWeightChange < tolerance)
            break;
    }

    // Calculate slope
    calculatingSlope(rowWeights, class, X, w_c, size);

    // Calculate bias
    calculatingBiasSoft(
        rowWeights, class, X, w_c, b, size, C
    );

    // Copy weights
    for (int j = 0; j < 5; j++)
        w[j] = w_c[0][j];

    // Check classification
    int correctlyClassified = 1;

    for (int i = 0; i < size; i++){

        float decisionValue =
            dotProduct5D(w_c, X, 0, i) + (*b);

        if (class[i] * decisionValue <= 0.0){
            correctlyClassified = 0;
            break;
        }
    }

    free(rowWeights);
    free(class);
    free(X);

    return correctlyClassified;
}