#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include "problem.h"

/* x_i is the current row 
    x_j is the incremented rows, including the current row.*/
/* Short Description: The dot product formula used for calculating the dot product of
two 5D vectors, x_i and x_j
Variables Used: vec1: points to the 5D values x_i
                vec2: points to the 5D values x_j, where x_j is the 
                     incremented rows, which also includes the current row. */
float dotProduct5D( float vec1[][5], float vec2[][5], int i, int j)
{
    return vec1[i][0] * vec2[j][0]
            + vec1[i][1] * vec2[j][1]
            + vec1[i][2] * vec2[j][2]
            + vec1[i][3] * vec2[j][3]
            + vec1[i][4] * vec2[j][4];
}

/* Short Description: The weight calculated tells us how much this point is located 
near the boundary between two classes. If the weight is high, then it sits relatively near the edge
and if it is 0 or low, then it is closer to the ceentroid than it is to the border. 
Variables Used: rowWeight: points to the weight of the current row
                X: points to the 5D array of the rows
                i: the current row being evaluated
                class: points to the array of class labels for each row (either 1 or -1)
                size: the total number of rows in the dataset
                learningRate: a constant that determines how much to adjust the weight based on the error. 
*/
float alphaWeight(float *rowWeight, float X[][5], int i, int *class, int size)
{
    float sum = 0.0f;
    for (int j = 0; j < size; j++) {
        if (rowWeight[j] > 0.0f) {
            sum += rowWeight[j] * class[j] * (dotProduct5D(X, X, i, j) + 1.0f);
        }
    }
    float diag = dotProduct5D(X, X, i, i) + 1.0f;
    float adjust = 1.0f - class[i] * sum;
    rowWeight[i] += adjust / diag;

    if (rowWeight[i] < 0.0f) {
        rowWeight[i] = 0.0f;
    }
    return rowWeight[i];
}
/*
    Short description: Balances the weights by shifting them based on the residual and active count.
                       Active count refers to the number of rows that have a weight greater than 0.0.
    variables Used: rowWeight: points to the weight of the current row
                    size: the total number of rows in the dataset
                    class: points to the array of class labels for each row (either 1 or -1)
 */
void BalanceViaShifting( float *rowWeight, int size, int *class){
    for ( int k=0; k < 10 ; k++){
        float residual = 0.0;
        int activeCount = 0;
        for ( int j=0; j < size ; j++){
            residual += rowWeight[j] * class[j];
            if (rowWeight[j] > 0.0){
                activeCount++;
            }
        }
        if (activeCount == 0) break;

        float shift = residual / activeCount;
        for ( int i = 0; i < size; i++){
            if (rowWeight[i] > 0.0){
                rowWeight[i] -= shift * class[i];
                if (rowWeight[i] < 0.0) rowWeight[i] = 0.0;
            }
        }
    }
}

/*
Short Description: This function calculates the weights for each row in the dataset based on the alphaWeight function.
Variables Used: rowWeight: points to the weight of the current row
                X: points to the 5D array of the rows
                size: the total number of rows in the dataset
                class: points to the array of class labels for each row (either 1 or -1)
                w: holds the calculated weight for each active row, which will help determine the border between class 1 and class -1.

*/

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

/*
Short Description: This function calculates the bias term for the decision boundary based on the support vectors.
Variables Used: rowWeights: points to the weight of the current row
                class: points to the array of class labels for each row (either 1 or -1)
                X: points to the 5D array of the rows
                b: holds the calculated bias term for the decision boundary.
                size: the total number of rows in the dataset
*/
void calculatingBias(float *rowWeights, int *class, float X[][5], float w[1][5], float *b, int size){
    float sum = 0.0;
    int supporVCount = 0;
    for (int i = 0; i < size; i++){
        if (rowWeights[i] > 0.0){
            sum += class[i] - dotProduct5D(w, X, 0, i);
            supporVCount++;
        }
    }
    if (supporVCount > 0){
        *b = sum / supporVCount;
    } else {
        *b = 0.0;
    }
}

/*
Short Description: This function checks if the dataset is linearly separable using a hard margin SVM approach.
Variables Used: class: points to the array of class labels for each row (either 1 or -1)
                X: points to the 5D array of the rows
                size: the total number of rows in the dataset
Return Value: 1 if the dataset is linearly separable, 0 otherwise
*/

int hardMargin2(const float *filtered_pos1, const float *filtered_neg1,
                size_t pos_count, size_t neg_count, float w[5], float *b, int size){
    float (*X)[5] = malloc((size_t)size * sizeof(*X));
    int *class = malloc((size_t)size * sizeof(int));
    float *rowWeights = calloc((size_t)size, sizeof(float));
    float mean[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (X == NULL || class == NULL || rowWeights == NULL) {
        fprintf(stderr, "Memory allocation failed.\n");
        free(X);
        free(class);
        free(rowWeights);
        return 0;
    }

    float w_c[1][5] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    const int maxIterations = 50000;
    const float tolerance = 1e-6f;

    int index = 0;
    for (size_t i = 0; i < pos_count; i++) {
        for (int j = 0; j < 5; j++) {
            X[index][j] = filtered_pos1[i * 5 + j];
            mean[j] += X[index][j];
        }
        class[index] = 1;
        index++;
    }
    for (size_t i = 0; i < neg_count; i++) {
        for (int j = 0; j < 5; j++) {
            X[index][j] = filtered_neg1[i * 5 + j];
            mean[j] += X[index][j];
        }
        class[index] = -1;
        index++;
    }

    for (int j = 0; j < 5; j++) {
        mean[j] /= (float)size;
    }
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < 5; j++) {
            X[i][j] -= mean[j];
        }
    }

    for (int iter = 0; iter < maxIterations; iter++) {
        float maxWeightChange = 0.0f;
        for (int i = 0; i < size; i++) {
            float oldWeight = rowWeights[i];
            float newWeight = alphaWeight(rowWeights, X, i, class, size);
            float difference = fabsf(newWeight - oldWeight);
            if (difference > maxWeightChange) maxWeightChange = difference;
        }
        if (maxWeightChange < tolerance) break;
    }

    calculatingSlope(rowWeights, class, X, w_c, size);

    float b_centered = 0.0f;
    for (int i = 0; i < size; i++) {
        b_centered += rowWeights[i] * class[i];
    }

    int isLinearlySeparable = 1;
    for (int i = 0; i < size; i++) {
        float decisionValue = dotProduct5D(w_c, X, 0, i) + b_centered;
        if (class[i] * decisionValue <= 0.95f) {
            isLinearlySeparable = 0;
            break;
        }
    }

    float shift = 0.0f;
    for (int j = 0; j < 5; j++) {
        w[j] = w_c[0][j];
        shift += mean[j] * w[j];
    }
    *b = b_centered - shift;

    free(rowWeights);
    free(class);
    free(X);
    return isLinearlySeparable;
}
