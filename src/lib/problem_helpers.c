#include "problem_helpers.h"

/* x_i is the current row
   x_j is the incremented rows, including the current row. */
/* Short Description: The dot product formula used for calculating the dot product of
two 5D vectors, x_i and x_j
Variables Used: vec1: points to the 5D values x_i
                vec2: points to the 5D values x_j, where x_j is the
                      incremented rows, which also includes the current row. */
float dotProduct5D(float vec1[][5], float vec2[][5], int i, int j)
{
    return vec1[i][0] * vec2[j][0]
            + vec1[i][1] * vec2[j][1]
            + vec1[i][2] * vec2[j][2]
            + vec1[i][3] * vec2[j][3]
            + vec1[i][4] * vec2[j][4];
}

/*
Short Description: This function calculates the weights for each row in the dataset.
Variables Used: rowWeights: points to the weight of the current row
                X: points to the 5D array of the rows
                size: the total number of rows in the dataset
                class: points to the array of class labels for each row (either 1 or -1)
                w: holds the calculated weight for each active row, which will help
                   determine the border between class 1 and class -1.
*/
void calculatingSlope(float *rowWeights, int *class, float X[][5], float w[1][5], int size)
{
    for (int i = 0; i < size; i++){
        if (rowWeights[i] > 0.0){
            float coeff = rowWeights[i] * class[i];
            for (int j = 0; j < 5; j++){
                w[0][j] += coeff * X[i][j];
            }
        }
    }
}
