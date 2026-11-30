#include <stdio.h>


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
float alphaWeight(float *rowWeight, float X[][5], int i, int *class, int size, float learningRate)
{
    float sum= 0.0;
    float adjust= 0.0;
    for (int j = 0 ; j < size; j++){
        sum += rowWeight[j] * class[j] * dotProduct5D( X, X, i, j);
    }
    adjust = 1.0 - class[i] * sum;
    rowWeight[i] = rowWeight[i] + learningRate * adjust;

    if (rowWeight[i] < 0.0){
        rowWeight[i] = 0.0;
    }
    return rowWeight[i];
}
size_t hardMargin_problem2() 
{
    return 0; 
}


/*
    Balances the weights by shifting them based on the residual and active count.
    variables Used: rowWeight: points to the weight of the current row
                    size: the total number of rows in the dataset
                    class: points to the array of class labels for each row (either 1 or -1)
 */
void BalanceViaShifting( float *rowWeight, int size, int *class){
    for ( int k=0; k < size ; k++){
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
                rowWeight[i] -= shift;
                if (rowWeight[i] < 0.0) rowWeight[i] = 0.0;
            }
        }
    }
}