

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