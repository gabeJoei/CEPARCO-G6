# CEPARCO-G6

**Group 6 Members:**

1. Bactong, Gabrielle Joei V.
2. Lobo, Shirley Marie A.
3. Panganiban, Diane
4. Gunita, Catherine Rosswyn D.

---

# Links to Videos:

Short video of final implementation: https://youtu.be/gzm6zVC_1O4?si=geabnkRzEynzmfC3

Short Video regarding mid milesone update: https://youtu.be/Y1XfzJOT3EU?si=cjUKtf7LXY6hccl9

Short Video Pitch: https://youtu.be/7RpqtJcGeFo

---

# Final Implementation Report

## 00. Final implementation execution screenshot

![Execution Output](execution.png)

## 01. Introduction

Support Vector Machines (SVMs) are widely used in machine learning training. However, the time it takes to train SVMs scales significantly with the number of data points $N$. In the dual formulation, every data point is a decision variable, causing SVMs to have a time complexity of $O(N^{3})$ (Abdiansah & Wardoyo, 2015; Suárez et al., 2025). A study by Suárez et al. (2025) approached this problem by removing points through linear programming that have no chance to be support vectors, reducing $N$ and speeding up training. Thus, this project built off their research and parallelized the linearly separable route of their pipeline, combining linear programming and SIMD programming to optimize training.

## 02. Pipeline Framework

The pipeline framework was obtained from Suárez et al. (2025) and is used for the baseline framework of this project. Suárez et al. (2025) designed a framework combining LP with SVM training:

1. **Separability Test (Proposition 1):** The pipeline first implements a linear programming feasibility problem to check if the convex hulls of two classes intersect. If an optimal solution is found, the dataset is not linearly separable. Otherwise, if it is infeasible, the dataset is linearly separable.
2. **Linearly Separable Route:** If separable, the algorithm calculates the barycenters of each class. It filters out points located further from the opposite class's center than the distance between the two centers, pruning redundant points. It then trains a fast, hard-margin SVM on the reduced data.
3. **Non-Separable Route:** If the convex hulls overlap, the algorithm runs specific LP checks on points to categorize whether they land inside the overlap zone or belong only to one class. Then, it calculates the misclassification rate and trains a soft-margin SVM.

## 03. Design Methodology

With the aforementioned framework, this project rebuilt Suárez et al.'s (2025) pipeline using C and external libraries designed for linear programming problems, GLPK and HiGHS. SIMD programming was used for parallelizing barycenter calculations and barycenter criteria within the linearly separable route.

### Linear Programming Problem 7: Separability Test (Proposition 1)

$$
\begin{aligned}
\max \quad & \sum_{i=1}^{m}\alpha_{i} \\
\text{s.t.} \quad & \sum_{i=1}^{m}\alpha_{i}x^{i}=\sum_{j=1}^{n}\beta_{j}y^{j}, \\
& \sum_{i=1}^{m}\alpha_{i}=1, \quad \sum_{j=1}^{n}\beta_{j}=1, \\
& \alpha_{i}, \beta_{j} \ge 0.
\end{aligned} \tag{7}
$$

Problem 7 proposed that the weighted average of points where all weights are non-negative and sum to one results in a generated point that is guaranteed to be inside the dataset's or class's convex hull. Thus, the Problem 7 solver aims to find a set of weights $\alpha$ and $\beta$ such that the generated point inside class $S_1$ is equal to the same generated point inside class $S_2$. If both generated points are equal and have little to no difference, then the convex hulls overlap and are not linearly separable. In this equation, Suárez et al. (2025) mention that the objective function does not matter as we are only checking for feasibility. The implementation of Problem 7 is found in function `solve_problem_7()` and interfaces with the GNU Linear Programming Kit (GLPK).

```c
// COO format for the constraint matrix. GLPK arrays start at index 1.
int *ia = malloc((1 + max_nz) * sizeof(int));
int *ja = malloc((1 + max_nz) * sizeof(int));
double *ar = malloc((1 + max_nz) * sizeof(double));
```

GLPK solves linear programs using a COO or coordinate sparse format. For instance, rather than allocating a 2D matrix that may waste memory space, GLPK requires loading non-zero elements using three parallel 1D arrays that store row indices, column indices, and their corresponding values as seen in the code section `int *ia`, `int *ja`, and `double *ar`, respectively. Additionally, GLPK uses 1-based indexing, and is followed at all times by adding `+1` to all matrix sizes, as seen in `malloc((1 + max_nz) * sizeof(int));` and `malloc((1 + max_nz) * sizeof(double));`.

In the following sections, we discuss how GLPK was used to map the Problem 7 equation to code in the form $Ax = b$.

#### a. Construction of constraint rows ($b$)

The GLPK library requires that all variables are on the left-hand side and constraints on the right-hand side. Thus, we first define the constraint rows $b$ and move $\sum \beta_{j}y^{j}$ from $\sum \alpha_{i}x^{i} = \sum \beta_{j}y^{j}$ to become $\sum \alpha_{i}x^{i} - \sum \beta_{j}y^{j} = 0$.

```c
glp_add_rows(lp, total_rows);

// (1) Rows 1..5
for (int k = 1; k <= PROBLEM7_FEATURES; k++)
{
    glp_set_row_bnds(lp, k, GLP_FX, 0.0, 0.0);
}

glp_set_row_bnds(lp, PROBLEM7_FEATURES + 1, GLP_FX, 1.0, 1.0); // (2) Row 6
glp_set_row_bnds(lp, PROBLEM7_FEATURES + 2, GLP_FX, 1.0, 1.0); // (3) Row 7
```

Here, the program adds 7 rows and declares them as fixed equality constraints. Line `(1)` enforces the constraint of $\sum_{i=1}^{m}\alpha_{i}x_{k}^{i}-\sum_{j=1}^{n}\beta_{j}y_{k}^{j}=0$ for each of the 5 features, line `(2)` enforces the constraint of $\sum_{i=1}^{m}\alpha_{i}=1$, and line `(3)` enforces the constraint of $\sum_{j=1}^{n}\beta_{j}=1$.

#### b. Construction of decision variables/weights ($x$)

Next, we define the weights $\alpha$ and $\beta$ that represent the decision variables.

```c
glp_add_cols(lp, total_vars);
for (int i = 1; i <= m; i++)
{
    glp_set_col_bnds(lp, i, GLP_LO, 0.0, 0.0);
    glp_set_obj_coef(lp, i, 1.0);
}
for (int j = 1; j <= n; j++)
{
    int col = m + j;
    glp_set_col_bnds(lp, col, GLP_LO, 0.0, 0.0);
    glp_set_obj_coef(lp, col, 0.0);
}
```

Each row in $S_1$ requires a decision variable $\alpha$ and each row in $S_2$ requires a decision variable $\beta$. Here, the program adds $m + n$ columns (total number of points in $S_1$ + total number of points in $S_2$), representing $\alpha$ and $\beta$, and sets a lower bound of $\alpha_{i} \ge 0$ and $\beta_{j} \ge 0$, ensuring that weights are non-negative. Additionally, it assigns `1.0` to $\alpha$ in `glp_set_obj_coef()` to set the objective function to $\sum \alpha_{i}$.

#### c. Construction of constraint matrix ($A$)

Then, we fill the COO arrays column-by-column. As mentioned earlier, `ia` is the row indices, `ja` is the column indices, and `ar` is the corresponding value.

```c
int idx = 1;
for (int i = 0; i < m; i++) {
    int col = i + 1;
    for (int k = 0; k < PROBLEM7_FEATURES; k++) {
        ia[idx] = k + 1;
        ja[idx] = col;
        ar[idx] = S1[i * PROBLEM7_FEATURES + k];
        idx++;
    }
    ia[idx] = PROBLEM7_FEATURES + 1;
    ja[idx] = col;
    ar[idx] = 1.0;
    idx++;
}

for (int j = 0; j < n; j++) {
    int col = m + j + 1;
    for (int k = 0; k < PROBLEM7_FEATURES; k++) {
        ia[idx] = k + 1;
        ja[idx] = col;
        ar[idx] = -S2[j * PROBLEM7_FEATURES + k];
        idx++;
    }
    ia[idx] = PROBLEM7_FEATURES + 2;
    ja[idx] = col;
    ar[idx] = 1.0;
    idx++;
}
```

#### d. Solving, Evaluation, and Cleanup

Lastly, the program loads the populated non-zero entries into GLPK and runs the simplex solver. This simplex solver returns whether an LP problem has a primal feasible solution. If the status is `GLP_NOFEAS` or `GLP_INFEAS`, then an overlapping convex hull was not found. Thus, the dataset is linearly separable and evaluates to true. Otherwise, a feasible intersection point exists and is not linearly separable.

```c
glp_load_matrix(lp, idx - 1, ia, ja, ar);
glp_simplex(lp, NULL);

int status = glp_get_status(lp);
int is_linearly_separable = (status == GLP_INFEAS || status == GLP_NOFEAS);

glp_delete_prob(lp);
free(ia);
free(ja);
free(ar);

return is_linearly_separable;
```

#### e. Sample result of problem 7

```text
GLPK Simplex Optimizer 5.0
7 rows, 2500 columns, 15000 non-zeros
      0: obj = -0.000000000e+00 inf = 2.000e+00 (2)
     10: obj = -0.000000000e+00 inf = 2.000e+00 (2)
LP HAS NO PRIMAL FEASIBLE SOLUTION
```

### Barycenter Calculation and Criteria

The barycenter criteria is implemented in both C and x86-64 assembly to reduce the number of data points used in the succeeding optimization process. Both processes filter the original dataset by retaining points based on their Euclidean distance from the barycenter of the opposing class. The C implementation uses standard mathematical operations through `math.h`, while the Assembly implementation uses AVX instructions to perform multiple floating-point operations through vector registers.

Both implementations follow the same general procedure: calculate the distance between class barycenters, calculate the distance of each point from the opposing barycenter, compare the distance, and retain qualifying points.

#### a. Calculation Distance Between Barycenters

The first process is to calculate the distance between the barycenter of the two classes. This serves as the threshold for determining whether a datapoint should be retained. The C implementation calculates the squared differences sequentially using a loop, while the Assembly uses AVX vector instructions to perform subtraction and multiplication on multiple floating-point values simultaneously. The resulting squared values are then horizontally added and passed through a square-root instruction.

**C Implementation**

```c
float barycenter_distance = 0.0f;
for (size_t i = 0; i < features; i++) {
    float difference = own_barycenter[i] - opposite_barycenter[i];
    barycenter_distance += difference * difference;
}
barycenter_distance = sqrtf(barycenter_distance);
```

**Assembly Implementation**

```nasm
vsubps ymm5, ymm1, ymm2         ; || Zbi - Zbj || = B
vmulps ymm5, ymm5, ymm5         ; B * B
vextractf128 xmm7, ymm5, 1
vaddps xmm5, xmm5, xmm7
vhaddps xmm5, xmm5, xmm5
vhaddps xmm5, xmm5, xmm5        ; Summation of B element
vsqrtss xmm5, xmm5, xmm5        ; Sqrt of B
```

#### b. Calculation of Individual Point Distances

After the first step, both implementations iterate through the original dataset and calculate the Euclidean distance of each point from the opposing class barycenter. The C implementation accesses individual features through nested loops, in contrast to the Assembly that loads the five features of a data point into a YMM register using `vmaskmovps`.

**C Implementation**

```c
for (size_t i = 0; i < rows; i++) {
    float point_distance = 0.0f;
    for (size_t j = 0; j < features; j++)
    {
        float difference = X[i * features + j] - opposite_barycenter[j];
        point_distance += difference * difference;
    }
    point_distance = sqrtf(point_distance);
```

**Assembly Implementation**

```nasm
vsubps ymm6, ymm0, ymm1         ; || x - Zbj || = A
vmulps ymm6, ymm6, ymm6         ; A * A
vextractf128 xmm7, ymm6, 1
vaddps xmm6, xmm6, xmm7
vhaddps xmm6, xmm6, xmm6
vhaddps xmm6, xmm6, xmm6        ; Summation of A element
vsqrtss xmm6, xmm6, xmm6
```

The Assembly implementation uses a mask containing five active elements to ensure only the five feature values are loaded. The distance calculations are then performed using vector subtraction and multiplication.

#### c. Application of Barycenter Criteria

After calculating both distances, the program compares the distance of the current data point from the opposing barycenter against the distance between the two class barycenters. If the condition is satisfied, the point is retained in the reduced dataset. Otherwise, it is excluded.

**C Implementation**

```c
    if (point_distance <= barycenter_distance) {
        for (size_t j = 0; j < features; j++)
            filtered[retained_rows * features + j] = X[i * features + j];
        retained_rows++;
    }
}
```

**Assembly Implementation**

```nasm
comiss xmm6, xmm5
jb .store
```

In the C implementation, the comparison uses the `<=` operator. The assembly uses the `comiss` instruction to compare the calculated distances and `jb` to branch to the storage section when the point distance is strictly less than the barycenter distance. When a point satisfies the criteria, its feature values are copied into the output array. The assembly performs this operation using a masked vector store instruction.

### Linear Programming Problems 11, 12, and 13

Problems 11, 12, and 13 are implemented to determine the position of each data point relative to the convex hulls of the two classes, $S_1$ and $S_2$. The implementation utilizes the GNU Linear Programming Kit (GLPK), an external C library that solves linear programming problems using the simplex method. The implementation is divided into three stages.

#### a. ML Modeling Construction

The extracted dataset is divided into two classes, where $S_1$ represents Class `-1` and $S_2$ represents Class `+1`. Each data point contains five features and is stored in a one-dimensional array using row-major representation. For each data point, a linear programming model is constructed according to the corresponding problems. Each decision variable represents a weight assigned to a data point in a class. The weights must be non-negative and sum up to `1` to make a valid convex combination.

##### i. LP Model Initialization

An LP model is first created using `glp_create_prob()`. The number of constraints and decision variables is determined by the selected convex hull problem. Each decision variable is assigned a lower bound of `0` using `glp_set_col_bnds()`, to ensure that convex combination weights remain non-negative. The objective direction is set to maximization. However, because the summation constraints fix the weights to sum to one, the objective value is constant and does not affect the feasibility determination.

```c
// Create GLPK model
glp_prob *lp = glp_create_prob();
if (lp == NULL)
    return LP_ERROR;

glp_set_prob_name(lp, "Convex_Hull_Feasibility");
glp_set_obj_dir(lp, GLP_MAX);

glp_add_rows(lp, (int)num_constraints);
glp_add_cols(lp, (int)num_variables);

// Set decision variable bounds and objective coefficients
for (size_t i = 0; i < num_variables; i++)
{
    glp_set_col_bnds(lp, (int)i + 1, GLP_LO, 0.0, 0.0);
    glp_set_obj_coef(lp, (int)i + 1, 1.0);
}
```

##### ii. GLPK Simplex Solver and Feasibility Checking

After constructing the LP model, the program invokes GLPK's simplex algorithm through `glp_simplex()`. The resulting solver and model statuses are evaluated to determine whether a feasible solution exists. The implementation uses three possible return values:

- `LP_FEASIBLE` – A valid convex combination exists.
- `LP_INFEASIBLE` – No feasible convex combination exists.
- `LP_ERROR` – An invalid input or solver error occurred.

After solving, dynamically allocated memory and the GLPK model are released to prevent unnecessary memory consumption.

```c
// Solve using simplex
glp_smcp parameters;
glp_init_smcp(&parameters);
parameters.msg_lev = GLP_MSG_OFF;

int solver_status = glp_simplex(lp, &parameters);
int model_status = glp_get_status(lp);

// Interpret solver result
LPResult result = LP_ERROR;
if (solver_status == 0) {
    if (model_status == GLP_OPT || model_status == GLP_FEAS) {
        result = LP_FEASIBLE;
    }
    else if (model_status == GLP_NOFEAS) {
        result = LP_INFEASIBLE;
    }
}
else if (solver_status == GLP_ENOPFS) {
    result = LP_INFEASIBLE;
}

// Free memory
free(indices);
free(values);
glp_delete_prob(lp);

return result;
```

#### b. Implementation of Problems 11, 12, and 13

Problem 11 determines whether a given point can be represented as a convex combination of the data points from both classes. The LP model contains two independent sets of decision variables and constraints corresponding to $S_1$ and $S_2$. For a dataset with five features, the model contains 12 equality constraints: ten feature constraints and two summation constraints.

```c
LPResult solve_problem11(const float *x, const float *S1, size_t m, const float *S2, size_t n, size_t features)
{
    return solve_convex_hull(x, S1, m, S2, n, features, 1, 1);
}
```

Problem 12 determines whether a given point belongs to the convex hull of $S_1$. The LP model uses only the data points belonging to Class `-1` and contains five feature constraints and one summation constraint.

```c
LPResult solve_problem12(const float *x, const float *S1, size_t m, size_t features)
{
    return solve_convex_hull(x, S1, m, NULL, 0, features, 1, 0);
}
```

Problem 13 follows the same procedure as Problem 12 but uses the data points belonging to Class `+1`. Its purpose is to determine whether a given point belongs to the convex hull of $S_2$.

```c
LPResult solve_problem13(const float *x, const float *S2, size_t n, size_t features)
{
    return solve_convex_hull(x, NULL, 0, S2, n, features, 0, 1);
}
```

##### Mathematical Formulation

$$
\begin{aligned}
\sum_{i=1}^{m}\alpha_{i} &= 1, \quad \sum_{j=1}^{n}\beta_{j} = 1 \\
\alpha_{i}, \beta_{j} &\ge 0
\end{aligned}
$$

Let $d$ represent the number of features, $m$ is number of points in $S_1$, and $n$ for points in $S_2$. This formula was used throughout the solving of Problems 11, 12, and 13.

#### c. LP Feasibility Testing

GLPK's simplex solver is executed through the `glp_simplex()` function. The feasibility of the model is determined using the status returned by `glp_get_status()`. The result indicates that a valid combination satisfying all constraints exists. An infeasible result indicates no combination exists. Solver errors are handled separately to avoid unsuccessful executions from being interpreted as infeasible. The reusable function `solve_convex_hull()` is implemented to construct and solve all three LP problems to reduce code redundancy.

#### d. Convex Hull Membership

The `classify_point()` function executes Problems 11, 12, and 13 for each data point and returns their corresponding feasibility results. The combination of the results determines if the point belongs exclusively to one hull, the intersection, or outside the convex hull.

```c
ConvexHullResult classify_point(const float *x, const float *S1, size_t m, const float *S2, size_t n, size_t features)
{
    ConvexHullResult result;
    result.problem11 = solve_problem11(x, S1, m, S2, n, features);
    result.problem12 = solve_problem12(x, S1, m, features);
    result.problem13 = solve_problem13(x, S2, n, features);
    return result;
}
```

| Problem 11 | Problem 12 | Problem 13 | Membership                 |
| :--------- | :--------- | :--------- | :------------------------- |
| Feasible   | Feasible   | Feasible   | Intersection $S_1$ & $S_2$ |
| Infeasible | Feasible   | Infeasible | $\text{Conv}(S_1)$ only    |
| Infeasible | Infeasible | Feasible   | $\text{Conv}(S_2)$ only    |
| Infeasible | Infeasible | Infeasible | Outside convex hulls       |

### Hard and Soft Margin

The hard and soft margin are algorithms used to identify the borderline or the hyperplane which separates points of different classes from each other. The hard margin is used to identify the hyperplane of an infeasible dataset, and the soft margin is used for the feasible dataset. The two algorithms are almost identical by nature with the exception of soft margin being a dual bound.

**Hard-Margin Equation**

$$
\begin{aligned}
\max_{\alpha} \quad & g(\alpha) = \sum_{i=1}^{N}\alpha_{i} - \frac{1}{2}\sum_{i=1}^{N}\sum_{j=1}^{N}\alpha_{i}\alpha_{j}y_{i}y_{j}(x_{i} \cdot x_{j}) \\
\text{s.t.} \quad & \sum_{i=1}^{N}\alpha_{i}y_{i} = 0, \\
& \alpha_{i} \ge 0 \quad \forall i = 1, \dots, N
\end{aligned} \tag{2}
$$

**Soft-Margin Equation**

$$
\begin{aligned}
\max_{\alpha} \quad & g(\alpha) = \sum_{i=1}^{N}\alpha_{i} - \frac{1}{2}\sum_{i=1}^{N}\sum_{j=1}^{N}\alpha_{i}\alpha_{j}y_{i}y_{j}(x_{i} \cdot x_{j}) \\
\text{s.t.} \quad & \sum_{i=1}^{N}\alpha_{i}y_{i} = 0, \\
& 0 \le \alpha_{i} \le C, \quad \forall i = 1, \dots, N
\end{aligned} \tag{4}
$$

#### a. Alpha Weight

The Alpha weight in the hard margin represents how close a point is to the edge or boundary of two classes with a constraint of $\alpha_i \ge 0$. Whereas in the alpha weight in the soft margin, it measures the margin satisfaction and enforces a box constraint of $0 \le \alpha_i \le C$, where $C$ is the maximum pull it can reach.

**Hard Margin**

```c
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
```

**Soft Margin**

```c
float alphaWeightWithBounds(float *rowWeight, float X[][5], int i, int *class, int size, float learningRate, float C)
{
    float sum = 0.0;
    for (int j = 0; j < size; j++) {
        sum += rowWeight[j] * class[j] * dotProduct5D(X, X, i, j);
    }
    float adjust = 1.0 - class[i] * sum;
    rowWeight[i] += learningRate * adjust;
    if (rowWeight[i] < 0.0) {
        rowWeight[i] = 0.0;
    }
    if (rowWeight[i] > C) {
        rowWeight[i] = C;
    }
    return rowWeight[i];
}
```

#### b. Shifting

For shifting, the hard margin ensures that the weight is balanced based on the residual and the active count of points near the edge. Similarly, the soft margin adjusts the weight by computing the imbalance among the points located at the edge and shifts the position of the boundary point within the bounds.

**Hard Margin**

```c
void BalanceViaShifting(float *rowWeight, int size, int *class) {
    for (int k = 0; k < 10; k++) {
        float residual = 0.0;
        int activeCount = 0;
        for (int j = 0; j < size; j++) {
            residual += rowWeight[j] * class[j];
            if (rowWeight[j] > 0.0) {
                activeCount++;
            }
        }
        if (activeCount == 0) break;
        float shift = residual / activeCount;
        for (int i = 0; i < size; i++) {
            if (rowWeight[i] > 0.0) {
                rowWeight[i] -= shift * class[i];
                if (rowWeight[i] < 0.0) rowWeight[i] = 0.0;
            }
        }
    }
}
```

**Soft Margin**

```c
void BalanceViaShiftingWithBounds(float *rowWeight, int size, int *class, float C) {
    for (int k = 0; k < 100; k++) {
        float residual = 0.0;
        float denominator = 0.0;
        for (int i = 0; i < size; i++) {
            residual += rowWeight[i] * class[i];
            if (rowWeight[i] > 0.0 && rowWeight[i] < C) {
                denominator++;
            }
        }
        if (fabs(residual) < 1e-6 || denominator == 0) {
            break;
        }
        float shift = residual / denominator;
        for (int i = 0; i < size; i++) {
            if (rowWeight[i] > 0.0 && rowWeight[i] < C) {
                rowWeight[i] -= shift * class[i];
                if (rowWeight[i] < 0.0) {
                    rowWeight[i] = 0.0;
                }
                if (rowWeight[i] > C) {
                    rowWeight[i] = C;
                }
            }
        }
    }
}
```

#### c. Bias and Slope

Once the alpha weight has been calculated, both hard and soft margin calculate for the bias term which is essential in determining the decision boundary based on the given support vector, and as for the slope it calculates the weight for each row in the dataset to be used to determine how much the hyperplane will be tilted.

**Hard Margin**

```c
void calculatingBias(float *rowWeights, int *class, float X[][5], float w[1][5], float *b, int size) {
    float sum = 0.0;
    int supportCount = 0;
    for (int i = 0; i < size; i++) {
        if (rowWeights[i] > 0.0) {
            sum += class[i] - dotProduct5D(w, X, 0, i);
            supportCount++;
        }
    }
    if (supportCount > 0) {
        *b = sum / supportCount;
    } else {
        *b = 0.0;
    }
}
```

**Soft Margin**

```c
void calculatingBiasSoft(float *rowWeights, int *class, float X[][5], float w[1][5], float *b, int size, float C) {
    float sum = 0.0;
    int supportVectorCount = 0;
    const float epsilon = 1e-5;
    for (int i = 0; i < size; i++) {
        if (rowWeights[i] > epsilon && rowWeights[i] < C - epsilon) {
            sum += class[i] - dotProduct5D(w, X, 0, i);
            supportVectorCount++;
        }
    }
    if (supportVectorCount > 0) {
        *b = sum / supportVectorCount;
    } else {
        *b = 0.0;
    }
}
```

**Hard Margin and Soft Margin**

```c
void calculatingSlope(float *rowWeights, int *class, float X[][5], float w[1][5], int size)
{
    for (int i = 0; i < size; i++) {
        if (rowWeights[i] > 0.0) {
            float coeff = rowWeights[i] * class[i];
            for (int j = 0; j < 5; j++) {
                w[0][j] += coeff * X[i][j];
            }
        }
    }
}
```

## 04. Testing Methodology

Data extraction from `.csv` files was validated by printing class dimensions and the first five elements of each class. For each of the linear programming problems, testing of functionality was done through unit testing. Small infeasible and feasible synthetic arrays of at most 10 elements were generated and fed to the LP solver. The results of the unit testing matched the expected results, thus passing the test. Additionally, SIMD implementations were compared against the baseline kernel C. Below are screenshots of the resulting outputs of unit tests, and output and timing comparisons against C and SIMD.

### a. Data Extraction Preview

```text
======== DATA EXTRACTION PREVIEW ========
Extracted 900 samples for Class -1
Extracted 1600 samples for Class 1
CLASS -1 (First 5 rows):
Row 0: x1 = 23.12, x2 = 27.38, x3 = 419.22, x4 = 719.38, x5 = 0.004819
Row 1: x1 = 24.22, x2 = 28.39, x3 = 463.61, x4 = 986.65, x5 = 0.005126
Row 2: x1 = 22.88, x2 = 26.97, x3 = 418.81, x4 = 692.74, x5 = 0.004551
Row 3: x1 = 23.70, x2 = 28.00, x3 = 504.01, x4 = 953.53, x5 = 0.005164
Row 4: x1 = 23.29, x2 = 26.74, x3 = 434.56, x4 = 671.97, x5 = 0.004752

CLASS 1 (First 5 rows):
Row 0: x1 = 21.69, x2 = 25.80, x3 = 350.97, x4 = 607.85, x5 = 0.004222
Row 1: x1 = 21.05, x2 = 23.69, x3 = 253.46, x4 = 514.49, x5 = 0.003603
Row 2: x1 = 21.39, x2 = 26.24, x3 = 346.24, x4 = 612.65, x5 = 0.004290
Row 3: x1 = 21.41, x2 = 25.80, x3 = 363.37, x4 = 588.63, x5 = 0.004090
Row 4: x1 = 19.52, x2 = 24.32, x3 = 210.03, x4 = 510.98, x5 = 0.003477
```

### b. Separability Test (Problem 7)

```text
GLPK Simplex Optimizer 5.0
7 rows, 2500 columns, 15000 non-zeros
      0: obj = -0.000000000e+00 inf = 2.000e+00 (2)
     10: obj = -0.000000000e+00 inf = 2.000e+00 (2)
LP HAS NO PRIMAL FEASIBLE SOLUTION
```

### c. ASM Hard-Margin Pipeline Results

```text
======== ASM HARD-MARGIN PIPELINE RESULTS ========
Barycenter for Class -1:
Barycenter Vector: [ 23.5016  27.6221 454.5072 776.0551   0.0049]
Barycenter for Class 1:
Barycenter Vector: [ 21.1957  25.1703 315.5362 524.5269   0.0040]

Retained Class -1 Samples (540 / 900):
Row 0: x1 = 23.12, x2 = 27.38, x3 = 419.22, x4 = 719.38, x5 = 0.004819
Row 1: x1 = 22.88, x2 = 26.97, x3 = 418.81, x4 = 692.74, x5 = 0.004551
Row 2: x1 = 23.29, x2 = 26.74, x3 = 434.56, x4 = 671.97, x5 = 0.004752
Row 3: x1 = 22.94, x2 = 27.28, x3 = 429.61, x4 = 674.52, x5 = 0.004734
Row 4: x1 = 23.13, x2 = 26.88, x3 = 403.71, x4 = 727.82, x5 = 0.004713

Retained Class 1 Samples (960 / 1600):
Row 0: x1 = 21.69, x2 = 25.80, x3 = 350.97, x4 = 607.85, x5 = 0.004222
Row 1: x1 = 21.39, x2 = 26.24, x3 = 346.24, x4 = 612.65, x5 = 0.004290
Row 2: x1 = 21.41, x2 = 25.80, x3 = 363.37, x4 = 588.63, x5 = 0.004090
Row 3: x1 = 22.11, x2 = 25.68, x3 = 347.08, x4 = 603.07, x5 = 0.004141
Row 4: x1 = 21.94, x2 = 25.74, x3 = 348.92, x4 = 612.99, x5 = 0.004339

======== HARD MARGIN SVM RESULTS (ASM) ========
The dataset is linearly separable.
Weight vector (w): [ -0.0010 -0.0017 -0.0214 -0.0383 -0.0000]
Bias (b): 32.4802
```

### d. Timing summary at different points of ASM Hard-Margin

```text
--------- TIMING SUMMARY (ASM, Avg of 10 runs) ---------
Stage 0 (Problem 7)  :  2773.62 us
Stage 1 (Barycenter) :     5.02 us
Stage 2 (Criteria)   :    35.98 us
Stage 3 (SVM Solver) : 32381.06 us
Whole Pipeline       : 35195.68 us
```

### e. C-Version Hard-Margin Pipeline Results

```text
======== C HARD-MARGIN PIPELINE RESULTS ========
Barycenter for Class -1:
Barycenter Vector: [ 23.5016  27.6221 454.5072 776.0551   0.0049]
Barycenter for Class 1:
Barycenter Vector: [ 21.1957  25.1703 315.5362 524.5269   0.0040]

Retained Class -1 Samples (540 / 900):
Row 0: x1 = 23.12, x2 = 27.38, x3 = 419.22, x4 = 719.38, x5 = 0.004819
Row 1: x1 = 22.88, x2 = 26.97, x3 = 418.81, x4 = 692.74, x5 = 0.004551
Row 2: x1 = 23.29, x2 = 26.74, x3 = 434.56, x4 = 671.97, x5 = 0.004752
Row 3: x1 = 22.94, x2 = 27.28, x3 = 429.61, x4 = 674.52, x5 = 0.004734
Row 4: x1 = 23.13, x2 = 26.88, x3 = 403.71, x4 = 727.82, x5 = 0.004713

Retained Class 1 Samples (960 / 1600):
Row 0: x1 = 21.69, x2 = 25.80, x3 = 350.97, x4 = 607.85, x5 = 0.004222
Row 1: x1 = 21.39, x2 = 26.24, x3 = 346.24, x4 = 612.65, x5 = 0.004290
Row 2: x1 = 21.41, x2 = 25.80, x3 = 363.37, x4 = 588.63, x5 = 0.004090
Row 3: x1 = 22.11, x2 = 25.68, x3 = 347.08, x4 = 603.07, x5 = 0.004141
Row 4: x1 = 21.94, x2 = 25.74, x3 = 348.92, x4 = 612.99, x5 = 0.004339

======== HARD MARGIN SVM RESULTS (C) ========
The dataset is linearly separable.
Weight vector (w): [ -0.0010 -0.0017 -0.0214 -0.0383 -0.0000]
Bias (b): 32.4802
```

### f. Timing Summary at different points of C-Version Hard-Margin

```text
--------- TIMING SUMMARY (C, Avg of 10 runs) ---------
Stage 0 (Problem 7)  :  2773.62 us
Stage 1 (Barycenter) :    39.85 us
Stage 2 (Criteria)   :   105.66 us
Stage 3 (SVM Solver) : 35715.04 us
Whole Pipeline       : 38634.17 us
```

### g. Sanity Check

```text
======== COMPARISON OF C vs ASM RESULTS ========
Comparing calculated centroids of C with ASM for class -1:
All barycenter values match between C and ASM implementations.
Comparing calculated centroids of C with ASM for class 1:
All barycenter values match between C and ASM implementations.
Comparing filtered_neg1 of C with ASM:
All values match between X and Y.
Comparing filtered_pos1 of C with ASM:
All values match between X and Y.
```

### h. Timing Summary Comparison of ASM and C-Version and Speed Up

| Timing at Points:  | ASM         | C-Version   | Speed Up |
| :----------------- | :---------- | :---------- | :------- |
| **Problem 7**      | 2773.62 us  | 2773.62 us  | 1.0 x    |
| **Barycenter Eq**  | 5.02 us     | 39.85 us    | 7.938 x  |
| **Criteria**       | 35.98 us    | 105.66 us   | 2.937 x  |
| **Hard-Margin**    | 32381.06 us | 35715.04 us | 1.103 x  |
| **Whole Pipeline** | 35195.68 us | 38634.17 us | 1.098 x  |

Based on the timing comparison of ASM and C and their respective speed ups, it is evident that functions where a SIMD implementation was adopted, such as the barycenter equations and barycenter criteria, demonstrated a speedup of 7.938x and 2.937x, respectively.

### i. Timing Soft Margin

```text
--------- TIMING SUMMARY (Soft Margin) ---------
Stage 0 (Problem 7)              :    83991.20 us
Stage 1 (Soft Margin (feasible)) : 81773674.60 us
Stage 2 (Whole Pipeline)         : 81782073.72 us
```

Based on the timing summary of the soft margin, each function took a longer time due to the complexity of sorting out and identifying each point's class and which data points are overlapping each other.

## 05. Realizations and Recommendations

The assembly SIMD implementations of barycenter calculations and barycenter criteria achieved significant localized speedups of 7.938x (5.02 us vs. 39.85 us) and 2.937x (35.98 us vs. 105.66 us), respectively. However, despite nearly being 8x faster in calculations, the entire pipeline achieved only a 1.098x overall speedup. Looking at the timing breakdown, the hard-margin pipeline took 32,381.06 us in ASM and 35,715.04 us in C, accounting for nearly 92% of total execution time. Meanwhile, Problem 7 took 83,991.20 us, and the soft-margin pipeline took 81,782,073.72 us (~81.78 s), significantly slower than the hard-margin pipeline. In Amdahl's law, the soft-margin dominates end-to-end speedup and is the true bottleneck as the algorithm requires solving separate LP problems for every single point to compute the misclassification rate before training the dual SVM.

Thus, to maximize performance in future projects, optimization should instead be focused on the dominant bottlenecks and parallelizing LP Problems 11–13 in the soft-margin pipeline.

---

# Mid Milestone Update

The following features were implemented as completion of the mid-project milestone:

### 1. Data extraction of feature values and classes from a synthetic dataset.

- For testing purposes, a smaller dataset, `sample.xlsx` (containing 815 rows), was used instead of `dataTra.xlsx` (containing 8,144 rows). The `.xlsx` file was converted to a `.csv` file for easier data extraction.
- Dynamically allocated 2D arrays, `X_classNeg1` and `X_class1`, are initialized to store datapoints of classes `-1` and `1`, respectively.
- `fgets()` was used to read the `.csv` line by line until the first `'\n'`. Each line was tokenized using `strtok()` based on the delimiter `','`.
- For each token, all feature values (`x1`, `x2`, `x3`, `x4`, `x5`) are extracted and converted to floats via `(float)atof()`. These feature values are initially stored as unclassified data points before being stored in their respective classes, `X_classNeg1` or `X_class1`.
- **The result:** Dynamically allocated 2D arrays `X_classNeg1` and `X_class1` containing all datapoints read from `sample.csv` belonging to class `-1` and `1`, respectively. These populated 2D arrays are needed for barycenter calculations.

### 2. Sequential implementation of barycenters calculation.

$$z^{B_{1}} = \frac{1}{m}\sum_{i=1}^{m}x^{i}$$

_Fig 2. Barycenter calculation equation_

- A barycenter is the geometric center of all data points belonging to a specific class (i.e., `-1`, `1`). Using a nested `for` loop, the algorithm processes the 2D array (`X_classNeg1` or `X_class1`) column by column across all five features (`x1`, `x2`, `x3`, `x4`, `x5`).
- For a given class, the algorithm iterates down all $m$ rows and sums the values of the current feature column.
- Once a column is fully traversed, the total feature sum is divided by the number of points $m$ to obtain the geometric center of that feature. This is repeated for all five features.
- **The result:** A 5D vector containing the geometric centers of features `x1`, `x2`, `x3`, `x4`, and `x5` of that class.

### 3. SIMD implementation of barycenters calculation.

- Instead of iterating through the 2D array column by column across all five features, SIMD YMM registers were used to horizontally iterate down all $m$ rows for each feature (`x1`, `x2`, `x3`, `x4`, `x5`) simultaneously.
- 256-bit YMM registers can store 8 floats and risk reading values belonging to another datapoint. `vmaskmovps` was used to mask only the 5 values belonging to the correct datapoint.
- Once all datapoints have been fully traversed, the total sum for each feature is divided by the number of points $m$ using `vdivps` to obtain the geometric center of all the datapoints (`z_B`).
- **The result:** A SIMD-calculated 5D vector containing the geometric centers of features `x1`, `x2`, `x3`, `x4`, and `x5` of that class.

### 4. SIMD implementation of Barycenter Criteria.

- Given that the dataset is a 5D dataset, we used `vmaskmovps` to mask only the 5 features of the given datapoint to prevent unwanted values from other datapoints.
- The program iterates through the loop of operations for each datapoint (row); it includes operations such as subtraction (`vsubps`), multiplication (`vmulps`), addition (`vaddps` and `vhaddps`), square root (`vsqrtss`), and a conditional statement that checks if the given datapoint is an outlier. An outlier is determined when the calculated Euclidean distance between a given point of class $X$ is further than the Euclidean distance between class $X$ and class $Y$. If true, then the datapoint is not stored into the retained vector of valid datapoints.
- **The result:** A SIMD-calculated set of valid 5D vectors containing valid datapoints that meet the criteria condition and the total number of valid points.

### 5. Sequential C implementation of Barycenter Criteria.

- The function `calculate_barycenter_criteria_c()` implements the sequential filtering of data points using the Barycenter Criteria.
- Initially, the program calculates the Euclidean distance between the two class barycenters (`own_barycenter` and `opposite_barycenter`) using a loop that iterates through all features.
- The program then iterates through each datapoint in the input array `X` and calculates its Euclidean distance from the opposite class barycenter.
- Using `sqrtf()` from `math.h`, the squared differences between corresponding features are summed and converted into Euclidean distances.
- A conditional statement checks whether the calculated distance of a datapoint from the opposite barycenter is less than or equal to the distance between the two class barycenters.
- If the condition is satisfied, the datapoint is copied into the filtered array. Otherwise, the datapoint is disregarded.
- The program continues until all datapoints have been evaluated. A counter (`retained_rows`) keeps track of the total number of retained datapoints.
- **The result:** A filtered dataset containing valid datapoints that satisfy the Barycenter Criteria, along with the total number of retained rows.

# Proposal

---

## 01. Abstract

The SVM algorithm is widely used in machine learning training. It is utilised in classification tasks and regression analysis. The aim of this project will be to adopt the study by Suarez et al. (2025), which focuses on optimising SVM using a linear regression approach. The same dataset used by Suarez et al. (2025) will be utilised in this project. The group will use YMM SIMD registers to implement the equations used in the linear regression approach. This addresses time complexity from executing barycenter (geometric) equations and criteria. In this study, all processes aside from data reduction such as linear optimization problem 7, point-convex hull test, misclassification, soft and hard margin will remain sequential. The expected output of the project will be the reduced and filtered training dataset, performance and execution time speedup matrices of the parallel approach, as well as the correctness check of the training dataset filtered through SIMD. A C implementation will also be implemented for the purpose of comparison with the resulting matrices of the parallel approach.

---

## 02. Description of Proposed Project

Support Vector Machines (SVMs) are widely used in machine learning training. They are used for classification tasks and regression analysis that can help with image classification, fraud detection, text classification, recommender systems, etc. (Mun, 2023). However, the time it takes to train SVMs scales significantly with the number of data points $N$. Every data point is a decision variable, causing SVMs to have a time complexity of $O(N^{3})$ (Abdiansah & Wardoyo, 2015; Suárez et al., 2025). A study by Suárez et al. (2025) approached this problem by removing points through linear programming that have no chance to be support vectors, reducing $N$ and speeding up training. Thus, our group aims to build off their research and to parallelize the remaining stages in their SVM pipeline, combining linear programming and SIMD programming to optimize training.

### a. Inputs to the project

The main input to be used for the project is the same training dataset used by Suárez et al. (2025). The dataset to be used is labeled `dataTra.xlsx` and is an $N \times D$ matrix with columns `x1`, `x2`, `x3`, `x4`, `x5`, and labels `y`. The dataset is accessible through this GitHub link: [Dataset](https://github.com/mcascont/SVM-Linear-Programming).

### b. Proposed Process

#### i. Processes to be parallelized

The processes to be parallelized using AVX2 are the following:

1. Barycenters (Geometric) Calculation
2. Filtering of the barycenters

#### ii. Existing Implementations

Over the years, attempts to optimize SVM algorithms have been proposed and studied by scholars. The identified implementations are honourable mentions from different approaches. Among the published studies, the linear regression method for optimising SVM, such as the method proposed by Suarez et al. (2025), has become the focus of our project. It essentially integrates linear programming techniques with SVM to classify optimal separators between sets of points. Another implementation is an optimisation-focused approach by Woodsend, K., & Gondzio, J. (2011), in which they introduce an interior point method for linear SVM training which takes advantage of the Hessian separability. The geometric approach using the convex hull is also a popular method of optimising the SVM algorithm. A study conducted by Mavroforakis ME and Theodoridis S (2006) introduced the concept of reduced convex hull and adapted the Schlesinger-Kozinec algorithm to be applied to both separable and non-separable SVMs. Lastly, clustering-based data reduction approach which removes data points that are unlikely to become a support vector (Suarez et al., 2025). An example study part of this approach is by Shen et al. (2016), which introduced the usage of parallel hyperplane scheme which combines k-means clustering with recursive hyperplane formation, effectively eliminating redundant points.

#### iii. Plans on how to parallelize the proposed process

As mentioned, the proposed project will build upon the implementation presented by Suarez et al. (2025). The project will optimize selected computationally intensive stages of the SVM data-reduction pipeline while retaining the remaining stages of the original workflow. In this project, the group will be optimizing the time complexity from performing barycenter (geometric) equation and the barycenter criteria by implementing the following equations using AVX2 SIMD instructions:

**Dimension Reduction Heuristics:**

**I. Barycenter (Geometric) Calculation**
$$z^{B_{1}} = \frac{1}{m}\sum_{i=1}^{m}x^{i}, \qquad z^{B_{2}} = \frac{1}{n}\sum_{j=1}^{n}y^{j}. \tag{8, 9}$$

_Figure 3: Barycenter (Geometric) Calculation Equation (image from: Suarez et al. (2025))_

The barycenter calculation calculates the center point of different classes and identifies if the point in space is within the validity range specified by the Barycenter criteria. x86-64 assembly with AVX2 SIMD instructions and 256-bit YMM registers can be used to parallelize geometric barycenter filtering. These instructions will allow multiple numerical values to be processed within a single vector operation by loading 8 single-precision float values per instruction using SIMD arithmetic operations.

**II. Barycenter Criteria**
$$||x - z^{B_{j}}||_{2} > ||z^{B_{i}} - z^{B_{j}}||_{2}, \quad i \neq j \tag{10}$$

_Figure 4: Barycenter Criteria Equation (image from: Suarez et al. (2025))_

The Barycenter Criteria can be parallelized by performing the Euclidean distance operation to find the distance between the two identified barycenters and the distance between point $X$ against a barycenter point. This utilizes the YMM register by loading 8 single-precision floats per instruction, where it performs SIMD arithmetic operations for calculating the Euclidean distance. For comparison, the compare packed instructions will be utilized to check if the point is within the valid area. Otherwise, the point will be disregarded.

#### iv. Correctness Checking

The group will be implementing their own sequential version of the SVM pipeline using C due to its pointers and arrays. Stages 1 to 3 of the pipeline (sequential barycenter calculations and filtering and gram matrix evaluation) will be implemented using arithmetic functions from `math.h` and nested `for` loops for dot products. Meanwhile, linear programming checks (LP 7 and LP 11–13) will be implemented using open-source libraries such as HiGHS or GLPK, intended for large-scale linear programming (LP) models. C will be the main driver that will be used to call on the SIMD implementation to compare speedup and correctness with the sequential implementation.

#### Other processes in the project that will not be parallelized

Aside from the processes mentioned above, the point-in-convex hull test, linear optimization problem 7 feasibility check, misclassification, as well as the soft and hard margin accomplished by Suárez et al. (2025) will not be parallelized and will remain sequential.

### c. Outputs of the project

The final output of the project will be the reduced and filtered training dataset. Additionally, the project will output the performance and execution time speedup metrics of the parallel approach compared to the sequential approach programmed in C:

$$T = \frac{T_{\text{sequential}}}{T_{\text{parallel}}}$$

Other outputs include the correctness or sanity check of the training dataset filtered through SIMD.

---

## 03. Proposed Target Implementation Platform of the Proposed Project

Development will be conducted using Visual Studio Code as the primary code editor, GCC or MSVC for compiling C code, and NASM for assembling x86-64 assembly routines. The implementation will run on a system with an AVX2-compatible CPU. The final toolchain, operating system, and hardware specifications will be documented once confirmed.

A sequential C implementation will serve as the baseline for performance comparisons, and the reference for validating the correctness of the parallel implementation. All implementations will use equivalent input datasets and workloads. Performance will be evaluated using execution time and speedup, calculated by dividing the sequential C execution time by the parallel implementation's execution time. Correctness checks will account for acceptable floating-point differences and vector boundary handling.

---

## 03. Mid-Project Milestones

The timeline below serves as our mid-project milestones for the proposed project:

- **Milestone #1 (Week 7–8):** Baseline implementation of the sequential C program.
  - Sequential implementation for the following processes: barycenters (Geometric) calculation, and filtering of the barycenters.
- **Milestone #2 (Week 8–9):** SIMD implementation of barycenters calculation and filtering.
- **Milestone #3 (Week 10):** Mid-project update demo.

The continuation serves as the remaining milestones for the project:

- **Milestone #4 (Week 10–11):** Unit testing, bug hunting, and finalizing.
- **Milestone #5 (Week 11–12):** Testing of correctness, performance, and speedup metrics.
- **Milestone #6 (Week 13):** Complete project submission and demo.

---

## 06. References

- Abdiansah, A., & Wardoyo, R. (2015). Time Complexity Analysis of Support Vector Machines (SVM) in LibSVM. _International Journal of Computer Applications_, 128(3), 28–34. https://doi.org/10.5120/ijca2015906480
- Mavroforakis, M. E., & Theodoridis, S. (2006). A geometric approach to support vector machine (SVM) classification. _IEEE Transactions on Neural Networks_, 17(3), 671–682. https://doi.org/10.1109/TNN.2006.873281
- Mun. (2023, February 19). SVMs in Practice: Applications and use cases for machine learning's most effective model. _Medium_. https://medium.com/@mun.articles/svms-in-practice-applications-and-use-cases-for-machine-learnings-most-effective-model-2ae25f4207ef
- Shen, X.-J., Mu, L., Li, Z., Wu, H.-X., Gou, J-P., & Chen, X. (2016). Large-scale support vector machine classification with redundant data reduction. _Neurocomputing_, 172, 189–197. https://doi.org/10.1016/j.neucom.2014.10.102
- Suárez, C. A., Castro, M., Leon, M., Martin-Barreiro, C., & Liut, M. (2025). Improving SVM performance through data reduction and misclassification analysis with linear programming. _Complex & Intelligent Systems_, 11(8), 356. https://doi.org/10.1007/s40747-025-01989-4
- Woodsend, K., & Gondzio, J. (2011). Exploiting separability in large-scale linear support vector machine training. _Computational Optimization and Applications_, 49(2), 241–269. https://doi.org/10.1007/s10589-009-9296-8
