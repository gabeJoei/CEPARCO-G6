
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <math.h>
#include <glpk.h>
#include "convex_hull_lp.h"

/*
    Internal LP Solver
    Problem 11: use_S1 = 1, use_S2 = 1
    Problem 12: use_S1 = 1, use_S2 = 0
    Problem 13: use_S1 = 0, use_S2 = 1
*/

static LPResult solve_convex_hull(const float *x, const float *S1, size_t m, const float *S2, size_t n, size_t features, int use_S1, int use_S2)
{

    if (x == NULL || features == 0 || (!use_S1 && !use_S2) ||
        (use_S1 && (S1 == NULL || m == 0)) ||
        (use_S2 && (S2 == NULL || n == 0)))
        return LP_ERROR;

    if (features >= (size_t)INT_MAX || m > (size_t)INT_MAX || n > (size_t)INT_MAX)
        return LP_ERROR;

    for (size_t f = 0; f < features; f++)
    {
        if (!isfinite(x[f]))
            return LP_ERROR;
    }

    // Determine LP dimensions
    size_t num_variables = (use_S1 ? m : 0) + (use_S2 ? n : 0);
    size_t constraints_per_class = features + 1;
    size_t num_constraints = (use_S1 ? constraints_per_class : 0) + (use_S2 ? constraints_per_class : 0);

    if (num_variables > (size_t)INT_MAX || num_constraints > (size_t)INT_MAX)
        return LP_ERROR;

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

    // Allocate matrix arrays
    size_t max_count = m > n ? m : n;

    int *indices = malloc((max_count + 1) * sizeof(int));
    double *values = malloc((max_count + 1) * sizeof(double));

    if (indices == NULL || values == NULL)
    {
        free(indices);
        free(values);
        glp_delete_prob(lp);
        return LP_ERROR;
    }

    int row_offset = 0;
    int col_offset = 0;

    /*
        PROBLEM 12 COMPONENT
        S1 feature constraints:
        sum(alpha_i * S1[i][f]) = x[f]
        sum(alpha_i) = 1
    */

    if (use_S1)
    {

        for (size_t f = 0; f < features; f++)
        {

            int row = row_offset + (int)f + 1;
            glp_set_row_bnds(lp, row, GLP_FX, (double)x[f], (double)x[f]);

            for (size_t i = 0; i < m; i++)
            {
                float coefficient = S1[i * features + f];

                if (!isfinite(coefficient))
                {
                    free(indices);
                    free(values);
                    glp_delete_prob(lp);
                    return LP_ERROR;
                }

                indices[i + 1] = col_offset + (int)i + 1;
                values[i + 1] = (double)coefficient;
            }

            glp_set_mat_row(lp, row, (int)m, indices, values);
        }

        // Sum of alpha variables = 1
        int sum_row = row_offset + (int)features + 1;
        glp_set_row_bnds(lp, sum_row, GLP_FX, 1.0, 1.0);

        for (size_t i = 0; i < m; i++)
        {
            indices[i + 1] = col_offset + (int)i + 1;
            values[i + 1] = 1.0;
        }

        glp_set_mat_row(lp, sum_row, (int)m, indices, values);

        row_offset += (int)constraints_per_class;
        col_offset += (int)m;
    }

    /*
        PROBLEM 13 COMPONENT
        S2 feature constraints:
        sum(beta_j * S2[j][f]) = x[f]
        sum(beta_j) = 1
    */

    if (use_S2)
    {

        for (size_t f = 0; f < features; f++)
        {

            int row = row_offset + (int)f + 1;
            glp_set_row_bnds(lp, row, GLP_FX, (double)x[f], (double)x[f]);

            for (size_t j = 0; j < n; j++)
            {
                float coefficient = S2[j * features + f];

                if (!isfinite(coefficient))
                {
                    free(indices);
                    free(values);
                    glp_delete_prob(lp);
                    return LP_ERROR;
                }

                indices[j + 1] = col_offset + (int)j + 1;
                values[j + 1] = (double)coefficient;
            }

            glp_set_mat_row(lp, row, (int)n, indices, values);
        }

        // Sum of beta variables = 1
        int sum_row = row_offset + (int)features + 1;
        glp_set_row_bnds(lp, sum_row, GLP_FX, 1.0, 1.0);

        for (size_t j = 0; j < n; j++)
        {
            indices[j + 1] = col_offset + (int)j + 1;
            values[j + 1] = 1.0;
        }

        glp_set_mat_row(lp, sum_row, (int)n, indices, values);
    }

    // Solve using simplex
    glp_smcp parameters;
    glp_init_smcp(&parameters);
    parameters.msg_lev = GLP_MSG_OFF;

    int solver_status = glp_simplex(lp, &parameters);
    int model_status = glp_get_status(lp);

    // Interpret solver result
    LPResult result = LP_ERROR;

    if (solver_status == 0)
    {
        if (model_status == GLP_OPT || model_status == GLP_FEAS)
        {
            result = LP_FEASIBLE;
        }
        else if (model_status == GLP_NOFEAS)
        {
            result = LP_INFEASIBLE;
        }
    }
    else if (solver_status == GLP_ENOPFS)
    {
        result = LP_INFEASIBLE;
    }

    // Free memory
    free(indices);
    free(values);
    glp_delete_prob(lp);

    return result;
}

/*
    PROBLEM 11
    Determine whether x belongs to Conv(S1) AND Conv(S2).
*/

LPResult solve_problem11(const float *x, const float *S1, size_t m, const float *S2, size_t n, size_t features)
{
    return solve_convex_hull(x, S1, m, S2, n, features, 1, 1);
}

/*
    PROBLEM 12
    Determine whether x belongs to Conv(S1).
*/

LPResult solve_problem12(const float *x, const float *S1, size_t m, size_t features)
{
    return solve_convex_hull(x, S1, m, NULL, 0, features, 1, 0);
}

/*
    PROBLEM 13
    Determine whether x belongs to Conv(S2).
*/

LPResult solve_problem13(const float *x, const float *S2, size_t n, size_t features)
{
    return solve_convex_hull(x, NULL, 0, S2, n, features, 0, 1);
}

/*
    CLASSIFICATION FUNCTION
    Executes Problems 11, 12, and 13 for one point.
*/

ConvexHullResult classify_point(const float *x, const float *S1, size_t m, const float *S2, size_t n, size_t features)
{

    ConvexHullResult result;

    result.problem11 = solve_problem11(x, S1, m, S2, n, features);
    result.problem12 = solve_problem12(x, S1, m, features);
    result.problem13 = solve_problem13(x, S2, n, features);

    return result;
}
