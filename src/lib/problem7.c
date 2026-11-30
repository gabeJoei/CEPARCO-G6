#include <stdlib.h>
#include <glpk.h>
#include "problem.h"

#define PROBLEM7_FEATURES 5

// NOTE: S1 = class_1, m = # of elements in class_1,
//       S2 = class_neg1, n = # of elements in class_neg1
int solve_problem_7(const float *S1, int m, const float *S2, int n)
{
    int total_vars = m + n;
    int total_rows = PROBLEM7_FEATURES + 2;
    int max_nz = total_vars * (PROBLEM7_FEATURES + 1);

    // COO format for the constraint matrix. GLPK arrays start at index 1.
    int *ia = malloc((1 + max_nz) * sizeof(int));
    int *ja = malloc((1 + max_nz) * sizeof(int));
    double *ar = malloc((1 + max_nz) * sizeof(double));

    glp_prob *lp = glp_create_prob();
    glp_set_prob_name(lp, "LP_Problem_7");
    glp_set_obj_dir(lp, GLP_MAX);

    // Rows 1..5: features, row 6: sum alpha = 1, row 7: sum beta = 1.
    glp_add_rows(lp, total_rows);
    for (int k = 1; k <= PROBLEM7_FEATURES; k++)
    {
        glp_set_row_bnds(lp, k, GLP_FX, 0.0, 0.0);
    }
    glp_set_row_bnds(lp, PROBLEM7_FEATURES + 1, GLP_FX, 1.0, 1.0);
    glp_set_row_bnds(lp, PROBLEM7_FEATURES + 2, GLP_FX, 1.0, 1.0);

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

    int idx = 1;
    for (int i = 0; i < m; i++)
    {
        int col = i + 1;
        for (int k = 0; k < PROBLEM7_FEATURES; k++)
        {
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

    for (int j = 0; j < n; j++)
    {
        int col = m + j + 1;
        for (int k = 0; k < PROBLEM7_FEATURES; k++)
        {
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

    glp_load_matrix(lp, idx - 1, ia, ja, ar);
    glp_simplex(lp, NULL);

    int status = glp_get_status(lp);
    int is_linearly_separable =
        (status == GLP_INFEAS || status == GLP_NOFEAS);

    glp_delete_prob(lp);
    free(ia);
    free(ja);
    free(ar);

    return is_linearly_separable;
}
