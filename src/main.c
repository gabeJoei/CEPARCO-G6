#include <stdio.h>
#include "include/dataset_loader.h"
#include "include/display_helpers.h"
#include "include/svm_workflow.h"
#include "include/problem.h"

#define DATASET_PATH "../infeasible_2500_uneven3.csv"
#define MAX_ROWS 2500
#define NUM_FEATURES 5
#define PREVIEW_ROWS 5

int main(void)
{
    Dataset dataset;

    // Input S1 and S2 from the CSV file.
    if (!load_csv(DATASET_PATH, MAX_ROWS, NUM_FEATURES, &dataset))
        return 1;

    printf("======== DATA EXTRACTION PREVIEW ========\n");
    printf("Extracted %d samples for Class -1\n", dataset.count_neg1);
    printf("Extracted %d samples for Class 1\n", dataset.count_pos1);
    printf("CLASS -1 (First 5 rows):\n");
    printVals(dataset.class_neg1,
              dataset.count_neg1 < PREVIEW_ROWS
                  ? (size_t)dataset.count_neg1
                  : PREVIEW_ROWS,
              dataset.features);
    printf("\nCLASS 1 (First 5 rows):\n");
    printVals(dataset.class_pos1,
              dataset.count_pos1 < PREVIEW_ROWS
                  ? (size_t)dataset.count_pos1
                  : PREVIEW_ROWS,
              dataset.features);

    int exit_code = 0;

    // Problem 7: determine whether the two convex hulls intersect.
    if (solve_problem_7(dataset.class_pos1, dataset.count_pos1,
                        dataset.class_neg1, dataset.count_neg1))
    {
        // Compute barycenters, apply the criteria, then solve hard-margin Problem 2.
        exit_code = run_hard_margin_path(&dataset);
    }
    else
    {
        // Solve Problems 11-13, then solve soft-margin Problem 4.
        run_soft_margin_path(&dataset);
    }

    free_dataset(&dataset);
    return exit_code;
}
