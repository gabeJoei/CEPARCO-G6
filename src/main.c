#include <stdio.h>
#include <stdlib.h>
#include "include/comparison_helpers.h"
#include "include/dataset_loader.h"
#include "include/display_helpers.h"
#include "include/problem.h"
#include "include/svm_workflow2.h"
#include "include/timing_helpers.h"

#define DATASET_PATH "../infeasible_2500_uneven3.csv"
#define MAX_ROWS 8143
#define PREVIEW_ROWS 5
#define BENCHMARK_RUNS 10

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
	printf("\n\n");

    int exit_code = 0;
	
		int separable = 0;
    // Problem 7: determine whether the two convex hulls intersect.
	double totalTimeP7 = 0.0;
	for ( int i = 1 ; i < BENCHMARK_RUNS ; i++){
		double start_p7 =  get_time_us();
		separable = solve_problem_7(dataset.class_pos1, dataset.count_pos1,
                        dataset.class_neg1, dataset.count_neg1);
	 totalTimeP7 += (float)(get_time_us() - start_p7);
	}

    if ( separable )
    {
        PipelineResult asm_res = {
            .filtered_neg1 = malloc((size_t)dataset.count_neg1 * NUM_FEATURES * sizeof(float)),
            .filtered_pos1 = malloc((size_t)dataset.count_pos1 * NUM_FEATURES * sizeof(float))
        };

        PipelineResult c_res = {
            .filtered_neg1 = malloc((size_t)dataset.count_neg1 * NUM_FEATURES * sizeof(float)),
            .filtered_pos1 = malloc((size_t)dataset.count_pos1 * NUM_FEATURES * sizeof(float))
        };

        if (!asm_res.filtered_neg1 || !asm_res.filtered_pos1 ||
            !c_res.filtered_neg1   || !c_res.filtered_pos1)
        {
            fprintf(stderr, "Memory allocation failed.\n");
            free(asm_res.filtered_neg1);
            free(asm_res.filtered_pos1);
            free(c_res.filtered_neg1);
            free(c_res.filtered_pos1);
            free_dataset(&dataset);
            return 1;
        }
		asm_res.p7_ave = totalTimeP7;
		c_res.p7_ave = totalTimeP7;
        exit_code = run_hard_margin_path(&dataset, 1, &asm_res);
        exit_code = run_hard_margin_path(&dataset, 0, &c_res);
    
            printf("\n======== COMPARISON OF C vs ASM RESULTS ========\n");
            printf("Comparing calculated centroids of C with ASM for class -1:\n");
            correctnessCheckEquations(c_res.z_B_neg, asm_res.z_B_neg, dataset.features);
            printf("Comparing calculated centroids of C with ASM for class 1:\n");
            correctnessCheckEquations(c_res.z_B_pos, asm_res.z_B_pos, dataset.features);

            if (c_res.retained_neg_count == asm_res.retained_neg_count &&
                c_res.retained_pos_count == asm_res.retained_pos_count)
            {
                printf("Comparing filtered_neg1 of C with ASM:\n");
                correctnessCheckCriteria(c_res.filtered_neg1, asm_res.filtered_neg1,
                                         c_res.retained_neg_count, dataset.features);
                printf("Comparing filtered_pos1 of C with ASM:\n");
                correctnessCheckCriteria(c_res.filtered_pos1, asm_res.filtered_pos1,
                                         c_res.retained_pos_count, dataset.features);
            }
            else
            {
                printf("Mismatch in retained counts: C=(%zu, %zu) vs ASM=(%zu, %zu)\n",
                       c_res.retained_neg_count, c_res.retained_pos_count,
                       asm_res.retained_neg_count, asm_res.retained_pos_count);
            }
			
        free(asm_res.filtered_neg1);
        free(asm_res.filtered_pos1);
        free(c_res.filtered_neg1);
        free(c_res.filtered_pos1);
    }
    else
    {
        // Solve Problems 11-13, then solve soft-margin Problem 4.
		
			double start = get_time_us();
        	run_soft_margin_path(&dataset);
			double endTime = get_time_us();
		printf( " Time it took for soft margin: %.2f", endTime-start);
		
		
    }

    free_dataset(&dataset);
    return exit_code;
}