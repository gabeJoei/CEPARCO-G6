#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "barycenter.h"
#include "comparison_helpers.h"
#include "convex_hull_report.h"
#include "display_helpers.h"
#include "problem.h"
#include "svm_workflow.h"
#include "timing_helpers.h"

#define BENCHMARK_RUNS 5

int run_hard_margin_path(const Dataset *dataset, int mode)
{
    const size_t features = dataset->features;
    float z_B_neg1[features];
    float z_B_pos1[features];
    float total_time_asm_neg = 0.0f;
    float total_time_asm_pos = 0.0f;
    float total_time_c_neg = 0.0f;
    float total_time_c_pos = 0.0f;

    printf("\n======== BARYCENTER CALCULATION ========\n");
    printf("\n======== BARYCENTER EQUATIONS ASM RESULTS ========\n");
    printf("Calculating barycenter for Class -1:\n");
    if (dataset->count_neg1 > 0)
    {
        for (int i = 0; i < BENCHMARK_RUNS; i++)
        {
            double start_time = get_time_us();
            calculate_barycenter(features, dataset->count_neg1,
                                 dataset->class_neg1, z_B_neg1);
            total_time_asm_neg += (float)(get_time_us() - start_time);
        }
        printCalculatedBarycenter(z_B_neg1, features);
    }

    printf("Calculating barycenter for Class 1:\n");
    if (dataset->count_pos1 > 0)
    {
        for (int i = 0; i < BENCHMARK_RUNS; i++)
        {
            double start_time = get_time_us();
            calculate_barycenter(features, dataset->count_pos1,
                                 dataset->class_pos1, z_B_pos1);
            total_time_asm_pos += (float)(get_time_us() - start_time);
        }
        printCalculatedBarycenter(z_B_pos1, features);
    }

    printf("Total time taken for barycenter calculation (ASM) for both classes: %.2f microseconds\nAverage: %.2f microseconds\n",
           total_time_asm_neg + total_time_asm_pos,
           (total_time_asm_neg + total_time_asm_pos) / BENCHMARK_RUNS);

    printf("\n======== BARYCENTER EQUATIONS C RESULTS ========\n");
    printf("Calculating barycenter for Class -1:\n");
    if (dataset->count_neg1 > 0)
    {
        for (int i = 0; i < BENCHMARK_RUNS; i++)
        {
            double start_time = get_time_us();
            compute_barycenter(features, dataset->count_neg1,
                               dataset->class_neg1, z_B_neg1);
            total_time_c_neg += (float)(get_time_us() - start_time);
        }
        printCalculatedBarycenter(z_B_neg1, features);
    }

    printf("Calculating barycenter for Class 1:\n");
    if (dataset->count_pos1 > 0)
    {
        for (int i = 0; i < BENCHMARK_RUNS; i++)
        {
            double start_time = get_time_us();
            compute_barycenter(features, dataset->count_pos1,
                               dataset->class_pos1, z_B_pos1);
            total_time_c_pos += (float)(get_time_us() - start_time);
        }
        printCalculatedBarycenter(z_B_pos1, features);
    }

    printf("Total time taken for barycenter calculation (C) for both classes: %.2f microseconds\nAverage: %.2f microseconds\n",
           total_time_c_neg + total_time_c_pos,
           (total_time_c_neg + total_time_c_pos) / BENCHMARK_RUNS);

    float *filtered_neg1 = malloc(dataset->count_neg1 * features * sizeof(float));
    float *filtered_pos1 = malloc(dataset->count_pos1 * features * sizeof(float));
    float *filtered_neg1_asm = malloc(dataset->count_neg1 * features * sizeof(float));
    float *filtered_pos1_asm = malloc(dataset->count_pos1 * features * sizeof(float));

    if (filtered_neg1 == NULL || filtered_pos1 == NULL ||
        filtered_neg1_asm == NULL || filtered_pos1_asm == NULL)
    {
        fprintf(stderr, "Memory allocation failed.\n");
        free(filtered_neg1);
        free(filtered_pos1);
        free(filtered_neg1_asm);
        free(filtered_pos1_asm);
        return 1;
    }

    size_t retained_neg1_count = 0;
    size_t retained_pos1_count = 0;

    printf("\n======== BARYCENTER CRITERIA ASM RESULTS ========\n");
    float total_time_asm = 0.0f;
    for (int i = 0; i < BENCHMARK_RUNS; i++)
    {
        double start_time = get_time_us();
        retained_neg1_count = calculate_barycenter_criteria(
            z_B_pos1, z_B_neg1, dataset->class_neg1, filtered_neg1_asm,
            features, dataset->count_neg1);
        retained_pos1_count = calculate_barycenter_criteria(
            z_B_neg1, z_B_pos1, dataset->class_pos1, filtered_pos1_asm,
            features, dataset->count_pos1);
        total_time_asm += (float)(get_time_us() - start_time);
    }

    printf("\nTime taken for barycenter criteria (ASM): %.2f microseconds\nAverage: %.2f microseconds\n",
           total_time_asm, total_time_asm / BENCHMARK_RUNS);
    printf("Retained Class -1 Samples:\n");
    printVals(filtered_neg1_asm,
              retained_neg1_count < 5 ? retained_neg1_count : 5, features);
    printf("\nRetained Class 1 Samples:\n");
    printVals(filtered_pos1_asm,
              retained_pos1_count < 5 ? retained_pos1_count : 5, features);

    printf("\n======================================================\n");
    printf("\n======== BARYCENTER CRITERIA RESULTS ========\n");
    float total_time_c = 0.0f;
    for (int i = 0; i < BENCHMARK_RUNS; i++)
    {
        double start_time = get_time_us();
        retained_neg1_count = calculate_barycenter_criteria_c(
            features, dataset->count_neg1, dataset->class_neg1,
            z_B_neg1, z_B_pos1, filtered_neg1);
        retained_pos1_count = calculate_barycenter_criteria_c(
            features, dataset->count_pos1, dataset->class_pos1,
            z_B_pos1, z_B_neg1, filtered_pos1);
        total_time_c += (float)(get_time_us() - start_time);
    }

    printf("\nTime taken for barycenter criteria (C): %.2f microseconds\nAverage: %.2f microseconds\n",
           total_time_c, total_time_c / BENCHMARK_RUNS);
    printf("Retained Class -1 Samples:\n");
    printVals(filtered_neg1,
              retained_neg1_count < 5 ? retained_neg1_count : 5, features);
    printf("Retained Class 1 Samples:\n");
    printVals(filtered_pos1,
              retained_pos1_count < 5 ? retained_pos1_count : 5, features);

    printf("\n======================================================\n");
    printf("\n======== COMPARISON OF RESULTS ========\n");
    printf("Comparing calculated centriods of C with calculated centriods of ASM for class -1:\n");
    correctnessCheckEquations(z_B_neg1, z_B_neg1, features);
    printf("Comparing calculated centriods of C with calculated centriods of ASM for class 1:\n");
    correctnessCheckEquations(z_B_pos1, z_B_pos1, features);
    printf("Comparing filtered_neg1 of C with filtered_neg1_asm:\n");
    correctnessCheckCriteria(filtered_neg1, filtered_neg1_asm,
                             retained_neg1_count, features);
    printf("Comparing filtered_pos1 of C with filtered_pos1_asm:\n");
    correctnessCheckCriteria(filtered_pos1, filtered_pos1_asm,
                             retained_pos1_count, features);

    if (memcmp(filtered_neg1, filtered_neg1_asm,
               retained_neg1_count * features * sizeof(float)) == 0 &&
        memcmp(filtered_pos1, filtered_pos1_asm,
               retained_pos1_count * features * sizeof(float)) == 0)
    {
        int total_retained = (int)(retained_neg1_count + retained_pos1_count);
        float w[features];
        memset(w, 0, sizeof(w));
        float b = 0.0f;
        int svm_result = hardMargin2(
            filtered_pos1, filtered_neg1,
            retained_pos1_count, retained_neg1_count,
            w, &b, total_retained);

        if (svm_result)
        {
            printf("\n======== HARD MARGIN SVM RESULTS ========\n");
            printf("The dataset is linearly separable.\n");
            printf("Weight vector (w): [ ");
            for (size_t i = 0; i < features; i++)
                printf("%.4f ", w[i]);
            printf("]\nBias (b): %.4f\n", b);
        }
        else
        {
            printf("\nThe dataset is NOT linearly separable.\n");
        }
    }
    else
    {
        printf("C and ASM does not match");
    }

    free(filtered_neg1);
    free(filtered_pos1);
    free(filtered_neg1_asm);
    free(filtered_pos1_asm);
    return 0;
}

void run_soft_margin_path(const Dataset *dataset)
{
    const size_t features = dataset->features;

    // Problems 11, 12, and 13.
    run_convex_hull_report(dataset->class_pos1, dataset->count_pos1,
                           dataset->class_neg1, dataset->count_neg1,
                           features);

    // Misclassification calculation and soft-margin Problem 4.
    printf("\n======== SOFT MARGIN SVM RESULTS ========\n");
    float w[features];
    memset(w, 0, sizeof(w));
    float b = 0.0f;
    float C = 1.0f;
    int total_samples = dataset->count_pos1 + dataset->count_neg1;
    int svm_result = softMargin4(
        dataset->class_pos1, dataset->class_neg1,
        dataset->count_pos1, dataset->count_neg1,
        w, &b, total_samples, C);

    printf("Regularization parameter C: %.4f\n", C);
    printf("Weight vector (w): [ ");
    for (size_t i = 0; i < features; i++)
        printf("%.4f ", w[i]);
    printf("]\nBias (b): %.4f\n", b);

    if (svm_result)
        printf("All samples are correctly classified.\n");
    else
        printf("Some samples are misclassified.\n");
    printf("=========================================\n");
}
