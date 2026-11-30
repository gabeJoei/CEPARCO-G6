#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "barycenter.h"
#include "comparison_helpers.h"
#include "convex_hull_report.h"
#include "display_helpers.h"
#include "problem.h"
#include "svm_workflow2.h"
#include "timing_helpers.h"

#define BENCHMARK_RUNS 10

int run_hard_margin_path(const Dataset *dataset, int mode, PipelineResult *res)
{
    if (res == NULL || res->filtered_neg1 == NULL || res->filtered_pos1 == NULL)
    {
        fprintf(stderr, "Invalid NULL buffer passed to run_hard_margin_path.\n");
        return 1;
    }

    float w[NUM_FEATURES]={0};
    float b = 0.0f;
    int svm_result = 0;
    size_t neg_count = 0;
    size_t pos_count = 0;

    double time_barycenter = 0.0;
    double time_criteria   = 0.0;
    double time_svm        = 0.0;
    double time_total      = 0.0;

    // Pass 0 is an untimed warm-up; passes 1..BENCHMARK_RUNS are timed
    for (int i = 1; i <= BENCHMARK_RUNS; i++)
    {
        b = 0.0f;

        double barycenter_start = get_time_us();

        // Stage 1: Barycenter Calculation
        if (mode)
        {
            if (dataset->count_neg1 > 0)
                calculate_barycenter(NUM_FEATURES, dataset->count_neg1,
                                     dataset->class_neg1, res->z_B_neg);
            if (dataset->count_pos1 > 0)
                calculate_barycenter(NUM_FEATURES, dataset->count_pos1,
                                     dataset->class_pos1, res->z_B_pos);
        }
        else
        {
            if (dataset->count_neg1 > 0)
                compute_barycenter(NUM_FEATURES, dataset->count_neg1,
                                   dataset->class_neg1, res->z_B_neg);
            if (dataset->count_pos1 > 0)
                compute_barycenter(NUM_FEATURES, dataset->count_pos1,
                                   dataset->class_pos1, res->z_B_pos);
        }
        double criteria_start = get_time_us();

        // Stage 2: Barycenter Criteria Filtering
        if (mode)
        {
            neg_count = calculate_barycenter_criteria(
                res->z_B_pos, res->z_B_neg, dataset->class_neg1, res->filtered_neg1,
                NUM_FEATURES, dataset->count_neg1);
            pos_count = calculate_barycenter_criteria(
                res->z_B_neg, res->z_B_pos, dataset->class_pos1, res->filtered_pos1,
                NUM_FEATURES, dataset->count_pos1);
        }
        else
        {
            neg_count = calculate_barycenter_criteria_c(
                NUM_FEATURES, dataset->count_neg1, dataset->class_neg1,
                res->z_B_neg, res->z_B_pos, res->filtered_neg1);
            pos_count = calculate_barycenter_criteria_c(
                NUM_FEATURES, dataset->count_pos1, dataset->class_pos1,
                res->z_B_pos, res->z_B_neg, res->filtered_pos1);
        }
        double hard_margin_start = get_time_us();

        // Stage 3: Hard-Margin SVM Solver
        int total_retained = (int)(neg_count + pos_count);
        svm_result = hardMargin2(
            res->filtered_pos1, res->filtered_neg1,
            pos_count, neg_count,
            w, &b, total_retained);
        double hard_margin_end = get_time_us();

        
        time_barycenter += (criteria_start - barycenter_start);
        time_criteria   += (hard_margin_start - criteria_start);
        time_svm        += (hard_margin_end - hard_margin_start);
        time_total      += (hard_margin_end - barycenter_start);
    }

    res->retained_neg_count = neg_count;
    res->retained_pos_count = pos_count;

    // Print results ONCE after the timed loop finishes
    const char *label = mode ? "ASM" : "C";

    printf("\n======== %s HARD-MARGIN PIPELINE RESULTS ========\n", label);
    if (dataset->count_neg1 > 0)
    {
        printf("Barycenter for Class -1:\n");
        printCalculatedBarycenter(res->z_B_neg, NUM_FEATURES);
    }
    if (dataset->count_pos1 > 0)
    {
        printf("Barycenter for Class 1:\n");
        printCalculatedBarycenter(res->z_B_pos, NUM_FEATURES);
    }

    printf("\nRetained Class -1 Samples (%zu / %d):\n", neg_count, dataset->count_neg1);
    printVals(res->filtered_neg1, neg_count < 5 ? neg_count : 5, NUM_FEATURES);
    printf("\nRetained Class 1 Samples (%zu / %d):\n", pos_count, dataset->count_pos1);
    printVals(res->filtered_pos1, pos_count < 5 ? pos_count : 5, NUM_FEATURES);

    if (svm_result)
    {
        printf("\n======== HARD MARGIN SVM RESULTS (%s) ========\n", label);
        printf("The dataset is linearly separable.\n");
        printf("Weight vector (w): [ ");
        for (size_t i = 0; i < NUM_FEATURES; i++)
            printf("%.4f ", w[i]);
        printf("]\nBias (b): %.4f\n", b);
    }
    else
    {
        printf("\nThe dataset is NOT linearly separable.\n");
    }
    res->barycenter_ave = time_barycenter/BENCHMARK_RUNS;
    res->criteria_ave = time_criteria/BENCHMARK_RUNS;
    res->hard_margin_start_ave = time_svm/BENCHMARK_RUNS;
    res->hard_margin_end_ave = time_total/BENCHMARK_RUNS;

    printf("\n-------- TIMING SUMMARY ( %s, Avg of %d runs) --------\n",label, BENCHMARK_RUNS);
    printf("Stage 0 (Problem 7) : %.2f us\n", res->p7_ave);
	printf("Stage 1 (Barycenter) : %.2f us\n", res->barycenter_ave);
	printf("Stage 2 (Criteria)   : %.2f us\n", res->criteria_ave);
	printf("Stage 3 (SVM Solver) : %.2f us\n", res->hard_margin_start_ave);
	printf("Whole Pipeline       : %.2f us\n", res->hard_margin_end_ave + res->p7_ave);
    return 0;
}

void run_soft_margin_path(const Dataset *dataset)
{
    // Problems 11, 12, and 13.
    run_convex_hull_report(dataset->class_pos1, dataset->count_pos1,
                           dataset->class_neg1, dataset->count_neg1,
                           NUM_FEATURES);

    // Misclassification calculation and soft-margin Problem 4.
    printf("\n======== SOFT MARGIN SVM RESULTS ========\n");
    float w[NUM_FEATURES]={0};
    float b = 0.0f;
    float C = 1.0f;
    int total_samples = dataset->count_pos1 + dataset->count_neg1;
    int svm_result = softMargin4(
        dataset->class_pos1, dataset->class_neg1,
        dataset->count_pos1, dataset->count_neg1,
        w, &b, total_samples, C);

    printf("Regularization parameter C: %.4f\n", C);
    printf("Weight vector (w): [ ");
    for (size_t i = 0; i < NUM_FEATURES; i++)
        printf("%.4f ", w[i]);
    printf("]\nBias (b): %.4f\n", b);

    if (svm_result)
        printf("All samples are correctly classified.\n");
    else
        printf("Some samples are misclassified.\n");
    printf("=========================================\n");
}