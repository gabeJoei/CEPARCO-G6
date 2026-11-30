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

#define BENCHMARK_RUNS 5

int run_hard_margin_path(const Dataset *dataset, int mode, PipelineResult *res)
{
    if (res == NULL || res->filtered_neg1 == NULL || res->filtered_pos1 == NULL)
    {
        fprintf(stderr, "Invalid NULL buffer passed to run_hard_margin_path.\n");
        return 1;
    }

    const size_t features = dataset->features;
    float w[features];
    float b = 0.0f;
    int svm_result = 0;
    size_t neg_count = 0;
    size_t pos_count = 0;

    double time_barycenter = 0.0;
    double time_criteria   = 0.0;
    double time_svm        = 0.0;
    double time_total      = 0.0;

    // Pass 0 is an untimed warm-up; passes 1..BENCHMARK_RUNS are timed
    for (int i = 0; i <= BENCHMARK_RUNS; i++)
    {
        memset(w, 0, sizeof(w));
        b = 0.0f;

        double t0 = get_time_us();

        // Stage 1: Barycenter Calculation
        if (mode)
        {
            if (dataset->count_neg1 > 0)
                calculate_barycenter(features, dataset->count_neg1,
                                     dataset->class_neg1, res->z_B_neg);
            if (dataset->count_pos1 > 0)
                calculate_barycenter(features, dataset->count_pos1,
                                     dataset->class_pos1, res->z_B_pos);
        }
        else
        {
            if (dataset->count_neg1 > 0)
                compute_barycenter(features, dataset->count_neg1,
                                   dataset->class_neg1, res->z_B_neg);
            if (dataset->count_pos1 > 0)
                compute_barycenter(features, dataset->count_pos1,
                                   dataset->class_pos1, res->z_B_pos);
        }
        double t1 = get_time_us();

        // Stage 2: Barycenter Criteria Filtering
        if (mode)
        {
            neg_count = calculate_barycenter_criteria(
                res->z_B_pos, res->z_B_neg, dataset->class_neg1, res->filtered_neg1,
                features, dataset->count_neg1);
            pos_count = calculate_barycenter_criteria(
                res->z_B_neg, res->z_B_pos, dataset->class_pos1, res->filtered_pos1,
                features, dataset->count_pos1);
        }
        else
        {
            neg_count = calculate_barycenter_criteria_c(
                features, dataset->count_neg1, dataset->class_neg1,
                res->z_B_neg, res->z_B_pos, res->filtered_neg1);
            pos_count = calculate_barycenter_criteria_c(
                features, dataset->count_pos1, dataset->class_pos1,
                res->z_B_pos, res->z_B_neg, res->filtered_pos1);
        }
        double t2 = get_time_us();

        // Stage 3: Hard-Margin SVM Solver
        int total_retained = (int)(neg_count + pos_count);
        svm_result = hardMargin2(
            res->filtered_pos1, res->filtered_neg1,
            pos_count, neg_count,
            w, &b, total_retained);
        double t3 = get_time_us();

        if (i > 0)
        {
            time_barycenter += (t1 - t0);
            time_criteria   += (t2 - t1);
            time_svm        += (t3 - t2);
            time_total      += (t3 - t0);
        }
    }

    res->retained_neg_count = neg_count;
    res->retained_pos_count = pos_count;

    // Print results ONCE after the timed loop finishes
    const char *label = mode ? "ASM" : "C";
    const double runs = (double)BENCHMARK_RUNS;

    printf("\n======== %s HARD-MARGIN PIPELINE RESULTS ========\n", label);
    if (dataset->count_neg1 > 0)
    {
        printf("Barycenter for Class -1:\n");
        printCalculatedBarycenter(res->z_B_neg, features);
    }
    if (dataset->count_pos1 > 0)
    {
        printf("Barycenter for Class 1:\n");
        printCalculatedBarycenter(res->z_B_pos, features);
    }

    printf("\nRetained Class -1 Samples (%zu / %d):\n", neg_count, dataset->count_neg1);
    printVals(res->filtered_neg1, neg_count < 5 ? neg_count : 5, features);
    printf("\nRetained Class 1 Samples (%zu / %d):\n", pos_count, dataset->count_pos1);
    printVals(res->filtered_pos1, pos_count < 5 ? pos_count : 5, features);

    if (svm_result)
    {
        printf("\n======== HARD MARGIN SVM RESULTS (%s) ========\n", label);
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

    printf("\n-------- TIMING SUMMARY (%s, Avg of %d runs) --------\n", label, BENCHMARK_RUNS);
    printf("Stage 1 (Barycenter) : %.2f us (Total: %.2f us)\n", time_barycenter / runs, time_barycenter);
    printf("Stage 2 (Criteria)   : %.2f us (Total: %.2f us)\n", time_criteria / runs, time_criteria);
    printf("Stage 3 (SVM Solver) : %.2f us (Total: %.2f us)\n", time_svm / runs, time_svm);
    printf("Whole Pipeline       : %.2f us (Total: %.2f us)\n", time_total / runs, time_total);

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