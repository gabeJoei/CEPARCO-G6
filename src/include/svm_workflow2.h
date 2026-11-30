#ifndef SVM_WORKFLOW2_H
#define SVM_WORKFLOW2_H

#include <stddef.h>
#include "dataset_loader.h"

#define NUM_FEATURES 5

typedef struct
{
    float z_B_neg[NUM_FEATURES];
    float z_B_pos[NUM_FEATURES];
    float *filtered_neg1;
    float *filtered_pos1;
    size_t retained_neg_count;
    size_t retained_pos_count;
    double criteria_ave;
    double barycenter_ave;
    double hard_margin_start_ave;
    double hard_margin_end_ave;
    double p7_ave;
} PipelineResult;

int run_hard_margin_path(const Dataset *dataset, int mode, PipelineResult *res);
void run_soft_margin_path(const Dataset *dataset);

#endif