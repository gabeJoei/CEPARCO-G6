#ifndef DATASET_LOADER_H
#define DATASET_LOADER_H

#include <stddef.h>

typedef struct
{
    float *class_neg1;
    float *class_pos1;
    int count_neg1;
    int count_pos1;
    size_t features;
} Dataset;

int load_csv(const char *path, size_t max_rows, size_t features, Dataset *dataset);
void free_dataset(Dataset *dataset);

#endif
