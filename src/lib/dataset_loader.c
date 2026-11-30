#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dataset_loader.h"

#define CSV_LINE_LENGTH 4096

int load_csv(const char *path, size_t max_rows, size_t features, Dataset *dataset)
{
    if (path == NULL || dataset == NULL || max_rows == 0 || features == 0)
        return 0;

    *dataset = (Dataset){0};
    dataset->features = features;
    dataset->class_neg1 = malloc(max_rows * features * sizeof(float));
    dataset->class_pos1 = malloc(max_rows * features * sizeof(float));

    if (dataset->class_neg1 == NULL || dataset->class_pos1 == NULL)
    {
        fprintf(stderr, "Memory allocation failed while loading the CSV.\n");
        free_dataset(dataset);
        return 0;
    }

    FILE *file = fopen(path, "r");
    if (file == NULL)
    {
        fprintf(stderr, "Could not open CSV file: %s\n", path);
        free_dataset(dataset);
        return 0;
    }

    char line[CSV_LINE_LENGTH];
    fgets(line, sizeof(line), file); // Skip the header.

    while (fgets(line, sizeof(line), file) != NULL)
    {
        line[strcspn(line, "\r\n")] = '\0';

        float row[features];
        int label = 0;
        size_t column = 0;
        char *token = strtok(line, ",");

        while (token != NULL)
        {
            if (column < features)
                row[column] = (float)atof(token);
            else if (column == features)
                label = atoi(token);

            token = strtok(NULL, ",");
            column++;
        }

        if (label == -1)
        {
            if ((size_t)dataset->count_neg1 >= max_rows)
                break;

            for (size_t feature = 0; feature < features; feature++)
                dataset->class_neg1[dataset->count_neg1 * features + feature] =
                    row[feature];
            dataset->count_neg1++;
        }
        else if (label == 1)
        {
            if ((size_t)dataset->count_pos1 >= max_rows)
                break;

            for (size_t feature = 0; feature < features; feature++)
                dataset->class_pos1[dataset->count_pos1 * features + feature] =
                    row[feature];
            dataset->count_pos1++;
        }
    }

    fclose(file);
    return 1;
}

void free_dataset(Dataset *dataset)
{
    if (dataset == NULL)
        return;

    free(dataset->class_neg1);
    free(dataset->class_pos1);
    *dataset = (Dataset){0};
}
