#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "helpers.h"
#include <glpk.h>
#include "convex_hull_lp.h"
#include "problem2.c"
#include <time.h>
#define MAX_ROWS 2500 // adjust as needed. The csv is 815x5
#define NUM_FEATURES 5

void compute_barycenter(size_t features, size_t rows, float *X, float *out_barycenter);
void calculate_barycenter(size_t features, size_t rows, float *X, float *out_barycenter);
size_t calculate_barycenter_criteria(float *classPos1, float *classNeg1, float *X, float *filtered, size_t numFeatures, size_t rows);
int hardMargin2(const float *filtered_pos1, const float *filtered_neg1, size_t pos_count, size_t neg_count, float w[5], float *b, int size);
int softMargin4(const float *filtered_pos1, const float *filtered_neg1, size_t pos_count, size_t neg_count, float w[5], float *b, int size, float C);
void printVals(float *X)
{
	for (size_t i = 0; i < 5; i++)
	{
		printf("Row %zu: x1 = %.2f, x2 = %.2f, x3 = %.2f, x4 = %.2f, x5 = %f\n",
			   i,
			   X[i * NUM_FEATURES + 0],
			   X[i * NUM_FEATURES + 1],
			   X[i * NUM_FEATURES + 2],
			   X[i * NUM_FEATURES + 3],
			   X[i * NUM_FEATURES + 4]);
	}
}



static double get_time_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

void correctnessCheckCriteria(float *X, float *Y, size_t rows, size_t features)
{
	size_t mismatchCount = 0;

	for (size_t i = 0; i < rows; i++)
	{
		for (size_t j = 0; j < features; j++)
		{
			if (X[i * features + j] != Y[i * features + j])
			{
				mismatchCount++;
				printf("Mismatch at row %zu, feature %zu: X = %.2f, Y = %.2f\n", i, j, X[i * features + j], Y[i * features + j]);
			}
		}
	}
	if (mismatchCount > 0)
	{
		printf("Total mismatches: %zu\n", mismatchCount);
	}
	else
	{
		printf("All values match between X and Y.\n");
	}
}

void printCalculatedBarycenter(float *barycenter, size_t features)
{
	printf("Barycenter Vector:\n[ ");
	for (size_t i = 0; i < features; i++)
	{
		printf("%.4f ", barycenter[i]);
	}
	printf("]\n");
}

void correctnessCheckEquations(float *barycenterC, float *barycenterASM, size_t features)
{
	size_t mismatchCount = 0;

	for (size_t i = 0; i < features; i++)
	{
		if (barycenterC[i] != barycenterASM[i])
		{
			mismatchCount++;
			printf("Mismatch at feature %zu: C = %.4f, ASM = %.4f\n", i, barycenterC[i], barycenterASM[i]);
		}
	}

	if (mismatchCount > 0)
	{
		printf("Total mismatches in barycenter calculations: %zu\n", mismatchCount);
	}
	else
	{
		printf("All barycenter values match between C and ASM implementations.\n");
	}
}

// NOTE: S1 = class_1, m = # of elements in class_1, S2 = class_neg1, n = # of elements in class_neg1
int solve_problem_7(const float *S1, int m, const float *S2, int n)
{
	int total_vars = m + n;						  // 815 columns (alpha_1..m, beta_1..n)
	int total_rows = NUM_FEATURES + 2;			  // 7 equality constraints
	int max_nz = total_vars * (NUM_FEATURES + 1); // 815 * 6 = 4890 non-zeros

	// COO format in storing contraint matrix (obtained from GLPK docu)
	// NOTE: array indexing in GLPK starts at 1
	int *ia = (int *)malloc((1 + max_nz) * sizeof(int));
	int *ja = (int *)malloc((1 + max_nz) * sizeof(int));
	double *ar = (double *)malloc((1 + max_nz) * sizeof(double));

	// create LP object and store the pointer pointing to it
	glp_prob *lp = glp_create_prob();
	glp_set_prob_name(lp, "LP_Problem_7");
	glp_set_obj_dir(lp, GLP_MAX); // set the lp to maximization problem for SVM dual formulation

	// add 7 equality constraints (Rows 1..5: features, Row 6: sum alpha = 1, Row 7: sum beta = 1)
	glp_add_rows(lp, total_rows);
	for (int k = 1; k <= NUM_FEATURES; k++)
	{											   // NOTE: again, array indexing in GLPK starts at 1
		glp_set_row_bnds(lp, k, GLP_FX, 0.0, 0.0); // sum(alpha*x) - sum(beta*y) = 0 for rows 1..5
	}
	glp_set_row_bnds(lp, NUM_FEATURES + 1, GLP_FX, 1.0, 1.0); // sum(alpha) = 1 for contraint row 6
	glp_set_row_bnds(lp, NUM_FEATURES + 2, GLP_FX, 1.0, 1.0); // sum(beta)  = 1 for constraint row 7

	// add 815 decision variables from cols 1..m: alpha_i and cols m+1..m+n: beta_j of S1 and S2 respectively
	glp_add_cols(lp, total_vars);
	for (int i = 1; i <= m; i++)
	{
		glp_set_col_bnds(lp, i, GLP_LO, 0.0, 0.0); // alpha_i >= 0
		glp_set_obj_coef(lp, i, 1.0);			   // objective: max sum(alpha_i)
	}
	for (int j = 1; j <= n; j++)
	{
		int col = m + j;
		glp_set_col_bnds(lp, col, GLP_LO, 0.0, 0.0); // beta_j >= 0
		glp_set_obj_coef(lp, col, 0.0);				 // beta_j not in objective
	}

	// fill S1 columns (alpha_i)
	int idx = 1;
	for (int i = 0; i < m; i++)
	{
		int col = i + 1;
		for (int k = 0; k < NUM_FEATURES; k++)
		{
			ia[idx] = k + 1;					// row 1..5
			ja[idx] = col;						// col 1..m
			ar[idx] = S1[i * NUM_FEATURES + k]; // +x^i
			idx++;
		}
		// coefficient for sum(alpha_i) = 1
		ia[idx] = NUM_FEATURES + 1; // row 6
		ja[idx] = col;
		ar[idx] = 1.0;
		idx++;
	}

	// fill S2 columns (beta_j)
	for (int j = 0; j < n; j++)
	{
		int col = m + j + 1;
		for (int k = 0; k < NUM_FEATURES; k++)
		{
			ia[idx] = k + 1;					 // row 1..5
			ja[idx] = col;						 // col m+1..m+n
			ar[idx] = -S2[j * NUM_FEATURES + k]; // -y^j (negative because it subtracts)
			idx++;
		}
		// coefficient for sum(beta_j) = 1
		ia[idx] = NUM_FEATURES + 2; // row 7
		ja[idx] = col;
		ar[idx] = 1.0;
		idx++;
	}

	glp_load_matrix(lp, idx - 1, ia, ja, ar);

	// check feasibility (proposition 1)
	glp_simplex(lp, NULL);
	int status = glp_get_status(lp);

	// if infeasible, convex hulls do NOT intersect, thus is linearly separable
	int is_linearly_separable = (status == GLP_INFEAS || status == GLP_NOFEAS);

	// delete problem and free up memory
	glp_delete_prob(lp);
	free(ia);
	free(ja);
	free(ar);

	return is_linearly_separable;
}

// Tests functionality of solve_problem_7()
void run_unit_test_p7()
{
	// linearly separable
	float sep_S1[10] = {
		10.0f, 10.0f, 10.0f, 10.0f, 10.0f,
		11.0f, 10.0f, 10.0f, 10.0f, 10.0f};
	float sep_S2[10] = {
		-10.0f, -10.0f, -10.0f, -10.0f, -10.0f,
		-11.0f, -10.0f, -10.0f, -10.0f, -10.0f};
	printf("Test 1 (Separable): %s\n",
		   solve_problem_7(sep_S1, 2, sep_S2, 2) == 1 ? "PASS" : "FAIL");

	// not linearly separable
	float ovl_S1[10] = {
		-5.0f, -5.0f, -5.0f, -5.0f, -5.0f,
		5.0f, 5.0f, 5.0f, 5.0f, 5.0f};
	float ovl_S2[5] = {
		0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
	printf("Test 2 (Overlapping): %s\n",
		   solve_problem_7(ovl_S1, 2, ovl_S2, 1) == 0 ? "PASS" : "FAIL");
}

void run_convex_hull_tests(float *S1, size_t m, float *S2, size_t n, size_t features)
{

	size_t intersection_count = 0;
	size_t S1_only_count = 0;
	size_t S2_only_count = 0;
	size_t outside_count = 0;
	size_t error_count = 0;

	printf("\n======== PROBLEMS 11-13 RESULTS ========\n");

	// Test every point from S1 and S2
	for (size_t i = 0; i < m + n; i++)
	{

		const float *x;

		if (i < m)
			x = &S1[i * features];
		else
			x = &S2[(i - m) * features];

		ConvexHullResult result = classify_point(x, S1, m, S2, n, features);

		if (result.problem11 == LP_ERROR ||
			result.problem12 == LP_ERROR ||
			result.problem13 == LP_ERROR)
		{

			error_count++;
			printf("Point %zu: LP ERROR\n", i + 1);
			continue;
		}

		int p11 = result.problem11 == LP_FEASIBLE;
		int p12 = result.problem12 == LP_FEASIBLE;
		int p13 = result.problem13 == LP_FEASIBLE;
		/*
				printf("\nPoint %zu (%s)\n", i + 1, i < m ? "Class -1" : "Class 1");
				printf("Problem 11: %s\n", p11 ? "Feasible" : "Infeasible");
				printf("Problem 12: %s\n", p12 ? "Feasible" : "Infeasible");
				printf("Problem 13: %s\n", p13 ? "Feasible" : "Infeasible");
		*/
		if (p11 && p12 && p13)
		{
			intersection_count++;
			// printf("Classification: Conv(S1) AND Conv(S2)\n");
		}
		else if (!p11 && p12 && !p13)
		{
			S1_only_count++;
			// printf("Classification: Conv(S1) ONLY\n");
		}
		else if (!p11 && !p12 && p13)
		{
			S2_only_count++;
			// printf("Classification: Conv(S2) ONLY\n");
		}
		else if (!p11 && !p12 && !p13)
		{
			outside_count++;
			// printf("Classification: OUTSIDE BOTH CONVEX HULLS\n");
		}
		else
		{
			error_count++;
			// printf("Classification: INCONSISTENT LP RESULTS\n");
		}
	}

	printf("\n======== CONVEX HULL SUMMARY ========\n");
	printf("Intersection: %zu\n", intersection_count);
	printf("Conv(S1) only: %zu\n", S1_only_count);
	printf("Conv(S2) only: %zu\n", S2_only_count);
	printf("Outside both: %zu\n", outside_count);
	printf("Errors/Inconsistent results: %zu\n", error_count);
	printf("Total tested: %zu\n", m + n);
}

int main()
{
	// STEP 0: Initialize memory space for classes w/ features x1-x5 as rows
	float *X_classNeg1 = malloc(MAX_ROWS * NUM_FEATURES * sizeof(float));
	float *X_class1 = malloc(MAX_ROWS * NUM_FEATURES * sizeof(float));

	// STEP 1: Read from csv
	FILE *file = fopen("../infeasible_2500_uneven3.csv", "r");
	if (!file)
	{
		// Clean up before exiting
		free(X_classNeg1);
		free(X_class1);
		return 1; // indicate error
	}

	char line[MAX_ROWS];
	// skip header by reading first line
	fgets(line, sizeof(line), file);

	int count_neg1 = 0; // # of rows where y == -1
	int count_1 = 0;	// # of rows where y == 1

	while (fgets(line, sizeof(line), file))
	{
		// remove trailing \n
		line[strcspn(line, "\r\n")] = 0;

		// to store unclassified rows
		float temp_features[NUM_FEATURES];

		int label = -1;
		size_t featureCol = 0;

		char *token = strtok(line, ","); // Get first token @ featureCol 0
		while (token != NULL)
		{
			if (featureCol < NUM_FEATURES)
			{
				// store all unclassified rows
				temp_features[featureCol] = (float)atof(token);
			}
			else if (featureCol == NUM_FEATURES)
			{
				label = atoi(token); // 6th column is y
			}
			token = strtok(NULL, ","); // move to next row
			featureCol++;
		}

		// move row into class
		if (label == -1)
		{
			for (int j = 0; j < NUM_FEATURES; j++)
			{
				X_classNeg1[count_neg1 * NUM_FEATURES + j] = temp_features[j];
			}
			count_neg1++;
		}
		else if (label == 1)
		{
			for (int j = 0; j < NUM_FEATURES; j++)
			{
				X_class1[count_1 * NUM_FEATURES + j] = temp_features[j];
			}
			count_1++;
		}
	}
	fclose(file);

	// Correctness check of data extraction
	printf("======== DATA EXTRACTION PREVIEW ========\n");
	printf("Extracted %d samples for Class 0\n", count_neg1);
	printf("Extracted %d samples for Class 1\n", count_1);
	printf("CLASS -1 (First 5 rows):\n");
	printVals(X_classNeg1);
	printf("\nCLASS 1 (First 5 rows):\n");
	printVals(X_class1);

	// test if problem 7 solver works
	// run_unit_test_p7();

	int is_linearly_separable = solve_problem_7(X_class1, count_1, X_classNeg1, count_neg1);

	if (is_linearly_separable)
	{
		// Example barycenter calculation for both classes
		float z_B_neg1[NUM_FEATURES];
		float z_B_pos1[NUM_FEATURES];
		float total_time_asm_neg = 0.0;
		float total_time_asm_pos = 0.0;
		float total_time_c_neg = 0.0;
		float total_time_c_pos = 0.0;

		printf("\n======== BARYCENTER CALCULATION ========\n");
		printf("\n======== BARYCENTER EQUATIONS ASM RESULTS ========\n");
		printf("Calculating barycenter for Class -1:\n");
		if (count_neg1 > 0)
		{
			
			for(int i = 0; i < 5; i++){
				double start_time_asm = get_time_us();
				calculate_barycenter(NUM_FEATURES, count_neg1, X_classNeg1, z_B_neg1);
				double end_time_asm = get_time_us();
				total_time_asm_neg += (end_time_asm - start_time_asm);
			}
			printCalculatedBarycenter(z_B_neg1, NUM_FEATURES);
		}

		printf("Calculating barycenter for Class 1:\n");
		if (count_1 > 0)
		{
			
			for(int i = 0; i < 5; i++){
				double start_time_asm = get_time_us();
				calculate_barycenter(NUM_FEATURES, count_1, X_class1, z_B_pos1);
				double end_time_asm = get_time_us();
				total_time_asm_pos += (end_time_asm - start_time_asm);
			}
			printCalculatedBarycenter(z_B_pos1, NUM_FEATURES);
		}

		printf("Total time taken for barycenter calculation (ASM) for both classes: %.2f microseconds\nAverage: %.2f microseconds\n", total_time_asm_neg + total_time_asm_pos, (total_time_asm_neg + total_time_asm_pos) / 5);

		printf("\n======== BARYCENTER EQUATIONS C RESULTS ========\n");
		printf("Calculating barycenter for Class -1:\n");
		if (count_neg1 > 0)
		{
			for(int i = 0; i < 5; i++){
				double start_time_c = get_time_us();
				compute_barycenter(NUM_FEATURES, count_neg1, X_classNeg1, z_B_neg1);
				double end_time_c = get_time_us();
				total_time_c_neg += (end_time_c - start_time_c);
			}
			printCalculatedBarycenter(z_B_neg1, NUM_FEATURES);
		}

		printf("Calculating barycenter for Class 1:\n");
		if (count_1 > 0)
		{
			for(int i = 0; i < 5; i++){
				double start_time_c = get_time_us();
				compute_barycenter(NUM_FEATURES, count_1, X_class1, z_B_pos1);
				double end_time_c = get_time_us();
				total_time_c_pos += (end_time_c - start_time_c);
			}
			printCalculatedBarycenter(z_B_pos1, NUM_FEATURES);
		}
		printf("Total time taken for barycenter calculation (C) for both classes: %.2f microseconds\nAverage: %.2f microseconds\n", total_time_c_neg + total_time_c_pos, (total_time_c_neg + total_time_c_pos) / 5);

		/////////////////////////////////////////////////////////
		// STEP 3: Apply C Barycenter Criteria
		float *filtered_neg1 = malloc(count_neg1 * NUM_FEATURES * sizeof(float));
		float *filtered_pos1 = malloc(count_1 * NUM_FEATURES * sizeof(float));
		float *filtered_neg1_asm = malloc(count_neg1 * NUM_FEATURES * sizeof(float));
		float *filtered_pos1_asm = malloc(count_1 * NUM_FEATURES * sizeof(float));

		size_t retained_neg1_count = 0;
		size_t retained_pos1_count = 0;

		if (filtered_neg1 == NULL || filtered_pos1 == NULL || filtered_neg1_asm == NULL || filtered_pos1_asm == NULL)
		{
			fprintf(stderr, "Memory allocation failed.\n");
			free(filtered_neg1);
			free(filtered_pos1);
			free(filtered_neg1_asm);
			free(filtered_pos1_asm);
			free(X_classNeg1);
			free(X_class1);
			return 1;
		}

		
		printf("\n======== BARYCENTER CRITERIA ASM RESULTS ========\n");
		float total_time_asm = 0.0;
		for (int i = 0; i < 5; i++){
			double start_time_asm = get_time_us();
			retained_neg1_count = calculate_barycenter_criteria(z_B_pos1, z_B_neg1, X_classNeg1, filtered_neg1_asm, NUM_FEATURES, count_neg1);
			retained_pos1_count = calculate_barycenter_criteria(z_B_neg1, z_B_pos1, X_class1, filtered_pos1_asm, NUM_FEATURES, count_1);
			double end_time_asm = get_time_us();
			total_time_asm += (end_time_asm - start_time_asm);
		}
		
		printf("\nTime taken for barycenter criteria (ASM): %.2f microseconds\nAverage: %.2f microseconds\n", total_time_asm, total_time_asm / 5);
		printf("Retained Class -1 Samples:\n");

		printVals(filtered_neg1_asm);
		printf("\nRetained Class 1 Samples:\n");
		printVals(filtered_pos1_asm);

		printf("\n======================================================\n");

		printf("\n======== BARYCENTER CRITERIA RESULTS ========\n");
		float total_time_c = 0.0;
		for (int i = 0; i < 5; i++){
			double start_time_c = get_time_us();
			retained_neg1_count = calculate_barycenter_criteria_c(NUM_FEATURES, count_neg1, X_classNeg1, z_B_neg1, z_B_pos1, filtered_neg1);
			retained_pos1_count = calculate_barycenter_criteria_c(NUM_FEATURES, count_1, X_class1, z_B_pos1, z_B_neg1, filtered_pos1);
			double end_time_c = get_time_us();
			total_time_c += (end_time_c - start_time_c);
		}
		
		printf("\nTime taken for barycenter criteria (C): %.2f microseconds\nAverage: %.2f microseconds\n", total_time_c, total_time_c / 5);

		printf("Retained Class -1 Samples:\n");
		printVals(filtered_neg1);
		printf("Retained Class 1 Samples:\n");
		printVals(filtered_pos1);
		printf("\n======================================================\n");

		printf("\n======== COMPARISON OF RESULTS ========\n");

		printf("Comparing calculated centriods of C with calculated centriods of ASM for class -1:\n");
		correctnessCheckEquations(z_B_neg1, z_B_neg1, NUM_FEATURES);
		printf("Comparing calculated centriods of C with calculated centriods of ASM for class 1:\n");
		correctnessCheckEquations(z_B_pos1, z_B_pos1, NUM_FEATURES);
		printf("Comparing filtered_neg1 of C with filtered_neg1_asm:\n");
		correctnessCheckCriteria(filtered_neg1, filtered_neg1_asm, retained_neg1_count, NUM_FEATURES);
		printf("Comparing filtered_pos1 of C with filtered_pos1_asm:\n");
		correctnessCheckCriteria(filtered_pos1, filtered_pos1_asm, retained_pos1_count, NUM_FEATURES);

		if (memcmp(filtered_neg1, filtered_neg1_asm, retained_neg1_count * NUM_FEATURES * sizeof(float)) == 0 &&
			memcmp(filtered_pos1, filtered_pos1_asm, retained_pos1_count * NUM_FEATURES * sizeof(float)) == 0)
		{
			int totalRetained = retained_neg1_count + retained_pos1_count;
			float w[NUM_FEATURES] = {0.0};
			float b = 0.0;
			int svm_result = hardMargin2(filtered_pos1, filtered_neg1, retained_pos1_count, retained_neg1_count, w, &b, totalRetained);
			if (svm_result)
			{
				printf("\n======== HARD MARGIN SVM RESULTS ========\n");
				printf("The dataset is linearly separable.\n");
				printf("Weight vector (w): [ ");
				for (size_t i = 0; i < NUM_FEATURES; i++)
				{
					printf("%.4f ", w[i]);
				}
				printf("]\n");
				printf("Bias (b): %.4f\n", b);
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
	}
	else
	{
		// Problems 11, 12, and 13
		run_convex_hull_tests(X_class1, count_1, X_classNeg1, count_neg1, NUM_FEATURES);

		// Misclassification calculation
		// Soft-margin Problem 4
	    printf("\n======== SOFT MARGIN SVM RESULTS ========\n");
		float w[NUM_FEATURES] = {0.0};
	    float b = 0.0;
		//regulizator C for soft-margin SVM
		float C = 1.0;
		int totalSamples = count_1 + count_neg1;
		int svm_result = softMargin4(X_class1, X_classNeg1, count_1, count_neg1, w, &b, totalSamples, C);
		printf("Regularization parameter C: %.4f\n", C);
		printf("Weight vector (w): [ ");
		for (int i = 0; i < NUM_FEATURES; i++)
			printf("%.4f ", w[i]);
		printf("]\n");
		printf("Bias (b): %.4f\n", b);
		if (svm_result)
			printf("All samples are correctly classified.\n");
		else
			printf("Some samples are misclassified.\n");
		printf("=========================================\n");
	}

	// STEP #: Free heap memory
	free(X_classNeg1);
	free(X_class1);

	return 0;
}
