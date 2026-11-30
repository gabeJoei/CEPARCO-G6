@echo off
C:\mingw64\bin\gcc.exe main.c lib\dataset_loader.c lib\svm_workflow2.c lib\barycenter.c lib\convex_hull_lp.c lib\convex_hull_report.c lib\problem7.c lib\problem_helpers.c lib\problem2.c lib\problem4.c lib\display_helpers.c lib\timing_helpers.c lib\comparison_helpers.c obj\calculate_barycenter.obj obj\calculate_barycenter_criteria.obj -Iinclude -IC:\msys64\mingw64\include -LC:\msys64\mingw64\lib -lglpk -lm -o main.exe
if %errorlevel% neq 0 (
    echo.
    echo BUILD FAILED!
    pause
    exit /b 1
)
set "PATH=C:\mingw64\bin;C:\msys64\mingw64\bin;%PATH%"
main.exe

pause
