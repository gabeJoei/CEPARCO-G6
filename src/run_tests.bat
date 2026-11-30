@echo off
C:\mingw64\bin\gcc.exe tests\test_runner.c tests\test_problem7.c tests\test_convex_hull.c lib\problem7.c lib\convex_hull_lp.c -Iinclude -Itests -IC:\msys64\mingw64\include -LC:\msys64\mingw64\lib -lglpk -lm -o unit_tests.exe
if %errorlevel% neq 0 (
    echo.
    echo TEST BUILD FAILED!
    pause
    exit /b 1
)
set "PATH=C:\mingw64\bin;C:\msys64\mingw64\bin;%PATH%"
unit_tests.exe
set TEST_EXIT_CODE=%errorlevel%
pause
exit /b %TEST_EXIT_CODE%
