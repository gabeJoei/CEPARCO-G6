@echo off
C:\mingw64\bin\gcc.exe main.c lib\barycenter.c lib\convex_hull_lp.c lib\problem2.c lib\problem4.c obj\calculate_barycenter.obj obj\calculate_barycenter_criteria.obj -Iinclude -IC:\msys64\mingw64\include -LC:\msys64\mingw64\lib -lglpk -lm -o main.exe
if %errorlevel% neq 0 (
    echo.
    echo BUILD FAILED!
    pause
    exit /b 1
)
set "PATH=C:\mingw64\bin;C:\msys64\mingw64\bin;%PATH%"
main.exe

pause