@echo off
rem Build drumform.cpp for one backend into its own folder.
rem Usage: build.cmd [cpu^|cuda^|vulkan^|plugin] [extra cmake options]   (default: cpu)
rem   cpu -> build\   cuda -> build-cuda\   vulkan -> build-vulkan\
rem   plugin -> build-plugin\   the standalone app and VST3, with Vulkan
setlocal EnableDelayedExpansion
set "BACKEND=%~1"
set "SOURCE=."
if "%BACKEND%"=="" set "BACKEND=cpu"
where cmake >nul 2>nul
if errorlevel 1 (
    set "VSCMAKE=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
    if exist "!VSCMAKE!\cmake.exe" set "PATH=!VSCMAKE!;%PATH%"
)
if /i "%BACKEND%"=="cpu" (
    set "DIR=build" & set "FLAGS="
) else if /i "%BACKEND%"=="cuda" (
    set "DIR=build-cuda" & set "FLAGS=-DDRUMFORM_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native"
) else if /i "%BACKEND%"=="vulkan" (
    set "DIR=build-vulkan" & set "FLAGS=-DDRUMFORM_VULKAN=ON"
) else if /i "%BACKEND%"=="plugin" (
    set "DIR=build-plugin" & set "SOURCE=plugin" & set "FLAGS="
) else (
    echo unknown backend: %BACKEND%  ^(cpu^|cuda^|vulkan^|plugin^)& exit /b 1
)
cd /d "%~dp0"
cmake -S %SOURCE% -B %DIR% -G "Visual Studio 17 2022" -A x64 %FLAGS% %2 %3 %4 %5
if errorlevel 1 exit /b 1
cmake --build %DIR% --config Release --parallel
if errorlevel 1 exit /b 1
if "%SOURCE%"=="plugin" (echo Built %DIR%\) else echo Built %DIR%\bin\Release\
