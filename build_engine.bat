@echo off
chcp 65001 > nul
setlocal
cd /d "E:\ai_3.72_dev_CUDA\RYZEN-v2-AI-Aimbot-"

set TRT_ROOT=E:\ai_3.72_dev_CUDA\RYZEN-v2-AI-Aimbot-\TensorRT-10.8.0.43.Windows.win10.cuda-12.8\TensorRT-10.8.0.43
set PATH=%TRT_ROOT%\bin;%TRT_ROOT%\lib;%PATH%

set TRTEXE=%TRT_ROOT%\bin\trtexec.exe
if not exist "%TRTEXE%" (
  echo [ERROR] trtexec.exe not found: %TRTEXE%
  pause
  exit /b 1
)

if not exist "best.onnx" (
  echo [ERROR] best.onnx not found.
  pause
  exit /b 1
)

if not exist "logs" mkdir logs
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set TS=%%i
set LOGFILE=logs\trtexec_%TS%.log

echo [INFO] Building TensorRT engine... (this may take several minutes)
"%TRTEXE%" --onnx=best.onnx --saveEngine=best.engine --fp16 --minShapes=images:1x3x640x640 --optShapes=images:1x3x640x640 --maxShapes=images:1x3x640x640 > "%LOGFILE%" 2>&1

echo [INFO] trtexec log: %LOGFILE%
if exist "best.engine" (
  echo [INFO] best.engine created successfully.
) else (
  echo [WARN] best.engine was not created. Check the log.
)
pause
