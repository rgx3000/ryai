@echo off
:: 管理者権限チェック＆自動昇格
net session >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [INFO] Requesting administrator privileges...
    powershell -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

chcp 65001 > nul
setlocal
cd /d "E:\ai_3.72_dev_CUDA\RYZEN-v2-AI-Aimbot-"

set TRT_ROOT=E:\ai_3.72_dev_CUDA\RYZEN-v2-AI-Aimbot-\TensorRT-10.8.0.43.Windows.win10.cuda-12.8\TensorRT-10.8.0.43
set PATH=%TRT_ROOT%\bin;%TRT_ROOT%\lib;%PATH%

if not exist ".venv\Scripts\activate.bat" (
  echo [INFO] Creating virtual environment - Python 3.12...
  py -3.12 -m venv .venv
)

call .venv\Scripts\activate.bat

if not exist ".venv\.deps_installed" (
  echo [INFO] Ensuring dependencies...
  python -m pip install --upgrade pip
  python -m pip install opencv-python mss numpy pywin32 ultralytics onnxruntime-gpu
  if %ERRORLEVEL% EQU 0 (
    type nul > .venv\.deps_installed
  )
) else (
  echo [INFO] Dependencies already installed.
)

python -c "import tensorrt" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
  echo [INFO] Installing TensorRT Python wheel...
  python -m pip install "%TRT_ROOT%\python\tensorrt-10.8.0.43-cp312-none-win_amd64.whl"
)

echo [INFO] CUDA status before:
python -c "import torch;print('torch',torch.__version__);print('cuda_available',torch.cuda.is_available());print('cuda_version',torch.version.cuda)"

set CUDA_OK=
for /f %%i in ('python -c "import torch;print(torch.cuda.is_available())" 2^>^&1') do set CUDA_OK=%%i
if /I "%CUDA_OK%" NEQ "True" (
  echo [INFO] Installing CUDA-enabled PyTorch - cu128...
  python -m pip uninstall -y torch torchvision torchaudio
  python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
)

echo [INFO] CUDA status after:
python -c "import torch;print('torch',torch.__version__);print('cuda_available',torch.cuda.is_available());print('cuda_version',torch.version.cuda)"

if not exist "best.onnx" (
  echo [ERROR] best.onnx not found. Please place ONNX and retry.
  pause
  exit /b 1
)

if exist "best.pt" (
  echo [WARN] best.pt exists. ONNX only is recommended.
)

if not exist "best.engine" (
  echo [INFO] best.engine not found. Building engine now...
  call build_engine.bat
  if not exist "best.engine" (
    echo [ERROR] best.engine was not created. Aborting.
    pause
    exit /b 1
  )
) else (
  echo [INFO] best.engine already exists. Using it.
)

if not exist "logs" mkdir logs
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set TS=%%i
set LOGFILE=logs\run_%TS%.log

echo [INFO] Starting Ryzen_Aim.py
echo [INFO] Log: %LOGFILE%
python Ryzen_Aim.py >> "%LOGFILE%" 2>&1

echo.
echo [INFO] Exit code: %ERRORLEVEL%
pause
