@echo off
setlocal

REM Installs CUDA-enabled PyTorch wheels (CUDA 12.1).
py -3 -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu121

REM Quick verification: should print True when CUDA is working.
py -3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

endlocal
