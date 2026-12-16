@echo off
cd /d "%~dp0"
where ffmpeg >nul || (echo Install FFmpeg first & goto fail)
py -3.11 -m venv .venv || goto fail
call .venv\Scripts\activate.bat || goto fail
python -m pip install -U pip || goto fail
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128 || goto fail
python -m pip install scipy "audio-separator[gpu] @ https://github.com/nomadkaraoke/python-audio-separator/archive/refs/heads/main.zip" || goto fail
python -c "import torch; from audio_separator.separator import Separator; assert hasattr(Separator,'separate_numpy'); print('CUDA:', torch.cuda.is_available())" || goto fail
if not exist input mkdir input
if not exist models mkdir models
echo Ready. Put music in input and open run.cmd
pause
exit /b 0
:fail
echo Setup failed
pause
exit /b 1
