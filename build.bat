@echo off
setlocal
cd /d "%~dp0"
echo === FragForge build (needs internet this one time) ===
if not exist _build mkdir _build
if not exist bin_cache mkdir bin_cache

echo [1/5] Python...
if not exist _build\uv.exe (
  curl -fL -o _build\uv.zip https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip || goto :fail
  tar -xf _build\uv.zip -C _build || goto :fail
)
if not exist _build\venv\Scripts\python.exe (
  _build\uv.exe venv _build\venv --python 3.12 --managed-python || goto :fail
)
_build\uv.exe pip install --python _build\venv\Scripts\python.exe PySide6-Essentials numpy opencv-python-headless moderngl pillow pyinstaller || goto :fail

echo [2/5] FFmpeg...
if not exist bin_cache\ffmpeg.exe (
  curl -fL -o _build\ffmpeg.zip https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip || goto :fail
  tar -xf _build\ffmpeg.zip -C _build || goto :fail
  copy /y _build\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.exe bin_cache\ >nul || goto :fail
  copy /y _build\ffmpeg-master-latest-win64-gpl\bin\ffprobe.exe bin_cache\ >nul || goto :fail
)

echo [3/5] Frame generation (RIFE)...
if not exist bin_cache\rife-ncnn-vulkan.exe (
  curl -fL -o _build\rife.zip https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip || goto :fail
  tar -xf _build\rife.zip -C _build || goto :fail
  xcopy /e /i /y _build\rife-ncnn-vulkan-20221029-windows\rife-v4.6 bin_cache\rife-v4.6 >nul || goto :fail
  copy /y _build\rife-ncnn-vulkan-20221029-windows\*.dll bin_cache\ >nul
  copy /y _build\rife-ncnn-vulkan-20221029-windows\rife-ncnn-vulkan.exe bin_cache\ >nul || goto :fail
)

echo [4/5] Voice removal (DeepFilterNet)...
if not exist bin_cache\deep-filter.exe (
  curl -fL -o bin_cache\deep-filter.tmp https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-pc-windows-msvc.exe || goto :fail
  ren bin_cache\deep-filter.tmp deep-filter.exe || goto :fail
)

echo [5/5] Packaging...
_build\venv\Scripts\python.exe make_icon.py || goto :fail
rem Built in _build first, then swapped in, so your settings, Edits and Demos in dist\FragForge survive.
_build\venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --windowed --name FragForge --icon icon.ico --add-data "icon.ico;." --collect-all moderngl --collect-all glcontext --workpath _build\work --distpath _build\dist app.py || goto :fail
if exist dist\FragForge\FragForge.exe del dist\FragForge\FragForge.exe
if exist dist\FragForge\FragForge.exe (
  echo FragForge is still open - close it and run this again.
  goto :fail
)
for %%d in (_internal bin assets) do if exist dist\FragForge\%%d rmdir /s /q dist\FragForge\%%d
xcopy /e /i /y _build\dist\FragForge dist\FragForge >nul || goto :fail
xcopy /e /i /y bin_cache dist\FragForge\bin >nul || goto :fail
xcopy /e /i /y assets dist\FragForge\assets >nul || goto :fail

echo.
echo DONE. Your app is dist\FragForge\FragForge.exe  (keep the whole FragForge folder together)
pause
exit /b 0

:fail
echo.
echo BUILD FAILED - screenshot the lines above and send them to Claude.
pause
exit /b 1
