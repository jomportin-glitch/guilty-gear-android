@echo off
rem Android build of Guilty Gear -Strive- (libggst.so + libggstimport.so + private\ggst\apk_nce\ggst.apk).
rem Usage: build_android.cmd [-Nce] [-Install] [-Release]
setlocal
cd /d "%~dp0..\..\.."
if exist "%CD%\private\venv\Scripts" set "PATH=%CD%\private\venv\Scripts;%PATH%"
if exist "%CD%\private\third_party\Vulkan-Headers-1.4.357" set "VULKAN_SDK=%CD%\private\third_party\Vulkan-Headers-1.4.357"
powershell -NoProfile -ExecutionPolicy Bypass -File android\build_apk.ps1 -Game ggst %*
