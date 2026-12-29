@echo off
title Ad maker
cd /d "%~dp0"
if exist C:\Python314\python.exe (C:\Python314\python.exe server.py) else (python server.py)
pause
