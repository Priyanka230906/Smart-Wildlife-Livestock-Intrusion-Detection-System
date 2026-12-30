@echo off
title Smart Farm - Share online
cd /d "%~dp0"
echo.
echo ===============================================
echo   SMART FARM - ONLINE LINK (for evaluation)
echo ===============================================
echo.
echo  Before this: the farm window (start_farm.bat) must be running
echo  and you must see the website at http://127.0.0.1:5000
echo.
if not exist cloudflared.exe (
  echo  cloudflared.exe is NOT in this folder.
  echo  Download "cloudflared-windows-amd64.exe" from:
  echo  https://github.com/cloudflare/cloudflared/releases/latest
  echo  Put it in this folder and rename it to cloudflared.exe
  echo.
  pause
  exit /b
)
echo  Starting the online link... wait 10 seconds.
echo  Look for a line like:  https://something-words.trycloudflare.com
echo  That is your link. Keep THIS window open. Closing it stops the link.
echo.
cloudflared.exe tunnel --url http://127.0.0.1:5000
pause