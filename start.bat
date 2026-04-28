@echo off
title Productivity MCP - Launcher
color 0A

echo ============================================
echo   Productivity MCP - Starting servers...
echo ============================================
echo.

REM Check if Node.js is installed
where node >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Node.js is NOT installed.
    echo.
    echo Please install it from: https://nodejs.org
    echo Download the LTS version, run the installer, then run this script again.
    echo.
    pause
    exit /b 1
)

echo [OK] Node.js found: 
node --version

REM Check if npm packages are installed
if not exist "frontend\node_modules" (
    echo.
    echo [INFO] Installing frontend packages (first time only, takes ~1 minute)...
    cd frontend
    npm install
    cd ..
    echo [OK] Frontend packages installed.
)

echo.
echo [INFO] Starting FastAPI backend on http://localhost:8000 ...
start "FastAPI Backend" cmd /k "uvicorn api.main:app --reload --port 8000"

REM Wait a moment for backend to start
timeout /t 3 /nobreak >nul

echo [INFO] Starting React frontend on http://localhost:5173 ...
start "React Frontend" cmd /k "cd frontend && npm run dev"

REM Wait for Vite to start
timeout /t 5 /nobreak >nul

echo.
echo ============================================
echo   Both servers are starting!
echo   Opening browser...
echo ============================================
echo.
echo   Backend:  http://localhost:8000
echo   Frontend: http://localhost:5173
echo.
echo   Close the two black windows to stop the servers.
echo ============================================

REM Open browser
start "" "http://localhost:5173"

pause
