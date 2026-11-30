@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

:: Chuyen ve dung thu muc chua file build.bat (quan trong khi bam dup)
cd /d "%~dp0"

set "TEX_FILE=%~1"
if "%TEX_FILE%"=="" set "TEX_FILE=main.tex"

for %%F in ("%TEX_FILE%") do (
    set "BASENAME=%%~nF"
)

set "START_TIME=%TIME%"

echo ============================================================
echo   LATEX BUILDER - TIEN TRINH BIEN DICH REPORT
echo   File nguon : %TEX_FILE%
echo   Thu muc    : %CD%
echo   Bat dau    : %START_TIME%
echo ============================================================
echo.

:: [1/4] Kiem tra MiKTeX / pdflatex
echo [1/4] Dang kiem tra MiKTeX / pdflatex...
set "PDFLATEX_EXE="

where pdflatex >nul 2>&1
if %errorlevel% equ 0 (
    set "PDFLATEX_EXE=pdflatex"
) else (
    if exist "%LocalAppData%\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe" (
        set "PDFLATEX_EXE=%LocalAppData%\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe"
    ) else if exist "%ProgramFiles%\MiKTeX\miktex\bin\x64\pdflatex.exe" (
        set "PDFLATEX_EXE=%ProgramFiles%\MiKTeX\miktex\bin\x64\pdflatex.exe"
    )
)

if "%PDFLATEX_EXE%"=="" (
    echo [LOI] Khong tim thay MiKTeX hoac pdflatex tren may.
    echo       Hay cai MiKTeX hoac them thu muc miktex\bin\x64 vao PATH.
    goto :fail
)

echo       OK - Dang dung: %PDFLATEX_EXE%
"%PDFLATEX_EXE%" --version | findstr /n "^" | findstr "^1: ^2:"
echo.

:: [2/4] Kiem tra file .tex
echo [2/4] Dang kiem tra file nguon "%TEX_FILE%"...
if not exist "%TEX_FILE%" (
    echo [LOI] Khong tim thay file "%TEX_FILE%".
    goto :fail
)
echo       OK - Da tim thay "%TEX_FILE%".
echo.

:: [3/4] Bien dich PDF (va BibTeX neu co file .bib)
echo [3/4] Dang bien dich "%TEX_FILE%" thanh PDF...
echo       --- Luot 1/2: pdflatex ---
"%PDFLATEX_EXE%" -interaction=nonstopmode -halt-on-error "%TEX_FILE%"
if errorlevel 1 (
    echo [LOI] Bien dich that bai o luot pdflatex lan 1.
    goto :fail
)

set "HAS_BIB=0"
if exist "*.bib" set "HAS_BIB=1"

if "%HAS_BIB%"=="1" (
    echo.
    echo       --- Xu ly tai lieu tham khao: bibtex ---
    where bibtex >nul 2>&1
    if %errorlevel% equ 0 (
        bibtex "%BASENAME%"
    ) else if exist "%LocalAppData%\Programs\MiKTeX\miktex\bin\x64\bibtex.exe" (
        "%LocalAppData%\Programs\MiKTeX\miktex\bin\x64\bibtex.exe" "%BASENAME%"
    )
)

echo.
echo       --- Luot 2/2: pdflatex (cap nhat muc luc / tham chieu) ---
"%PDFLATEX_EXE%" -interaction=nonstopmode -halt-on-error "%TEX_FILE%"
if errorlevel 1 (
    echo [LOI] Bien dich that bai o luot pdflatex lan 2.
    goto :fail
)
echo.

:: [4/4] Xac nhan file PDF dau ra
echo [4/4] Dang kiem tra file PDF dau ra...
if not exist "%BASENAME%.pdf" (
    echo [LOI] Tien trinh ket thuc nhung khong tao duoc "%BASENAME%.pdf".
    goto :fail
)

for %%A in ("%BASENAME%.pdf") do set "PDF_SIZE=%%~zA"
echo ============================================================
echo   THANH CONG!
echo   File PDF   : %CD%\%BASENAME%.pdf
echo   Dung luong : %PDF_SIZE% bytes
echo   Ket thuc   : %TIME%
echo ============================================================
goto :end

:fail
echo.
echo ============================================================
echo   BUILD THAT BAI - Hay kiem tra thong bao loi hoac file .log
echo ============================================================

:end
echo.
pause
endlocal