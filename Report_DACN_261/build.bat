@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PATH=%PATH%;%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64;%ProgramFiles%\MiKTeX\miktex\bin\x64"
where xelatex.exe >nul 2>&1 || (
    echo Khong tim thay XeLaTeX. Hay cai MiKTeX hoac them XeLaTeX vao PATH.
    goto failed
)

set "work=build-%RANDOM%-%RANDOM%"
mkdir "%work%" || goto failed
for /L %%i in (1,1,3) do (
    echo Dang bien dich lan %%i/3...
    xelatex.exe -interaction=nonstopmode -halt-on-error -file-line-error -output-directory="%work%" main.tex >"%work%\console.txt"
    if errorlevel 1 (
        type "%work%\console.txt"
        goto cleanupError
    )
)
move /y "%work%\main.pdf" main.pdf >nul || (
    echo Khong the ghi main.pdf. Hay dong file PDF va thu lai.
    goto cleanupError
)
rd /s /q "%work%" || goto failed
for %%e in (aux lof log lot out toc xdv) do (
    if exist "main.%%e" del /q "main.%%e"
)
echo Da tao main.pdf
popd
exit /b 0

:cleanupError
rd /s /q "%work%"
:failed
popd
pause
exit /b 1
