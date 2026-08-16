@echo off
chcp 65001 >nul
title 学习环境检查
echo ================================================
echo   LLM 学习环境检查
echo ================================================
echo.
echo [1] conda 是否可用 ...
where conda >nul 2>&1
if %errorlevel%==0 (
    conda --version
) else (
    echo    未找到 conda（请先运行"安装并验证.ps1"或手动安装）
)
echo.
echo [2] llm 环境与 GPU 验证 ...
call conda activate llm 2>nul
if %errorlevel%==0 (
    python -c "import torch; print('   torch', torch.__version__); print('   cuda :', torch.cuda.is_available()); print('   gpu  :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
    if %errorlevel%==0 (echo. & echo    ✅ 环境正常，可以开始第一课了！) else (echo    ⚠️ 导入失败，把上面报错贴给我)
) else (
    echo    llm 环境不存在或激活失败（请先运行"安装并验证.ps1"）
)
echo.
pause
