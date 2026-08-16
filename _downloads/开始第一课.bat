@echo off
chcp 65001 >nul
title 第一课：机器学习最小闭环
echo ================================================
echo   第一课 Part A：线性回归（手动梯度下降）
echo   运行后把最后几行输出贴给 AI 即可开始教学
echo ================================================
echo.
call conda activate llm
cd /d "C:\Users\gyz2021\Desktop\AI Study\code\lesson01"
python linear_regression_numpy.py
echo.
echo === 跑完了 ===
echo 如果看到 w 接近 2、b 接近 3、MSE 接近 4，就成功了！
pause
