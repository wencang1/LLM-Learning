@echo off
chcp 65001 >nul
title LLM 学习终端
echo 已激活 llm 环境，当前目录 = 学习仓库
echo 输入命令开始学习，例如：cd code\lesson01
echo.
call conda activate llm
cd /d "C:\Users\gyz2021\Desktop\AI Study"
cmd /k
