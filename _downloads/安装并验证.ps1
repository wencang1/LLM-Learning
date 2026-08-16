# 安装并验证.ps1 —— Anaconda/Miniconda 安装 + LLM 学习环境搭建
# ==================================================================
# 前提：安装包已下载到本文件夹（Anaconda3-*.exe 或 Miniconda3-*.exe）
# 运行：右键本文件 -> 「使用 PowerShell 运行」
#       或：powershell -ExecutionPolicy Bypass -File "安装并验证.ps1"
# 说明：脚本会静默安装 → 创建 llm 环境(Python 3.11) → 装 numpy/matplotlib/torch(CUDA) → 验证 GPU
#
# 不想下载安装包？也可以在你自己的 PowerShell 里直接运行（用你的网络）：
#   winget install Anaconda.Anaconda3     （或 Miniconda: winget install Anaconda.Miniconda3）
# 装完后：conda create -n llm python=3.11 -y
#         conda activate llm
#         pip install numpy matplotlib
#         pip install torch --index-url https://download.pytorch.org/whl/cu121
# ==================================================================
$ErrorActionPreference = 'Stop'

$here = $PSScriptRoot
$installer = Get-ChildItem $here -Filter "*conda*.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $installer) {
    Write-Host "❌ 未找到安装包。请先把 Anaconda 或 Miniconda 的 .exe 下载到本文件夹：" -ForegroundColor Red
    Write-Host "   Anaconda : https://repo.anaconda.com/archive/Anaconda3-2024.10-1-Windows-x86_64.exe  (~800MB)"
    Write-Host "   Miniconda: https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe   (~80MB，推荐)"
    exit 1
}

$isAnaconda = $installer.Name -like "Anaconda*"
$root = if ($isAnaconda) { "$env:USERPROFILE\anaconda3" } else { "$env:USERPROFILE\miniconda3" }
$condaExe = "$root\Scripts\conda.exe"

Write-Host "[1/4] 静默安装 $($installer.Name) -> $root ..." -ForegroundColor Cyan
if (-not (Test-Path $condaExe)) {
    Start-Process -Wait -FilePath $installer.FullName -ArgumentList `
        "/InstallationType=JustMe", "/AddToPath=1", "/RegisterPython=0", "/S", "/D=$root"
} else {
    Write-Host "已检测到 $root，跳过安装"
}

Write-Host "[2/4] 创建环境 llm (Python 3.11) ..." -ForegroundColor Cyan
& $condaExe create -n llm python=3.11 -y

Write-Host "[3/4] 安装 numpy / matplotlib / torch(CUDA 12.1) ..." -ForegroundColor Cyan
& $condaExe run -n llm pip install --upgrade pip
& $condaExe run -n llm pip install numpy matplotlib
# 国内网络慢时，可把下行换成清华镜像:
#   & $condaExe run -n llm pip install torch --index-url https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu121
& $condaExe run -n llm pip install torch --index-url https://download.pytorch.org/whl/cu121

Write-Host "[4/4] 验证 ..." -ForegroundColor Cyan
& $condaExe run -n llm python -c "import torch; print('torch', torch.__version__); print('cuda:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

Write-Host "`n✅ 环境搭建完成！以后使用:  conda activate llm" -ForegroundColor Green
Write-Host "验证命令: python -c \"import torch; print(torch.cuda.is_available())\"  (应输出 True)"
