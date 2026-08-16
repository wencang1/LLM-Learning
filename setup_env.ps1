# setup_env.ps1 — 一键搭建学习环境（Windows）
# 用途：安装 Miniconda → 创建 llm 环境(Python 3.11) → 安装 numpy/matplotlib/torch(CUDA) → 验证 GPU
# 运行：powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
$ErrorActionPreference = 'Stop'

$condaRoot = "$env:USERPROFILE\miniconda3"
$condaExe = "$condaRoot\Scripts\conda.exe"

Write-Host "=== [1/3] 检查 / 安装 Miniconda ===" -ForegroundColor Cyan
if (Test-Path $condaExe) {
    Write-Host "已检测到 Miniconda: $condaRoot"
} else {
    Write-Host "未检测到 Miniconda，开始下载安装包（约 80MB，需要网络）..."
    $installer = "$env:TEMP\Miniconda3-latest-Windows-x86_64.exe"
    Invoke-WebRequest -Uri "https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe" -OutFile $installer
    Write-Host "静默安装中（约 1-3 分钟）..."
    Start-Process -Wait -FilePath $installer -ArgumentList `
        "/InstallationType=JustMe", "/AddToPath=1", "/RegisterPython=0", "/S", "/D=$condaRoot"
    Write-Host "Miniconda 安装完成"
}

Write-Host "`n=== [2/3] 创建环境 llm (Python 3.11) ===" -ForegroundColor Cyan
& $condaExe create -n llm python=3.11 -y

Write-Host "`n=== [3/3] 安装依赖: numpy / matplotlib / torch(CUDA) ===" -ForegroundColor Cyan
& $condaExe run -n llm pip install --upgrade pip
& $condaExe run -n llm pip install numpy matplotlib
& $condaExe run -n llm pip install torch --index-url https://download.pytorch.org/whl/cu121

Write-Host "`n=== 验证 ===" -ForegroundColor Cyan
& $condaExe run -n llm python -c "import torch; print('torch', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

Write-Host "`n=== 完成 ===" -ForegroundColor Green
Write-Host "以后使用：打开新终端，运行  conda activate llm"
Write-Host "然后就能跑学习代码，例如：python linear_regression_numpy.py"
