<#
.SYNOPSIS
    Native Windows (MinGW GCC for portable C core + MSVC/CUDA 12.x for libawzeal_qwen4_v2.dll and libawzeal_cuda.dll) build without WSL.
    Resolves Issue #3 (official Windows build target for RTX 40/50 series).
.EXAMPLE
    .\tools\build_windows.ps1 -CudaArchs "89;120" -OutDir build-win
#>
[CmdletBinding()]
param(
    [string]$CudaArchs = "89;120",
    [string]$OutDir = "build-win",
    [switch]$CpuOnly,
    [switch]$CudaOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$OutPath = Join-Path $RepoRoot $OutDir
New-Item -ItemType Directory -Force -Path $OutPath | Out-Null

if (-not $CudaOnly) {
    $gcc = Get-Command gcc.exe -ErrorAction SilentlyContinue
    if (-not $gcc -and (Test-Path "C:\msys64\mingw64\bin\gcc.exe")) {
        $env:PATH = "C:\msys64\mingw64\bin;$env:PATH"
        $gcc = Get-Command gcc.exe -ErrorAction SilentlyContinue
    }
    if (-not $gcc) {
        throw "gcc.exe (MinGW-w64) not found for src/portable/bonsai.c; pass -CudaOnly to build CUDA DLL with MSVC only."
    }
    Write-Host "[awzeal-win] Building portable CPU core (libawzeal_bonsai.dll) with $($gcc.Source)..."
    & $gcc.Source -O3 -mavx2 -mfma -mf16c -Wall -Wno-unused-function -shared `
        -I"$RepoRoot\src" `
        -o "$OutPath\libawzeal_bonsai.dll" `
        "$RepoRoot\src\portable\bonsai.c" -lm -lpthread
    if ($LASTEXITCODE -ne 0) { throw "gcc failed building libawzeal_bonsai.dll" }

    Write-Host "[awzeal-win] Building Superintelligence CPU core (libawzeal_superintelligence.dll)..."
    & $gcc.Source -O3 -mavx2 -mfma -mf16c -Wall -Wno-unused-function -fopenmp -shared `
        -I"$RepoRoot\src" `
        -o "$OutPath\libawzeal_superintelligence.dll" `
        "$RepoRoot\src\cpu\awzeal_superintelligence.c" -fopenmp -lm
    if ($LASTEXITCODE -ne 0) { throw "gcc failed building libawzeal_superintelligence.dll" }
}

if ($CpuOnly) {
    Get-ChildItem $OutPath -Include *.dll | Format-Table Name, Length -AutoSize
    Write-Host "[awzeal-win] CpuOnly complete: $OutPath\libawzeal_bonsai.dll"
    exit 0
}

# Locate MSVC cl.exe (Visual Studio 2022) for nvcc host compiler
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vsPath) {
            $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $vcvars) {
                $envDump = cmd.exe /c "`"$vcvars`" >nul && set"
                foreach ($line in $envDump) {
                    if ($line -match '^([^=]+)=(.*)$') {
                        [Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
                    }
                }
            }
        }
    }
}

$nvcc = Get-Command nvcc.exe -ErrorAction SilentlyContinue
if (-not $nvcc) {
    throw "nvcc.exe not found on PATH. Install CUDA Toolkit 12.8+ or pass -CpuOnly."
}

$gencode = @()
foreach ($a in ($CudaArchs -split '[,;\s]+' | Where-Object { $_ })) {
    $gencode += "-gencode"
    $gencode += "arch=compute_$a,code=sm_$a"
}

$defFile = Join-Path $RepoRoot "tools\awzeal_qwen4_v2.def"
Write-Host "[awzeal-win] Building libawzeal_qwen4_v2.dll (CUDA_ARCHS=$CudaArchs)..."
& $nvcc.Source -O3 --shared `
    -Xcompiler "/MD /O2 /D_CRT_SECURE_NO_WARNINGS /wd4244 /wd4267 /wd4305" `
    -Xlinker "/DEF:$defFile" `
    @gencode `
    -I"$RepoRoot\src" -I"$RepoRoot\src\cuda" `
    -DAWZEAL_PREFIX_KV_BUILD=1 -DAWZEAL_DET_TOPK=1 `
    -o "$OutPath\libawzeal_qwen4_v2.dll" `
    "$RepoRoot\src\cuda\awzeal_qwen4_v2_unified.cu" -lcublas
if ($LASTEXITCODE -ne 0) { throw "nvcc failed building libawzeal_qwen4_v2.dll" }

$cudaDefFile = Join-Path $RepoRoot "tools\libawzeal_cuda.def"
$winCompatHeader = Join-Path $RepoRoot "src\cuda\awzeal_win_compat.h"
Write-Host "[awzeal-win] Building libawzeal_cuda.dll (CUDA_ARCHS=$CudaArchs)..."
& $nvcc.Source -O3 --shared `
    -include "$winCompatHeader" `
    -Xcompiler "/MD /O2 /D_CRT_SECURE_NO_WARNINGS /wd4244 /wd4267 /wd4305" `
    -Xlinker "msvcrt.lib" -Xlinker "ucrt.lib" -Xlinker "vcruntime.lib" `
    -Xlinker "/DEF:$cudaDefFile" `
    @gencode `
    -I"$RepoRoot\src" -I"$RepoRoot\src\cuda" `
    -o "$OutPath\libawzeal_cuda.dll" `
    "$RepoRoot\src\cuda\awzeal_cuda_hooks.cu" -lcublas
if ($LASTEXITCODE -ne 0) { throw "nvcc failed building libawzeal_cuda.dll" }

# R6: Copy required CUDA runtime DLLs alongside built libraries so Python ctypes.CDLL
# works out of the box on Windows even without PATH scanning.
$cudaBinDir = Split-Path -Parent $nvcc.Source
foreach ($dllPattern in @("cublas64_*.dll", "cublasLt64_*.dll", "cudart64_*.dll")) {
    Get-ChildItem -Path $cudaBinDir -Filter $dllPattern -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item -Path $_.FullName -Destination (Join-Path $OutPath $_.Name) -Force
    }
}

Get-ChildItem $OutPath -Include *.dll,*.lib | Format-Table Name, Length -AutoSize
Write-Host "[awzeal-win] Native Windows build complete: $OutPath"
