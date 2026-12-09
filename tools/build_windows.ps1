<#
.SYNOPSIS
    Native Windows (MSVC + CUDA 12.x) build for awzeal-core without WSL.
    Resolves Issue #3 (official Windows build target for RTX 40/50 series).
.EXAMPLE
    .\tools\build_windows.ps1 -CudaArchs "89;120" -OutDir build-win
#>
[CmdletBinding()]
param(
    [string]$CudaArchs = "89;120",
    [string]$OutDir = "build-win",
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$OutPath = Join-Path $RepoRoot $OutDir
New-Item -ItemType Directory -Force -Path $OutPath | Out-Null

# Locate cl.exe (Visual Studio 2022 Build Tools / Enterprise / Community)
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

Write-Host "[awzeal-win] Building portable CPU core (libawzeal_bonsai.dll)..."
& cl.exe /O2 /LD /D_CRT_SECURE_NO_WARNINGS /I"$RepoRoot\src" `
    "$RepoRoot\src\portable\bonsai.c" `
    "/Fe:$OutPath\libawzeal_bonsai.dll" "/Fo:$OutPath\"
if ($LASTEXITCODE -ne 0) { throw "cl.exe failed building libawzeal_bonsai.dll" }

if ($CpuOnly) {
    Write-Host "[awzeal-win] CpuOnly requested — done: $OutPath\libawzeal_bonsai.dll"
    exit 0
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

Write-Host "[awzeal-win] Building libawzeal_qwen4_v2.dll (CUDA_ARCHS=$CudaArchs)..."
& $nvcc.Source -O3 --shared -Xcompiler "/MD /O2 /D_CRT_SECURE_NO_WARNINGS" `
    @gencode `
    -I"$RepoRoot\src" -I"$RepoRoot\src\cuda" `
    -DAWZEAL_PREFIX_KV_BUILD=1 -DAWZEAL_DET_TOPK=1 `
    -o "$OutPath\libawzeal_qwen4_v2.dll" `
    "$RepoRoot\src\cuda\awzeal_qwen4_v2.cu" -lcublas
if ($LASTEXITCODE -ne 0) { throw "nvcc failed building libawzeal_qwen4_v2.dll" }

Get-ChildItem $OutPath -Include *.dll,*.lib | Format-Table Name, Length -AutoSize
Write-Host "[awzeal-win] Native Windows build complete: $OutPath"
