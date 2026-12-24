# setup.ps1 -- first run on a new PC: venv, packages, PyTorch, tests.
#   Get-ChildItem -Recurse -File | Unblock-File; .\setup.ps1
#   .\setup.ps1 -Cpu        PC without an NVIDIA GPU (solver works but is slow; no real training)
# Safe to re-run: an existing venv is reused.
param([switch]$Cpu)
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$venv = 'C:\venvs\cube'
$vpy = Join-Path $venv 'Scripts\python.exe'

Write-Host '[1/4] venv (creating a new one takes up to a minute, with no output)' -ForegroundColor Cyan
if (Test-Path $vpy) { Write-Host "      reusing $venv" }
else {
    & py -3 -m venv $venv
    if (-not (Test-Path $vpy)) { Write-Host '      could not create the venv. Is Python 3.10+ installed (py -3 --version)?' -ForegroundColor Red; exit 1 }
    Write-Host "      created $venv"
}

Write-Host '[2/4] numpy, RubikTwoPhase, flask' -ForegroundColor Cyan
& $vpy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host '      pip failed' -ForegroundColor Red; exit 1 }

Write-Host '[3/4] PyTorch' -ForegroundColor Cyan
if ($Cpu) { & $vpy -m pip install torch } else { & (Join-Path $PSScriptRoot 'install_torch.ps1') }
if ($LASTEXITCODE -ne 0) { Write-Host '      PyTorch not ready. No NVIDIA GPU? Use: .\setup.ps1 -Cpu' -ForegroundColor Red; exit 1 }

Write-Host '[4/4] tests' -ForegroundColor Cyan
foreach ($t in 'test_cube_core.py', 'test_solver.py') {
    & $vpy $t
    if ($LASTEXITCODE -ne 0) { Write-Host "      $t FAILED -- send the output" -ForegroundColor Red; exit 1 }
}
Write-Host "`nSETUP OK. Next: start .\index.html, or see README.md" -ForegroundColor Green
exit 0
