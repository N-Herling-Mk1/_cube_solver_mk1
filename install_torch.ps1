# install_torch.ps1 -- put a CUDA build of PyTorch into C:\venvs\cube (needed for depth_model / cost_to_go / solve).
# Run from the project folder:  Unblock-File .\install_torch.ps1; .\install_torch.ps1
# v2: the probe contains NO double quotes (PS 5.1 strips them when calling native exes -> SyntaxError in v1),
#     and a probe that errors stops the script instead of uninstalling a good build.
$ErrorActionPreference = 'Continue'
$vpy = 'C:\venvs\cube\Scripts\python.exe'
if (-not (Test-Path $vpy)) { Write-Host "venv not found: $vpy" -ForegroundColor Red; exit 1 }

# prints: <version> <True|False> <gpu name or 0>
$probe = 'import torch; c = torch.cuda.is_available(); print(torch.__version__, c, torch.cuda.get_device_name(0) if c else 0)'

function Probe {
    $out = & $vpy -c $probe 2>&1
    return @{ code = $LASTEXITCODE; text = ($out | Out-String).Trim() }
}

$p = Probe
if ($p.code -eq 0) {
    Write-Host "[torch] currently: $($p.text)"
    if ($p.text -match ' True ') { Write-Host "[torch] CUDA build already present -- nothing to do" -ForegroundColor Green; exit 0 }
    Write-Host "[torch] build without CUDA found -- removing it first" -ForegroundColor Yellow
    & $vpy -m pip uninstall -y torch
} else {
    Write-Host "[torch] not installed yet"
}

# Newest CUDA index first; the first one that installs AND sees the GPU wins.
foreach ($cu in 'cu130', 'cu128', 'cu126') {
    Write-Host "[torch] trying https://download.pytorch.org/whl/$cu ..." -ForegroundColor Cyan
    & $vpy -m pip install torch --index-url "https://download.pytorch.org/whl/$cu"
    if ($LASTEXITCODE -ne 0) { Write-Host "  no matching wheel on $cu" -ForegroundColor Yellow; continue }
    $p = Probe
    if ($p.code -ne 0) {
        Write-Host "  probe FAILED (torch left installed, not removed):" -ForegroundColor Red
        Write-Host $p.text
        exit 1
    }
    Write-Host "  -> $($p.text)"
    if ($p.text -match ' True ') { Write-Host "[torch] OK -- CUDA build installed" -ForegroundColor Green; exit 0 }
    Write-Host "  installed, but torch.cuda.is_available() is False; trying next index" -ForegroundColor Yellow
    & $vpy -m pip uninstall -y torch
}
Write-Host "[torch] no CUDA build saw the GPU. Run nvidia-smi and send me its output plus the lines above." -ForegroundColor Red
exit 1
