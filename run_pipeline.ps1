# run_pipeline.ps1 -- full score + solver pipeline with the venv python, stage by stage.
#   .\run_pipeline.ps1                 all stages with the defaults
#   .\run_pipeline.ps1 -From 5         resume at stage 5
#   .\run_pipeline.ps1 -Only 7         run one stage
#   .\run_pipeline.ps1 -Quick          tiny settings (minutes) to check everything runs end to end
# Stages: 1 tests | 2 exact score table | 3 dataset (SYNTH) | 4 entropy curve
#         5 depth model (fresh walks, no dataset needed) | 6 cost-to-go (DAVI) | 7 solver benchmark
#         8 state paths -> entropy scores | 9 rebuild index.html from the results
param([int]$From = 1, [int]$Only = 0, [switch]$Quick)
$ErrorActionPreference = 'Continue'
$vpy = 'C:\venvs\cube\Scripts\python.exe'
Set-Location $PSScriptRoot
if (-not (Test-Path $vpy)) { Write-Host "venv not found: $vpy" -ForegroundColor Red; exit 1 }

if ($Quick) {
    $N = 20000; $KMAX = 12; $DIT = 1000; $NP = 5; $ITERS = 3000; $CHK = 200; $MAXP = 400; $EVAL = 500; $BENCH = 20; $BK = 8
    $MC = '--mc-kmax 10 --mc-n 100000'
} else {
    $N = 200000; $KMAX = 25; $DIT = 60000; $NP = 50; $ITERS = 60000; $CHK = 500; $MAXP = 2000; $EVAL = 2000; $BENCH = 100; $BK = 25
    $MC = ''
}
$TABLE = 'results\score_table_face_k5.npz'

$stages = @(
    @{ n = 1; name = 'unit tests';              cmd = "test_cube_core.py" },
    @{ n = 2; name = 'exact score table k<=5';  cmd = "score_exact.py build --kmax 5 --out results" },
    @{ n = 3; name = 'dataset (SYNTH)';         cmd = "make_dataset.py --n $N --kmax $KMAX --out data" },
    @{ n = 4; name = 'entropy curve';           cmd = "entropy_walk.py --out results $MC" },
    @{ n = 5; name = 'depth model P(k|s)';      cmd = "depth_model.py --stream-iters $DIT --batch 4096 --kmax $KMAX --exact-table $TABLE" },
    @{ n = 6; name = 'cost-to-go J(s) (DAVI)';  cmd = "cost_to_go.py --iters $ITERS --check-every $CHK --max-period $MAXP --eval-every $EVAL --exact-table $TABLE" },
    @{ n = 7; name = 'solver benchmark';        cmd = "solve.py --bench $BENCH --kmax $BK --exact-table $TABLE" },
    @{ n = 8; name = 'state paths (SYNTH)';     cmd = "state_entropy.py --paths $NP --kmax $BK --solve" },
    @{ n = 9; name = 'front page';              cmd = "make_site.py" }
)

$t0 = Get-Date
foreach ($s in $stages) {
    if ($Only -and $s.n -ne $Only) { continue }
    if (-not $Only -and $s.n -lt $From) { continue }
    Write-Host ""
    Write-Host ("=" * 78) -ForegroundColor DarkCyan
    Write-Host ("[stage {0}/9] {1}{2}" -f $s.n, $s.name, $(if ($Quick) { '  (QUICK)' } else { '' })) -ForegroundColor Cyan
    Write-Host ("  python {0}" -f $s.cmd) -ForegroundColor DarkGray
    Write-Host ("=" * 78) -ForegroundColor DarkCyan
    $ts = Get-Date
    $argv = @($s.cmd -split ' ' | Where-Object { $_ -ne '' })   # @() forces an array: a 1-token command must not splat as characters
    & $vpy @argv
    if ($LASTEXITCODE -ne 0) {
        Write-Host ("[stage {0}] FAILED (exit {1}) -- stop here, send the output. Resume with -From {0}" -f $s.n, $LASTEXITCODE) -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host ("[stage {0}] done in {1:n1} min" -f $s.n, ((Get-Date) - $ts).TotalMinutes) -ForegroundColor Green
}
Write-Host ("`nALL REQUESTED STAGES DONE in {0:n1} min" -f ((Get-Date) - $t0).TotalMinutes) -ForegroundColor Green
Write-Host "Outputs: results\ (score table, entropy curve)  data\ (SYNTH dataset)  models\ (depth_model, ctg_model, logs, bench)"
