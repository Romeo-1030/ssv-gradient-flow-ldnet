param(
    [string]$PythonExe,
    [string]$Out,
    [switch]$Worker
)

$ErrorActionPreference = 'Stop'
if (-not $PythonExe) {
    $localPython = Join-Path $PSScriptRoot '../../../.venv/Scripts/python.exe'
    if (Test-Path -LiteralPath $localPython) {
        $PythonExe = (Resolve-Path -LiteralPath $localPython).Path
    } else {
        $PythonExe = (Get-Command python -ErrorAction Stop).Source
    }
}
$PythonExe = (Resolve-Path -LiteralPath $PythonExe).Path
if (-not $Out) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $Out = Join-Path $PSScriptRoot "results/replays/$stamp"
}
$Out = [System.IO.Path]::GetFullPath($Out)
if (-not $Worker) {
    if (Test-Path -LiteralPath $Out) { throw "Choose a new run directory: $Out" }
    [System.IO.Directory]::CreateDirectory($Out) | Out-Null
    $logs = Join-Path $PSScriptRoot 'results/background_logs'
    [System.IO.Directory]::CreateDirectory($logs) | Out-Null
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $outLog = Join-Path $logs "$stamp.out.log"
    $errLog = Join-Path $logs "$stamp.err.log"
    $flags = @('-NoProfile','-NonInteractive','-File',('"{0}"' -f $PSCommandPath),
        '-Worker','-PythonExe',('"{0}"' -f $PythonExe),'-Out',('"{0}"' -f $Out))
    $job = Start-Process -FilePath (Get-Process -Id $PID).Path -ArgumentList $flags -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
    [pscustomobject]@{ProcessId=$job.Id; Output=$Out; Log=$outLog; ErrorLog=$errLog} | ConvertTo-Json
    exit 0
}

function Invoke-Stage([string]$Script, [string[]]$StageArgs) {
    Write-Output "Running $Script"
    & $PythonExe -u (Join-Path $PSScriptRoot $Script) @StageArgs
    if ($LASTEXITCODE -ne 0) { throw "$Script exited with code $LASTEXITCODE" }
}
try {
    Invoke-Stage 'data.py' @('--out', $Out)
    Invoke-Stage 'train_model.py' @('--train', "$Out/train.npz", '--valid', "$Out/valid.npz", '--out', $Out)
    Invoke-Stage 'infer.py' @('--out', $Out)
    Invoke-Stage 'score.py' @('--results', $Out)
    Invoke-Stage 'heat_dictionary.py' @('--validation', "$Out/valid.npz", '--out', $Out)
    [System.IO.File]::WriteAllText((Join-Path $Out 'run_status.txt'),'complete')
} catch {
    [System.IO.File]::WriteAllText((Join-Path $Out 'run_status.txt'),"failed: $_")
    throw
}
