param(
    [string]$Out = (Join-Path $PSScriptRoot 'results'),
    [string]$PythonExe = (Join-Path $PSScriptRoot '../../../.venv/Scripts/python.exe'),
    [switch]$Worker,
    [string]$RunId
)

$ErrorActionPreference = 'Stop'
$Out = [IO.Path]::GetFullPath($Out)
$PythonExe = (Resolve-Path -LiteralPath $PythonExe).Path
$armNames = @('inverse', 'velocity', 'velocity_bend')

function Timestamp { [DateTime]::UtcNow.ToString('o') }
function Write-State {
    $state.updated_utc = Timestamp
    $temporary = "$statusPath.tmp"
    [IO.File]::WriteAllText($temporary, ($state | ConvertTo-Json -Depth 6))
    Move-Item -LiteralPath $temporary -Destination $statusPath -Force
}

if (-not $Worker) {
    $RunId = (Get-Date -Format 'yyyyMMdd-HHmmss-fff') + '-' + [Guid]::NewGuid().ToString('N').Substring(0,8)
}
if ($RunId -notmatch '^[A-Za-z0-9-]+$') { throw 'Invalid run ID.' }
$logDir = Join-Path (Join-Path $Out 'background_logs') $RunId
$statusPath = Join-Path $logDir 'status.json'
$state = [ordered]@{
    run_id=$RunId; status='queued'; stage='startup'; worker_pid=$null
    output=$Out; log_directory=$logDir; python=$PythonExe
    started_utc=(Timestamp); updated_utc=$null; finished_utc=$null
    processes=[ordered]@{}; error_message=$null
}
if (-not $Worker) {
    [IO.Directory]::CreateDirectory($logDir) | Out-Null
    Write-State
    $flags = @('-NoProfile', '-NonInteractive', '-File', ('"{0}"' -f $PSCommandPath),
        '-Worker', '-RunId', $RunId, '-Out', ('"{0}"' -f $Out), '-PythonExe', ('"{0}"' -f $PythonExe))
    $job = Start-Process -FilePath (Get-Process -Id $PID).Path -ArgumentList $flags -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -RedirectStandardOutput (Join-Path $logDir 'worker.out.log') -RedirectStandardError (Join-Path $logDir 'worker.err.log') -PassThru
    [pscustomobject]@{run_id=$RunId; worker_pid=$job.Id; status_file=$statusPath; logs=$logDir; output=$Out} | ConvertTo-Json
    exit 0
}

function Start-Stage([string]$Name, [string]$Script, [string[]]$StageArgs) {
    $stdout = Join-Path $logDir "$Name.out.log"
    $stderr = Join-Path $logDir "$Name.err.log"
    $flags = @('-u', ('"{0}"' -f (Join-Path $PSScriptRoot $Script)))
    $flags += @($StageArgs | ForEach-Object { '"{0}"' -f $_ })
    $proc = Start-Process -FilePath $PythonExe -ArgumentList $flags -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $state.processes[$Name] = [ordered]@{
        pid=$proc.Id; script=$Script; arguments=$StageArgs; status='running'
        started_utc=(Timestamp); finished_utc=$null; exit_code=$null; stdout=$stdout; stderr=$stderr
    }
    Write-State
    return $proc
}

function Finish-Stage([string]$Name, $Process) {
    $Process.WaitForExit()
    $record = $state.processes[$Name]
    $record.exit_code = $Process.ExitCode
    $record.finished_utc = Timestamp
    $record.status = if ($Process.ExitCode -eq 0) { 'complete' } else { 'failed' }
    Write-State
}

function Invoke-Stage([string]$Name, [string]$Script, [string[]]$StageArgs) {
    $state.stage = $Name
    $proc = Start-Stage $Name $Script $StageArgs
    Finish-Stage $Name $proc
    if ($proc.ExitCode -ne 0) { throw "$Name exited with code $($proc.ExitCode). See $Name.err.log." }
}

$runLock = $null
$children = @{}
try {
    $state.worker_pid = $PID
    $runLock = [IO.File]::Open((Join-Path $Out 'run.lock'), 'OpenOrCreate','ReadWrite','None')
    $state.status = 'running'
    Write-State
    $locked = Join-Path $Out 'locked'
    $manifest = Join-Path $locked 'manifest.json'
    if (-not (Test-Path -LiteralPath $manifest)) {
        Invoke-Stage 'lock' 'lock_data.py' @('--out', $locked)
    }
    $expected = (Get-Content -Raw -LiteralPath $manifest | ConvertFrom-Json).locked_sha256
    foreach ($name in @('three_frames.npz','private_initials.json')) {
        $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $locked $name)).Hash
        if ($actual -ne $expected.$name) { throw "Locked input checksum mismatch: $name" }
    }
    Invoke-Stage 'prepare' 'formal_train.py' @('--phase', 'prepare', '--out', $Out)
    $state.stage = 'train'
    foreach ($arm in $armNames) {
        $children[$arm] = Start-Stage $arm 'formal_train.py' @('--phase','train','--arm',$arm,'--out',$Out)
    }
    while ($children.Count -gt 0) {
        foreach ($arm in @($children.Keys)) {
            if ($children[$arm].HasExited) {
                Finish-Stage $arm $children[$arm]
                $children.Remove($arm)
            }
        }
        if ($children.Count -gt 0) { Start-Sleep -Seconds 1 }
    }
    $failures = @($armNames | Where-Object { $state.processes[$_].exit_code -ne 0 })
    if ($failures.Count) { throw "Training failed: $($failures -join ', '). See the per-arm logs." }
    Invoke-Stage 'freeze' 'freeze.py' @('--out',$Out)
    Invoke-Stage 'score' 'evaluate_formal.py' @('--out',$Out)
    Invoke-Stage 'collapse' 'plot_collapse.py' @('--out',$Out)
    $state.status = 'complete'
} catch {
    $state.status = 'failed'
    $state.error_message = $_.Exception.Message
    [Console]::Error.WriteLine($state.error_message)
} finally {
    foreach ($arm in @($children.Keys)) { Finish-Stage $arm $children[$arm] }
    $state.finished_utc = Timestamp
    Write-State
    if ($runLock) { $runLock.Dispose() }
}
if ($state.status -ne 'complete') { exit 1 }
