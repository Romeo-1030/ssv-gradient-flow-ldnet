param(
    [string]$Out = (Join-Path $PSScriptRoot 'results'),
    [string]$PythonExe,
    [switch]$Worker,
    [string]$RunId
)
$ErrorActionPreference = 'Stop'
if (-not $PythonExe) {
    $candidate = Join-Path $PSScriptRoot '../../../.venv-cuda/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $candidate)) { $candidate = Join-Path $PSScriptRoot '../../../.venv/Scripts/python.exe' }
    $PythonExe = $candidate
}
$PythonExe = (Resolve-Path -LiteralPath $PythonExe).Path
$Out = [IO.Path]::GetFullPath($Out)
if (-not $Worker) { $RunId = (Get-Date -Format 'yyyyMMdd-HHmmss-fff')+'-'+[Guid]::NewGuid().ToString('N').Substring(0,8) }
if ($RunId -notmatch '^[A-Za-z0-9-]+$') { throw 'Invalid run ID.' }
$logs = Join-Path (Join-Path $Out 'logs') $RunId
$status = Join-Path $logs 'status.json'
if (-not $Worker) {
    [IO.Directory]::CreateDirectory($logs) | Out-Null
    $flags = @('-NoProfile','-NonInteractive','-File',('"{0}"' -f $PSCommandPath),'-Worker','-RunId',$RunId,'-Out',('"{0}"' -f $Out),'-PythonExe',('"{0}"' -f $PythonExe))
    $job = Start-Process -FilePath (Get-Process -Id $PID).Path -ArgumentList $flags -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -RedirectStandardOutput (Join-Path $logs 'worker.out') -RedirectStandardError (Join-Path $logs 'worker.err') -PassThru
    [pscustomobject]@{ run=$RunId; pid=$job.Id; status=$status; logs=$logs } | ConvertTo-Json
    exit 0
}
$state = [ordered]@{ run=$RunId; pid=$PID; status='running'; stage='startup'; started=[DateTime]::UtcNow.ToString('o'); finished=$null; stages=[ordered]@{} }
function Store-State {
    $stagePath = "$status.tmp"
    [IO.File]::WriteAllText($stagePath,($state | ConvertTo-Json -Depth 5))
    Move-Item -LiteralPath $stagePath -Destination $status -Force
}
$runLock=$null
try {
    $runLock=[IO.File]::Open((Join-Path $Out 'run.lock'),'OpenOrCreate','ReadWrite','None')
    Store-State
    foreach ($stageName in @('data','train','evaluate','plot_two_fronts')) {
        $state.stage=$stageName
        $stageStdout=Join-Path $logs "$stageName.out"
        $stageErr=Join-Path $logs "$stageName.err"
        $flags=@('-u',('"{0}"' -f (Join-Path $PSScriptRoot "$stageName.py")),'--out',('"{0}"' -f $Out))
        $child=Start-Process -FilePath $PythonExe -ArgumentList $flags -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardOutput $stageStdout -RedirectStandardError $stageErr -PassThru
        $state.stages[$stageName]=[ordered]@{pid=$child.Id; started=[DateTime]::UtcNow.ToString('o'); code=$null; stdout=$stageStdout; stderr=$stageErr}
        Store-State
        $child.WaitForExit()
        $state.stages[$stageName].code=$child.ExitCode
        $state.stages[$stageName].finished=[DateTime]::UtcNow.ToString('o')
        Store-State
        if ($child.ExitCode -ne 0) {throw "$stageName failed ($($child.ExitCode)); see $stageErr"}
    }
    $state.status='complete'
} catch {
    $state.status='failed'
    $state.error=$_.Exception.Message
} finally {
    $state.finished=[DateTime]::UtcNow.ToString('o')
    Store-State
    if ($runLock) {$runLock.Dispose()}
}
if ($state.status -ne 'complete') { exit 1 }
