<#
Sets up the nightly download of the queued slides as a Windows task.

The task does not store where the project is. It starts in the folder that holds the
project and looks there for it, so the project folder may be renamed at any time. After
moving the project to another place, run this script once more.
#>
param(
    [string]$Window = '23:30-04:30',
    [datetime]$Until = '2027-01-31',
    [string[]]$Manifest = @(
        'outputs/gdc/slides.csv', 'outputs/gdc/stage2/slides.csv',
        'outputs/gdc/stage3/slides.csv', 'outputs/gdc/stage4/slides.csv'
    )
)
$ErrorActionPreference = 'Stop'
$name = 'FrozenQC NIH download'
$project = Split-Path $PSScriptRoot
$start, $end = $Window -split '-'
$settingsFile = Join-Path $project '.venv\pyvenv.cfg'
$base = ((Get-Content $settingsFile) -match '^home\s*=')[0] -replace '^home\s*=\s*', ''

$find = "import os,subprocess,sys;" +
    "here=[d for d in sorted(os.listdir()) if os.path.isfile(d+'/src/frozenqc/cli.py') and os.path.isfile(d+'/.venv/Scripts/pythonw.exe')];" +
    "sys.exit(subprocess.call([os.path.abspath(here[0]+'/.venv/Scripts/pythonw.exe'),'-m','frozenqc.cli',*sys.argv[1:]],cwd=here[0]))"
$arguments = "-I -c `"$find`" gdc-download --root dataset --window $Window --manifest $($Manifest -join ' ')"

$action = New-ScheduledTaskAction -Execute (Join-Path $base 'pythonw.exe') -Argument $arguments -WorkingDirectory (Split-Path $project)
$trigger = New-ScheduledTaskTrigger -Daily -At $start
$trigger.EndBoundary = $Until.Date.Add([timespan]$end).ToString('s')
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -WakeToRun -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 6)
$description = "Downloads the queued frozen slides from the NIH between $start and $end. Safe to delete."
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Description $description -Force | Out-Null
Get-ScheduledTask -TaskName $name | Get-ScheduledTaskInfo | Select-Object TaskName, NextRunTime
