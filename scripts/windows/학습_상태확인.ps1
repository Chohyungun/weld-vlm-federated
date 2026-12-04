param([string]$Config = $env:WELD_RECOVERY_CONFIG, [ValidateRange(0, 86400)][int]$WaitSeconds = 600)
$ProjectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
if (-not $Config) { throw 'Set WELD_RECOVERY_CONFIG or pass -Config.' }
& (Join-Path $ProjectRoot '.venv/Scripts/python.exe') (Join-Path $ProjectRoot 'scripts/control_followup_training.py') --config $Config --action status --wait-seconds $WaitSeconds
exit $LASTEXITCODE
