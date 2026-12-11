param(
    [Parameter(Mandatory=$true)][string]$SupportingData,
    [Parameter(Mandatory=$true)][string]$Measurements,
    [Parameter(Mandatory=$true)][string]$Project,
    [int]$Workers = 4
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
function Invoke-Python {
    param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python stage failed with exit code $LASTEXITCODE" }
}
Invoke-Python code/00_prepare_inputs.py ancillary $SupportingData data/ancillary_spectra.npz
Invoke-Python code/00_prepare_inputs.py response $Measurements data/response_full.npz
Invoke-Python code/00_prepare_inputs.py project-manifest $Project data/scenes.csv
Invoke-Python code/run_pipeline.py features data/scenes.csv data/ancillary_spectra.npz data/response_full.npz outputs/features --workers $Workers
Invoke-Python code/run_pipeline.py dataset outputs/features/feature_manifest.csv outputs/dataset
Invoke-Python code/run_pipeline.py train outputs/dataset outputs/results --counts 10 --workers $Workers
Invoke-Python code/run_pipeline.py infer outputs/features/feature_manifest.csv outputs/results --channels 10
