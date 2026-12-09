param(
    [Parameter(Mandatory = $true)]
    [string]$DatasetRepo,

    [Parameter(Mandatory = $true)]
    [string]$ModelRepo,

    [Parameter(Mandatory = $true)]
    [string]$Bucket,

    [string]$Flavor = "rtx-pro-6000",
    [string]$Timeout = "8h",
    [switch]$Start
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
# The pinned image predates the checkout's Gemma 4 per-tower attention loader.
$haloSourceDirectory = Join-Path $repoRoot "halo"
$configDirectory = Join-Path $repoRoot "examples\sft\gemma4"
$scriptDirectory = Join-Path $repoRoot "scripts\hf_jobs"
$hfCommand = Get-Command hf -ErrorAction SilentlyContinue
if ($hfCommand) {
    $hfExecutable = $hfCommand.Source
} else {
    $hfExecutable = Join-Path (Split-Path $repoRoot -Parent) ".venv\Scripts\hf.exe"
    if (-not (Test-Path $hfExecutable)) {
        throw "Cannot find the HF CLI; install huggingface_hub or activate the project virtual environment."
    }
}

$arguments = @(
    "--name", "halo-spice-gemma4-sft",
    "--detach",
    "--flavor", $Flavor,
    "--timeout", $Timeout,
    "--scheduling-timeout", "5m",
    "--secrets", "HF_TOKEN",
    "--env", "HF_HOME=/tmp/hf",
    "--env", "HF_DATASETS_CACHE=/tmp/hf/datasets",
    "--env", "TMPDIR=/tmp",
    "--env", "PYTHONPATH=/workspace",
    "--env", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
    "--env", "PYTHONIOENCODING=utf-8",
    "--env", "LANG=C.UTF-8",
    "--env", "LC_ALL=C.UTF-8",
    "-v", "hf://datasets/$($DatasetRepo):/mnt/spice:ro",
    "-v", "$($haloSourceDirectory):/workspace/halo:ro",
    "-v", "$($configDirectory):/configs:ro",
    "-v", "$($scriptDirectory):/scripts:ro",
    "-v", "hf://buckets/$($Bucket):/outputs",
    "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    "--",
    "python", "/scripts/train_spice_energy.py",
    "--config", "/configs/gemma4-e2b-spice-lora.yaml",
    "--model-repo", $ModelRepo
)

if (-not $Start) {
    $arguments = @("--dry-run") + $arguments
    Write-Output "Dry run only. Add -Start only after authorizing final fine-tuning."
}

& $hfExecutable jobs run @arguments
if ($LASTEXITCODE -ne 0) {
    throw "HF Job submission failed with exit code $LASTEXITCODE"
}
