param([Parameter(Mandatory=$true)][string]$Ref)
$ErrorActionPreference = 'Stop'
if ($Ref -notmatch '^[a-f0-9]{40}$') { throw 'An immutable 40-character commit SHA is required' }
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$head = (& git rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $head -ne $Ref) { throw 'Worker checkout does not match the requested commit' }
if (& git status --porcelain --untracked-files=no) { throw 'Worker checkout has tracked edits' }
$envPath = 'C:\Programming\CarbonForge\.env'
if (!(Test-Path $envPath)) { throw 'Existing Forge environment file is missing' }
# Voice samples on a plain folder. The weights stay on Docker's own disk: read across the Windows drive (281 MB/s) the
# first press of Translate took 30 s, not 10.
$env:TRANSLATE_VOICES_DIR = 'D:/Forge/translate-voices'
$composeArgs = @('compose', '--env-file', $envPath, '-f', 'docker-compose.translate.yml')
& docker @composeArgs build translate
if ($LASTEXITCODE -ne 0) { throw 'Translator image build failed; running services left unchanged' }
# Public weights are downloaded without allocating any GPU memory.
& docker @composeArgs run --rm --no-deps translate python -m translate_service.download
if ($LASTEXITCODE -ne 0) { throw 'Translator model download failed' }
& docker @composeArgs up -d --no-deps translate
if ($LASTEXITCODE -ne 0) { throw 'Translator worker start failed' }
$healthy = $false
for ($i=0; $i -lt 20; $i++) {
  try {
    $health = Invoke-RestMethod -TimeoutSec 5 http://localhost:5128/health
    if ($health.ok -and $health.languages.Count -gt 70) { $healthy = $true; break }
  } catch { }
  Start-Sleep -Seconds 3
}
if (!$healthy) { throw 'Translator worker health check failed' }
# Each build leaves the image before it behind, 10 GB at a time.
& docker image prune -f --filter 'label=app=carbon-forge-translate' | Out-Null
Write-Output ('TRANSLATE_DEPLOY_OK ref=' + $Ref + ' ready=' + $health.ready + ' reason=' + $health.reason)
