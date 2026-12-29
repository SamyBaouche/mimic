# Mimic installer for Windows. In PowerShell:
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/SamyBaouche/mimic/main/install.ps1 | iex"
# Installs uv (which brings its own Python), Mimic, and Ollama (the AI, on this computer),
# then opens Mimic in your browser. Nothing you install here sends your invoices anywhere.

function Step($text) { Write-Host "`n==> $text" -ForegroundColor Green }
function Have($name) { [bool](Get-Command $name -ErrorAction SilentlyContinue) }
$bin = Join-Path $env:USERPROFILE ".local\bin"

Step "1/4  uv (it installs Python for Mimic)"
if (-not (Have "uv")) {
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$bin;$env:Path"
}
if (-not (Have "uv")) { Write-Host "uv did not install. See https://docs.astral.sh/uv/ then run this again." -ForegroundColor Red; return }

Step "2/4  Mimic"
uv tool install --upgrade mimic-agent
uv tool update-shell | Out-Null   # 'mimic' works in every new window
$env:Path = "$bin;$env:Path"

Step "3/4  Ollama (runs the AI on this computer)"
if (-not (Have "ollama")) {
    if (Have "winget") {
        winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements
    } else {
        irm https://ollama.com/install.ps1 | iex
    }
    $env:Path = "$env:LOCALAPPDATA\Programs\Ollama;$env:Path"
}
try { Invoke-RestMethod http://localhost:11434/api/tags -TimeoutSec 3 | Out-Null }
catch {
    if (Have "ollama") { Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden; Start-Sleep -Seconds 4 }
}

Step "4/4  Starting Mimic (the first time downloads the AI models, a few GB)"
mimic start
