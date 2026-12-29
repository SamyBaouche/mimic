#!/bin/sh
# Mimic installer for macOS and Linux:
#   curl -LsSf https://raw.githubusercontent.com/SamyBaouche/mimic/main/install.sh | sh
# Installs uv (which brings its own Python), Mimic, and Ollama (the AI, on this computer),
# then opens Mimic in your browser. Nothing you install here sends your invoices anywhere.
set -e
step() { printf '\n\033[32m==> %s\033[0m\n' "$1"; }
have() { command -v "$1" >/dev/null 2>&1; }
export PATH="$HOME/.local/bin:$PATH"

step "1/4  uv (it installs Python for Mimic)"
have uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

step "2/4  Mimic"
uv tool install --upgrade mimic-agent
uv tool update-shell >/dev/null 2>&1 || true

step "3/4  Ollama (runs the AI on this computer)"
if ! have ollama; then
    if [ "$(uname)" = "Darwin" ]; then
        if have brew; then brew install ollama
        else echo "Install Ollama from https://ollama.com/download, then run this again."; exit 1; fi
    else
        curl -fsSL https://ollama.com/install.sh | sh
    fi
fi
if ! curl -s --max-time 3 http://localhost:11434/api/tags >/dev/null 2>&1; then
    (ollama serve >/dev/null 2>&1 &)
    sleep 4
fi

step "4/4  Starting Mimic (the first time downloads the AI models, a few GB)"
mimic start
