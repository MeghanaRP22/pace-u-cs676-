#!/bin/bash
# run_demo.sh - start the Drug Safety Signal Investigator demo (Streamlit) on this laptop.
#
# Put this file inside the DSI_final folder (next to requirements.txt), then:
#   chmod +x run_demo.sh      (only once)
#   ./run_demo.sh             (start the demo)
#   ./run_demo.sh --test      (also run the 172 tests first)
#
# Stop the app with Control + C.

MODEL_BASE="qwen2.5:3b"
MODEL_FT="dsi-qwen"
OLLAMA_URL="http://localhost:11434"

say()  { printf "\n\033[1;34m==> %s\033[0m\n" "$1"; }
ok()   { printf "    \033[1;32mOK\033[0m  %s\n" "$1"; }
warn() { printf "    \033[1;33m!!\033[0m  %s\n" "$1"; }
fail() { printf "\n\033[1;31mSTOP: %s\033[0m\n\n" "$1"; exit 1; }

# 1. Go to the project folder (the folder this script is in)
cd "$(dirname "$0")" || fail "Cannot open the project folder."
[ -f "app/streamlit_app.py" ] || fail "app/streamlit_app.py not found. Put run_demo.sh inside the DSI_final folder."
say "Project folder: $(pwd)"

# 2. Python environment (.venv)
say "Checking the Python environment"
if [ ! -d ".venv" ]; then
  warn "No .venv yet. Creating it and installing packages (first time only, a few minutes)..."
  python3 -m venv .venv || fail "Could not create .venv."
  source .venv/bin/activate
  pip install -q -r requirements.txt && pip install -q -e . || fail "Package install failed."
else
  source .venv/bin/activate
fi
python -c "import streamlit, dsi" 2>/dev/null || {
  warn "Some packages are missing. Installing..."
  pip install -q -r requirements.txt && pip install -q -e . || fail "Package install failed."
}
ok "Python environment ready ($(python --version 2>&1))"

# 3. Ollama (runs the Qwen models)
say "Checking Ollama"
command -v ollama >/dev/null 2>&1 || fail "Ollama is not installed. Install it from https://ollama.com and run this script again."
if ! curl -s "$OLLAMA_URL/api/tags" >/dev/null 2>&1; then
  warn "Ollama is not running. Starting it..."
  open -a Ollama 2>/dev/null || (ollama serve >/dev/null 2>&1 &)
  for i in $(seq 1 30); do
    curl -s "$OLLAMA_URL/api/tags" >/dev/null 2>&1 && break
    sleep 1
  done
  curl -s "$OLLAMA_URL/api/tags" >/dev/null 2>&1 || fail "Ollama did not start. Open the Ollama app by hand, then run this script again."
fi
ok "Ollama is running"

# 4. Models
say "Checking the models"
if ollama list | grep -q "^$MODEL_BASE"; then
  ok "$MODEL_BASE (base model) found"
else
  warn "$MODEL_BASE not found. Downloading it (about 2 GB)..."
  ollama pull "$MODEL_BASE" || fail "Could not download $MODEL_BASE. Check the internet connection."
fi
if ollama list | grep -q "^$MODEL_FT"; then
  ok "$MODEL_FT (fine-tuned model) found"
else
  warn "$MODEL_FT not found. Use 'Base Qwen' in the app."
fi

# 5. Warm up the base model so the first demo run is faster (kept in memory for 60 minutes)
say "Loading $MODEL_BASE into memory (warm-up)"
curl -s "$OLLAMA_URL/api/generate" \
  -d "{\"model\":\"$MODEL_BASE\",\"prompt\":\"ready\",\"stream\":false,\"keep_alive\":\"60m\"}" >/dev/null 2>&1 \
  && ok "Model loaded" || warn "Warm-up skipped; the first run may be a little slower."

# 6. Optional: run the tests
if [ "$1" = "--test" ]; then
  say "Running the automated tests"
  pytest -q || fail "Some tests failed. Do not demo until this is fixed."
fi

# 7. Start the app
say "Starting the Streamlit app"
echo "    The browser opens at http://localhost:8501"
echo "    Demo: ciprofloxacin + AORTIC ANEURYSM + 2017/12/31 -> Run screening -> Investigate with agents"
echo "    Stop the app with Control + C"
echo
streamlit run app/streamlit_app.py
