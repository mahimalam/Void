#!/usr/bin/env bash
# run.sh - Main entry point for J.A.R.V.I.S. on Linux

# Change to the directory of the script
cd "$(dirname "$0")"

VENV_DIR=""
if [ -d ".venv-linux" ]; then
    VENV_DIR=".venv-linux"
elif [ -d ".venv" ]; then
    VENV_DIR=".venv"
elif [ -d ".venv-win" ]; then
    VENV_DIR=".venv-win"
else
    echo "Error: Virtual environment not found (.venv-linux or .venv). Please run ./setup.sh first."
    exit 1
fi

PYTHON_BIN="./$VENV_DIR/bin/python"
if [ ! -f "$PYTHON_BIN" ]; then
    if command -v python3.11 &>/dev/null; then
        PYTHON_BIN="python3.11"
    else
        PYTHON_BIN="python3"
    fi
fi

# Ensure local venv bin is in PATH
export PATH="$(pwd)/$VENV_DIR/bin:$PATH"

# Normalize PulseAudio/PipeWire mic input volume (unmute and set to 90%)
if command -v pactl &>/dev/null; then
    pactl set-source-mute @DEFAULT_SOURCE@ 0 2>/dev/null || true
    pactl set-source-volume @DEFAULT_SOURCE@ 90% 2>/dev/null || true
fi

# Terminate any previously orphaned JARVIS process so ports and locks are immediately freed
CURRENT_PID=$$
for pid in $(pgrep -f "python.*core.main" 2>/dev/null); do
    if [ "$pid" != "$CURRENT_PID" ]; then
        echo "Cleaning up previous JARVIS instance (PID $pid)..."
        kill -15 $pid 2>/dev/null || true
        sleep 0.5
        kill -9 $pid 2>/dev/null || true
    fi
done

echo "Starting J.A.R.V.I.S..."
"$PYTHON_BIN" -m core.main
EXIT_CODE=$?

# If Jarvis requested a reboot (exit code 42), the restart_jarvis.sh 
# script handles it. Here we just exit normally.
exit $EXIT_CODE
