#!/bin/bash
# Script to run the YOLO Drone Server in the correct virtual environment

# Get the script's directory
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

# Check if .venv exists
if [ ! -d ".venv" ]; then
    echo "ERROR: .venv directory not found in $DIR"
    exit 1
fi

# Clean up any existing server on port 8000
echo "Cleaning up existing processes on port 8000..."
fuser -k 8000/tcp 2>/dev/null || true

# Activate virtual environment and run the server
echo "Starting YOLO Drone Server..."
./.venv/bin/python -u server.py
