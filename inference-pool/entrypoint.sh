#!/bin/bash
set -e

echo "Starting Ollama server..."
ollama serve &

echo "Waiting for Ollama to start..."
until bash -c "echo > /dev/tcp/localhost/11434" 2>/dev/null; do
    sleep 1
done
echo "Ollama is running."

MODEL="${OLLAMA_MODEL:-smollm2:360m}"
echo "Pulling model '$MODEL' (skips download if already present)..."
ollama pull "$MODEL"
echo "Model '$MODEL' ready."

echo "Ready to serve. Model: $MODEL"
wait
