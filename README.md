cat << 'EOF' > README.md
# Local Image Generator (`sd-turbo`)

A lightweight Python script running `stabilityai/sd-turbo` locally on Apple Silicon (M1) using Hugging Face `diffusers` and PyTorch (`mps`).

## Setup & Run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install diffusers transformers accelerate torch
python generate.py