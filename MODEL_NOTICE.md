# Model and Runtime Notice

This repository does not include base-model weights.

The runtime uses these upstream models:

- `Qwen/Qwen2.5-7B-Instruct` for SQL generation.
- `Qwen/Qwen3.5-0.8B` for the optional answer-style selector.

Review and follow the upstream model licenses, acceptable-use terms, and any
ModelScope account or regional requirements before downloading or deploying
the models.

The project-specific Qwen2.5 v5 LoRA adapter is distributed separately as a
GitHub Release asset. The repository tracks only its configuration. The
one-click startup script asks for confirmation before downloading either a
base model or the adapter, and it verifies the adapter archive checksum when a
checksum asset is available.

Local serving uses loopback OpenAI-compatible vLLM endpoints and does not
require an API credential. The verified single-GPU profile used an NVIDIA A10
24GB with the inventory recorded in `requirements-cloud-a10.freeze.txt`.
That file documents a working image; it is not a command to reinstall the GPU
stack. Torch, CUDA, Transformers, PEFT, and vLLM versions must remain mutually
compatible.

Model files are intentionally excluded from Git. Do not commit downloaded
snapshots, caches, or generated model artifacts.
