# Model setup

Download separately and retain upstream model terms.

- models/big-lama.pt — TorchScript big-LaMa checkpoint used by the original LaMa inference interface. The script calls the model with image and mask tensors. A different checkpoint format requires conversion. See https://github.com/advimman/lama
- models/klein/ — Diffusers-format black-forest-labs/FLUX.2-klein-base-4B. See https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B
- models/qwen/ — Qwen/Qwen2.5-VL-7B-Instruct. Required only for automatic captions. See https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct

Models are loaded from these local directories. LPIPS separately uses pretrained AlexNet weights. Cached CPU sample replay does not load the restoration or generation models.
