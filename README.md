# Structure-Aware Restoration of Analog Film Light Leaks

A small research code release for restoring partially visible image structure and generating content inside user-selected loss regions.

**Method** — white leaks use frequency fusion and transmission-based detail amplification. Red leaks use G/B-to-R regression fitted outside the leak mask. A user-selected core is completed with FLUX.2 Klein, optionally guided by a Qwen caption. Reference attention supports F, C0 and C5. The pipeline saves the result, generation weights and run metadata.

## Results

- White synthetic test — 132 images from 11 held-out source photographs. Median source-averaged PSNR gain over degraded inputs was **4.26 dB** in the partially obscured region, with improvement on 10/11 sources.
- The proposed correction did not meet the preregistered superiority criterion against simple frequency fusion.
- Selective reference blocking improved core LPIPS over reference retention in 15/22 synthetic cases from the same 11 sources, while PSNR decreased in both degradation groups.
- New real-photo evaluation used 24 images and one evaluator. Missing scores were assigned 1 in 201/495 rating fields.

See [archived reports](reports/) and [experiment instructions](docs/experiments.md). Real collected web photos are omitted from this release. Sample film photographs belong to the researcher.

## Install

Use Python 3.12 and a CUDA GPU for model inference.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The research environment used an NVIDIA RTX A5000 with 24 GB VRAM. Requirements use the stable PyTorch 2.7.1 / torchvision 0.22.1 pair. Original runs used development wheels of 2.7.0 / 0.22.0. All dependency versions are recorded in the original results, and hardware or library changes can affect generated pixels.

Install model files as described in [models/README.md](models/README.md). Weights are downloaded separately under their upstream terms.

## Restore one photo

White pixels in a mask designate its region. Input and masks must have the same dimensions. The core must lie inside the range. Processing uses a short side of at most 512 pixels.

```bash
# Signal-based white restoration
python src/restore.py examples/input.png examples/range_mask.png \
  --colour white --out outputs/white

# Restore and generate with selective reference blocking
python src/restore.py examples/input.png examples/range_mask.png \
  --colour white --core examples/core_mask.png --arm C5 \
  --prompt "A residential street with houses, vegetation, utility poles and sky." \
  --out outputs/complete
```

Omit --prompt to obtain an automatic caption with Qwen. --fixed-prompt uses the shared scene-continuation instruction alone. For red regression set --colour red. Output directories must be new or empty.

Outputs include final.png, generated_map.png and meta.json. The supplied examples/restored.png was generated with this public pipeline and the C5 command above. Newly generated scene content has no verified real-world ground truth.

## Inspect or replay experiments

These commands use included user-owned samples and cached outputs. They require no model weights and run on CPU.

```bash
python experiments/frequency_fusion.py --out outputs/frequency
python experiments/information_analysis.py --out outputs/band_correlations.csv
python evaluation/evaluate.py --summary
python evaluation/summarize_ratings.py
python src/check_pipeline.py
```

For metric calculation, caption comparison and reference ablation, see [docs/experiments.md](docs/experiments.md). The small data pack contains representative examples. Full archived score tables are included for source-level aggregation. Rebuilding every historical dataset or exploratory experiment requires the original private data.

## Files

- src/ — restoration, model conditioning, finishing and integrity checks
- experiments/ — information analysis, frequency replay and reference/caption comparison
- evaluation/ — image metrics and archived result aggregation
- examples/ — user-owned photo, masks and archived output
- data/ — score tables and small user-owned reproducibility samples
- reports/ — final evaluation reports
- third_party/ — archived upstream Klein inpainting implementation and its license

## Acknowledgements

This work uses [LaMa](https://github.com/advimman/lama), [FLUX.2](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), [Diffusers](https://github.com/huggingface/diffusers), and [LPIPS](https://github.com/richzhang/PerceptualSimilarity). Third-party terms are described in [third_party/README.md](third_party/README.md).
