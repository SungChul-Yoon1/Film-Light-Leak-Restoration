# Experiments shown in the portfolio

## H1 — Remaining image information

```bash
python experiments/information_analysis.py --out outputs/band_correlations.csv
```

Recomputes bandwise Pearson correlation with ground truth for the held-out b05 white example. Input and LaMa are compared within the strong non-transition region, using the same six-band Laplacian decomposition as the study. This example is separate from the earlier eight-source development analysis.

The script also displays the archived relative-information summary. data/information_summary.csv and data/frequency_correlations.csv preserve the original results. Recomputing normalized mutual information across the entire original collection requires private source photos and alignments.

## H2 experiment 1 — Frequency fusion

```bash
python experiments/frequency_fusion.py --out outputs/frequency
```

Recomposes the archived LaMa and DCP predictions for one held-out source using fixed research functions. Candidates include whole-range LaMa, simple fusion B0, C1b and C1e. The original development fusion results are retained in data/frequency_fusion_summary.csv.

## H2 experiment 2 — Independent evaluation

```bash
python evaluation/evaluate.py \
  --prediction outputs/frequency/C1e.png \
  --target data/samples/test_b05_B_neutral/gt.png \
  --input data/samples/test_b05_B_neutral/deg.jpg \
  --masks data/samples/test_b05_B_neutral/masks.npz \
  --out outputs/restoration_metrics.csv

python evaluation/evaluate.py --summary
```

R1_oc is the strong region and transition union excluding the beta >= 0.5 generation core. Normal pixels are outside extent. The summary command aggregates all 132 archived white cases by source and reports the source-level median gain. Image evaluation recomputes one included example. The packaged sample PSNR was checked against its original record.

## H3 experiment 1 — Automatic captions

Requires separately installed LaMa, Klein and Qwen weights plus a CUDA GPU.

```bash
python experiments/reference_ablation.py examples/input.png examples/range_mask.png \
  --core examples/core_mask.png --colour white --comparison caption \
  --out outputs/caption
```

Compares automatic scene caption with the fixed continuation instruction using reference retention in both conditions. The runner verifies identical prefilled images. No model training is performed.

For a small archived synthetic example, compare the included no_vlm.png and F.png.

```bash
python evaluation/evaluate.py \
  --prediction data/samples/test_b08_CB_neutral/F.png \
  --target data/samples/test_b08_CB_neutral/gt.png \
  --input data/samples/test_b08_CB_neutral/deg.jpg \
  --masks data/samples/test_b08_CB_neutral/masks.npz \
  --lpips --out outputs/generation_metrics.csv
```

Both independent experiments use the JPEG-decoded deg.jpg. deg.png is retained for provenance. --lpips uses spatial AlexNet LPIPS and may download pretrained weights.

## H3 experiment 2 — Remove damaged reference tokens

First run the README complete-restoration command to prepare outputs/complete.

```bash
python experiments/reference_removal.py --prepared outputs/complete \
  --out outputs/reference_removal
```

Uses the identical prepared image and prompt for full reference and reference removal. When the generation mask touches one side, a non-overlapping horizontal crop is encoded and original position IDs are retained. Otherwise reference tokens overlapping the generation mask and their position IDs are removed. This ports the original integrated-probe rule to a supplied photo. It is different from the C0 attention-mask implementation.

The original nine development photographs include third-party web photos and are omitted. This command reproduces the intervention on the user-owned example, rather than the specific W03/W09 demonstration images.

## H3 experiment 3 — Selective attention blocking

```bash
python experiments/reference_ablation.py examples/input.png examples/range_mask.png \
  --core examples/core_mask.png --colour white --comparison reference \
  --prompt "A residential street with houses, vegetation, utility poles and sky." \
  --out outputs/reference
```

F retains reference attention. C0 blocks generation-mask reference keys at every block and step. C5 blocks them at blocks 6–10 for the first 25 of 50 steps. Seed 20261223, guidance 4 and strength 1 are fixed. If --prompt is omitted, one automatic caption is shared across F/C0/C5. Token layout and all attention calls are audited.

## Human scores and release checks

evaluation/summarize_ratings.py reaggregates the anonymized rating table. Missing ratings were assigned 1 and counted in the imputed column. Real-photo conclusions are single-evaluator visual preferences.

The packaged synthetic PSNR and LPIPS match archived scores. Attention-hook tests and actual W18 C5 inference passed, including unchanged outside-mask pixels. Diffusers 0.38.0 was installed in an isolated directory for the model test. A complete clean install with the stable PyTorch wheel pair remains unverified. Original research runs used development PyTorch wheels.
