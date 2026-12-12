# Blueberry-SSC-Prediction

This repository accompanies the manuscript **Explainable Deep Learning for Non-Destructive Blueberry Quality Detection: Spectral Feature Attribution and Interpretation**.

It provides processed spectral datasets (256 MI-selected SG first-derivative features), trained model weights (`weight.pth`), and evaluation code for blueberry soluble solids content (SSC) prediction.

## Usage

Keep all files in the same directory and set `ROOT = Path(__file__).resolve().parent` in the evaluation script if necessary.

```bash
pip install -r requirements.txt
python MS_CBAM_2DCNN_evaluate.py
```

Standardization is fitted using only the calibration set. No retraining or separate scaler files are required. Results are saved to `MS_CBAM_2DCNN_metrics.csv`.

## Results

| Dataset | Samples | R² | RMSE (°Brix) | RPD |
| --- | ---: | ---: | ---: | ---: |
| Calibration set | 335 | 0.9373 | 0.2752 | 3.9982 |
| Prediction set | 84 | 0.8870 | 0.3927 | 2.9930 |
| Additional evaluation set | 30 | 0.8861 | 0.6705 | 3.0142 |

The original prediction set was used for model-configuration selection. The additional samples provide supplementary evaluation under the investigated conditions. This repository reproduces the selected model's evaluation, not the full training pipeline.

