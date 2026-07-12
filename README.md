# Tidalsaurus Development Handover Package

This lightweight package was extracted from the original workspace for continued development. It preserves the original SSL code, classifier retraining workflow, pretrained models, final classifier, result arrays, and final analysis notebook. Large image datasets are not included.

## Directory structure

```text
Tidalsaurus_handover/
├── project_config.py                 # Central path configuration
├── requirements.txt
├── data/
│   ├── re-made_images/               # Extract the original mock_images data here
│   ├── original_ssl_datasets/        # Optional original SSL datasets
│   ├── totalimages.pdf                # Re-made image visualisation used for visual classification
│   ├── visual_classification_v1.xlsx
│   └── CAS_parameter_recalculate_7_1.xlsx
├── models/
│   ├── pretrained_encoder/           # Original NNCLR encoder
│   ├── original_classifier/          # Original classifier
│   └── retrained_classifier/         # Final retrained classifier
├── src/
│   ├── original_ssl/                 # Original Tidalsaurus code
│   └── classifier_retraining/        # New training, testing, and prediction code
├── notebooks/final_analysis.ipynb    # Final analysis
├── results/
│   ├── final_test/                    # Final 960-object predictions
│   ├── retrained_model_test/          # Best-model test results
│   ├── prediction_960/                # Final 960-object prediction comparison
│   ├── original_model_test/           # Original-classifier comparison
│   └── figures/                       # Final figures
└── scripts/check_handover.py          # Integrity check
```

## 1. Environment setup

Python 3.9 is recommended. Use an isolated environment because the project depends on older package versions.

```bash
cd Tidalsaurus_handover
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Older TensorFlow releases may need a dedicated compatibility environment on Apple Silicon. If installation fails, use Linux/x86_64, Conda, or the original project environment. The final results notebook does not load a model and mainly requires NumPy, Pandas, SciPy, scikit-learn, Matplotlib, and Excel support.

## 2. Extracting the re-made images

The original `mock_images` dataset is labelled **re-made images** in this package. Extract its archive contents into:

```text
Tidalsaurus_handover/data/re-made_images/
```

Correct:

```text
data/re-made_images/final_images_<SGID>_95.npy
```

Incorrect:

```text
data/re-made_images/mock_images/final_images_<SGID>_95.npy
```

Do not leave an extra nested `mock_images` directory. Each filename's `SGID` must match the `SGID` column in `data/visual_classification_v1.xlsx`. See `data/re-made_images/README.md`.

`data/totalimages.pdf` is a visualisation catalogue generated from the re-made images. It was used to inspect the galaxies and produce the classifications recorded in `data/visual_classification_v1.xlsx`. Keep the PDF, classification spreadsheet, and re-made images together as the provenance chain for the visual labels:

```text
re-made images → totalimages.pdf → visual inspection → visual_classification_v1.xlsx
```

## 3. Optional original SSL data

This data is only needed to retrain the NNCLR encoder or reproduce the original project tests. Extract it as:

```text
data/original_ssl_datasets/Unlabelled_ds/
data/original_ssl_datasets/Tidal_ds/
```

If the downloaded directories have different names, update `splits` in `src/original_ssl/training.py` and `src/original_ssl/model_testing.py`. The new classifier workflow and final analysis do not require this approximately 14 GB dataset.

## 4. Integrity check

After extracting the re-made images, run:

```bash
python scripts/check_handover.py
```

This verifies that every SGID has a corresponding `.npy` file and that the three models and final result arrays are complete.

## 5. Main entry points

Run all commands from the `Tidalsaurus_handover/` root.

Retrain the classifier:

```bash
python src/classifier_retraining/retrainingClassifier.py
```

The final classifier was trained with the sequential split `[480, 180, 206]`: 480 training images, 180 validation images, and 206 test images. The split depends on Excel row order, so do not reorder rows or alter the index. A new model is written to `results/retrained_model_test/Finetuned_classifier/`. After validating it, manually replace `models/retrained_classifier/` if appropriate. This avoids overwriting the delivered final model accidentally.

Test the delivered classifier:

```bash
python src/classifier_retraining/test_retrained_model.py
```

Generate predictions and ROC results for the final 960 objects:

```bash
python src/classifier_retraining/prediction.py
```

Open the final analysis:

```bash
jupyter lab notebooks/final_analysis.ipynb
```

The notebook reads paths from `project_config.py` and writes figures to `results/figures/`. The final prediction sample contains the last 960 objects, stored in `results/prediction_960/`. The complete sequential division is therefore 480 training, 180 validation, 206 testing, and 960 prediction objects, for a total of 1,826 objects.

## 6. Path management

Do not add hard-coded paths across multiple scripts. When relocating data, models, or results, edit only `project_config.py`. Key settings are:

- `RE_MADE_IMAGES_DIR`: re-made images;
- `PRETRAINED_ENCODER_PATH`: NNCLR encoder;
- `RETRAINED_CLASSIFIER_PATH`: final retrained classifier;
- `FINAL_TEST_DIR`: final 960-object results;
- `FIGURES_DIR`: notebook figure output.

## 7. Excluded historical material

This package excludes duplicate notebooks, other training runs, the approximately 14 GB original datasets, several 0.5–1.1 GB intermediate arrays, and exploratory figures. These are not part of the final reproduction path. If a full audit is required, archive them separately from the original workspace.
