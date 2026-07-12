# Comparison and Verification Methods to Trace Interaction-Driven Disturbances in Galaxies

**Short project title:** *Verifying Methods Tracing Galaxy Disturbances*

This repository contains the code, trained models, measurements, visual classifications, and analysis products used to compare two methods for identifying interaction-driven disturbances in galaxies:

1. a self-supervised learning (SSL) approach based on the Tidalsaurus NNCLR encoder and a retrained linear classifier; and
2. the classical concentration-asymmetry-smoothness (CAS) morphological approach.

Visual classifications provide the common reference labels used to evaluate and compare SSL classifier scores and CAS measurements. The repository includes the reproducible analysis chain from the re-made galaxy images to visual labels, CAS parameters, SSL predictions, performance metrics, and comparison figures. The large re-made image dataset is distributed separately and is not committed to this repository.

## Method comparison

```text
Re-made galaxy images
        │
        ├── Visual inspection → visual classification reference labels
        │
        ├── Pretrained NNCLR encoder + retrained classifier → SSL scores
        │
        └── Segmentation + C/A/S calculation → CAS parameters
                                                        │
Visual labels + SSL scores + CAS parameters ────────────┘
        ↓
Final comparative analysis, ROC curves, metrics, and figures
```

The final classifier uses 480 training images, 180 validation images, and 206 test images. The remaining 960 objects form the final prediction and method-comparison sample, giving 1,826 visually classified objects in total.

## Publication

This repository accompanies the following paper:

> Haotian Lyu, Sarah Brough, Aman Khalid, Alice Desmons, and Elizaveta Sazonova, “Comparison and verification methods to trace interaction-driven disturbances in galaxies,” *Monthly Notices of the Royal Astronomical Society* (2026), [doi:10.1093/mnras/stag865](https://doi.org/10.1093/mnras/stag865).

The published paper is included at [`paper/stag865.pdf`](paper/stag865.pdf). When using the code, trained models, CAS measurements, visual classifications, or derived results from this repository, please cite the paper above.

## Repository contents

- original Tidalsaurus SSL architecture and testing code;
- the pretrained NNCLR encoder and original classifier;
- the final classifier retrained on 480 visually classified re-made images;
- classifier training, testing, and 960-object prediction code;
- the complete CAS calculation pipeline and final CAS workbook;
- visual classification results and the PDF catalogue used for inspection;
- saved SSL predictions, ROC arrays, metrics, and figures;
- the final notebook comparing SSL, CAS, and visual classifications.

## Directory structure

```text
Verifying-methods-tracing-galaxy-disturbances/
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
├── paper/
│   └── stag865.pdf                    # Published MNRAS paper
├── src/
│   ├── original_ssl/                 # Original Tidalsaurus code
│   ├── classifier_retraining/        # New training, testing, and prediction code
│   └── cas/                          # CAS parameter calculation pipeline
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
cd Verifying-methods-tracing-galaxy-disturbances
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Older TensorFlow releases may need a dedicated compatibility environment on Apple Silicon. If installation fails, use Linux/x86_64, Conda, or the original project environment. The final results notebook does not load a model and mainly requires NumPy, Pandas, SciPy, scikit-learn, Matplotlib, and Excel support.

## 2. Extracting the re-made images

The original `mock_images` dataset is labelled **re-made images** in this package. Extract its archive contents into:

```text
Verifying-methods-tracing-galaxy-disturbances/data/re-made_images/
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

## 5. CAS parameter calculation

The complete code used to produce `data/CAS_parameter_recalculate_7_1.xlsx` is included in `src/cas/`. The former `classified_sample` input path referred to the same image collection previously named `mock_images`; both are now consistently represented by `data/re-made_images/`.

Run the CAS calculation from the repository root:

```bash
python src/cas/calculate_cas.py
```

The pipeline performs source segmentation and then calculates concentration, rotational asymmetry, smoothness, and their background or propagated uncertainties. It resumes by skipping SGIDs already present in `data/CAS_parameter_recalculate_7_1.xlsx`. To calculate all rows from scratch, first move the existing workbook to a backup location. See `src/cas/README.md` for the file-level description.

## 6. Main classifier entry points

Run all commands from the `Verifying-methods-tracing-galaxy-disturbances/` root.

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

## 7. Path management

Do not add hard-coded paths across multiple scripts. When relocating data, models, or results, edit only `project_config.py`. Key settings are:

- `RE_MADE_IMAGES_DIR`: re-made images;
- `PRETRAINED_ENCODER_PATH`: NNCLR encoder;
- `RETRAINED_CLASSIFIER_PATH`: final retrained classifier;
- `FINAL_TEST_DIR`: final 960-object results;
- `FIGURES_DIR`: notebook figure output.

## 8. Excluded historical material

This package excludes duplicate notebooks, other training runs, the approximately 14 GB original datasets, several 0.5–1.1 GB intermediate arrays, and exploratory figures. These are not part of the final reproduction path. If a full audit is required, archive them separately from the original workspace.
