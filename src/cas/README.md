# CAS Calculation Code

This directory contains the complete code used to calculate concentration (C), asymmetry (A), and smoothness (S) for the re-made images.

## Files

- `calculate_cas.py`: batch pipeline, path configuration, resume support, and Excel output;
- `segmentation.py`: source detection and deblended segmentation;
- `concentration.py`: enclosed-flux radii and concentration;
- `asymmetry.py`: rotational asymmetry and background correction;
- `smoothness.py`: Petrosian radius, smoothness, and background correction.

The old `classified_sample` path referred to the same image collection previously called `mock_images`. In this handover package it is consistently named `data/re-made_images/`.

Run the complete calculation from the repository root:

```bash
python src/cas/calculate_cas.py
```

The script reads SGIDs from `data/visual_classification_v1.xlsx`, loads images named `data/re-made_images/final_images_<SGID>_95.npy`, and writes or resumes `data/CAS_parameter_recalculate_7_1.xlsx`.

The calculation uses random background resampling for A and S corrections. Results may vary slightly between independent runs unless both Python and NumPy random-number generators are seeded before calling the pipeline.
