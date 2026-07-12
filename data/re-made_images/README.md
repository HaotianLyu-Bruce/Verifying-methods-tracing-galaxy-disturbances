# Re-made Images Data Location

This directory stores the regenerated simulated image data. It was named `mock_images` in the original workspace and is consistently called **re-made images** in this handover package. The large image files are not included in the lightweight package.

Extract the data archive directly into this directory. Files must appear at this level rather than inside another nested directory:

```text
data/re-made_images/
├── final_images_5_95.npy
├── final_images_53_95.npy
├── final_images_<SGID>_95.npy
└── ...
```

Each `SGID` comes from the `SGID` column in `../visual_classification_v1.xlsx`. The training and prediction code uses this filename pattern:

```text
final_images_{SGID}_95.npy
```

The catalogue `../totalimages.pdf` visualises these re-made images and was used to create the labels in `../visual_classification_v1.xlsx` through visual inspection.

After extraction, run the integrity check from the project root:

```bash
python scripts/check_handover.py
```
