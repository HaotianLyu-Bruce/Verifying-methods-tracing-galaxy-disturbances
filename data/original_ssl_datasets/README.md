# Original SSL Data Location

This directory is only required when retraining or testing the original Tidalsaurus SSL workflow. The large original dataset is not included in the lightweight package.

Obtain the `Datasets` content from the original project Zenodo archive and extract the TensorFlow dataset directories here. The original scripts currently expect:

```text
data/original_ssl_datasets/
├── Unlabelled_ds/
└── Tidal_ds/
```

If the downloaded data uses different directory names, such as `No_tidal` or `Tidal_ds_no_dup`, verify their meaning and update:

```python
# src/original_ssl/training.py
# src/original_ssl/model_testing.py
splits = ['Unlabelled_ds', 'Tidal_ds']
```

This dataset is not required to reproduce the new classifier workflow, run predictions, or execute the final analysis notebook.
