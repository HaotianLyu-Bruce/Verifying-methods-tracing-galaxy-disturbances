"""Check required handover files without loading the large image arrays."""

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from project_config import (  # noqa: E402
    CAS_PARAMETER_PATH,
    FINAL_TEST_DIR,
    ORIGINAL_CLASSIFIER_PATH,
    PRETRAINED_ENCODER_PATH,
    RE_MADE_IMAGES_DIR,
    RETRAINED_CLASSIFIER_PATH,
    TOTAL_IMAGES_PDF_PATH,
    VISUAL_CLASSIFICATION_PATH,
)


def check_saved_model(path: Path) -> list[str]:
    required = [
        path / "saved_model.pb",
        path / "variables" / "variables.index",
        path / "variables" / "variables.data-00000-of-00001",
    ]
    return [str(item.relative_to(PROJECT_ROOT)) for item in required if not item.exists()]


def main() -> int:
    missing: list[str] = []

    for data_file in (VISUAL_CLASSIFICATION_PATH, CAS_PARAMETER_PATH, TOTAL_IMAGES_PDF_PATH):
        if not data_file.exists():
            missing.append(str(data_file.relative_to(PROJECT_ROOT)))

    for model in (
        PRETRAINED_ENCODER_PATH,
        ORIGINAL_CLASSIFIER_PATH,
        RETRAINED_CLASSIFIER_PATH,
    ):
        missing.extend(check_saved_model(model))

    for filename in ("PRE.npy", "FPR.npy", "TPR.npy", "Thresholds.npy"):
        path = FINAL_TEST_DIR / filename
        if not path.exists():
            missing.append(str(path.relative_to(PROJECT_ROOT)))

    missing_images: list[str] = []
    if VISUAL_CLASSIFICATION_PATH.exists():
        frame = pd.read_excel(VISUAL_CLASSIFICATION_PATH)
        if "SGID" not in frame.columns:
            missing.append("data/visual_classification_v1.xlsx: missing SGID column")
        else:
            for sgid in frame["SGID"]:
                path = RE_MADE_IMAGES_DIR / f"final_images_{sgid}_95.npy"
                if not path.exists():
                    missing_images.append(path.name)

    if missing:
        print("Missing required handover files:")
        for item in missing:
            print(f"  - {item}")

    if missing_images:
        print(
            f"Missing {len(missing_images)} re-made image files in "
            f"{RE_MADE_IMAGES_DIR.relative_to(PROJECT_ROOT)}/"
        )
        for item in missing_images[:10]:
            print(f"  - {item}")
        if len(missing_images) > 10:
            print(f"  ... and {len(missing_images) - 10} more")

    if missing or missing_images:
        return 1

    print("Handover check passed: tables, models, results, and re-made images are complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
