"""Calculate concentration, asymmetry, and smoothness for re-made images."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from project_config import (  # noqa: E402
    CAS_PARAMETER_PATH,
    RE_MADE_IMAGES_DIR,
    VISUAL_CLASSIFICATION_PATH,
)

from asymmetry import calculate_asymmetry, calculate_background_asymmetry  # noqa: E402
from concentration import calculate_concentration  # noqa: E402
from segmentation import create_segmentation  # noqa: E402
from smoothness import calculate_background_smoothness, calculate_smoothness  # noqa: E402


SAVE_EVERY_N = 2
BACKGROUND_SAMPLES = 100
GALAXY_CENTRE = (63.5, 63.5)
ASYMMETRY_BOUNDS = [(60, 67), (60, 67)]


def load_image_and_segmentation(sgid, images_dir=RE_MADE_IMAGES_DIR):
    """Load one five-band image, sum its bands, and create segmentation maps."""
    image_path = Path(images_dir) / f"final_images_{sgid}_95.npy"
    image = np.load(image_path)
    summed_image = np.sum(image, axis=0)
    segmentation, deblended_segmentation = create_segmentation(summed_image)
    return summed_image, segmentation, deblended_segmentation


def find_asymmetry_centre(image, segmentation):
    """Find the centre that minimises uncorrected rotational asymmetry."""

    def loss(centre):
        asymmetry = calculate_asymmetry(centre, image, segmentation)
        return asymmetry if np.isfinite(asymmetry) else 999.0

    result = minimize(
        loss,
        x0=GALAXY_CENTRE,
        method="Powell",
        bounds=ASYMMETRY_BOUNDS,
    )
    return result.fun, tuple(result.x)


def calculate_image_cas(sgid, images_dir=RE_MADE_IMAGES_DIR):
    """Calculate all CAS values and uncertainties for one image."""
    image, _, segmentation = load_image_and_segmentation(sgid, images_dir)
    if segmentation is None:
        raise ValueError(f"No source segmentation was produced for SGID {sgid}")

    asymmetry_uncorrected, asymmetry_centre = find_asymmetry_centre(
        image, segmentation
    )
    asymmetry_background, asymmetry_error = calculate_background_asymmetry(
        asymmetry_centre,
        image,
        segmentation,
        BACKGROUND_SAMPLES,
    )

    concentration, concentration_error, r20, r80 = calculate_concentration(
        centre=GALAXY_CENTRE,
        image=image,
        segmentation=segmentation,
    )
    smoothness_uncorrected, petrosian_radius = calculate_smoothness(
        GALAXY_CENTRE,
        image=image,
        segmentation=segmentation,
    )
    smoothness_background, smoothness_error = calculate_background_smoothness(
        GALAXY_CENTRE,
        image,
        segmentation,
        BACKGROUND_SAMPLES,
    )

    return {
        "SGID": sgid,
        "C_parameter": concentration,
        "C_error": concentration_error,
        "r_20": r20,
        "r_80": r80,
        "A_uncorrect": asymmetry_uncorrected,
        "A_bkg_avg": asymmetry_background,
        "A_parameter": asymmetry_uncorrected - asymmetry_background,
        "A_error": asymmetry_error,
        "A_Centre": asymmetry_centre,
        "S_parameter": 10 * (smoothness_uncorrected - smoothness_background),
        "S_error": smoothness_error,
        "rp": petrosian_radius,
    }


def save_results(rows, output_path):
    """Append a batch of result rows to the output workbook."""
    output_path = Path(output_path)
    batch = pd.DataFrame(rows)
    if output_path.exists():
        existing = pd.read_excel(output_path)
        batch = pd.concat([existing, batch], ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    batch.to_excel(output_path, index=False)
    return batch


def main(
    classifications_path=VISUAL_CLASSIFICATION_PATH,
    images_dir=RE_MADE_IMAGES_DIR,
    output_path=CAS_PARAMETER_PATH,
):
    """Calculate CAS values, resuming from SGIDs already present in the output."""
    classifications = pd.read_excel(classifications_path)
    if "SGID" not in classifications.columns:
        raise KeyError(f"Missing SGID column in {classifications_path}")

    output_path = Path(output_path)
    if output_path.exists():
        completed = set(pd.read_excel(output_path)["SGID"])
    else:
        completed = set()

    pending_rows = []
    sgids = classifications["SGID"]
    for index, sgid in enumerate(sgids, start=1):
        if sgid in completed:
            print(f"Skipping completed SGID {sgid}")
            continue

        print(f"Processing image {index}/{len(sgids)}, SGID={sgid}")
        pending_rows.append(calculate_image_cas(sgid, images_dir))

        if len(pending_rows) >= SAVE_EVERY_N:
            save_results(pending_rows, output_path)
            print(f"Saved {len(pending_rows)} CAS result rows")
            pending_rows.clear()

    if pending_rows:
        combined = save_results(pending_rows, output_path)
        print(f"Final save completed with {len(combined)} total rows")


if __name__ == "__main__":
    main()
