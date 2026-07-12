"""Rotational asymmetry measurements and background correction."""

import numpy as np
from skimage.transform import rotate


def _central_source_masks(image, segmentation):
    """Return masks for the central source plus background, and source only."""
    central_pixel = np.array([image.shape[0] // 2, image.shape[1] // 2])
    source_id = segmentation.data[central_pixel[0], central_pixel[1]]
    source_and_background = np.where(
        (segmentation.data == source_id) | (segmentation.data == 0), 1, 0
    )
    source_only = np.where(segmentation.data == source_id, 1, 0)
    return source_and_background, source_only


def calculate_asymmetry(centre, image, segmentation):
    """Calculate uncorrected 180-degree rotational asymmetry."""
    mask, _ = _central_source_masks(image, segmentation)
    rotated_image = rotate(
        image,
        180,
        center=centre,
        order=1,
        mode="reflect",
        preserve_range=True,
    )
    rotated_mask = rotate(
        mask,
        180,
        center=centre,
        order=0,
        mode="reflect",
        preserve_range=True,
    ).astype(int)
    combined_mask = np.logical_and(mask, rotated_mask).astype(int)
    residual = np.abs(image - rotated_image) * combined_mask
    return np.sum(residual) / np.sum(image * mask)


def calculate_background_asymmetry(
    centre, image, segmentation, sample_count
):
    """Estimate the mean background asymmetry and its standard deviation."""
    source_and_background, source_only = _central_source_masks(image, segmentation)
    image_masked = image * source_and_background
    background_values = image[segmentation.data == 0].ravel()
    values = []

    for _ in range(sample_count):
        noise_image = image.copy()
        noise_image[source_only == 1] = np.random.choice(
            background_values,
            size=np.sum(source_only),
            replace=True,
        )
        rotated_noise = rotate(
            noise_image,
            180,
            center=centre,
            order=1,
            mode="reflect",
            preserve_range=True,
        )
        rotated_mask = rotate(
            source_and_background,
            180,
            center=centre,
            order=0,
            mode="reflect",
            preserve_range=True,
        ).astype(int)
        combined_mask = np.logical_and(
            source_and_background, rotated_mask
        ).astype(int)
        residual = np.abs(noise_image - rotated_noise) * combined_mask
        values.append(np.sum(residual) / np.sum(image_masked))

    return np.mean(values), np.std(values)
