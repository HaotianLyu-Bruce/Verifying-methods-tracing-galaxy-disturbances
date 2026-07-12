"""Concentration measurements based on enclosed source flux."""

import numpy as np


def find_flux_radius(image, segmentation, centre, flux_fraction):
    """Find the radius enclosing a requested fraction of central-source flux."""
    central_pixel = np.array([image.shape[0] // 2, image.shape[1] // 2])
    source_id = segmentation.data[central_pixel[0], central_pixel[1]]
    mask = np.where(segmentation.data == source_id, 1, 0)
    masked_image = image * mask
    total_flux = np.sum(masked_image)

    y, x = np.indices(image.shape)
    distance_map = np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2)
    image_flat = masked_image.ravel()
    distance_flat = distance_map.ravel()
    order = np.argsort(distance_flat)
    sorted_flux = image_flat[order]
    sorted_distance = distance_flat[order]
    unique_distances = np.unique(sorted_distance)
    unique_distances = unique_distances[unique_distances != 0]

    cumulative_flux = [
        np.sum(sorted_flux[sorted_distance < radius])
        for radius in unique_distances
    ]
    radius_index = np.searchsorted(cumulative_flux, flux_fraction * total_flux)
    if radius_index >= len(unique_distances):
        raise ValueError(f"Could not find radius enclosing {flux_fraction:.0%} of flux")

    radius = unique_distances[radius_index]
    if radius_index > 0:
        radius_error = (
            unique_distances[radius_index] - unique_distances[radius_index - 1]
        ) / 2
    else:
        radius_error = 0.0
    return radius, abs(radius_error)


def calculate_concentration(centre, image, segmentation):
    """Calculate C = 5 log10(r80/r20) and its propagated uncertainty."""
    r20, r20_error = find_flux_radius(image, segmentation, centre, 0.2)
    r80, r80_error = find_flux_radius(image, segmentation, centre, 0.8)
    concentration = 5 * np.log10(r80 / r20)
    concentration_error = concentration * np.sqrt(
        (r80_error / r80) ** 2 + (r20_error / r20) ** 2
    )
    return concentration, concentration_error, r20, r80
