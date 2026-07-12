"""Petrosian-radius and smoothness measurements."""

import random

import numpy as np
from scipy.ndimage import uniform_filter


def _central_source_mask(image, segmentation):
    """Return a binary mask selecting the source at the image centre."""
    central_pixel = np.array([image.shape[0] // 2, image.shape[1] // 2])
    source_id = segmentation.data[central_pixel[0], central_pixel[1]]
    return np.where(segmentation.data == source_id, 1, 0)


def calculate_petrosian_radius(centre, image, segmentation, eta_target=0.2):
    """Find the radius where the Petrosian ratio is closest to eta_target."""
    mask = _central_source_mask(image, segmentation)
    masked_image = image * mask

    y, x = np.indices(image.shape)
    distance_map = np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2) * mask
    image_flat = masked_image.ravel()
    distance_flat = distance_map.ravel()
    order = np.argsort(distance_flat)
    sorted_flux = image_flat[order]
    sorted_distance = distance_flat[order]
    unique_distances = np.unique(sorted_distance)
    unique_distances = unique_distances[unique_distances != 0]

    surface_brightness = []
    cumulative_flux = []
    cumulative_pixels = []
    for radius in unique_distances:
        pixels_at_radius = sorted_flux[sorted_distance == radius]
        surface_brightness.append(np.sum(pixels_at_radius) / len(pixels_at_radius))
        cumulative_flux.append(np.sum(sorted_flux[sorted_distance < radius]))
        cumulative_pixels.append(np.sum(sorted_distance < radius))

    surface_brightness = np.asarray(surface_brightness)
    cumulative_flux = np.asarray(cumulative_flux)
    cumulative_pixels = np.asarray(cumulative_pixels)
    has_pixels = cumulative_pixels > 0
    average_brightness = cumulative_flux[has_pixels] / cumulative_pixels[has_pixels]
    positive_brightness = average_brightness > 0
    eta = (
        surface_brightness[has_pixels][positive_brightness]
        / average_brightness[positive_brightness]
    )
    valid_distances = unique_distances[has_pixels][positive_brightness]
    return valid_distances[np.argmin(np.abs(eta - eta_target))]


def calculate_smoothness(centre, image, segmentation):
    """Calculate uncorrected smoothness and the Petrosian radius."""
    petrosian_radius = calculate_petrosian_radius(centre, image, segmentation)
    kernel_size = max(1, int(0.3 * petrosian_radius))
    mask = _central_source_mask(image, segmentation)
    masked_image = image * mask
    smoothed = uniform_filter(masked_image, size=kernel_size) * mask
    residual = masked_image - smoothed
    return np.sum(residual) / np.sum(masked_image), petrosian_radius


def calculate_background_smoothness(
    centre, image, segmentation, sample_count
):
    """Estimate mean background smoothness and its standard deviation."""
    petrosian_radius = calculate_petrosian_radius(centre, image, segmentation)
    kernel_size = max(1, int(0.3 * petrosian_radius))
    mask = _central_source_mask(image, segmentation)
    masked_image = image * mask
    background_values = image[segmentation.data == 0].ravel()
    background_values = background_values[background_values != 0]
    if len(background_values) == 0:
        raise ValueError("No non-zero background pixels are available")

    values = []
    source_locations = np.argwhere(mask == 1)
    for _ in range(sample_count):
        noise_image = mask.astype(float)
        for row, column in source_locations:
            noise_image[row, column] = background_values[
                random.randint(0, len(background_values) - 1)
            ]
        smoothed = uniform_filter(noise_image, size=kernel_size) * mask
        residual = noise_image - smoothed
        values.append(np.sum(residual) / np.sum(masked_image))

    return np.mean(values), np.std(values)
