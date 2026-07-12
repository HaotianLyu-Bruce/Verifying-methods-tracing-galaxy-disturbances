"""Source detection and deblended segmentation for re-made images."""

from astropy.convolution import Gaussian2DKernel, convolve
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import deblend_sources, detect_sources, detect_threshold


def create_segmentation(image):
    """Create initial and deblended source-segmentation maps."""
    background = Background2D(
        image,
        (30, 30),
        filter_size=(3, 3),
        bkg_estimator=MedianBackground(),
    )
    threshold = detect_threshold(image, 1.1, background=background.background)

    kernel = Gaussian2DKernel(5, x_size=5, y_size=5)
    kernel.normalize()
    convolved_image = convolve(image, kernel)
    segmentation = detect_sources(convolved_image, threshold, npixels=8)
    if segmentation is None:
        return None, None

    deblended = deblend_sources(
        convolved_image,
        segmentation,
        npixels=8,
        nlevels=1,
        mode="exponential",
        progress_bar=False,
    )
    return segmentation, deblended
