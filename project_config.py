"""Central paths for the handover project."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RE_MADE_IMAGES_DIR = DATA_DIR / "re-made_images"
ORIGINAL_SSL_DATASETS_DIR = DATA_DIR / "original_ssl_datasets"
VISUAL_CLASSIFICATION_PATH = DATA_DIR / "visual_classification_v1.xlsx"
CAS_PARAMETER_PATH = DATA_DIR / "CAS_parameter_recalculate_7_1.xlsx"
TOTAL_IMAGES_PDF_PATH = DATA_DIR / "totalimages.pdf"

MODELS_DIR = PROJECT_ROOT / "models"
PRETRAINED_ENCODER_PATH = MODELS_DIR / "pretrained_encoder"
ORIGINAL_CLASSIFIER_PATH = MODELS_DIR / "original_classifier"
RETRAINED_CLASSIFIER_PATH = MODELS_DIR / "retrained_classifier"

RESULTS_DIR = PROJECT_ROOT / "results"
FINAL_TEST_DIR = RESULTS_DIR / "final_test"
RETRAINED_MODEL_TEST_DIR = RESULTS_DIR / "retrained_model_test"
PREDICTION_960_DIR = RESULTS_DIR / "prediction_960"
ORIGINAL_MODEL_TEST_DIR = RESULTS_DIR / "original_model_test"
FIGURES_DIR = RESULTS_DIR / "figures"

ORIGINAL_SSL_SOURCE_DIR = PROJECT_ROOT / "src" / "original_ssl"


def ensure_output_directories() -> None:
    """Create directories written to by the supplied scripts."""
    for path in (RESULTS_DIR, FINAL_TEST_DIR, RETRAINED_MODEL_TEST_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
