import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from project_config import (PRETRAINED_ENCODER_PATH, RE_MADE_IMAGES_DIR,
                            RETRAINED_MODEL_TEST_DIR, VISUAL_CLASSIFICATION_PATH,
                            ORIGINAL_SSL_SOURCE_DIR, ensure_output_directories)
sys.path.insert(0, str(ORIGINAL_SSL_SOURCE_DIR))

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
import tensorflow.keras.layers as layers
import numpy as np

from retrain_data_preparation import split_and_label_datasets
from augmentations import augmenter
from model_define import NNCLR

# HYPERPARAMETERS
# For the the Dataset
bands = ['g', 'r', 'i', 'z', 'y'] # List of channels (in order) of the image
datasizes = [480, 180, 206] # Final classifier training, validation, and testing sizes

# For augmentation
noise_range = [1,3] # Minimum and maximum values of uniform distribution for noise
jitter_max = 13 # Maximum pixels for jittering image centre
CROP_TO = 96 # Height/width of images after augmentation

# For training
num_epochs = 60 # Number of epochs for retraining linear classifier
labelled_batch_size = 24 # Batch size when retraining classifier

# Model parameters
input_shape = (128, 128, 5) # Shape of images given to the model
encoder_input_shape = (CROP_TO, CROP_TO, input_shape[2]) # Shape of images after augmentations
shuffle_buffer = 5000 # Shuffle buffer for shuffling datasets
temperature = 0.1 # Model temperature parameter
queue_size = 10000 # Number of examples in queue for self-supervised training
AUTOTUNE = tf.data.AUTOTUNE

# For loading pre-trained models and saving models
NNCLR_load_path = PRETRAINED_ENCODER_PATH
save_path = RETRAINED_MODEL_TEST_DIR
classifications_path = VISUAL_CLASSIFICATION_PATH
images_dir = RE_MADE_IMAGES_DIR
ensure_output_directories()

# For retraining
# Load and prepare datasets
labelled_train_dataset, val_dataset, test_dataset, scale = split_and_label_datasets(
    datasizes, classifications_path, labelled_batch_size, shuffle_buffer, images_dir
)

# Instantiate models
# Self-supervised NNCLR model
model = NNCLR(input_shape = input_shape,
              encoder_input_shape = encoder_input_shape, 
              temperature = temperature, 
              queue_size = queue_size,
              scale = scale,
              noise_range = noise_range,
              jitter_max = jitter_max,
              CROP_TO = CROP_TO
              )

# Supervised finetuned classifier
finetuning_model = keras.Sequential(
    [
        layers.Input(shape=input_shape),
        augmenter(input_shape, scale, noise_range, jitter_max, CROP_TO),
        model.encoder,
        layers.Dense(1,activation='sigmoid'),
    ],
    name="finetuning_model",
    )

def train_and_load(model, finetuning_model, num_epochs_sup, save_path, datasets, NNCLR_path = None):
    # Function to load the trained SSL model and retrain the linear classifier
    
    # Extract the datasets
    labelled_train_dataset, val_dataset, test_dataset = datasets
    
    # Load and compile the trained SSL model
    model.encoder = keras.models.load_model(NNCLR_path)
    model.compile(contrastive_optimizer=keras.optimizers.Adam())
    
    # Retrain the linear classifier
    finetuning_model.compile(optimizer=keras.optimizers.Adam(), 
                             loss=keras.losses.BinaryCrossentropy(), 
                             metrics=[keras.metrics.BinaryAccuracy(name="acc")])
    
    finetuned_history = finetuning_model.fit(labelled_train_dataset, 
                                            epochs = num_epochs_sup, 
                                            validation_data = val_dataset,
                                            )
    # Plot the loss and save plot
    plt.figure()
    plt.plot(finetuned_history.history["loss"], label = 'train')
    plt.plot(finetuned_history.history["val_loss"],label = 'validation')
    plt.xlabel('Epochs')
    plt.ylabel('Binary Crossentropy')
    plt.title("Classifier Loss")
    plt.legend(loc='upper right')
    Loss_name = Path(save_path) / "Classifier_Loss.png"
    plt.savefig(Loss_name)

    # Save the training and validation loss arrays
    Train_loss = np.asarray(finetuned_history.history["loss"])
    Train_loss_name = Path(save_path) / "Train_loss.npy"
    np.save(Train_loss_name,Train_loss)

    Val_loss = np.asarray(finetuned_history.history["val_loss"])
    Val_loss_name = Path(save_path) / "Val_loss.npy"
    np.save(Val_loss_name,Val_loss)

    # Save finetuned classifier model
    Model_name = Path(save_path) / "Finetuned_classifier"
    finetuning_model.save(Model_name)
    return

train_and_load(model=model, finetuning_model=finetuning_model, num_epochs=num_epochs, 
               save_path=save_path, datasets=[labelled_train_dataset, val_dataset, test_dataset], NNCLR_path=NNCLR_load_path)
