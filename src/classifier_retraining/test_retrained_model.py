import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from project_config import (PRETRAINED_ENCODER_PATH, RE_MADE_IMAGES_DIR,
                            RETRAINED_CLASSIFIER_PATH, RETRAINED_MODEL_TEST_DIR,
                            VISUAL_CLASSIFICATION_PATH, ORIGINAL_SSL_SOURCE_DIR,
                            ensure_output_directories)
sys.path.insert(0, str(ORIGINAL_SSL_SOURCE_DIR))
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
import tensorflow.keras.layers as layers
from sklearn.metrics import roc_curve
from sklearn.metrics import auc
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix

from augmentations import augmenter
from model_define import NNCLR
from retrain_data_preparation import split_and_label_datasets

# HYPERPARAMETERS
# For the the Dataset
bands = ['g', 'r', 'i', 'z', 'y'] # List of channels (in order) of the image
datasizes = [480, 180, 206] # Final classifier training, validation, and testing sizes

# For augmentation
noise_range = [1,3] # Minimum and maximum values of uniform distribution for noise
jitter_max = 13 # Maximum pixels for jittering image centre
CROP_TO = 96 # Height/width of images after augmentation

# For training
labelled_batch_size = 24 # Batch size when training classifier

# Model parameters
input_shape = (128, 128, 5) # Shape of images given to the model
encoder_input_shape = (CROP_TO, CROP_TO, input_shape[2]) # Shape of images after augmentations
shuffle_buffer = 5000 # Shuffle buffer for shuffling datasets
temperature = 0.1 # Model temperature parameter
queue_size = 10000 # Number of examples in queue for self-supervised training
AUTOTUNE = tf.data.AUTOTUNE

# For loading trained models and saving results
NNCLR_load_path = str(PRETRAINED_ENCODER_PATH)
save_path = str(RETRAINED_MODEL_TEST_DIR)
Classifier_load_path = str(RETRAINED_CLASSIFIER_PATH)
classifications_path = VISUAL_CLASSIFICATION_PATH
images_dir = RE_MADE_IMAGES_DIR
ensure_output_directories()

# For retraining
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

def test_model(model, finetuning_model, save_path, NNCLR_path, Classifier_path, datasets):
    # Function to test the performance of model with pre-trained SSL model and retrained classifier
    
    # Extract the data
    labelled_train_dataset, val_dataset, test_dataset = datasets

    # Load the saved self-supervised NNCLR model
    model.encoder = keras.models.load_model(NNCLR_path)
    # Compile model
    model.compile(contrastive_optimizer=keras.optimizers.Adam())

    # Load the saved retrained supervised finetuned classifier
    finetuning_model = keras.models.load_model(Classifier_path)
    # Compile the retrained supervised finetuned classifier
    finetuning_model.compile(optimizer=keras.optimizers.Adam(), 
                             loss=keras.losses.BinaryCrossentropy(), 
                             metrics=[keras.metrics.BinaryAccuracy(name="acc")])
    
    # Extract images and labels from testing dataset
    for images, labels in test_dataset:
        numpy_images = images.numpy()
        numpy_labels = labels.numpy()
    
    # Apply model to testing set
    predictions  = finetuning_model.predict(numpy_images).ravel()
    fpr, tpr, thresholds = roc_curve(numpy_labels, predictions)
    
    # Calculate the all the metrics
    AUC = auc(fpr, tpr)

    index = np.searchsorted(fpr, 0.20)
    current_prediction = (predictions >= thresholds[index]).astype(int)

    [tn, fp], [fn, tp] = confusion_matrix(numpy_labels, current_prediction)
    accuracy = accuracy_score(numpy_labels, current_prediction)
    precision = precision_score(numpy_labels, current_prediction)
    recall = recall_score(numpy_labels, current_prediction)
    f1 = f1_score(numpy_labels, current_prediction)

    list_metric = [tn, fp, fn, tp, accuracy, precision, recall, f1, AUC, index]
    numpy_metric = np.array(list_metric)

    #Save FPR, TPR, Thresholds Arrays, and all the metrics.
    FPR = save_path+"/FPR.npy"
    TPR = save_path+"/TPR.npy"
    Thresholds = save_path+"/Thresholds.npy"
    PRE = save_path+"/PRE.npy"
    Metrics = save_path+"/Metrics.npy"

    np.save(PRE, predictions)
    np.save(Metrics, numpy_metric)
    np.save(FPR,fpr)
    np.save(TPR,tpr)
    np.save(Thresholds,thresholds)

    # Plot and save ROC curve
    plt.figure(figsize=(8, 6))  # Make the figure square for better aesthetics
    plt.plot(fpr, tpr, color='darkblue', lw=2, label=f'AUC = {AUC:.3f}')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1)  # Diagonal line
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.xlim([0.0, 1.05])
    plt.ylim([0.0, 1.05])
    plt.legend(loc='lower right', fontsize=10, frameon=False)
    plt.tight_layout()
    filename = save_path + '/ROC_curce.png'
    plt.savefig(filename, dpi=300)
    
    return

test_model(model = model, finetuning_model = finetuning_model, save_path = save_path,
           NNCLR_path = NNCLR_load_path, Classifier_path = Classifier_load_path,
           datasets = [labelled_train_dataset, val_dataset, test_dataset])  
