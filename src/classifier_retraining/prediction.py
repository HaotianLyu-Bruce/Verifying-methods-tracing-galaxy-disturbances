import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from project_config import (FINAL_TEST_DIR, PRETRAINED_ENCODER_PATH,
                            RE_MADE_IMAGES_DIR, RETRAINED_CLASSIFIER_PATH,
                            VISUAL_CLASSIFICATION_PATH, ORIGINAL_SSL_SOURCE_DIR,
                            ensure_output_directories)
sys.path.insert(0, str(ORIGINAL_SSL_SOURCE_DIR))
# If not running training.py from folder where other python files are stored
# Add path to folder where other required python files are stored
#sys.path.append('/path/to/model/python/files')

from augmentations import augmenter
from model_define import NNCLR
from retrain_data_preparation import split_and_label_datasets

import matplotlib.pyplot as plt
import tensorflow as tf
import pandas as pd
from tensorflow import keras
import tensorflow.keras.layers as layers
from sklearn.metrics import roc_curve
from sklearn.metrics import auc
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import numpy as np

# HYPERPARAMETERS
# For the the Dataset
bands = ['g', 'r', 'i', 'z', 'y'] # List of channels (in order) of the image
datasizes = [866, 0, 960]

# For augmentation
noise_range = [1,3] # Minimum and maximum values of uniform distribution for noise
jitter_max = 13 # Maximum pixels for jittering image centre
CROP_TO = 96 # Height/width of images after augmentation

# For training
num_epochs = 25 # Number of epochs for training self-supervised NNCLR model
num_epochs_sup = 60 # Number of epochs for training supervised finetuned classifier
labelled_batch_size = 24 # Batch size when training classifier
unlabelled_batch_size = 220 # Batch size when training encoder

# Model parameters
input_shape = (128, 128, 5) # Shape of images given to the model
encoder_input_shape = (CROP_TO, CROP_TO, input_shape[2]) # Shape of images after augmentations
shuffle_buffer = 5000 # Shuffle buffer for shuffling datasets
temperature = 0.1 # Model temperature parameter
queue_size = 10000 # Number of examples in queue for self-supervised training
AUTOTUNE = tf.data.AUTOTUNE

# For loading pre-trained models and saving models
NNCLR_load_path = str(PRETRAINED_ENCODER_PATH)
save_path = str(FINAL_TEST_DIR)
# Classifier_load_path = save_path + "/Finetuned_classifier"
Classifier_load_path = str(RETRAINED_CLASSIFIER_PATH)

classifications_path = VISUAL_CLASSIFICATION_PATH
images_dir = RE_MADE_IMAGES_DIR
ensure_output_directories()

_, _, prediction_dataset, scale = split_and_label_datasets(
    datasizes, classifications_path, labelled_batch_size, shuffle_buffer, images_dir
)

# For retraining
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

def predict_model(model, finetuning_model, save_path, NNCLR_path, Classifier_path, datasets):
    test_dataset = datasets

    # Load the saved self-supervised NNCLR model
    model.encoder = keras.models.load_model(NNCLR_path)
    # Compile model
    model.compile(contrastive_optimizer=keras.optimizers.Adam())

    # Load the saved supervised finetuned classifier
    finetuning_model = keras.models.load_model(Classifier_path)
    # Compile the supervised finetuned classifier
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
    # y_pred_binary = (predictions >= 0.5).astype(int)
    
    # thresholds_positive = np.linspace(0, 1, 100)
    # list_acc = []
    # for i in thresholds_positive:
    #     current_predition = (predictions >= i).astype(int)
    #     current_acc = accuracy_score(numpy_labels, current_predition)
    #     list_acc.append(current_acc)
   
    # y_pred_binary = (predictions >= 0.5).astype(int)
    # f1 = f1_score(numpy_labels, y_pred_binary)
    # accuracy = accuracy_score(numpy_labels, y_pred_binary)
    # print(accuracy, f1)

    # print(np.max(list_acc), thresholds_positive[np.argmax(list_acc)])

    # Calculate area under the roc curve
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

    #Save FPR and TPR Arrays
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
    plt.figure()
    plt.plot([0, 1], [0, 1], 'k--')
    plt.plot(fpr, tpr, label='AUC = {:.3f}'.format(AUC))

    plt.xlabel('False positive rate')
    plt.ylabel('True positive rate')
    plt.title('Finetuned Classifier ROC ')
    plt.legend(loc='lower right')
    ROC_name = save_path+"/ROC_curve.png"
    plt.savefig(ROC_name)


    # Create the plot
    plt.figure(figsize=(8, 6))  # Make the figure square for better aesthetics
    plt.plot(fpr, tpr, color='darkblue', lw=2, label=f'AUC = {AUC:.3f}')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1)  # Diagonal line

    # Customize the plot for a professional appearance
    plt.title('ROC curve for best model on total images', fontsize=14)
    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (TPR)', fontsize=12)
    plt.xlim([0.0, 1.05])
    plt.ylim([0.0, 1.05])

    # Add a grid
    plt.grid(True, linestyle='--', alpha=0.7)

    # Add legend
    plt.legend(loc='lower right', fontsize=10)

    # Use tight layout for better spacing
    plt.tight_layout()
    filename = save_path + '/ROC_curce_thesis.png'
    # Save the figure as high-resolution image for papers
    plt.savefig(filename, dpi=300)
    # plt.figure()
    # plt.plot(thresholds_positive, list_acc, label='Accuracy')

    # plt.xlabel('Dividing line between positive and nagetive')
    # plt.ylabel('Accuracy')
    # plt.legend(loc='lower right')
    # ACC_name = save_path+"/Accuracy.png"
    # plt.savefig(ACC_name)
    print(recall)
    return

predict_model(model = model, finetuning_model = finetuning_model, save_path = save_path,
           NNCLR_path = NNCLR_load_path, Classifier_path = Classifier_load_path,
           datasets = prediction_dataset)  
