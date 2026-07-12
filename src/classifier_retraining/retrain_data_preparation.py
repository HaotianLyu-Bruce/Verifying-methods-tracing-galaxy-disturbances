import numpy as np
import pandas as pd
import tensorflow as tf
from astropy.stats import mad_std
from pathlib import Path

def calculate_scale(img, bands=['g', 'r', 'i', 'z', 'y']):
    # Help function to find the median absolute deviation of each channel to use for normalisationg and augmentations

    scaling = []
    for i, b in enumerate(bands):
        sigma = mad_std(img[..., i].flatten())
        scaling.append(sigma)
    return scaling

def normalization_prediction(img, scale):
    # Help function to normalises images

    img = tf.math.asinh(img / tf.constant(scale, dtype=tf.float32) / 3.)
    return img

def data_preparation(classifications_path, images_dir):
    # Help function to prepare entire dataset
    
    # Load the images
    data = pd.read_excel(classifications_path) 
    total_image_list = []

    for i in range(len(data)):
        current_SGID = data['SGID'][i]
        current_file_name = Path(images_dir) / f'final_images_{current_SGID}_95.npy'
        current_image = np.load(current_file_name)
        current_image_reshape = np.swapaxes(current_image, 2, 0)
        total_image_list.append(current_image_reshape)
    total_image_array = np.array(total_image_list)
    
    # Calculate scale and do normalization
    scale = calculate_scale(total_image_array)
    norm_numpy_img = normalization_prediction(total_image_array, scale)
    return norm_numpy_img, scale

def label_data(image, confidence):
    # Help function to label dataset with visual confidence level

    return image, tf.cond(confidence >= 2, lambda: 1, lambda: 0)

def split_and_label_datasets(datasizes, classifications_path, labelled_batch_size, shuffle_buffer, images_dir):
    # function to split and label the prepared dataset

    #Prepare the entire dataset
    dataset, scale = data_preparation(classifications_path, images_dir)
    
    # Label the entire dataset
    df = pd.read_excel(classifications_path)
    confidence = np.array(df['Score_max'])
    dataset_score = tf.data.Dataset.from_tensor_slices((dataset, confidence))
    labelled_dset = dataset_score.map(label_data)
    
    # Split the dataset into train, validation and test sets
    train_size, val_size, test_size = datasizes
    labelled_train_dset = labelled_dset.take(train_size)
    labelled_val_dset = labelled_dset.skip(train_size).take(val_size)
    labelled_test_dset = labelled_dset.skip(train_size + val_size).take(test_size)

    # Batch and shuffle datasets
    labelled_train_dataset = (labelled_train_dset
                             .shuffle(buffer_size=shuffle_buffer)
                             .batch(labelled_batch_size, drop_remainder=True)
                             )
    
    if val_size != 0:
        val_dataset = (labelled_val_dset
                    .batch(val_size)
                    .shuffle(buffer_size=shuffle_buffer)
                    )
    else:
        val_dataset = None

    test_dataset = (labelled_test_dset
                   .batch(test_size)
                   )

    return labelled_train_dataset, val_dataset, test_dataset, scale



