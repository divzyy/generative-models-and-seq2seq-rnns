"""Convolutional autoencoder on the Anime Faces dataset."""

import matplotlib.pyplot as plt
import numpy as np
import os
import seaborn as sns
import tensorflow as tf
import zipfile
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
from sklearn.manifold import TSNE
from tensorflow.keras.layers import Dense, Flatten, Conv2D, Conv2DTranspose, Reshape
from tqdm import tqdm
from google.colab import drive

"""# Mount google Drive

"""

drive.mount('/content/drive', force_remount=True)

"""# Dataset Preparation

"""

extract_to = '/content/drive/MyDrive/Input/anime'

def extract_and_load_dataset(
    zip_path,
    extract_to=extract_to,
    num_samples=20000,
    image_size=(64, 64),
    scale=False
):
    if not os.path.exists(extract_to):
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"Dataset extracted to {extract_to}")
    else:
        print(f"Dataset already extracted at {extract_to}")

    images_path = os.path.join(extract_to, 'data', 'images')
    image_files = sorted(os.listdir(images_path))[:num_samples]

    X = np.empty((len(image_files), *image_size, 3), dtype=np.float32)

    for i, img_file in enumerate(image_files):
        img_path = os.path.join(images_path, img_file)
        with Image.open(img_path) as img:
            img = img.resize(image_size).convert('RGB')
            X[i] = np.asarray(img, dtype=np.float32)

    if scale:
        X = (X / 127.5) - 1.0
    else:
        X /= 255.0

    return X


zip_file_path = '/content/drive/MyDrive/Input/anime.zip'
dataset = extract_and_load_dataset(zip_path=zip_file_path)
print(f"Loaded {dataset.shape[0]} images of size {dataset.shape[1]}x{dataset.shape[2]}x{dataset.shape[3]}")

"""**Display grid of loaded images**

"""

def display_image_grid(img_array, epoch_label='', plot_title='', grid_size=3, save_plot=False, normalize=False):
    """
    To show a grid of images.
    """
    if normalize:
        img_array = (img_array + 1) / 2.0

    plt.figure(figsize=(grid_size * 2, grid_size * 2))

    for idx in range(grid_size * grid_size):
        plt.subplot(grid_size, grid_size, idx + 1)
        plt.axis('off')
        plt.imshow(img_array[idx])

    plt.suptitle(f"{plot_title}  {epoch_label}", fontsize=14)

    if save_plot:
        filename = f'results/generated_output_epoch_{epoch_label}.png'
        plt.savefig(filename)
        plt.close()
    else:
        plt.show()


sample_indices = np.random.randint(0, dataset.shape[0], 9)
display_image_grid(dataset[sample_indices], plot_title='Anime Faces (64x64x3)', grid_size=3)

"""# Convolutional Autoencoder (CAE)

1. Define CAE Encoder and Decoder Functions
"""

def build_conv_net(in_shape, out_shape, n_downsampling_layers=4, filters=128, out_activation='relu'):
    """
    Building a basic convolutional encoder network
    """
    default_args = dict(kernel_size=(3,3), strides=(2,2), padding='same', activation='relu')
    input_layer = tf.keras.Input(shape=in_shape)
    x = Conv2D(filters=filters, name='enc_input', **default_args)(input_layer)
    for _ in range(n_downsampling_layers):
        x = Conv2D(**default_args, filters=filters)(x)
    x = Flatten()(x)
    x = Dense(out_shape, activation=out_activation, name='enc_output')(x)
    model = tf.keras.Model(inputs=input_layer, outputs=x, name='Encoder')
    model.summary()
    return model

def build_deconv_net(latent_dim, n_upsampling_layers=4, filters=128, activation_out='sigmoid'):
    """
    Building a basic decoder (deconvolutional) network
    """
    input_layer = tf.keras.Input(shape=(latent_dim,))
    x = Dense(4 * 4 * 64, input_dim=latent_dim, name='dec_input')(input_layer)
    x = Reshape((4, 4, 64))(x)
    default_args = dict(kernel_size=(3,3), strides=(2,2), padding='same', activation='relu')
    for _ in range(n_upsampling_layers):
        x = Conv2DTranspose(filters=filters, **default_args)(x)
    x = Conv2D(filters=3, kernel_size=(3,3), padding='same', activation=activation_out, name='dec_output')(x)
    model = tf.keras.Model(inputs=input_layer, outputs=x, name='Decoder')
    model.summary()
    return model

"""2. Build the Encoder and Decoder Models

"""

CAE_LATENT_DIM = 128

# encoder
encoder_cae = build_conv_net(
    in_shape=(64, 64, 3),
    out_shape=CAE_LATENT_DIM,
    n_downsampling_layers=4,
    filters=64,
    out_activation='relu'
)

# decoder
decoder_cae = build_deconv_net(
    latent_dim=CAE_LATENT_DIM,
    n_upsampling_layers=4,
    filters=64,
    activation_out='sigmoid'
)

"""3. Building and Compiling the Convolutional Autoencoder (CAE)

"""

# CAE model by connecting encoder and decoder
from tensorflow.keras import Model


input_cae = encoder_cae.input
latent_vector = encoder_cae(input_cae)
reconstructed_img = decoder_cae(latent_vector)

# model
cae_model = Model(inputs=input_cae, outputs=reconstructed_img, name='ConvAutoencoder')

# Compiling with binary cross-entropy
cae_model.compile(optimizer='adam', loss='binary_crossentropy')


cae_model.summary()

"""4. CAE Training with Input vs. Reconstruction Visualization After Each Epoch

"""

n_grid = 6
input_examples_idx = np.random.choice(dataset.shape[0], n_grid, replace=False)
original_images = dataset[input_examples_idx]

plt.figure(figsize=(8, 4))
for i in range(n_grid):
    plt.subplot(2, 3, i+1)
    plt.imshow(original_images[i])
    plt.axis('off')
plt.suptitle('CAE Input Images Used for Reconstructions', fontsize=14)
plt.tight_layout()
plt.savefig('/content/drive/MyDrive/Output/cae_input_image_used.png')
plt.show()

import json

class CAEReconstructionGrid(tf.keras.callbacks.Callback):
    def __init__(self, example_images, save_epochs=(1, 15, 30)):
        self.example_images = example_images
        self.n_images = example_images.shape[0]
        self.save_epochs = set(save_epochs)

    def on_epoch_end(self, epoch, logs=None):
        recon = self.model.predict(self.example_images)
        current_epoch = epoch + 1

        plt.figure(figsize=(8, 4))
        for i in range(self.n_images):
            plt.subplot(2, 3, i+1)
            plt.imshow(np.clip(recon[i], 0, 1))
            plt.axis('off')
        plt.suptitle(f'CAE Reconstructions After Epoch {current_epoch}', fontsize=14)
        plt.tight_layout()
        plt.show()

        if current_epoch in self.save_epochs:
            path = '/content/drive/MyDrive/Output'
            filename = f'cae_recon_epoch_{current_epoch}.png'
            plt.savefig(path + '/' + filename)
            print(f"Saved reconstruction grid to {filename}")
        plt.close()

# Using the same 6 input images
recon_callback = CAEReconstructionGrid(original_images, save_epochs=(1, 15, 30))

history_cae = cae_model.fit(
    x=dataset, y=dataset,
    epochs=30,
    batch_size=64,
    shuffle=True,
    callbacks=[recon_callback]
)

# Save loss history
with open('/content/drive/MyDrive/Output/cae_loss_history.json', 'w') as f:
    json.dump(history_cae.history['loss'], f)


plt.plot(history_cae.history['loss'], marker='o')
plt.xlabel('Epoch')
plt.ylabel('Loss (Binary Crossentropy)')
plt.title('CAE Training Loss Curve')
plt.grid(True)
plt.savefig('/content/drive/MyDrive/Output/cae_training_curve.png')
plt.show()