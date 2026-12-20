"""Variational autoencoder on the Anime Faces dataset."""

import matplotlib.pyplot as plt
import numpy as np
import os
import seaborn as sns
import tensorflow as tf
import zipfile
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
from sklearn.manifold import TSNE
from tensorflow.keras.layers import Dense, Flatten, Conv2D, Conv2DTranspose, Reshape, Layer, Input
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

"""Display grid of loaded images

"""

def display_image_grid(img_array, epoch_label='', plot_title='', grid_size=3, save_plot=False, normalize=False):
    """
    This is to show a grid of images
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

"""# Variational Autoencoder (VAE)

1. Build VAE Encoder, Decoder, and Sampling Layer
"""

import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, Conv2DTranspose, Dense, Flatten, Reshape, Layer
from tensorflow.keras.models import Model

# VAE Sampling Layer
class Sampling(Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

# Encoder
def build_vae_encoder(input_shape=(64, 64, 3), latent_dim=64, filters=128):
    inputs = Input(shape=input_shape)
    x = Conv2D(filters, 3, strides=2, padding='same', activation='relu')(inputs)
    for _ in range(4):
        x = Conv2D(filters, 3, strides=2, padding='same', activation='relu')(x)
    x = Flatten()(x)
    z_mean = Dense(latent_dim, name="z_mean")(x)
    z_log_var = Dense(latent_dim, name="z_log_var")(x)
    z = Sampling()([z_mean, z_log_var])
    return Model(inputs, [z_mean, z_log_var, z], name="VAE_Encoder")

# Decoder
def build_vae_decoder(latent_dim=64, filters=64):
    inputs = Input(shape=(latent_dim,))
    x = Dense(4*4*64, activation='relu')(inputs)
    x = Reshape((4, 4, 64))(x)
    for _ in range(4):
        x = Conv2DTranspose(filters, 3, strides=2, padding='same', activation='relu')(x)
    outputs = Conv2DTranspose(3, 3, padding='same', activation='sigmoid')(x)
    return Model(inputs, outputs, name="VAE_Decoder")

# Instantiate encoder and decoder
vae_latent_dim = 64
vae_encoder = build_vae_encoder(input_shape=(64, 64, 3), latent_dim=vae_latent_dim, filters=64)
vae_decoder = build_vae_decoder(latent_dim=vae_latent_dim, filters=64)


vae_encoder.summary()
vae_decoder.summary()

"""2. Building and Compiling the VAE Model

"""

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.losses import binary_crossentropy

class VAE(Model):
    def __init__(self, encoder, decoder, input_shape=(64,64,3), **kwargs):
        super(VAE, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.input_shape_ = input_shape
        self.total_loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.recon_loss_tracker = tf.keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")

    def train_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstructed = self.decoder(z)

            # Reconstruction loss
            recon_loss = tf.reduce_mean(
                binary_crossentropy(
                    tf.reshape(data, [-1, tf.reduce_prod(self.input_shape_)]),
                    tf.reshape(reconstructed, [-1, tf.reduce_prod(self.input_shape_)]),
                )
            )

            # KL divergence loss normalized by input dimension
            input_dim = tf.cast(tf.reduce_prod(self.input_shape_), tf.float32)
            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
            ) / input_dim

            total_loss = recon_loss + kl_loss

        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))

        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "loss": self.total_loss_tracker.result(),
            "recon_loss": self.recon_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker]

# Instantiate and compile
vae_model = VAE(vae_encoder, vae_decoder, input_shape=(64,64,3))
vae_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3))
print("VAE model assembled and compiled")

"""3. Training the VAE and Visualizing Reconstructions During Training

"""

n_grid = 6
input_examples_idx = np.random.choice(dataset.shape[0], n_grid, replace=False)
original_images = dataset[input_examples_idx]

# Display input images once before training
plt.figure(figsize=(8, 4))
for i in range(n_grid):
    plt.subplot(2, 3, i+1)
    plt.imshow(original_images[i])
    plt.axis('off')
plt.suptitle('VAE Input Images Used for Reconstructions', fontsize=14)
plt.tight_layout()
plt.savefig('/content/drive/MyDrive/Output/vae_input_image_used.png')
plt.show()


class VAEReconstructionGrid(tf.keras.callbacks.Callback):
    def __init__(self, example_images, save_epochs=(1, 25, 50)):
        self.example_images = example_images
        self.n_images = example_images.shape[0]
        self.save_epochs = set(save_epochs)

    def on_epoch_end(self, epoch, logs=None):
        z_mean, z_log_var, z = self.model.encoder(self.example_images)
        recon = self.model.decoder(z)
        current_epoch = epoch + 1

        plt.figure(figsize=(8,4))
        for i in range(self.n_images):
            plt.subplot(2, 3, i+1)
            plt.imshow(np.clip(recon[i], 0, 1))
            plt.axis('off')
        plt.suptitle(f'VAE Reconstructions After Epoch {current_epoch}', fontsize=14)
        plt.tight_layout()
        plt.show()

        # Diagnostic output for latent space
        kl_total = -0.5 * np.sum(1 + z_log_var.numpy() - np.square(z_mean.numpy()) - np.exp(z_log_var.numpy()))
        kl_mean_per_sample = kl_total / z.shape[0]
        kl_mean_per_dim = kl_total / z.shape[1]
        print(f"KL Total (sampled {z.shape[0]}): {kl_total:.2f}, KL mean per-sample: {kl_mean_per_sample:.2f}, KL mean per-dim: {kl_mean_per_dim:.2f}")
        print(f"z_mean mean/std: {np.mean(z_mean.numpy()):.4f} {np.std(z_mean.numpy()):.4f}, z_log_var mean/std: {np.mean(z_log_var.numpy()):.4f} {np.std(z_log_var.numpy()):.4f}")

        if current_epoch in self.save_epochs:
            path = '/content/drive/MyDrive/Output'
            filename = f'vae_recon_epoch_{current_epoch}.png'
            plt.savefig(path + '/' + filename)
            print(f"Saved VAE reconstruction grid to {filename}")
        plt.close()

recon_callback = VAEReconstructionGrid(original_images, save_epochs=(1, 25, 50))

EPOCHS = 50
BATCH_SIZE = 8

history = vae_model.fit(
    x=dataset, y=None,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    callbacks=[recon_callback]
)

"""4. Plotting and Saving VAE Loss Curves (Reconstruction & KL Loss)

"""

import json

epochs = range(1, len(history.history['loss']) + 1)
plt.figure(figsize=(12, 5))

# Total and Reconstruction Loss
plt.subplot(1, 2, 1)
plt.plot(epochs, history.history["loss"], label="Total Loss", linestyle='dashed')
plt.plot(epochs, history.history["recon_loss"], label="Reconstruction Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("VAE Total and Reconstruction Loss")
plt.legend()
plt.grid(True)

# KL Divergence Loss
plt.subplot(1, 2, 2)
plt.plot(epochs, history.history["kl_loss"], label="KL Divergence", color='green')
plt.xlabel("Epoch")
plt.ylabel("KL Loss")
plt.title("VAE KL Divergence Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('/content/drive/MyDrive/Output/vae_losses_separate.png')
plt.show()

# Save loss history
with open('/content/drive/MyDrive/Output/vae_loss_history.json', 'w') as f:
    json.dump({
        "loss": history.history["loss"],
        "recon_loss": history.history["recon_loss"],
        "kl_loss": history.history["kl_loss"]
    }, f)

"""5. Final Reconstructions: VAE Input Images and Their Reconstructions

"""

z_mean, z_log_var, z = vae_model.encoder(original_images)
recon = vae_model.decoder(z)

plt.figure(figsize=(8, 4))
for i in range(original_images.shape[0]):
    # Input images
    plt.subplot(2, original_images.shape[0], i+1)
    plt.imshow(np.clip(original_images[i], 0, 1))
    plt.axis('off')
    if i == 0:
        plt.ylabel("Input", fontsize=12)

    # Reconstructions
    plt.subplot(2, original_images.shape[0], original_images.shape[0] + i + 1)
    plt.imshow(np.clip(recon[i], 0, 1))
    plt.axis('off')
    if i == 0:
        plt.ylabel("Recon", fontsize=12)

plt.suptitle('VAE Final Reconstructions (Top: Input, Bottom: Reconstructed)', fontsize=14)
plt.tight_layout()
plt.savefig('/content/drive/MyDrive/Output/vae_final_reconstructions.png')
plt.show()

"""6. Novel Image Generation: Sampling from the VAE Latent Space

"""

# Number of novel images to generate
n_samples = 6
latent_dim = vae_model.encoder.output_shape[0][-1]

# Sample random latent vectors from normal distribution
random_z = np.random.normal(size=(n_samples, latent_dim))

# Decoding random z's into images
generated_images = vae_model.decoder(random_z)


n_cols = 6
n_rows = n_samples // n_cols + int(n_samples % n_cols != 0)
plt.figure(figsize=(12, 3 * n_rows))
for i in range(n_samples):
    plt.subplot(n_rows, n_cols, i+1)
    plt.imshow(np.clip(generated_images[i], 0, 1))
    plt.axis('off')
plt.suptitle('VAE: Novel Images from Random Latent Vectors', fontsize=16)
plt.tight_layout()
plt.savefig('/content/drive/MyDrive/Output/vae_new_generated_images.png')
plt.show()

"""7. Latent Space Interpolation: Smooth Transitions Between Random Vectors

"""

# steps in interpolation
n_interpolations = 10
latent_dim = vae_model.encoder.output_shape[0][-1]

z_start = np.random.normal(size=(latent_dim,))
z_end = np.random.normal(size=(latent_dim,))

# Generate linearly spaced latent vectors between z_start and z_end
alphas = np.linspace(0, 1, n_interpolations)
interpolated_z = np.array([(1 - alpha) * z_start + alpha * z_end for alpha in alphas])

# Decode each interpolated vector
interpolated_images = vae_model.decoder(interpolated_z)

plt.figure(figsize=(20, 3))
for i in range(n_interpolations):
    plt.subplot(1, n_interpolations, i+1)
    plt.imshow(np.clip(interpolated_images[i], 0, 1))
    plt.axis('off')
    if i == 0:
        plt.title('Start')
    elif i == n_interpolations - 1:
        plt.title('End')
plt.suptitle('VAE Latent Space Interpolation', fontsize=16)
plt.tight_layout()
plt.savefig('/content/drive/MyDrive/Output/vae_latent_interpolation.png')
plt.show()

"""8. Visualizing the VAE Latent Space with t-SNE

"""

from sklearn.manifold import TSNE
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

# Sample a subset for annotated t-SNE
n_samples = 5000
idx = np.random.choice(dataset.shape[0], size=n_samples, replace=False)
images_subset = dataset[idx]

# Get latent vectors for the subset
z_mean, z_log_var, _ = vae_model.encoder(images_subset)
latents = z_mean.numpy()

# t-SNE transform
tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
z_2d = tsne.fit_transform(latents)

# Plot t-SNE with thumbnails
def plot_tsne_with_images(z_2d, images, title="t-SNE of VAE Latent Space", zoom=0.25):
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_title(title)
    ax.set_xlabel('t-SNE dim 1')
    ax.set_ylabel('t-SNE dim 2')
    ax.set_xticks([])
    ax.set_yticks([])


    for point, img in zip(z_2d, images):
        image = np.clip(img, 0, 1)
        imagebox = OffsetImage(image, zoom=zoom)
        ab = AnnotationBbox(imagebox, point, frameon=False, pad=0.1)
        ax.add_artist(ab)


    ax.scatter(z_2d[:,0], z_2d[:,1], s=5, alpha=0.3, c='k')
    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/Output/vae_latent_tsne.png', dpi=150)
    plt.show()

plot_tsne_with_images(z_2d, images_subset, title="t-SNE of VAE Latent Space", zoom=0.23)