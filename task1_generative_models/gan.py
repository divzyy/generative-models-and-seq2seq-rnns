"""Generative adversarial network on the Anime Faces dataset."""

import matplotlib.pyplot as plt
import numpy as np
import os
import seaborn as sns
import tensorflow as tf
import zipfile
import json
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
from sklearn.manifold import TSNE
from tensorflow.keras.layers import Dense, Flatten, Conv2D, Conv2DTranspose, Reshape
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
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
    To Show a grid of images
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

"""# Generative Adversarial Networks (GANs)

1. GAN: Convolution and Deconvolution Networks
"""

# Encoder Conv Net (Discriminator)
def build_conv_net(in_shape, out_shape, n_downsampling_layers=4, filters=128, out_activation='sigmoid'):
    default_args = dict(kernel_size=(3,3), strides=(2,2), padding='same', activation='relu')
    input_img = Input(shape=in_shape)
    x = Conv2D(filters=filters, name='enc_input', **default_args)(input_img)
    for _ in range(n_downsampling_layers):
        x = Conv2D(filters=filters, **default_args)(x)
    x = Flatten()(x)
    x = Dense(out_shape, activation=out_activation, name='enc_output')(x)
    model = Model(inputs=input_img, outputs=x, name='ConvNet')
    model.summary()
    return model

# Decoder Deconv Net (Generator)
def build_deconv_net(latent_dim, n_upsampling_layers=4, filters=128, activation_out='tanh'):
    input_latent = Input(shape=(latent_dim,))
    x = Dense(4*4*64, activation='relu')(input_latent)
    x = Reshape((4,4,64))(x)
    default_args = dict(kernel_size=(3,3), strides=(2,2), padding='same', activation='relu')
    for _ in range(n_upsampling_layers):
        x = Conv2DTranspose(filters=filters, **default_args)(x)

    # we use Conv2D to output correct shape
    x = Conv2D(3, kernel_size=(3,3), padding='same', activation=activation_out, name='dec_output')(x)
    model = Model(inputs=input_latent, outputs=x, name='DeconvNet')
    model.summary()
    return model

"""2. Build GAN Models: Generator, Discriminator, and GAN

"""

def build_gan(dataset, latent_dim=256, filters=128, lr=0.0002, beta_1=0.5):
    data_shape = dataset.shape[1:]

    disc_optimizer = tf.keras.optimizers.Adam(learning_rate=lr, beta_1=beta_1)
    gan_optimizer = tf.keras.optimizers.Adam(learning_rate=lr, beta_1=beta_1)

    generator = build_deconv_net(latent_dim, activation_out='tanh', filters=filters)
    discriminator = build_conv_net(in_shape=data_shape, out_shape=1, filters=filters)

    # Compile discriminator
    discriminator.trainable = True
    discriminator.compile(loss='binary_crossentropy', optimizer=disc_optimizer, metrics=['accuracy'])

    # Build GAN
    discriminator.trainable = False
    gan_output = discriminator(generator.output)
    GAN = tf.keras.Model(inputs=generator.input, outputs=gan_output)

    # Compile GAN
    GAN.compile(loss='binary_crossentropy', optimizer=gan_optimizer)

    print(f"Models built with dataset shape: {data_shape}")
    print(f"Generator output range: {generator(tf.random.normal((1, latent_dim))).numpy().min():.3f} to {generator(tf.random.normal((1, latent_dim))).numpy().max():.3f}")

    return discriminator, generator, GAN

"""3. Training the CAE and Visualizing Loss Curve Plot along with Reconstructions During Training

"""

dataset_scaled = (dataset * 2.0) - 1.0

tf.config.run_functions_eagerly(True)
discriminator, generator, GAN = build_gan(dataset_scaled, latent_dim=256)
print(f"Models ready! Dataset: {dataset_scaled.shape}, latent_dim: 256")

output_dir = "/content/drive/MyDrive/Output"
os.makedirs(output_dir, exist_ok=True)

n_grid = 6
input_examples_idx = np.random.choice(dataset.shape[0], n_grid, replace=False)
original_images = dataset[input_examples_idx]

plt.figure(figsize=(12, 4))
for i in range(n_grid):
    plt.subplot(2, 3, i+1)
    plt.imshow(np.clip(original_images[i], 0, 1))
    plt.axis('off')
plt.suptitle('GAN Input Images Used for Reconstruction', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'gan_input_images.png'))
plt.show()


# generated images
def grid_plot(imgs, epoch, name='Generated Images', n=4, scale=True):
    if scale:
        imgs = (imgs + 1) / 2.0
    imgs = np.clip(imgs, 0, 1)
    fig, axes = plt.subplots(2, 3, figsize=(6,6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs[i])
        ax.axis('off')
    plt.suptitle(f'{name} {epoch+1}')
    plt.tight_layout()
    plt.show()


# Train Function
def train_gan(generator, discriminator, gan, dataset, latent_dim=256, n_epochs=50, batch_size=64):

    batches_per_epoch = dataset.shape[0] // batch_size

    gen_losses = []
    disc_losses = []

    for epoch in range(n_epochs):
        epoch_d_loss = 0.0
        epoch_g_loss = 0.0

        for _ in tqdm(range(batches_per_epoch), desc=f"Epoch {epoch}"):

            half_batch = batch_size // 2

            # Train Discriminator
            discriminator.trainable = True
            idx = np.random.randint(0, dataset.shape[0], half_batch)

            real_images = dataset[idx] + tf.random.normal(dataset[idx].shape, 0.0, 0.05)
            real_labels = np.ones((half_batch, 1)) * 0.9

            latent_vectors = tf.random.normal((half_batch, latent_dim))
            gen_images = generator(latent_vectors, training=False)

            fake_images = gen_images + tf.random.normal(gen_images.shape, 0, 0.05)
            fake_labels = np.zeros((half_batch, 1))

            X = tf.concat([real_images, fake_images], 0)
            y = tf.concat([real_labels, fake_labels], 0)

            d_loss = discriminator.train_on_batch(X, y)
            epoch_d_loss += float(d_loss[0])

            # Train Generator
            discriminator.trainable = False
            latent_vectors = tf.random.normal((batch_size, latent_dim))
            y_gan = np.ones((batch_size, 1)) * 0.9

            g_loss = gan.train_on_batch(latent_vectors, y_gan)
            epoch_g_loss += float(g_loss)

        # Averages
        epoch_d_loss /= batches_per_epoch
        epoch_g_loss /= batches_per_epoch

        # Save to history
        disc_losses.append(epoch_d_loss)
        gen_losses.append(epoch_g_loss)

        print(f"Epoch {epoch+1}/{n_epochs} | D loss: {epoch_d_loss:.4f} | G loss: {epoch_g_loss:.4f}")

        noise = tf.random.normal((6, latent_dim))
        generated_images = generator(noise, training=False)
        grid_plot(generated_images.numpy(), epoch, name='GAN Reconstruction After Epoch')

    return gen_losses, disc_losses

gen_losses, disc_losses = train_gan(generator, discriminator, GAN, dataset_scaled, n_epochs=50)

"""4. Plotting and saving GAN Loss Curves

"""

# Save loss history
loss_history = {"gen_loss": gen_losses, "disc_loss": disc_losses}
with open(os.path.join(output_dir, "gan_loss_history.json"), "w") as f:
    json.dump(loss_history, f)


plt.figure(figsize=(10,5))
plt.plot(range(1, len(gen_losses)+1), gen_losses, label="Generator Loss", marker='o')
plt.plot(range(1, len(disc_losses)+1), disc_losses, label="Discriminator Loss", marker='x')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GAN Training Loss Curves")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "gan_loss_curve.png"))
plt.show()

"""5. Real vs Generated Images Comparison

"""

# Number of examples to generate
n_grid = 6
idx = np.random.choice(dataset.shape[0], n_grid, replace=False)
real_images = dataset[idx]

# Generating random latent vectors for fake images
latent_dim = 256
random_z = tf.random.normal(shape=(n_grid, latent_dim))
generated_images = generator(random_z, training=False).numpy()
# rescale from [-1,1] to [0,1]
generated_images = (generated_images + 1.0) / 2.0

plt.figure(figsize=(8, 4))
for i in range(n_grid):
    # real images
    plt.subplot(2, n_grid, i+1)
    plt.imshow(np.clip(real_images[i], 0, 1))
    plt.axis('off')
    if i == 0:
        plt.ylabel("Real", fontsize=12)

    # generated images
    plt.subplot(2, n_grid, n_grid + i + 1)
    plt.imshow(np.clip(generated_images[i], 0, 1))
    plt.axis('off')
    if i == 0:
        plt.ylabel("Fake", fontsize=12)

plt.suptitle('GAN Final Comparison (Top: Real, Bottom: Generated)', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'gan_final_comparison.png'))
plt.show()

"""6. Novel Image Generation

"""

# Number of novel images to generate
n_samples = 6
latent_dim = 256

# Sample random latent vectors
random_z = tf.random.normal(shape=(n_samples, latent_dim))

# Generate images
generated_images = generator(random_z, training=False).numpy()
generated_images = (generated_images + 1.0) / 2.0

n_cols = 6
n_rows = n_samples // n_cols + int(n_samples % n_cols != 0)
plt.figure(figsize=(12, 3 * n_rows))
for i in range(n_samples):
    plt.subplot(n_rows, n_cols, i+1)
    plt.imshow(np.clip(generated_images[i], 0, 1))
    plt.axis('off')

plt.suptitle('GAN: Novel Images from Random Latent Vectors', fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'gan_new_generated_images.png'))
plt.show()

"""7. Latent Space Interpolation

"""

# GAN Latent Space Interpolation

# Number of interpolation steps
n_interpolations = 10
latent_dim = 256

# two random noise vectors
z_start = np.random.normal(size=(latent_dim,))
z_end = np.random.normal(size=(latent_dim,))

# Generate linearly spaced latent vectors between start and end
alphas = np.linspace(0, 1, n_interpolations)
interpolated_z = np.array([(1 - alpha) * z_start + alpha * z_end for alpha in alphas])

# Generate images from interpolated latent vectors
interpolated_images = generator(interpolated_z, training=False).numpy()


plt.figure(figsize=(20, 3))
for i in range(n_interpolations):
    plt.subplot(1, n_interpolations, i+1)
    plt.imshow((interpolated_images[i] + 1.0) / 2.0)
    plt.axis('off')
    if i == 0:
        plt.title('Start')
    elif i == n_interpolations - 1:
        plt.title('End')
plt.suptitle('GAN Latent Space Interpolation', fontsize=16)
plt.tight_layout()
plt.savefig('/content/drive/MyDrive/Output/gan_latent_interpolation.png')
plt.show()