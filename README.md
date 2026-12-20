# Generative Models and Sequence-to-Sequence RNNs

Three generative models — a convolutional autoencoder, a variational autoencoder and a GAN —
trained on 20,000 anime face images, and encoder–decoder LSTMs that learn two-digit arithmetic
across text and image modalities.

**The GAN produces the sharpest images and the least varied ones.** Six independently sampled
latent vectors decode to six near-identical dark-haired, teal-eyed faces, while its discriminator
loss falls to 0.28 as generator loss climbs past 3.0 — the signature of mode collapse under a
winning discriminator. The VAE is the opposite: every sample is blurry, and every sample is
different. **On the RNN side, character accuracy hides sequence failure.** At a 10% training split
the text-to-text model gets 59% of individual characters right and 8% of complete answers.

## Results

### Task 1 — generative models on Anime Faces

| Model | Latent dim | Training | Loss behaviour | Sample quality |
|---|---|---|---|---|
| CAE | 128 | 30 epochs, batch 64 | BCE 0.57 → 0.50 | Blurry reconstructions, no sampling |
| VAE | 64 | 50 epochs, batch 8, lr 1e-3 | Total 0.56 → 0.51, KL 0.005 → 0.008 | Blurry, varied |
| GAN | 256 | 50 epochs, batch 64, lr 2e-4, β₁ 0.5 | G 1.88 → 3.0+, D 0.42 → 0.28 | Sharp, collapsed |

![VAE samples from random latent vectors](figures/vae_novel_samples.png)
![GAN samples from random latent vectors](figures/gan_novel_samples.png)

The two grids are the comparison. Both show six samples from six random latent vectors. The VAE
varies hair colour, eye colour and framing while smoothing away detail; the GAN renders strands of
hair and defined eyes on what is essentially the same face six times.

![GAN generator and discriminator loss](figures/gan_loss_curves.png)

The loss curves diverge monotonically instead of settling into the equilibrium a healthy GAN
reaches. Once the discriminator wins, the generator's gradient points toward whichever narrow
region of output space still fools it, and diversity is the thing that gets sacrificed.

### Task 2 — encoder–decoder RNNs for arithmetic

Text-to-text, by training fraction:

| Train split | Character accuracy | Sequence accuracy |
|---|---|---|
| 50% | 0.98 | 0.93 |
| 25% | 0.92 | 0.79 |
| 10% | 0.59 | **0.08** |

![Digit- and sequence-level accuracy by training fraction](figures/rnn_accuracy_by_train_size.png)

Character accuracy degrades gracefully; sequence accuracy falls off a cliff. Getting a three-character
answer right requires every position correct, so per-character errors compound — and at 10% the model
has learned digit statistics rather than arithmetic.

Adding LSTM depth to the encoder, all at the same splits as the baselines:

| Model | Metric | Baseline | Deeper encoder |
|---|---|---|---|
| Text-to-text (50/50) | Sequence accuracy | 0.93 | 0.993 |
| Image-to-text (75/25) | Sequence accuracy | 0.52 | 0.77 |
| Image-to-text (75/25) | Validation loss | 1.20–1.30 | 0.41 |
| Text-to-image (75/25) | Sequence accuracy | 0.9042 | 0.9468 |
| Text-to-image (75/25) | Digit-level accuracy | 0.9671 | 0.9818 |

Depth helps most where the task is hardest: +25 points for image-to-text, which has to recognise
noisy MNIST digits before it can do arithmetic, against +6 for text-to-text working on clean one-hot
input. Text-to-image outputs were scored with a separate CNN digit classifier that reaches 99.45%
on real MNIST answer images, so the generated-image accuracies measure the generator rather than the
classifier.

## Discussion

**Sharpness and coverage are separate axes.** The usual framing is that GANs are sharp and VAEs are
blurry, which is true here but incomplete. A pixel-wise reconstruction loss forces the VAE to account
for every training image, so it covers the data at the cost of averaging detail. An adversarial loss
only asks that outputs be indistinguishable from real ones, which a single convincing face satisfies.
The blur and the diversity have the same cause, and so do the sharpness and the collapse.

**The VAE's KL term is small by construction.** The implementation divides the KL divergence by the
input dimension (64 × 64 × 3 = 12,288), so it contributes roughly 0.008 against a reconstruction loss
near 0.51 — about 1.5% of the total. The latent space is barely pulled toward the prior, which is
worth knowing when reading the sampled outputs: this model sits closer to a noisy autoencoder than a
strongly regularised VAE.

## Limitations

- **No quantitative sample metric.** There is no FID, precision/recall or coverage measure, so the
  mode collapse is diagnosed from six samples and the loss curves rather than measured.
- **Single run per configuration, no seeds.** Every number comes from one training run, including the
  baseline-versus-deeper comparisons.
- **Task 1 models were not tuned on equal footing** — batch size, learning rate, latent dimension and
  epoch count all differ between the CAE, VAE and GAN, so the comparison is between three tuned
  systems, not a controlled ablation.
- **Several Task 2 metrics are reported as ranges** (image-to-text validation accuracy 0.7–0.79),
  which reflects reading them off training curves rather than a final evaluation pass.
- **The Task 1 scripts hardcode Google Drive paths** (`/content/drive/MyDrive/...`) and call
  `drive.mount`, so they run as written only in Colab.

## Architecture

```
Task 1 (64x64x3 anime faces)

  CAE / VAE                                   GAN
  image -> Conv2D x5 (stride 2) -> Dense      z ~ N(0, I), 256-d
        -> latent (CAE 128-d, VAE 64-d)         -> Generator: Dense 4x4x64 -> Conv2DTranspose x4 -> Conv2D, tanh
        -> Dense 4x4x64 -> Conv2DTranspose x4   -> fake image
        -> Conv2D / Conv2DTranspose, sigmoid  real or fake image
        -> reconstruction                       -> Discriminator: Conv2D x5 (stride 2) -> Dense(1), sigmoid

Task 2 (two-digit arithmetic, e.g. "47+18")

  query (one-hot text  or  5 MNIST-style images via TimeDistributed CNN)
    -> LSTM encoder (256 units; 1 layer baseline, 2-3 stacked in the deeper variants)
    -> RepeatVector(answer length)
    -> LSTM decoder (256 units, return_sequences)
    -> TimeDistributed Dense softmax   (text answer)
       or TimeDistributed Dense -> Conv2DTranspose x2 -> Conv2D, sigmoid   (28x28 answer images)
```

**Task 1 — generative models.** All three models share the same convolutional building blocks.
The encoder (and the GAN discriminator) is a stack of 3×3, stride-2 `Conv2D` layers with ReLU
that shrinks the 64×64 input, followed by a `Dense` head. The decoder (and the GAN generator)
projects the latent vector to a 4×4×64 tensor and upsamples it with stride-2 `Conv2DTranspose`
layers back to 64×64×3.

- **CAE:** deterministic 128-d bottleneck, sigmoid output, trained with binary cross-entropy.
- **VAE:** the encoder outputs `z_mean` and `z_log_var`; a sampling layer applies the
  reparameterisation trick, and a custom `train_step` adds the KL term to the reconstruction loss.
  New faces come from decoding `z ~ N(0, I)`.
- **GAN:** tanh generator on [-1, 1] images and a sigmoid discriminator, both trained with Adam
  (lr 2e-4, β₁ 0.5). The discriminator is trained on half-real, half-fake batches with label
  smoothing, then frozen inside the combined model while the generator is updated.

**Task 2 — encoder–decoder RNNs.** Every model follows the same sequence-to-sequence pattern: an
LSTM encoder compresses the query into a single state vector, `RepeatVector` copies it once per
answer position, and an LSTM decoder produces one output per position.

- **Text-to-text:** one-hot characters in, softmax over 13 characters out.
- **Image-to-text:** each query symbol is a 28×28 image; a `TimeDistributed` CNN
  (Conv 32 → pool → Conv 64 → pool → flatten) turns each one into a feature vector for the LSTM.
- **Text-to-image:** the decoder output at each step goes through a `Dense` → 7×7×32 reshape and
  two `Conv2DTranspose` layers to draw a 28×28 digit.
- **Evaluation classifier:** a separate small CNN trained on MNIST reads the generated answer
  images so they can be scored as digits.
- **Deeper variants:** the same models with extra stacked LSTM layers in the encoder.

## Repository structure

| Path | Purpose |
|---|---|
| `task1_generative_models/cae.py` | Convolutional autoencoder, latent 128 |
| `task1_generative_models/vae.py` | Variational autoencoder, reparameterisation, t-SNE of latent space |
| `task1_generative_models/gan.py` | DCGAN-style generator and discriminator, label smoothing |
| `task2_seq2seq_rnns/rnn_arithmetic.py` | Text-to-text, image-to-text and text-to-image LSTM models |
| `figures/` | Result plots, embedded above |

## Data

The **Anime Faces** dataset (Kaggle, ~21,551 unlabelled images) is not redistributed here. The
Task 1 scripts expect `anime.zip` containing `data/images/`, and load the first 20,000 files resized
to 64×64 RGB, scaled to [0, 1] for the CAE and VAE and to [-1, 1] for the GAN.

Task 2 needs no download beyond **MNIST**, which arrives through `tf.keras.datasets`. The arithmetic
dataset is generated in the script: 20,000 queries over all two-digit additions and subtractions, as
five-character strings and as stacked MNIST digit images, with `+` and `-` signs drawn using OpenCV.

## Requirements and running it

```
numpy
pandas
scipy
matplotlib
seaborn
scikit-learn
pillow
opencv-python
tqdm
tensorflow
```

```bash
pip install -r requirements.txt
python task2_seq2seq_rnns/rnn_arithmetic.py
```

Trained on Google Colab with a GPU. The three Task 1 scripts read from and write to Google Drive
paths and call `drive.mount`; to run them elsewhere, change the `extract_to`, `zip_file_path` and
`savefig` paths and drop the mount. `rnn_arithmetic.py` runs anywhere.

## Contributions

- Nallathambi Vethiappan
- Deepak Somesh K J
- Divyanshi Singh
