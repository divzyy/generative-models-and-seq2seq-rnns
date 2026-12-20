"""Encoder-decoder RNNs for two-digit arithmetic across text and image modalities."""

import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
import numpy as np
import tensorflow as tf
import random
from sklearn.model_selection import train_test_split

from tensorflow.keras.layers import Dense, RNN, LSTM, Flatten, TimeDistributed, LSTMCell, MaxPooling2D, Input, Dropout
from tensorflow.keras.layers import RepeatVector, Conv2D, SimpleRNN, GRU, Reshape, ConvLSTM2D, Conv2DTranspose, BatchNormalization
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from scipy.ndimage import rotate


# plus/minus operand signs
def generate_images(number_of_images=50, sign='-'):
    blank_images = np.zeros([number_of_images, 28, 28])  # Dimensionality to match the size of MNIST images (28x28)
    x = np.random.randint(12, 16, (number_of_images, 2)) # Randomized x coordinates
    y1 = np.random.randint(6, 10, number_of_images)       # Randomized y coordinates
    y2 = np.random.randint(18, 22, number_of_images)

    for i in range(number_of_images): # to generate n different images
        cv2.line(blank_images[i], (y1[i], x[i,0]), (y2[i], x[i, 1]), (255,0,0), 2, cv2.LINE_AA)     # lines with random coordinates
        if sign == '+':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)

    return blank_images

def show_generated(images, n=5):
    plt.figure(figsize=(2, 2))
    for i in range(n**2):
        plt.subplot(n, n, i+1)
        plt.axis('off')
        plt.imshow(images[i])
    plt.show()

show_generated(generate_images())
show_generated(generate_images(sign='+'))

def create_data(highest_integer, num_addends=2, operands=['+', '-']):



    """
    it builds a small dataset of + / - sums.
    for each a, b in [1, highest_integer]:
    X_text: e.g. "51+21"  - sum as text
    X_img : 5 MNIST images for the characters in X_text
    y_text: e.g. "72"     - result as text
    y_img : MNIST images for the digits in y_text
    Digit images are chosen at random from MNIST.

    """

    num_indices = [np.where(MNIST_labels==x) for x in range(10)]
    num_data = [MNIST_data[inds] for inds in num_indices]
    image_mapping = dict(zip(unique_characters[:10], num_data))
    image_mapping['-'] = generate_images()
    image_mapping['+'] = generate_images(sign='+')
    image_mapping['*'] = generate_images(sign='*')
    image_mapping[' '] = np.zeros([1, 28, 28])

    X_text, X_img, y_text, y_img = [], [], [], []

    for i in range(highest_integer + 1):      # First addend
        for j in range(highest_integer + 1):  # Second addend
            for sign in operands: # to create all possible combinations of operands
                query_string = to_padded_chars(str(i) + sign + str(j), max_len=max_query_length, pad_right=True)
                query_image = []
                for n, char in enumerate(query_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    query_image.append(image_set[index].squeeze())

                result = eval(query_string)
                result_string = to_padded_chars(result, max_len=max_answer_length, pad_right=True)
                result_image = []
                for n, char in enumerate(result_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    result_image.append(image_set[index].squeeze())

                X_text.append(query_string)
                X_img.append(np.stack(query_image))
                y_text.append(result_string)
                y_img.append(np.stack(result_image))

    return np.stack(X_text), np.stack(X_img)/255., np.stack(y_text), np.stack(y_img)/255.

def to_padded_chars(integer, max_len=3, pad_right=False):
    """
    it returns a string of len()=max_len, which contain the integer padded with ' ' on either right or left side
    """
    length = len(str(integer))
    padding = (max_len - length) * ' '
    if pad_right:
        return str(integer) + padding
    else:
        return padding + str(integer)

"""Build the dataset."""

# to show the generated query/answer pairs

unique_characters = '0123456789+- '       # all unique characters that are used in the queries, total 13
highest_integer = 99                      # highest value of integers contained in the queries

max_int_length = len(str(highest_integer))             # Max number of chars in an integer
max_query_length = max_int_length * 2 + 1              # Max length of the query string (has two integers and an operand [e.g. '22+10'])
max_answer_length = 3                                  # Max length of the answer string (the longest resulting query string is ' 1-99'='-98')

# Create the data
(MNIST_data, MNIST_labels), _ = tf.keras.datasets.mnist.load_data()
X_text, X_img, y_text, y_img = create_data(highest_integer)
print(X_text.shape, X_img.shape, y_text.shape, y_img.shape)


## Display the samples
def display_sample(n):
    labels = ['X_img:', 'y_img:']
    for i, data in enumerate([X_img, y_img]):
        plt.subplot(1,2,i+1)
        # plt.set_figheight(15)
        plt.axis('off')
        plt.title(labels[i])
        plt.imshow(np.hstack(data[n]), cmap='gray')
    print('='*50, f'\nQuery #{n}\n\nX_text: "{X_text[n]}" = y_text: "{y_text[n]}"')
    plt.show()

for _ in range(10):
    display_sample(np.random.randint(0, 10000, 1)[0])

"""One-hot encoding and decoding of queries and answers."""

# One-hot encode/decode text queries and answers so RNNs can use them

def encode_labels(labels, max_len=3):
  n = len(labels)
  length = len(labels[0])
  char_map = dict(zip(unique_characters, range(len(unique_characters))))
  one_hot = np.zeros([n, length, len(unique_characters)])
  for i, label in enumerate(labels):
      m = np.zeros([length, len(unique_characters)])
      for j, char in enumerate(label):
          m[j, char_map[char]] = 1
      one_hot[i] = m

  return one_hot


def decode_labels(labels):
    pred = np.argmax(labels, axis=2)
    predicted = [''.join([unique_characters[i] for i in j]) for j in pred]

    return predicted

X_text_onehot = encode_labels(X_text)
y_text_onehot = encode_labels(y_text)

print(X_text_onehot.shape, y_text_onehot.shape)

"""Text-to-text model."""

def build_text2text_model():

    # initializing a sequential model
    text2text = tf.keras.Sequential()

    # Encode the input sequence with an RNN to get a 256-dim vector
    # Here the input has shape [5, 13]: 5 time steps, 13 possible characters
    # Each of the 5 characters is fed to the RNN one by one
    # For variable-length sequences (like sentences), use input_shape=(None, unique_characters)

    text2text.add(LSTM(256, input_shape=(None, len(unique_characters))))

    # Decoder RNN:
    # Feed it its own previous output at each time step
    # Do this for 3 steps, since the answer is at most 3 characters long

    text2text.add(RepeatVector(max_answer_length))

    # return_sequences=True makes the RNN output at every time step
    # with shape (num_samples, timesteps, output_dim)
    # need this because TimeDistributed below expects a full sequence over time

    text2text.add(LSTM(256, return_sequences=True))

    # Apply a Dense layer at each time step. For every step in the sequence, it picks which character to output

    text2text.add(TimeDistributed(Dense(len(unique_characters), activation='softmax')))

    # compile the model using categorical crossentropy as a loss function
    text2text.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    text2text.summary()

    return text2text

"""Compute digit and sequence level accuracies

"""

def compute_digit_and_sequence_accuracy(y_true_onehot, y_pred_onehot):

    """
    Compute accuracy for sequence models at two levels:

    y_true_onehot: (N, T, vocab_size)
    y_pred_onehot: (N, T, vocab_size)

    Returns:
    digit_acc: % of individual positions guessed correctly
    seq_acc : % of whole sequences guessed perfectly

    """


    # Convert one-hot/posterior to class indices
    true_idx = np.argmax(y_true_onehot, axis=-1)   # (N, T)
    pred_idx = np.argmax(y_pred_onehot, axis=-1)

    # Digit-level accuracy: per-position correctness
    digit_acc = np.mean(pred_idx == true_idx)

    # Sequence-level accuracy: all positions in a sequence correct
    seq_correct = np.all(pred_idx == true_idx, axis=1)
    seq_acc = np.mean(seq_correct)

    return digit_acc, seq_acc

"""Text-to-Text: Training and Evaluating the Model

"""

import pandas as pd
from IPython.display import display

def train_and_evaluate_text2text(select_model, train_sizes=[0.5, 0.25, 0.1], epochs=10, batch_size=128):

    # Training a text2text model on several train/test splits and accuracy

    results = {}
    X = X_text_onehot
    y = y_text_onehot

    for train_size in train_sizes:
        model = select_model
        (X_train, X_test,
         y_train, y_test,
         X_text_train, X_text_test,
         y_text_train_str, y_text_test_str) = train_test_split(
            X, y,
            X_text, y_text,
            train_size=train_size,
            random_state=42,
            shuffle=True
        )

        # Training
        hist = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            # verbose=2
        )

        # Evaluate
        eval_res = model.evaluate(X_test, y_test, verbose=0)
        results[train_size] = {
            "history": hist.history,
            "eval_loss": eval_res[0],
            "eval_acc": eval_res[1],
            "n_train": X_train.shape[0],
            "n_test": X_test.shape[0],
        }

        # Predictions on test set
        preds = model.predict(X_test, batch_size=256)
        pred_strings = decode_labels(preds)
        true_strings = decode_labels(y_test)

        print(f"\nTrain size {train_size}: "
              f"test accuracy = {results[train_size]['eval_acc']:.4f}, "
              f"test loss = {results[train_size]['eval_loss']:.4f}")

        # Picking mismatches
        mismatch_rows = []
        for i, (q, pred, true_) in enumerate(
            zip(X_text_test, pred_strings, true_strings)
        ):
            if pred != true_:
                mismatch_rows.append(
                    {
                        "test_index": i,
                        "query": q,
                        "true_answer": true_,
                        "predicted_answer": pred,
                    }
                )
            if len(mismatch_rows) >= 10:
                break

        if mismatch_rows:
            print("Some misclassified queries (test_index, query, predicted, true):")
            for row in mismatch_rows:
                print(f"  {row['test_index']:4d} | "
                      f"'{row['query']}' | pred '{row['predicted_answer']}' "
                      f"| true '{row['true_answer']}'")
        else:
            print("No mismatches among first test examples.")

        digit_acc, seq_acc = compute_digit_and_sequence_accuracy(y_test, preds)
        results[train_size]["seq_acc"] = seq_acc
        print(f"(train_size={train_size})")
        print(f"  Digit-level accuracy    : {digit_acc:.4f}")
        print(f"  Sequence-level accuracy : {seq_acc:.4f}")

        # Comparision table (20 samples from test set)

        n_vis = min(20, len(X_text_test))
        vis_df = pd.DataFrame({
            "query": X_text_test[:n_vis],
            "true_answer": true_strings[:n_vis],
            "predicted_answer": pred_strings[:n_vis],
        })
        vis_df["correct"] = vis_df["true_answer"] == vis_df["predicted_answer"]
        print("\nSample of predictions on the test set:")
        display(vis_df)

    return results, model

"""Text-to-Text: Predicting on few samples from test set

"""

def predict_sample_text2text(model, sample_index=0):

    # Predicting one sample from X_text_onehot or a random one and print predicted vs true.

    (X_train_oh, X_test_oh,
      y_train_oh, y_test_oh,
      X_train_str, X_test_str,
      y_train_str, y_test_str) = train_test_split(
        X_text_onehot, y_text_onehot,
        X_text, y_text,
        train_size=0.5,
        random_state=42,
        shuffle=True
    )
    x = X_test_oh[sample_index:sample_index + 1]
    y_true = decode_labels(y_test_oh[sample_index:sample_index + 1])[0]
    query = X_test_str[sample_index]


    pred = model.predict(x)
    pred_string = decode_labels(pred)[0]
    correct = (pred_string == y_true)

    print(f"Query     : '{query}'")
    print(f"Predicted : '{pred_string}'")
    print(f"True      : '{y_true}'")
    print(f"Correct   : {correct}")

    plt.figure(figsize=(6, 1.5))
    plt.axis("off")
    color = "green" if correct else "red"
    text = f"Query: {query}   |   Pred: {pred_string}   |   True: {y_true}"
    plt.text(0.01, 0.5, text, fontsize=12, color=color)
    plt.tight_layout()
    plt.show()
    return pred_string, y_true

"""Text-to-Text: RUN

"""

split = [0.1, 0.25, 0.5]
epochs = 50
batch_size = 64

results, model = train_and_evaluate_text2text(build_text2text_model(), split, epochs, batch_size)

print(f"Results: {results}")
for i in range(5):
  predict_sample_text2text(model, sample_index=10)

splits = sorted(results.keys())
accs   = [results[s]["eval_acc"] for s in splits]
seq_accs  = [results[s]["seq_acc"]  for s in splits]

char_minus_seq = [c - s for c, s in zip(accs, seq_accs)]
x = np.arange(len(splits))
plt.figure(figsize=(8, 6))

plt.bar(x, seq_accs, label="Sequence-Level Accuracy")
plt.bar(x, char_minus_seq, bottom=seq_accs, label="Character-Level Accuracy")

for i, (c_acc, s_acc) in enumerate(zip(accs, seq_accs)):
    plt.text(x[i], s_acc/2, f"{s_acc:.2f}", ha="center", va="center", color="black")  # seq in middle
    plt.text(x[i], c_acc + 0.01, f"{c_acc:.2f}", ha="center", va="bottom", color="black")  # char at top

plt.ylim(0, 1.02)
plt.xticks(x, split)
plt.xlabel("Train-Test Split (%)")
plt.ylabel("Accuracy")
plt.title("Accuracy Across Different Train-Test Splits")
plt.legend()
plt.tight_layout()
plt.show()

"""Image-to-text model."""

def build_img2text_model():

    model = tf.keras.Sequential()
    image_shape = (28, 28, 1)

    # For feature extraction, we used TimeDistributed CNN Layers
    model.add(TimeDistributed(Conv2D(32, (3, 3), activation='relu'), input_shape=(None, *image_shape)))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))
    model.add(TimeDistributed(Conv2D(64, (3, 3), activation='relu')))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))
    model.add(TimeDistributed(Flatten()))

    # Encoder
    model.add(LSTM(256, return_sequences=False))

    # Repeat the encoded vector once per output time step

    model.add(RepeatVector(max_answer_length))

    # LSTM decoder that outputs one hidden state per predicted character

    model.add(LSTM(256, return_sequences=True))

    # For each time step, to predict a character
    model.add(TimeDistributed(Dense(len(unique_characters), activation="softmax")))


    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )

    model.summary()
    return model


def train_and_evaluate_img2text(select_model, test_size=0.25, epochs=50, batch_size=128):

    results = {}

    X = np.expand_dims(X_img, axis=-1)
    y = y_text_onehot

    print("\n" + "=" * 70)
    print(f"Training image-to-text model with test_size = {test_size}")

    model = select_model

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        shuffle=True,
        random_state=42
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
    )

    # Evaluate on test set
    eval_loss, eval_acc = model.evaluate(X_test, y_test, verbose=0)
    results[test_size] = {
        "history": history.history,
        "eval_loss": float(eval_loss),
        "eval_acc": float(eval_acc),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
    }
    print(f"Test accuracy: {eval_acc:.4f}, test loss: {eval_loss:.4f}")

    # a few misclassified examples
    y_pred = model.predict(X_test, batch_size=256)
    pred_strings = decode_labels(y_pred)
    true_strings = decode_labels(y_test)

    mismatches = []
    for i, (p, t) in enumerate(zip(pred_strings, true_strings)):
        if p != t:
            mismatches.append((i, p, t))
        if len(mismatches) >= 5:
            break

    if mismatches:
        print("Some misclassified examples (index_in_test, predicted, true):")
        for idx, p, t in mismatches:
            print(f"  {idx}: '{p}'   vs   '{t}'")
    else:
        print("No mismatches in first few examples.")
        for i in range(min(5, len(pred_strings))):
            print(f"  {i}: pred='{pred_strings[i]}'  true='{true_strings[i]}'")

    digit_acc, seq_acc = compute_digit_and_sequence_accuracy(y_test, y_pred)
    print(f"  Digit-level accuracy    : {digit_acc:.4f}")
    print(f"  Sequence-level accuracy : {seq_acc:.4f}")

    return results, model

"""Image-to-Text: Predicting on few samples from test set

"""

def predict_sample_img2text(model, sample_index=0):

    X_samp = np.expand_dims(X_img, axis=-1)
    X_train, X_test, y_train, y_test = train_test_split(
        X_samp, y_text_onehot,
        train_size=0.25,
        shuffle=True,
        random_state=42,
    )
    x = X_test[sample_index:sample_index + 1]
    y_true = decode_labels(y_test[sample_index:sample_index + 1])[0]


    y_pred = model.predict(x)
    pred_string = decode_labels(y_pred)[0]
    print(f"Predicted: '{pred_string}'  |  True: '{y_true}'")
    return pred_string, y_true

img2text_results, img2text_model = train_and_evaluate_img2text(
    build_img2text_model(),
    test_size=0.25,
    epochs=50,
    batch_size=32,
)

print("Image-to-text results:", img2text_results)


for i in range(10):
    predict_sample_img2text(img2text_model, sample_index=i)

"""Text-to-image model."""

y_img = y_img.astype("float32")
if y_img.max() > 1.0:
    y_img /= 255.0


def build_text2img_model():

    vocab_size = len(unique_characters)

    # Encoder
    encoder_inputs = Input(shape=(max_query_length, vocab_size))
    encoder_state = LSTM(256)(encoder_inputs)

    # Decoder
    x = RepeatVector(max_answer_length)(encoder_state)
    x = LSTM(256, return_sequences=True)(x)

    # Project each time step to a 7x7x32 feature map
    x = TimeDistributed(Dense(7 * 7 * 32, activation="relu"))(x)
    x = TimeDistributed(Reshape((7, 7, 32)))(x)

    # Upsample to 14x14, then 28x28 with deconvolutions
    x = TimeDistributed(
        Conv2DTranspose(32, (3, 3), strides=2, padding="same", activation="relu")
    )(x)
    x = TimeDistributed(
        Conv2DTranspose(16, (3, 3), strides=2, padding="same", activation="relu")
    )(x)

    # Final 1-channel digit image, pixels in [0, 1]
    x = TimeDistributed(
        Conv2D(1, (3, 3), padding="same", activation="sigmoid")
    )(x)

    # Remove the channel axis so the shape becomes (time, 28, 28).
    decoder_outputs = Reshape((max_answer_length, 28, 28))(x)

    model = Model(encoder_inputs, decoder_outputs)
    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["mse"]
    )
    model.summary()
    return model


def train_and_evaluate_text2img(select_model, test_size=0.25, epochs=50, batch_size=128):

    results = {}

    X = X_text_onehot
    y = y_img

    print("\n" + "=" * 70)
    print(f"Training text-to-image model with test_size = {test_size}")

    model = select_model

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        shuffle=True,
        random_state=42
    )

    es = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[es],
        verbose=2,
    )

    eval_loss, eval_mse = model.evaluate(X_test, y_test, verbose=0)
    results[test_size] = {
        "history": history.history,
        "eval_loss": float(eval_loss),
        "eval_mse": float(eval_mse),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
    }
    print(f"Test BCE loss: {eval_loss:.6f}, test MSE: {eval_mse:.6f}")
    y_pred = model.predict(X_test[:10], batch_size=10)
    per_example_mse = np.mean((y_pred - y_test[:10]) ** 2, axis=(1, 2, 3))
    print("Per-example MSE of first 10 test samples:", per_example_mse)

    return results, model


def visualize_text2img_sample(model, sample_index=0):

    X_train, X_test, y_train, y_test, X_text_train, X_text_test = train_test_split(
        X_text_onehot,
        y_img,
        X_text,
        test_size=0.25,
        shuffle=True,
        random_state=42,
    )
    x = X_test[sample_index:sample_index + 1]
    y_true_imgs = y_test[sample_index]
    query_text = X_text_test[sample_index]


    y_pred_imgs = model.predict(x)[0]
    y_pred_imgs = np.clip(y_pred_imgs, 0.0, 1.0)

    # ground truth vs generated images
    fig, axes = plt.subplots(2, 1, figsize=(6, 4))
    axes[0].set_title(f'True answer images for query: "{query_text}"')
    axes[0].axis("off")
    axes[0].imshow(np.hstack(y_true_imgs), cmap="gray")

    axes[1].set_title("Generated answer images (model output)")
    axes[1].axis("off")
    axes[1].imshow(np.hstack(y_pred_imgs), cmap="gray")

    plt.tight_layout()
    plt.show()

    return y_true_imgs, y_pred_imgs, query_text

text2img_split = 0.25
text2img_epochs = 100
text2img_batch_size = 32

text2img_results, text2img_model = train_and_evaluate_text2img(
    build_text2img_model(),
    test_size=text2img_split,
    epochs=text2img_epochs,
    batch_size=text2img_batch_size,
)

print("Text-to-image results:", text2img_results)


for i in range(5):
    visualize_text2img_sample(
        text2img_model,
        sample_index=i
    )

"""Evaluating the generated images with simple digit classifier.

"""

NUM_DIGIT_CLASSES = 11


def prepare_digit_classifier_data():
    """
    Images: 28x28 patches from y_img for each answer position
    Labels: taken from y_text_onehot via decode_labels;
        non-digits are mapped to class 10 ("blank")
    """

    # Decode all answer strings from one-hot
    all_answer_strings = decode_labels(y_text_onehot)

    N = y_img.shape[0]
    T = max_answer_length

    # Images: (N, T, 28, 28) -> (N*T, 28, 28, 1)
    imgs = y_img.reshape(N * T, 28, 28, 1).astype("float32")

    labels = np.zeros(N * T, dtype=np.int32)

    for i, ans in enumerate(all_answer_strings):
        for t in range(T):
            c = ans[t]
            idx = i * T + t
            if c.isdigit():
                labels[idx] = int(c)
            else:
                labels[idx] = 10

    return imgs, labels

def build_digit_classifier():
    """
    Here we built an CNN classifier:
      Input: 28x28x1 image
      Output: 11 classes (0-9 digits + blank)
    """
    inp = Input(shape=(28, 28, 1))

    x = Conv2D(32, (3, 3), padding="same", activation="relu")(inp)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = MaxPooling2D((2, 2))(x)

    x = Flatten()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    out = Dense(NUM_DIGIT_CLASSES, activation="softmax")(x)

    model = Model(inp, out)
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    model.summary()
    return model


def train_digit_classifier(test_size=0.25, epochs=10, batch_size=128):
    """
    Here we train a classifier on ground-truth answer images y_img

    It Returns:
        digit_model - trained classifier
        X_train, X_test, y_train, y_test - for later analysis
    """
    imgs, labels = prepare_digit_classifier_data()
    X_train, X_test, y_train, y_test = train_test_split(
        imgs, labels,
        test_size=test_size,
        shuffle=True,
        random_state=42,
        stratify=labels
    )

    digit_model = build_digit_classifier()
    history = digit_model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
    )

    loss, acc = digit_model.evaluate(X_test, y_test, verbose=0)
    print(f"Digit classifier test accuracy on real answer images: {acc:.4f}")

    return digit_model, (X_train, X_test, y_train, y_test)

def evaluate_generated_images_with_classifier(text2img_model,
                                              digit_model,
                                              test_size_for_split=0.25,
                                              batch_size=128):
    """
    Evaluating a text-to-image model using trained digit classifier
    """
    X_train, X_test, y_train, y_test, y_text_train, y_text_test = train_test_split(
        X_text_onehot,
        y_img,
        y_text_onehot,
        test_size=test_size_for_split,
        shuffle=True,
        random_state=42,
    )

    # Decode answer strings for test set
    answer_strings_test = decode_labels(y_text_test)

    num_samples = X_test.shape[0]
    T = max_answer_length

    y_pred_imgs = text2img_model.predict(X_test, batch_size=batch_size)

    gen_imgs_flat = y_pred_imgs.reshape(num_samples * T, 28, 28, 1)
    true_labels = np.zeros(num_samples * T, dtype=np.int32)
    for i, ans in enumerate(answer_strings_test):
        for t in range(T):
            c = ans[t]
            idx = i * T + t
            if c.isdigit():
                true_labels[idx] = int(c)
            else:
                true_labels[idx] = 10

    logits = digit_model.predict(gen_imgs_flat, batch_size=batch_size)
    pred_classes = np.argmax(logits, axis=1)
    digit_acc = np.mean(pred_classes == true_labels)

    correct_seq = 0
    for i in range(num_samples):
        start = i * T
        end = start + T
        if np.all(pred_classes[start:end] == true_labels[start:end]):
            correct_seq += 1
    seq_acc = correct_seq / num_samples

    print(f"Digit-level accuracy on GENERATED images: {digit_acc:.4f}")
    print(f"Sequence-level accuracy on GENERATED answers: {seq_acc:.4f}")

    return digit_acc, seq_acc

# Training digit classifier on real answer images
digit_model, _ = train_digit_classifier(
    test_size=0.25,
    epochs=10,
    batch_size=128,
)

# Evaluating text-to-image model
digit_acc, seq_acc = evaluate_generated_images_with_classifier(
    text2img_model=text2img_model,
    digit_model=digit_model,
    test_size_for_split=0.25,
    batch_size=128,
)

"""Text-to_Text: with Additional Layers.

"""

def build_text2text_model_deep():
    model = tf.keras.Sequential()

    # Encoder: 2 stacked LSTMs
    model.add(
        LSTM(
            256,
            return_sequences=True,
            input_shape=(max_query_length, len(unique_characters)),
        )
    )
    model.add(
        LSTM(
            256,
            return_sequences=True,
        )
    )
    model.add(LSTM(256))

    # Decoder
    model.add(RepeatVector(max_answer_length))
    model.add(LSTM(256, return_sequences=True))
    model.add(TimeDistributed(Dense(len(unique_characters), activation="softmax")))

    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    model.summary()
    return model

split = [0.5]
epochs = 100
batch_size = 128

results_deep, model_deep = train_and_evaluate_text2text(build_text2text_model_deep(), split, epochs, batch_size)
print(f"Results: {results_deep}")

for i in range(10):
  predict_sample_text2text(model_deep, sample_index=i)

"""Image-to-Text: with Additional Layers

"""

def build_img2text_model_deep():
    """
    Image-to-text encoder-decoder with a stacked ConvLSTM encoder.
    """
    model = tf.keras.Sequential()
    image_shape = (28, 28, 1)

    # TimeDistributed CNN feature extractor
    model.add(
        TimeDistributed(
            Conv2D(32, (3, 3), activation="relu"),
            input_shape=(None, *image_shape),
        )
    )
    model.add(TimeDistributed(MaxPooling2D((2, 2))))
    model.add(TimeDistributed(Conv2D(64, (3, 3), activation="relu")))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))
    model.add(TimeDistributed(Flatten()))

    # Encoder: 2 stacked LSTMs
    model.add(
        LSTM(
            256,
            return_sequences=True,
        )
    )
    model.add(
        LSTM(
            256,
            return_sequences=False,
        )
    )

    # Decoder
    model.add(RepeatVector(max_answer_length))
    model.add(LSTM(256, return_sequences=True))
    model.add(
        TimeDistributed(
            Dense(len(unique_characters), activation="softmax")
        )
    )

    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )

    model.summary()
    return model

img2text_results_deep, img2text_model_deep = train_and_evaluate_img2text(
    build_img2text_model_deep(),
    test_size=0.25,
    epochs=50,
    batch_size=128,
)

print("Image-to-text results:", img2text_results_deep)

for i in range(10):
    predict_sample_img2text(img2text_model_deep, sample_index=i)

def build_text2img_model_deep():
    """
    Text-to-image model with a stacked LSTM encoder.
    """
    vocab_size = len(unique_characters)

    # Encoder: 2 stacked LSTMs
    encoder_inputs = Input(shape=(max_query_length, vocab_size))

    x = LSTM(
        256,
        return_sequences=True,
    )(encoder_inputs)
    x = LSTM(
        256,
        return_sequences=True,
    )(x)
    encoder_state = LSTM(256,
        return_sequences=False)(x)

    # Decoder:
    x = RepeatVector(max_answer_length)(encoder_state)
    x = LSTM(256, return_sequences=True)(x)

    x = TimeDistributed(Dense(7 * 7 * 32, activation="relu"))(x)
    x = TimeDistributed(Reshape((7, 7, 32)))(x)

    x = TimeDistributed(
        Conv2DTranspose(32, (3, 3), strides=2, padding="same", activation="relu")
    )(x)
    x = TimeDistributed(
        Conv2DTranspose(16, (3, 3), strides=2, padding="same", activation="relu")
    )(x)

    x = TimeDistributed(
        Conv2D(1, (3, 3), padding="same", activation="sigmoid")
    )(x)

    decoder_outputs = Reshape((max_answer_length, 28, 28))(x)

    model = Model(encoder_inputs, decoder_outputs)
    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["mse"],
    )
    model.summary()
    return model

text2img_splits = 0.25
text2img_epochs = 100
text2img_batch_size = 32

text2img_results_deep, text2img_model_deep = train_and_evaluate_text2img(
    build_text2img_model_deep(),
    test_size=text2img_splits,
    epochs=text2img_epochs,
    batch_size=text2img_batch_size,
)

print("Text-to-image results:", text2img_results_deep)


for i in range(5):
    visualize_text2img_sample(
        text2img_model_deep,
        sample_index=i
    )

digit_model_n, _ = train_digit_classifier(
    test_size=0.25,
    epochs=10,
    batch_size=128,
)

digit_acc_deep, seq_acc_deep = evaluate_generated_images_with_classifier(
    text2img_model=text2img_model_deep,
    digit_model=digit_model_n,
    test_size_for_split=0.25,
    batch_size=128,
)