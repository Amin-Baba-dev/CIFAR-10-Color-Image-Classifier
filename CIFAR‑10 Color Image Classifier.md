# 🖼️ CIFAR‑10 Color Image Classifier (CNN)

This repository provides a complete TensorFlow/Keras implementation of a Convolutional Neural Network (CNN) designed to classify 32×32 RGB images from the CIFAR‑10 dataset into 10 distinct classes (airplanes, cars, birds, cats, etc.). 

The architecture leverages `Conv2D`, `MaxPooling2D`, and `BatchNormalization` layers to push accuracy above **80%**.

---

## 🚀 Complete Code

Below is the full script. Simply copy, run, and watch the model train.

```python
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# 1. Load CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# 2. Preprocess data
# Normalize pixel values to [0,1]
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Convert labels to one-hot encoding (or use sparse_categorical_crossentropy)
y_train = tf.keras.utils.to_categorical(y_train, num_classes=10)
y_test = tf.keras.utils.to_categorical(y_test, num_classes=10)

# 3. Build the CNN model
model = models.Sequential([
    # First convolutional block
    layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.2),

    # Second convolutional block
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),

    # Third convolutional block
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.4),

    # Fully connected layers
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

# 4. Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 5. Train the model
history = model.fit(x_train, y_train,
                    epochs=30,
                    batch_size=64,
                    validation_split=0.2,
                    verbose=1)

# 6. Evaluate on test set
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f'\nTest accuracy: {test_acc:.4f}')

model.summary()

🧠 Explanation of Design Decisions
Why use Convolutional Layers (Conv2D)?

    CIFAR‑10 images are 32×32 RGB – they have spatial structure (edges, textures, shapes).

    Dense layers treat each pixel independently and cannot capture local patterns.

    Conv2D layers apply learnable filters that slide over the image, detecting features like edges or colour blobs, and they share weights, drastically reducing the number of parameters and enabling translation invariance.

Why use MaxPooling2D?

    Downsampling reduces the spatial dimensions, which:

        Decreases computational load and number of parameters.

        Increases the receptive field of subsequent convolutions, helping the network learn higher‑level features.

        Provides a degree of translation invariance.

Why use BatchNormalization?

    Normalises the activations of each layer, which:

        Speeds up training by allowing higher learning rates.

        Reduces internal covariate shift, making the network more stable.

        Acts as a mild regulariser, often reducing the need for heavy dropout.

Why use Dropout?

    CIFAR‑10 is a relatively small dataset (50k training images). CNNs can easily overfit.

    Dropout randomly turns off neurons during training, forcing the network to learn redundant representations and improving generalisation.

    We increase the dropout rate progressively in deeper layers (where more overfitting occurs).

Why this architecture (three convolutional blocks + dense layers)?

    Starting with 32 filters and doubling to 64, then 128 – a common pattern that increases feature depth as spatial size shrinks, balancing expressiveness and parameter count.

    Two convolutional layers per block allow learning more complex features per scale (e.g., first edge, then corners, then patterns).

    The dense head (256 units) combines all high‑level features for the final classification.

Why padding='same'?

    Preserves the spatial dimensions after convolution, making it easier to stack layers and design the network (downsampling only happens at MaxPooling). This avoids shrinking too fast.

Why adam optimizer?

    Adaptive learning rate – works well out‑of‑the‑box without much tuning, converges quickly.

Why 30 epochs?

    Empirical: CIFAR‑10 with this architecture typically plateaus around 25–35 epochs. We used a validation split to monitor overfitting.

Why categorical_crossentropy?

    Standard loss for multi‑class classification with one‑hot encoded labels. (Alternatively, use sparse_categorical_crossentropy if labels are integers.)

Why batch_size=64?

    A balance between GPU memory utilisation and stable gradient estimates.
