import tensorflow as tf
from tensorflow.keras import layers, Model
import matplotlib.pyplot as plt
import numpy as np

latent_dim = 2  # latent space size

# Encoder
inputs = layers.Input(shape=(28, 28, 1))
x = layers.Flatten()(inputs)
x = layers.Dense(256, activation="relu")(x)
mu = layers.Dense(latent_dim)(x)
log_var = layers.Dense(latent_dim)(x)

# Reparameterization trick
def sampling(args):
    mu, log_var = args
    epsilon = tf.random.normal(shape=(tf.shape(mu)[0], latent_dim))
    return mu + tf.exp(0.5 * log_var) * epsilon

z = layers.Lambda(sampling)([mu, log_var])

# Decoder
decoder_input = layers.Input(shape=(latent_dim,))
d = layers.Dense(256, activation="relu")(decoder_input)
d = layers.Dense(28*28, activation="sigmoid")(d)
outputs = layers.Reshape((28, 28, 1))(d)
decoder = Model(decoder_input, outputs)

# Full VAE
outputs = decoder(z)
vae = Model(inputs, outputs)

# VAE Loss
reconstruction_loss = tf.keras.losses.binary_crossentropy(tf.keras.backend.flatten(inputs),
                                                          tf.keras.backend.flatten(outputs))
reconstruction_loss *= 28 * 28
kl_loss = -0.5 * tf.reduce_sum(1 + log_var - tf.square(mu) - tf.exp(log_var), axis=1)
vae_loss = tf.reduce_mean(reconstruction_loss + kl_loss)
vae.add_loss(vae_loss)
vae.compile(optimizer="adam")

# Load MNIST
(x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

# Train VAE
vae.fit(x_train, epochs=20, batch_size=128, validation_data=(x_test, None))

# Generate new samples
z_samples = np.random.normal(size=(10, latent_dim))
generated_imgs = decoder.predict(z_samples)

# Plot generated images
plt.figure(figsize=(20, 4))
for i in range(10):
    ax = plt.subplot(1, 10, i + 1)
    plt.imshow(generated_imgs[i].reshape(28, 28), cmap="gray")
    plt.axis("off")
plt.show()
