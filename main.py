import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

# ===============================
# 1. Load Dataset
# ===============================

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# ===============================
# 2. Normalize Data
# ===============================

x_train = x_train / 255.0
x_test = x_test / 255.0

# Convert labels into categorical format
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# ===============================
# 3. Build Neural Network
# ===============================

model = Sequential([
    Flatten(input_shape=(28,28)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

# ===============================
# 4. Compile Model
# ===============================

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ===============================
# 5. Train Model
# ===============================

history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.2
)

# ===============================
# 6. Evaluate Model
# ===============================

loss, accuracy = model.evaluate(x_test, y_test)

print("\nTest Accuracy:", accuracy)
print("Test Loss:", loss)

# ===============================
# 7. Plot Accuracy
# ===============================

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Model Accuracy")
plt.show()