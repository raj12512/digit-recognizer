import gradio as gr
import numpy as np
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
from PIL import Image

# ----------------------
# Step 1: Load or train model
# ----------------------
try:
    model = load_model("mnist_model.h5")
except:
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    y_train = to_categorical(y_train)
    y_test = to_categorical(y_test)

    model = Sequential([
        Flatten(input_shape=(28,28)),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, epochs=3, batch_size=32)
    model.save("mnist_model.h5")

# ----------------------
# Step 2: Prediction function
# ----------------------
def predict_digit(image):
    """
    Input: 28x28 PIL image or numpy array
    Output: Dict of predictions
    """
    # Convert image to grayscale if needed
    img = np.array(image)
    if img.ndim == 3:
        img = np.mean(img, axis=2)
    
    # Resize to 28x28 if not already
    if img.shape != (28,28):
        img = Image.fromarray(img).resize((28,28))
        img = np.array(img)
    
    # Normalize
    img = img / 255.0
    img = img.reshape(1,28,28)
    
    pred = model.predict(img, verbose=0)
    return {str(i): float(pred[0][i]) for i in range(10)}

# ----------------------
# Step 3: Gradio Interface
# ----------------------
iface = gr.Interface(
    fn=predict_digit,
    inputs=gr.inputs.Image(shape=(28,28), image_mode='L', invert_colors=True, source="canvas"),
    outputs=gr.outputs.Label(num_top_classes=1),
    title="Handwritten Digit Recognizer",
    description="Draw a digit (0-9) and the model will predict it!"
)

iface.launch()
