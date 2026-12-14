
import tensorflow as tf
import os

model_path = "models/terravision_resnet50.keras"

print("Checking model file...")

if os.path.exists(model_path):
    print("Model file found!")

    model = tf.keras.models.load_model(model_path)

    print("Model loaded successfully!")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)

else:
    print("Model file not found. Check the models folder.")
