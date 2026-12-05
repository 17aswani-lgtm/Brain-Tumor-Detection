
import tensorflow as tf

models = [
    "brain_tumor_model.keras",
    "mobilenetv2_brain_tumor.keras"
]

for file in models:
    print("\nMODEL:", file)

    model = tf.keras.models.load_model(file)

    print("Input Shape:", model.input_shape)
    print("Output Shape:", model.output_shape)

    for layer in model.layers:
        print(layer.name, layer.__class__.__name__, layer.get_config().get("scale"))
