import numpy as np
import onnx
import tensorflow as tf
import tf2onnx
import sys
import os
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input
from tensorflow import keras

input_shape = (1, 72, 72, 10)
s = (72, 72, 10)

os.environ["CUDA_VISIBLE_DEVICES"] = ""

tf.config.run_functions_eagerly(True)
model = keras.models.load_model(sys.argv[1], compile=False)
count = 0
input_layer = Input(shape=model.layers[0].input_shape[0][1:], name=model.layers[0].name)
x = input_layer
output = None

is_split_model = False
x_Y = None
x_C = None
for _idx, layer in enumerate(model.layers[1:]):
    layer_type = "common"
    if ("_y_" in layer.name) or layer.name.endswith("_Y") or layer.name.endswith("_y"):
        layer_type = "luma"
        if x_Y is None:
            x_Y = x[:, :, :, :16]
    elif (
        ("_c_" in layer.name) or layer.name.endswith("_C") or layer.name.endswith("_c")
    ):
        layer_type = "chroma"
        if x_C is None:
            x_C = x[:, :, :, 16:]

    elif (
        "tf_op_layer_strided_slice" == layer.name
        or "tf_op_layer_strided_slice_1" == layer.name
    ):
        continue

    if layer_type == "luma":
        x_Y = layer(x_Y)
        is_split_model = True
    elif layer_type == "chroma":
        x_C = layer(x_C)
        is_split_model = True
    else:
        x = layer(x)

    if "output_layer" in layer.name:
        count = count + 1
        if not is_split_model:
            output = x
            break
        if 2 == count:
            output = tf.keras.layers.Concatenate()([x_Y, x_C])
            break


tf_model = Model(inputs=input_layer, outputs=output)

model_onnx, _ = tf2onnx.convert.from_keras(
    tf_model, [tf.TensorSpec(input_shape, name="input_1")], opset=13
)

x = np.linspace(0, 1, np.prod(s)).reshape(input_shape).astype(np.float32)
results_tf = tf_model(x).numpy()
onnx.save(model_onnx, sys.argv[2])
