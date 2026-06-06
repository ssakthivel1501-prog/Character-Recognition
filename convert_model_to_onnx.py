"""
Convert a Keras .h5 model to ONNX using Python 3.10/3.11 environment.
Run this script with a Python that has TensorFlow and tf2onnx installed:

py -3.10 -m pip install tensorflow tf2onnx
py -3.10 convert_model_to_onnx.py --input models/airwrite_model.h5 --output models/airwrite_model.onnx

"""
import argparse
import os


def convert_h5_to_onnx(input_path, output_path, opset=13):
    try:
        import tensorflow as tf
    except Exception as e:
        raise RuntimeError("TensorFlow is required to convert the model. Run this script with Python 3.10/3.11 where TensorFlow is installed.") from e
    try:
        import tf2onnx
    except Exception as e:
        raise RuntimeError("tf2onnx is required. Install with `pip install tf2onnx` in the Python 3.10 venv.") from e

    model = tf.keras.models.load_model(input_path, compile=False)
    # Create a sample input signature assuming model input is (1,28,28,1)
    spec = (tf.TensorSpec((1, 28, 28, 1), tf.float32, name="input"),)
    print(f"Converting {input_path} -> {output_path} (opset={opset})")
    model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=opset, output_path=output_path)
    print("Saved ONNX model to:", output_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', '-i', required=True, help='Path to .h5 Keras model')
    parser.add_argument('--output', '-o', required=False, help='Output ONNX path (defaults to same name with .onnx)')
    parser.add_argument('--opset', type=int, default=13, help='ONNX opset version')
    args = parser.parse_args()

    inp = args.input
    out = args.output or os.path.splitext(inp)[0] + '.onnx'
    convert_h5_to_onnx(inp, out, opset=args.opset)
