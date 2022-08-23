python model_conversion.py
python main.py --input_onnx IB_model.onnx --output NnlfSet0_model_float.sadl

echo "[INFO] WRITE INT16 MODEL"
tail -n 1 Q.log | ./naive_quantization NnlfSet0_model_float.sadl NnlfSet0_model_int16.sadl