import tf2onnx
import tensorflow as tf
import os


def convert_keras_to_onnx(models_dir, model_file):
    # Charger ton modèle Keras
    model = tf.keras.models.load_model(os.path.join(models_dir, model_file))

    # --- Encoder ONNX ---
    encoder_inputs = model.get_layer("encoder_input").input
    _, state_h_enc, state_c_enc = model.get_layer("encoder_lstm").output
    encoder_model = tf.keras.Model(encoder_inputs, [state_h_enc, state_c_enc])

    # Convertir en ONNX
    spec = (tf.TensorSpec(encoder_model.input.shape, tf.float32, name="encoder_input"),)
    encoder_onnx, _ = tf2onnx.convert.from_keras(encoder_model, input_signature=spec, opset=13)
    with open(os.path.join(models_dir, "encoder.onnx"), "wb") as f:
        f.write(encoder_onnx.SerializeToString())

    # --- Decoder step ONNX ---
    decoder_inputs = model.get_layer("decoder_input").input
    dec_emb = model.get_layer("dec_embedding")(decoder_inputs)

    decoder_state_input_h = tf.keras.Input(shape=(512,), name="dec_state_h")
    decoder_state_input_c = tf.keras.Input(shape=(512,), name="dec_state_c")
    decoder_lstm = model.get_layer("decoder_lstm")
    decoder_outputs, state_h, state_c = decoder_lstm(
        dec_emb, initial_state=[decoder_state_input_h, decoder_state_input_c]
    )
    dropout_out = model.get_layer("dropout_3")(decoder_outputs)
    decoder_dense = model.get_layer("output_classifier")
    decoder_outputs = decoder_dense(dropout_out)

    decoder_step_model = tf.keras.Model(
        [decoder_inputs, decoder_state_input_h, decoder_state_input_c],
        [decoder_outputs, state_h, state_c]
    )

    # Convertir decoder en ONNX
    spec = (
        tf.TensorSpec([1,1], tf.float32, name="decoder_input"),
        tf.TensorSpec([1,512], tf.float32, name="dec_state_h"),
        tf.TensorSpec([1,512], tf.float32, name="dec_state_c"),
    )
    decoder_onnx, _ = tf2onnx.convert.from_keras(decoder_step_model, input_signature=spec, opset=13)
    with open(os.path.join(models_dir, "decoder.onnx"), "wb") as f:
        f.write(decoder_onnx.SerializeToString())


if __name__ == "__main__":
    convert_keras_to_onnx("models", "model.keras")
