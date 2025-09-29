# app.py

from flask import Flask, render_template, request
import os
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input
import pickle
import numpy as np

# Importation des fonctions depuis le dossier src
from src.data_utils import clean_text, tokenize, translate_lstm_with_confidence_v2, translate_with_fallback_v4


print("--- Démarrage de l'application et chargement des modèles ---")

# Chargement des vocabulaires
with open("data/processed/vocabularies.pkl", 'rb') as f:
    vocabs = pickle.load(f)
    fr_vocab = vocabs['fr_vocab']
    en_vocab = vocabs['en_vocab']

# Chargement et préparation du modèle LSTM
models_dir = Path("models")
best_lstm_model = tf.keras.models.load_model(models_dir / "best_lstm_model.keras")

LSTM_HID_DIM = best_lstm_model.get_layer("encoder_lstm").units
encoder_model_lstm = Model(inputs=best_lstm_model.input[0], outputs=best_lstm_model.get_layer("encoder_lstm").output[1:])
decoder_state_input_h = Input(shape=(LSTM_HID_DIM,))
decoder_state_input_c = Input(shape=(LSTM_HID_DIM,))
decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]
decoder_input_single_step = Input(shape=(1,))
decoder_embedding_layer = best_lstm_model.get_layer("dec_embedding")
decoder_lstm_layer = best_lstm_model.get_layer("decoder_lstm")
output_layer = best_lstm_model.get_layer("output_classifier")
decoder_embedding = decoder_embedding_layer(decoder_input_single_step)
decoder_outputs, dec_state_h, dec_state_c = decoder_lstm_layer(decoder_embedding, initial_state=decoder_states_inputs)
logits = output_layer(decoder_outputs)
decoder_model_lstm = Model(inputs=[decoder_input_single_step] + decoder_states_inputs, outputs=[logits, dec_state_h, dec_state_c])

from transformers import pipeline
translator_hf = pipeline("translation_fr_to_en", model="Helsinki-NLP/opus-mt-fr-en")

print("--- Modèles chargés. L'application est prête. ---")

# Création de l'instance de l'application Flask
app = Flask(__name__)

# Définition la route principale
@app.route('/', methods=['GET', 'POST'])
def index():
    translation_result = None
    model_used = None
    original_text = ""

    if request.method == 'POST':
        original_text = request.form['text_to_translate']
        if original_text:
            # On appelle notre logique de fallback
            translation_result, model_used = translate_with_fallback_v4(
                french_sentence=original_text,
                my_model_encoder=encoder_model_lstm,
                my_model_decoder=decoder_model_lstm,
                hf_pipeline=traducteur_hf,
                fr_vocab=fr_vocab,
                en_vocab=en_vocab,
                FR_MAXLEN=FR_MAXLEN,
                EN_MAXLEN_DEC_IN=EN_MAXLEN_DEC_IN,
                clean_text=clean_text,
                tokenize=tokenize,
                translate_function_with_confidence=translate_lstm_with_confidence_v2
            )

    return render_template(
        'index.html',
        translation=translation_result,
        model=model_used,
        original_text=original_text
    )

if __name__ == '__main__':
    app.run(debug=True)