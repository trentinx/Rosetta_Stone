# app.py

import pickle
from flask import Flask, render_template, request
from pathlib import Path
from rosetta_flask.data_utils import *
                                      
print("--- Démarrage de l'application et chargement des modèles ---")

# Chargement des vocabulaires
with open(Path(__file__).parent.parent / "data" / "processed" / "vocabularies.pkl", 'rb') as f:
    vocabs = pickle.load(f)
    fr_vocab = vocabs['fr_vocab']
    en_vocab = vocabs['en_vocab']


# Chargement et préparation du modèle LSTM
model_path = Path(__file__).parent.parent / "models"
translator  = Translator(model_path / "encoder.onnx",model_path / "decoder.onnx", fr_vocab, en_vocab)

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
            translation_result, model_used = translate_with_fallback(original_text, translator)

    return render_template(
        'index.html',
        translation=translation_result,
        model=model_used,
        original_text=original_text
    )

if __name__ == '__main__':
    app.run(debug=True)
