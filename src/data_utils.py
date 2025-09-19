# src/data_utils.py

import pandas as pd
import random
import json
from pathlib import Path
import numpy as np
import os
import re
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, SimpleRNN, Dense, Dropout
import optuna
import nltk
from tqdm.keras import TqdmCallback
from optuna.integration import TFKerasPruningCallback
from nltk.tokenize import word_tokenize, sent_tokenize
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt 
from wordcloud import WordCloud
try:
    import spacy
    nlp_fr = spacy.blank("fr")
    nlp_en = spacy.blank("en")
except ImportError:
    nlp_fr, nlp_en = None, None
from collections import Counter
from sklearn.model_selection import train_test_split

try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False
    # On peut ajouter un message pour informer l'utilisateur si la librairie est manquante
    print("Attention : La librairie 'wordcloud' n'est pas installée. Les fonctions de WordCloud seront désactivées.")


def load_and_deduplicate_data(fr_path, en_path):

    """
    Charge les fichiers bruts des textes anglais et français, supprime les lignes vides, et les 
    paires dupliquées.
    """
    # Chargement des fichiers bruts
    with open(fr_path, "r", encoding="utf-8") as f:
        fr_lines_raw = [line.strip() for line in f if line.strip()]
    with open(en_path, "r", encoding="utf-8") as f:
        en_lines_raw = [line.strip() for line in f if line.strip()]

    # Vérification de l'alignement
    assert len(fr_lines_raw) == len(en_lines_raw), "Les fichiers sources ne sont pas alignés"

    print(f"Nombre initial de paires: {len(fr_lines_raw)}")

    # Suppression des doublons (paires FR-EN)
    pairs = list(zip(fr_lines_raw, en_lines_raw))
    unique_pairs = list(dict.fromkeys(pairs))
    print(f"Nombre de paires après suppression des doublons: {len(unique_pairs)}")

    fr_lines_raw, en_lines_raw = zip(*unique_pairs)
    fr_lines_raw, en_lines_raw = list(fr_lines_raw), list(en_lines_raw)

    return fr_lines_raw, en_lines_raw
    

def log_sample_pairs(fr_lines, en_lines, sample_size=5):
    
    """
    Affiche un échantillon des premières et dernières paires pour vérification.
    """
    total_pairs = len(fr_lines)
    print(f"Nombre total de paires phrase-français/phrase-anglais : {total_pairs}")

    print("\nExemple des premières paires (FR | EN) :")
    for i in range(min(sample_size, total_pairs)):
        print(f"{i+1}: FR: {fr_lines[i]}  |  EN: {en_lines[i]}")

    print("\nExemple des dernières paires (FR | EN) :")
    for i in range(total_pairs - min(sample_size, total_pairs), total_pairs):
        print(f"{i+1}: FR: {fr_lines[i]}  |  EN: {en_lines[i]}")

# Fonction de nettoyage de base
def clean_text(s: str) -> str:
    """
    Nettoie et normalise une chaîne de caractères :
    1. Met en minuscules.
    2. Ajoute des espaces autour de la ponctuation pour une meilleure tokenisation.
    3. Supprime les caractères non désirés (garde lettres, chiffres, apostrophes, ponctuation de base).
    4. Réduit les espaces multiples à un seul.
    """
    s = s.lower()
    # Ajoute un espace autour de la ponctuation pour la traiter comme un token
    s = re.sub(r"([?.!,¿])", r" \1 ", s)
    # Supprime tout ce qui n'est pas un caractère alphanumérique, apostrophe ou ponctuation de base
    s = re.sub(r"[^a-zA-Z0-9'?.!,¿]+", " ", s)
    # Réduit les espaces multiples
    s = re.sub(r'\s+', ' ', s).strip()
    return s

# Unification de la tokenisation. spaCy est préférable, NLTK en fallback.
def tokenize(sentence: str, lang: str):
    """Tokenise une phrase en utilisant spaCy si possible, sinon NLTK."""
    if lang == "fr" and nlp_fr:
        return [tok.text for tok in nlp_fr.tokenizer(sentence)]
    if lang == "en" and nlp_en:
        return [tok.text for tok in nlp_en.tokenizer(sentence)]
    
    # Fallback sur NLTK
    return word_tokenize(sentence)


# Fonction de division du corpus
def split_corpus(fr_data, en_data, train_size=0.8, val_size=0.1, test_size=0.1, random_state=42):
    """Divise les données tokenisées en ensembles train/validation/test."""
    assert len(fr_data) == len(en_data), "Les corpus n'ont pas la même taille."
    assert train_size + val_size + test_size == 1.0, "La somme des tailles des splits doit être 1.0."
    
    indices = list(range(len(fr_data)))
    train_val_indices, test_indices = train_test_split(
        indices, test_size=test_size, random_state=random_state
    )
    val_relative_size = val_size / (train_size + val_size)
    train_indices, val_indices = train_test_split(
        train_val_indices, test_size=val_relative_size, random_state=random_state
    )
    
    return {
        "train_fr": [fr_data[i] for i in train_indices], "train_en": [en_data[i] for i in train_indices],
        "val_fr": [fr_data[i] for i in val_indices], "val_en": [en_data[i] for i in val_indices],
        "test_fr": [fr_data[i] for i in test_indices], "test_en": [en_data[i] for i in test_indices],
    }


def log_sequence_stats(list_of_token_lists, stage_name=""):
    lengths = [len(seq) for seq in list_of_token_lists]
    # Calcule la moyenne en évitant la division par zéro si la liste est vide
    avg_len = sum(lengths) / len(lengths) if lengths else 0
    print(f"Statistiques {stage_name}:")
    print(f"\tNombre d'exemples: {len(lengths)}")
    print(f"\tLongueur moyenne: {avg_len:.2f}")
    print(f"\tLongueur min: {min(lengths) if lengths else 0}")
    print(f"\tLongueur max: {max(lengths) if lengths else 0}")

    
# Pipeline principal de préparation des données
def prepare_data(fr_lines, en_lines):
    """
    Pipeline complet : nettoie, tokenise et divise le dataset.
    """
    print("Étape 1: Nettoyage et normalisation des phrases...")
    
    # Appliquer le nettoyage de base à toutes les lignes
    fr_cleaned = [clean_text(line) for line in fr_lines]
    en_cleaned = [clean_text(line) for line in en_lines]
    
    print(f"Exemple FR nettoyé: '{fr_lines[0]}' -> '{fr_cleaned[0]}'")
    print(f"Exemple EN nettoyé: '{en_lines[0]}' -> '{en_cleaned[0]}'")
    
    # Suppression des paires dupliquées *après* nettoyage
    pairs = list(zip(fr_cleaned, en_cleaned))
    unique_pairs = sorted(list(set(pairs))) # set pour dédoublonner, sorted pour la reproductibilité
    
    print(f"\nNombre de paires initiales : {len(pairs)}")
    print(f"Nombre de paires uniques après nettoyage : {len(unique_pairs)}")
    
    fr_unique, en_unique = zip(*unique_pairs)
    
    # Filtrage des paires vides qui auraient pu être créées par le nettoyage
    fr_final, en_final = [], []
    for fr, en in zip(fr_unique, en_unique):
        if fr and en: # Garder uniquement si les deux phrases ne sont pas vides
            fr_final.append(fr)
            en_final.append(en)
            
    print(f"Nombre de paires après filtrage des vides : {len(fr_final)}")

    print("\nÉtape 2: Tokenisation des phrases...")
    fr_tokenized = [tokenize(s, 'fr') for s in fr_final]
    en_tokenized = [tokenize(s, 'en') for s in en_final]

    print(f"Exemple FR tokenisé: {fr_tokenized[0]}")
    print(f"Exemple EN tokenisé: {en_tokenized[0]}")
    
    # Logging des stats
    log_sequence_stats(fr_tokenized, "Français (tokenisé)")
    log_sequence_stats(en_tokenized, "Anglais (tokenisé)")
    
    print("\nÉtape 3: Division en ensembles train/validation/test...")
   
    splits = split_corpus(fr_tokenized, en_tokenized)

    # Log info taille splits
    for split_name in ['train', 'val', 'test']:
        print(f"Taille du split {split_name}: {len(splits[f'{split_name}_fr'])} paires")
        
    return splits


# Fonctions de statistiques et de visualisation

def get_word_stats(tokenized_sentences: list):
    """Calcule les fréquences de tous les mots dans un corpus tokenisé."""
    flat_list = [word for sentence in tokenized_sentences for word in sentence]
    return Counter(flat_list)

def display_frequent_words(counter: Counter, lang_name: str, k: int = 10):
    """Affiche les k mots les plus et les moins fréquents."""
    all_words_sorted = counter.most_common()
    
    print(f"\n--- Statistiques pour : {lang_name} ---")
    
    # Affichage des plus fréquents
    df_top = pd.DataFrame(all_words_sorted[:k], columns=['Mot', 'Fréquence'])
    print(f"\nLes {k} mots les plus fréquents :")
    print(df_top)
    
    # Affichage des moins fréquents
    df_bottom = pd.DataFrame(all_words_sorted[-k:], columns=['Mot', 'Fréquence'])
    print(f"\nLes {k} mots les moins fréquents :")
    print(df_bottom)

def plot_top_words(counter: Counter, title: str, filename: str, k: int = 20):
    """Crée un graphique en barres des k mots les plus fréquents."""
    top_k_words = counter.most_common(k)
    words, frequencies = zip(*top_k_words)
    
    plt.figure(figsize=(12, 6))
    plt.bar(words, frequencies, color='skyblue')
    plt.title(title, fontsize=16)
    plt.xlabel("Mots", fontsize=12)
    plt.ylabel("Fréquence", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(filename)
    print(f"\nGraphique en barres sauvegardé sous : {filename}")
    plt.close()

def plot_zipf_distribution(counter: Counter, title: str, filename: str):
    """
    Crée un graphique de la distribution des fréquences (Loi de Zipf)
    sur une échelle log-log.
    """
    freq_of_freqs = Counter(counter.values())
    x, y = zip(*sorted(freq_of_freqs.items()))

    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, s=20)
    plt.xscale('log')
    plt.yscale('log')
    plt.title(title, fontsize=16)
    plt.xlabel("Fréquence d'un mot (Word Frequency)", fontsize=12)
    plt.ylabel("Nombre de mots avec cette fréquence", fontsize=12)
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Graphique de la loi de Zipf sauvegardé sous : {filename}")
    plt.close()

def generate_wordcloud(counter: Counter, title: str, filename: str):
    """Génère et sauvegarde un nuage de mots à partir d'un compteur."""
    if not WORDCLOUD_AVAILABLE:
        return # Ne fait rien si la librairie est manquante

    wc = WordCloud(
        width=1200,
        height=600,
        background_color="white",
        max_words=100,
        collocations=False, # Important pour ne pas grouper les mots
        random_state=42
    ).generate_from_frequencies(counter)

    plt.figure(figsize=(15, 7))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(title, fontsize=20)
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Nuage de mots sauvegardé sous : {filename}")
    plt.close()

class Vocabulary:
    PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN = "<PAD>", "<SOS>", "<EOS>", "<UNK>"
    PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3

    def __init__(self, name: str):
        self.name = name
        self.word2idx = {self.PAD_TOKEN: 0, self.SOS_TOKEN: 1, self.EOS_TOKEN: 2, self.UNK_TOKEN: 3}
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.n_words = 4

    def build_vocabulary(self, sentence_list: list, min_freq: int = 2, max_size: int = None):
        """Construit le vocabulaire à partir d'une liste de phrases tokenisées."""
        print(f"Construction du vocabulaire '{self.name}'...")
        counter = Counter(word for sentence in sentence_list for word in sentence)
        
        # Votre excellente logique de tri et de filtrage
        items = sorted(
            [item for item in counter.items() if item[1] >= min_freq],
            key=lambda x: (-x[1], x[0]) # Tri par fréquence (décroissant) puis par ordre alphabétique
        )

        if max_size:
            items = items[:max(0, max_size - self.n_words)]

        for word, _ in items:
            if word not in self.word2idx:
                self.word2idx[word] = self.n_words
                self.idx2word[self.n_words] = word
                self.n_words += 1
        
        print(f"Taille finale du vocabulaire '{self.name}': {self.n_words} mots.")

    def numericalize(self, sentence_tokens: list) -> list:
        """Convertit une liste de mots en une liste d'indices avec <SOS> et <EOS>."""
        return [self.SOS_IDX] + [self.word2idx.get(token, self.UNK_IDX) for token in sentence_tokens] + [self.EOS_IDX]

def create_model_rnn(trial, SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, FR_MAXLEN, EN_MAXLEN_DEC_IN):
    """Construit un modèle Seq2Seq avec les hyperparamètres suggérés par Optuna."""
    # Définition de l'espace de recherche
    EMB_DIM = trial.suggest_int('emb_dim', 128, 512, step=64)
    HID_DIM = trial.suggest_int('hid_dim', 256, 1024, step=128)
    DROPOUT_RATE = trial.suggest_float('dropout_rate', 0.1, 0.5)
    LEARNING_RATE = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)

    # Architecture du modèle
    # Encodeur
    encoder_inputs = tf.keras.layers.Input(shape=(FR_MAXLEN,), name="encoder_input")
    encoder_embedding = tf.keras.layers.Embedding(
        input_dim=SRC_VOCAB_SIZE, output_dim=EMB_DIM, mask_zero=True
    )(encoder_inputs)
    # Note : return_sequences=True est gardé. Bien que non essentiel pour un modèle simple,
    # cela ne nuit pas et serait nécessaire pour ajouter un mécanisme d'attention plus tard.
    _, enc_state_h = tf.keras.layers.SimpleRNN(
        HID_DIM, return_state=True, name="encoder_rnn"
    )(encoder_embedding)
    
    # Décodeur
    decoder_inputs = tf.keras.layers.Input(shape=(EN_MAXLEN_DEC_IN,), name="decoder_input")
    decoder_embedding_layer = tf.keras.layers.Embedding(
        input_dim=TGT_VOCAB_SIZE, output_dim=EMB_DIM, mask_zero=True
    )
    decoder_embedding = decoder_embedding_layer(decoder_inputs)
    
    decoder_rnn = tf.keras.layers.SimpleRNN(
        HID_DIM, return_sequences=True, return_state=True, name="decoder_rnn"
    )
    # On initialise le décodeur avec l'état de l'encodeur
    decoder_outputs, _ = decoder_rnn(decoder_embedding, initial_state=enc_state_h)
    decoder_outputs = tf.keras.layers.Dropout(DROPOUT_RATE)(decoder_outputs)

    # Couche de sortie
    logits = tf.keras.layers.Dense(TGT_VOCAB_SIZE, activation="softmax")(decoder_outputs)

    model = tf.keras.Model(inputs=[encoder_inputs, decoder_inputs], outputs=logits)
    
    # Compilation
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model

def objective_rnn(trial, SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, FR_MAXLEN, EN_MAXLEN_DEC_IN, final_data):
    """Exécute un essai d'entraînement complet pour Optuna."""
    # Nettoyer la session Keras pour éviter les fuites de mémoire
    tf.keras.backend.clear_session()
    
    # --- Création du modèle pour cet essai ---
    model = create_model_rnn(trial, SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, FR_MAXLEN, EN_MAXLEN_DEC_IN)
    
    # --- Préparation des données ---
    # On récupère nos données préparées et on les formate pour model.fit()
    X_train = (final_data['train_encoder_input'], final_data['train_decoder_input'])
    y_train = final_data['train_decoder_target']
    
    X_val = (final_data['val_encoder_input'], final_data['val_decoder_input'])
    y_val = final_data['val_decoder_target']

    # --- Callbacks ---
    # Créer un dossier unique pour sauvegarder le meilleur modèle de cet essai
    trial_dir = f"optuna_trial_rnn_{trial.number}"
    os.makedirs(trial_dir, exist_ok=True)
    
    callbacks = [
        TqdmCallback(verbose=1), # Barre de progression
        TFKerasPruningCallback(trial, "val_accuracy"), # "Élagage" des essais non prometteurs
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, verbose=1, mode='max'),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(trial_dir, "best_rnn_model.keras"),
            save_best_only=True,
            monitor="val_accuracy",
            mode='max'
        ),
    ]

    # --- Entraînement ---
    history = model.fit(
        X_train,
        y_train,
        epochs=20, # Un nombre d'époques suffisant pour que EarlyStopping puisse agir
        batch_size=trial.suggest_categorical('batch_size', [32, 64]),
        validation_data=(X_val, y_val),
        verbose=0, # On désactive la sortie de Keras pour garder celle d'Optuna propre
        callbacks=callbacks,
    )
    
    # Retourner la meilleure performance de cet essai
    best_val_accuracy = max(history.history["val_accuracy"])
    return best_val_accuracy

def translate(
    sentence: str,
    encoder_model,
    decoder_model,
    fr_vocab,
    en_vocab,
    FR_MAXLEN,
    EN_MAXLEN_DEC_IN,
    clean_text,
    tokenize
):
    """
    Traduit une phrase française brute en anglais en utilisant les modèles d'inférence.
    """
    # --- 1. Prétraitement de la phrase d'entrée ---
    clean_sentence = clean_text(sentence)
    tokens = tokenize(clean_sentence, 'fr')
    
    # Conversion en indices numériques
    numericalized = [fr_vocab.word2idx.get(token, fr_vocab.UNK_IDX) for token in tokens]
    
    # Padding pour correspondre à la taille d'entrée de l'encodeur
    padded_input = tf.keras.preprocessing.sequence.pad_sequences(
        [numericalized], maxlen=FR_MAXLEN, padding="post", value=fr_vocab.PAD_IDX
    )

    # --- 2. Encodage ---
    # On obtient le vecteur de pensée de la phrase source
    state_vector = encoder_model.predict(padded_input, verbose=0)

    # --- 3. Boucle de Décodage ---
    # On initialise la boucle avec le jeton <SOS>
    current_token_idx = np.zeros((1, 1))
    current_token_idx[0, 0] = en_vocab.SOS_IDX
    
    decoded_sentence_tokens = []
    
    for _ in range(EN_MAXLEN_DEC_IN): # Limite pour éviter les boucles infinies
        # On prédit le mot suivant et on récupère le nouvel état
        logits, state_vector = decoder_model.predict(
            [current_token_idx, state_vector], verbose=0
        )
        
        # On choisit le mot avec la plus haute probabilité (argmax)
        predicted_token_idx = np.argmax(logits[0, -1, :])
        
        # Si c'est le jeton de fin, on arrête la traduction
        if predicted_token_idx == en_vocab.EOS_IDX:
            break
        
        # On ajoute le mot prédit à notre phrase
        predicted_word = en_vocab.idx2word.get(predicted_token_idx, en_vocab.UNK_TOKEN)
        decoded_sentence_tokens.append(predicted_word)
        
        # Le mot prédit devient l'entrée pour la prochaine itération
        current_token_idx[0, 0] = predicted_token_idx

    return " ".join(decoded_sentence_tokens)

import tensorflow as tf
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout
from tensorflow.keras.models import Model

def create_model_lstm(trial, SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, FR_MAXLEN, EN_MAXLEN_DEC_IN):
    """Construit un modèle Seq2Seq avec des couches LSTM et des hyperparamètres d'Optuna."""
   
    EMB_DIM = trial.suggest_int('emb_dim', 128, 512, step=64)
    HID_DIM = trial.suggest_int('hid_dim', 256, 768, step=128)
    DROPOUT_RATE = trial.suggest_float('dropout_rate', 0.1, 0.5)
    LEARNING_RATE = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)

    # Encodeur
    encoder_inputs = Input(shape=(FR_MAXLEN,), name="encoder_input")
    encoder_embedding = Embedding(input_dim=SRC_VOCAB_SIZE, output_dim=EMB_DIM, mask_zero=True, name="enc_embedding")(encoder_inputs)
    
    encoder_lstm = LSTM(HID_DIM, return_state=True, name="encoder_lstm")
    _, enc_state_h, enc_state_c = encoder_lstm(encoder_embedding)
    
    encoder_states = [enc_state_h, enc_state_c]
    
    # Décodeur
    decoder_inputs = Input(shape=(EN_MAXLEN_DEC_IN,), name="decoder_input")
    decoder_embedding_layer = Embedding(input_dim=TGT_VOCAB_SIZE, output_dim=EMB_DIM, mask_zero=True, name="dec_embedding")
    decoder_embedding = decoder_embedding_layer(decoder_inputs)
    
    
    decoder_lstm = LSTM(HID_DIM, return_sequences=True, return_state=True, name="decoder_lstm")
    
    decoder_outputs, _, _ = decoder_lstm(decoder_embedding, initial_state=encoder_states)
    decoder_outputs = Dropout(DROPOUT_RATE)(decoder_outputs)

    # Couche de sortie
    logits = Dense(TGT_VOCAB_SIZE, activation="softmax", name="output_classifier")(decoder_outputs)
    model = Model(inputs=[encoder_inputs, decoder_inputs], outputs=logits)
    
    # Compilation
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=["accuracy"],
    )
    return model

import os
from tqdm.keras import TqdmCallback
from optuna.integration import TFKerasPruningCallback

def objective_lstm(trial, SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, FR_MAXLEN, EN_MAXLEN_DEC_IN, final_data):
    """Exécute un essai d'entraînement complet pour le modèle LSTM."""
    tf.keras.backend.clear_session()
    
    model = create_model_lstm(trial, SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, FR_MAXLEN, EN_MAXLEN_DEC_IN)
    
    # Préparation des données
    X_train = (final_data['train_encoder_input'], final_data['train_decoder_input'])
    y_train = final_data['train_decoder_target']
    X_val = (final_data['val_encoder_input'], final_data['val_decoder_input'])
    y_val = final_data['val_decoder_target']

    # Callbacks
    
    trial_dir = f"optuna_trial_lstm_{trial.number}"
    os.makedirs(trial_dir, exist_ok=True)
    
    callbacks = [
        TqdmCallback(verbose=1),
        TFKerasPruningCallback(trial, "val_accuracy"),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, verbose=1, mode='max'),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(trial_dir, "best_lstm_model.keras"),
            save_best_only=True,
            monitor="val_accuracy",
            mode='max'
        ),
    ]

    # Entraînement
    history = model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=trial.suggest_categorical('batch_size', [32, 64]),
        validation_data=(X_val, y_val),
        verbose=0,
        callbacks=callbacks,
    )
    
    best_val_accuracy = max(history.history["val_accuracy"])
    return best_val_accuracy

import numpy as np
import tensorflow as tf

def translate_lstm(
    sentence: str,
    encoder_model,
    decoder_model,
    fr_vocab,
    en_vocab,
    FR_MAXLEN,
    EN_MAXLEN_DEC_IN,
    clean_text,
    tokenize
):
    """
    Traduit une phrase française en anglais en utilisant un modèle encodeur-décodeur LSTM.

    Args:
        sentence (str): La phrase brute à traduire.
        encoder_model: Le modèle d'inférence de l'encodeur LSTM.
        decoder_model: Le modèle d'inférence du décodeur LSTM.
        fr_vocab: L'objet vocabulaire pour le français.
        en_vocab: L'objet vocabulaire pour l'anglais.
        FR_MAXLEN (int): La longueur de padding pour les phrases sources.
        EN_MAXLEN_DEC_IN (int): La longueur maximale de la phrase de sortie.
        clean_text (function): La fonction pour nettoyer le texte.
        tokenize (function): La fonction pour tokeniser le texte.

    Returns:
        str: La phrase traduite.
    """
    # 1. Prétraitement de la phrase d'entrée
    # Le processus est identique à celui du RNN : nettoyage, tokenisation, numérisation, padding.
    clean_sentence = clean_text(sentence)
    tokens = tokenize(clean_sentence, 'fr')
    numericalized = [fr_vocab.word2idx.get(token, fr_vocab.UNK_IDX) for token in tokens]
    padded_input = tf.keras.preprocessing.sequence.pad_sequences(
        [numericalized], maxlen=FR_MAXLEN, padding="post", value=fr_vocab.PAD_IDX
    )

    # 2. Encodage
    # L'encodeur retourne maintenant une liste de deux états : [state_h, state_c].
    states_value = encoder_model.predict(padded_input, verbose=0)

    # 3. Boucle de Décodage
    # On initialise la boucle avec le jeton <SOS> comme premier mot d'entrée.
    current_token_idx = np.zeros((1, 1))
    current_token_idx[0, 0] = en_vocab.SOS_IDX
    
    decoded_sentence_tokens = []
    
    # On limite la boucle pour éviter les traductions infinies.
    for _ in range(EN_MAXLEN_DEC_IN):
        # Le décodeur prend maintenant le token et les deux états en entrée.
        # Il retourne les prédictions (logits) et les deux états mis à jour.
        logits, h, c = decoder_model.predict(
            [current_token_idx] + states_value, verbose=0
        )
        
        # On met à jour les états pour la prochaine itération de la boucle.
        states_value = [h, c]
        
        # On choisit le mot avec la plus haute probabilité (argmax).
        predicted_token_idx = np.argmax(logits[0, -1, :])
        
        # Si le modèle prédit la fin de la phrase, on arrête.
        if predicted_token_idx == en_vocab.EOS_IDX:
            break
        
        # On convertit l'indice en mot et on l'ajoute à la phrase traduite.
        predicted_word = en_vocab.idx2word.get(predicted_token_idx, en_vocab.UNK_TOKEN)
        decoded_sentence_tokens.append(predicted_word)
        
        # Le mot qui vient d'être prédit devient l'entrée pour la prochaine étape.
        current_token_idx[0, 0] = predicted_token_idx

    # On joint les mots traduits pour former la phrase finale.
    return " ".join(decoded_sentence_tokens)

import tensorflow as tf
from tensorflow.keras.layers import Input, Embedding, GRU, Dense, Dropout
from tensorflow.keras.models import Model

def create_model_gru(trial, SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, FR_MAXLEN, EN_MAXLEN_DEC_IN):
    """Construit un modèle Seq2Seq avec des couches GRU et des hyperparamètres d'Optuna."""
    # L'espace de recherche des hyperparamètres est le même
    EMB_DIM = trial.suggest_int('emb_dim', 128, 512, step=64)
    HID_DIM = trial.suggest_int('hid_dim', 256, 768, step=128)
    DROPOUT_RATE = trial.suggest_float('dropout_rate', 0.1, 0.5)
    LEARNING_RATE = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)

    # Architecture du modèle avec GRU
    # Encodeur
    encoder_inputs = Input(shape=(FR_MAXLEN,), name="encoder_input")
    encoder_embedding = Embedding(input_dim=SRC_VOCAB_SIZE, output_dim=EMB_DIM, mask_zero=True, name="enc_embedding")(encoder_inputs)
    
    # ON REMPLACE SimpleRNN PAR GRU. La logique de l'état est identique.
    _, enc_state_h = GRU(HID_DIM, return_state=True, name="encoder_gru")(encoder_embedding)
    
    # Décodeur
    decoder_inputs = Input(shape=(EN_MAXLEN_DEC_IN,), name="decoder_input")
    decoder_embedding_layer = Embedding(input_dim=TGT_VOCAB_SIZE, output_dim=EMB_DIM, mask_zero=True, name="dec_embedding")
    decoder_embedding = decoder_embedding_layer(decoder_inputs)
    
    # ON REMPLACE SimpleRNN PAR GRU.
    decoder_gru = GRU(HID_DIM, return_sequences=True, return_state=True, name="decoder_gru")
    decoder_outputs, _ = decoder_gru(decoder_embedding, initial_state=enc_state_h)
    decoder_outputs = Dropout(DROPOUT_RATE)(decoder_outputs)

    # Couche de sortie
    logits = Dense(TGT_VOCAB_SIZE, activation="softmax", name="output_classifier")(decoder_outputs)
    model = Model(inputs=[encoder_inputs, decoder_inputs], outputs=logits)
    
    # Compilation
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=["accuracy"],
    )
    return model

import os
from tqdm.keras import TqdmCallback
from optuna.integration import TFKerasPruningCallback

def objective_gru(trial, SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, FR_MAXLEN, EN_MAXLEN_DEC_IN, final_data):
    """Exécute un essai d'entraînement complet pour le modèle GRU."""
    tf.keras.backend.clear_session()
    
    # On appelle la fonction de création du modèle GRU
    model = create_model_gru(trial, SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, FR_MAXLEN, EN_MAXLEN_DEC_IN)
    
    # --- Préparation des données (inchangée) ---
    X_train = (final_data['train_encoder_input'], final_data['train_decoder_input'])
    y_train = final_data['train_decoder_target']
    X_val = (final_data['val_encoder_input'], final_data['val_decoder_input'])
    y_val = final_data['val_decoder_target']

    # Callbacks
    # On met à jour les noms de dossiers et fichiers pour le GRU
    trial_dir = f"optuna_trial_gru_{trial.number}"
    os.makedirs(trial_dir, exist_ok=True)
    
    callbacks = [
        TqdmCallback(verbose=1),
        TFKerasPruningCallback(trial, "val_accuracy"),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, verbose=1, mode='max'),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(trial_dir, "best_gru_model.keras"),
            save_best_only=True,
            monitor="val_accuracy",
            mode='max'
        ),
    ]

    # Entraînement
    history = model.fit(
        X_train,
        y_train,
        epochs=20,
        batch_size=trial.suggest_categorical('batch_size', [32, 64]),
        validation_data=(X_val, y_val),
        verbose=0,
        callbacks=callbacks,
    )
    
    best_val_accuracy = max(history.history["val_accuracy"])
    return best_val_accuracy

def translate_gru(
    sentence: str,
    encoder_model,
    decoder_model,
    fr_vocab,
    en_vocab,
    FR_MAXLEN,
    EN_MAXLEN_DEC_IN,
    clean_text,
    tokenize
):
    """Traduit une phrase en utilisant un modèle GRU d'inférence."""
    
    # Le prétraitement est identique
    clean_sentence = clean_text(sentence)
    tokens = tokenize(clean_sentence, 'fr')
    numericalized = [fr_vocab.word2idx.get(token, fr_vocab.UNK_IDX) for token in tokens]
    padded_input = tf.keras.preprocessing.sequence.pad_sequences(
        [numericalized], maxlen=FR_MAXLEN, padding="post", value=fr_vocab.PAD_IDX
    )

    # L'encodeur retourne un seul état, comme le RNN
    state_vector = encoder_model.predict(padded_input, verbose=0)

    # La boucle de décodage est identique à celle du RNN
    current_token_idx = np.zeros((1, 1))
    current_token_idx[0, 0] = en_vocab.SOS_IDX
    
    decoded_sentence_tokens = []
    
    for _ in range(EN_MAXLEN_DEC_IN):
        logits, state_vector = decoder_model.predict(
            [current_token_idx, state_vector], verbose=0
        )
        
        predicted_token_idx = np.argmax(logits[0, -1, :])
        
        if predicted_token_idx == en_vocab.EOS_IDX:
            break
        
        predicted_word = en_vocab.idx2word.get(predicted_token_idx, en_vocab.UNK_TOKEN)
        decoded_sentence_tokens.append(predicted_word)
        
        current_token_idx[0, 0] = predicted_token_idx

    return " ".join(decoded_sentence_tokens)