## Librairies de base

import numpy as np
import os
import re
import requests
import onnxruntime as ort
from nltk.tokenize import word_tokenize
from collections import Counter


try:
    import spacy
    nlp_fr = spacy.blank("fr")
    nlp_en = spacy.blank("en")
except ImportError:
    nlp_fr, nlp_en = None, None



def pad_sequences(sequences, maxlen=None, dtype='int32', padding='pre', truncating='pre', value=0):
    """
    Re-implémentation simplifiée de tf.keras.preprocessing.sequence.pad_sequences
    Permet de padder ou tronquer des séquences de longueurs variables.
    
    Args:
        sequences (list of list of int): Liste de séquences à padder.
        maxlen (int, optional): Longueur maximale des séquences après padding/troncature.
        dtype (str, optional): Type de données du tableau retourné.
        padding (str, optional): 'pre' ou 'post', indique où ajouter le padding.
        truncating (str, optional): 'pre' ou 'post', indique où tronquer.
        value (int, optional): Valeur de padding.   
    Returns:
        np.ndarray: Tableau 2D des séquences padées/tronquées.
    """
    lengths = [len(s) for s in sequences]
    if maxlen is None:
        maxlen = max(lengths)

    x = (np.ones((len(sequences), maxlen)) * value).astype(dtype)

    for idx, s in enumerate(sequences):
        if truncating == 'pre':
            trunc = s[-maxlen:]
        else:
            trunc = s[:maxlen]

        trunc = np.asarray(trunc, dtype=dtype)

        if padding == 'post':
            x[idx, :len(trunc)] = trunc
        else:
            x[idx, -len(trunc):] = trunc
    return x
    

def clean_text(s: str) -> str:
    """
    Nettoie et normalise une chaîne de caractères :
    1 Met en minuscules.
    2. Ajoute des espaces autour de la ponctuation pour une meilleure tokenisation.
    3. Supprime les caractères non désirés (garde lettres, chiffres, apostrophes, ponctuation de base).
    4. Réduit les espaces multiples à un seul.
    Args:
        s (str): Chaîne de caractères à nettoyer.
    Returns:
        str: Chaîne nettoyée et normalisée.
    """
    s = s.lower()
    # Ajoute un espace autour de la ponctuation pour la traiter comme un token
    s = re.sub(r"([?.!,¿])", r" \1 ", s)
    # Supprime tout ce qui n'est pas un caractère alphanumérique, apostrophe ou ponctuation de base
    s = re.sub(r"[^a-zA-Z0-9'?.!,¿]+", " ", s)
    # Réduit les espaces multiples
    s = re.sub(r'\s+', ' ', s).strip()
    return s



## Fonction de tokenisation avec spaCy (NLTK en fallback)

def tokenize(sentence: str, lang: str):
    """Tokenise une phrase en utilisant spaCy si possible, sinon NLTK.
    
    Args:
        sentence (str): La phrase à tokeniser.
        lang (str): La langue de la phrase ('fr' ou 'en').
    Returns:
        list of str: Liste des tokens extraits de la phrase.
    """
    if lang == "fr" and nlp_fr:
        return [tok.text for tok in nlp_fr.tokenizer(sentence)]
    if lang == "en" and nlp_en:
        return [tok.text for tok in nlp_en.tokenizer(sentence)]
    
    # Fallback sur NLTK
    return word_tokenize(sentence)


def preprocess(sentence: str,  vocab, maxlen):
    """
    Prétraite une phrase : nettoyage, tokenisation, numéricalisation et padding.
    Args:
        sentence (str): La phrase à prétraiter.
        vocab (Vocabulary): Vocabulaire pour la numéricalisation.
        maxlen (int): Longueur maximale pour le padding.
    Returns:
        np.ndarray: Séquence numérisée et padée.
    """
    clean_sentence = clean_text(sentence)
    tokens = tokenize(clean_sentence, 'fr')
    numericalized = [vocab.word2idx.get(token, vocab.UNK_IDX) for token in tokens]
    return pad_sequences(
        [numericalized], maxlen=maxlen, padding="post", value=vocab.PAD_IDX
    )

def translate_with_fallback(french_sentence: str,translator, confidence_threshold: float = -0.05):
    """
    Traduit une phrase, en utilisant Hugging Face comme fallback si la qualité 
    ou la confiance du modèle est jugée insuffisante.
    Args:
        french_sentence (str): La phrase en français à traduire.
        translator (Translator): Instance de la classe Translator pour la traduction locale.
        confidence_threshold (float): Seuil de confiance en log-probabilité pour déclencher le fallback.
    Returns:
        tuple: (traduction finale, modèle utilisé)
    """
    # La traduction et la confiance de notre modèle
    my_translation, confidence = translator.translate(french_sentence)

    # Les règles de décision (heuristiques + confiance)
    is_bad_translation = False
    reason = "" # Pour savoir pourquoi le fallback a été déclenché
    
    # Règle 1: La traduction contient-elle des mots inconnus?
    if "<UNK>" in my_translation:
        is_bad_translation = True
        reason = "Mot inconnu détecté"

    # Règle 2: La traduction est-elle vide ?
    elif not my_translation.strip():
        is_bad_translation = True
        reason = "Traduction vide"
        
    # Nouvelle règle: la log-probabilité est-elle trop basse?
    # Un score de -2.0 est bien moins confiant qu'un score de -0.2
    elif not is_bad_translation and confidence < confidence_threshold:
        is_bad_translation = True
        reason = f"Confiance faible (log-prob : {confidence:.2f} < {confidence_threshold})"

    # 3. Appliquer la décision
    if is_bad_translation:
        print("-> Basculement vers l'API Hugging Face.")
        # ON APPELLE MAINTENANT L'API AU LIEU DU PIPELINE LOCAL
        final_translation = query_hf_api(french_sentence)
        used_model = "Hugging Face (API) because " + reason
    else:
        print("-> Utilisation de votre modèle.")
        final_translation = my_translation
        used_model = "Modèle local avec indice de confiance :" + f"({confidence:.2f})"

    return final_translation, used_model


def query_hf_api(sentence: str):
    """
     Interroge l'API d'Inférence de Hugging Face pour traduire une phrase.
    Args:
        sentence (str): La phrase en français à traduire.
    Returns:
        str: La traduction en anglais.
    """
    HF_API_TOKEN = os.environ.get("HF_API_TOKEN","") # On charge le token depuis les variables d'environnement
    API_URL = "https://api-inference.huggingface.co/models/Helsinki-NLP/opus-mt-fr-en"
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    """Interroge l'API d'Inférence de Hugging Face."""
    try:
        response = requests.post(API_URL, headers=headers, json={"inputs": sentence})
        response.raise_for_status() # Lève une erreur si la requête échoue
        result = response.json()
        return result[0]['translation_text']
    except requests.exceptions.RequestException as e:
        print(f"Erreur API Hugging Face : {e}")
        return "Erreur de traduction (service externe indisponible)."
    

class Vocabulary:
    """
    Classe pour gérer le vocabulaire : construction, numéricalisation, etc.
   
    Args:
        name (str): Nom du vocabulaire (ex: 'source' ou 'target').
    Attributes:
        word2idx (dict): Dictionnaire mappant les mots à leurs indices.
        idx2word (dict): Dictionnaire mappant les indices aux mots.
        n_words (int): Nombre total de mots dans le vocabulaire.
    4 tokens spéciaux sont ajoutés automatiquement : <PAD>, <SOS>, <EOS>, <UNK>.
    4 indices spéciaux sont réservés : 0, 1, 2, 3.
    Méthodes:
        build_vocabulary(sentence_list, min_freq=2, max_size=None): Construit le vocabulaire.
        numericalize(sentence_tokens): Convertit une liste de mots en indices.
    """
    PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN = "<PAD>", "<SOS>", "<EOS>", "<UNK>"
    PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3

    def __init__(self, name: str):
        self.name = name
        self.word2idx = {self.PAD_TOKEN: 0, self.SOS_TOKEN: 1, self.EOS_TOKEN: 2, self.UNK_TOKEN: 3}
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.n_words = 4

    def build_vocabulary(self, sentence_list: list, min_freq: int = 2, max_size: int = None):
        """
        Construit le vocabulaire à partir d'une liste de phrases tokenisées.
        Args:
            sentence_list (list of list of str): Liste de phrases, chaque phrase étant une liste de tokens.
            min_freq (int, optional): Fréquence minimale pour qu'un mot soit inclus.
            max_size (int, optional): Taille maximale du vocabulaire (incluant les tokens spéciaux).
        
        Returns:
            None
        """
        print(f"Construction du vocabulaire '{self.name}'...")
        counter = Counter(word for sentence in sentence_list for word in sentence)
        
        # Logique de tri et de filtrage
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
        """Convertit une liste de mots en une liste d'indices avec <SOS> et <EOS>.
        Args:
            sentence_tokens (list of str): Liste de tokens à convertir.
        Returns:
            list of int: Liste d'indices correspondant aux tokens, avec <SOS> au début et <EOS> à la fin.
        """
        return [self.SOS_IDX] + [self.word2idx.get(token, self.UNK_IDX) for token in sentence_tokens] + [self.EOS_IDX]
    

class Translator:
    """
    Classe pour gérer la traduction en utilisant des modèles ONNX.
    Args:
        encoder_path (str): Chemin vers le modèle encodeur ONNX.
        decoder_path (str): Chemin vers le modèle décodeur ONNX. 
        src_vocab (Vocabulary): Vocabulaire source (français).
        tgt_vocab (Vocabulary): Vocabulaire cible (anglais).
    Méthodes:
        translate(sentence): Traduit une phrase et retourne la traduction et la confiance.
    """
    def __init__(self, encoder_path, decoder_path, src_vocab, tgt_vocab):
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.src_maxlen = None
        self.tgt_maxlen = 17  

        # Charger modèles ONNX
        self.enc_sess = ort.InferenceSession(encoder_path)
        self.dec_sess = ort.InferenceSession(decoder_path)

        # Inputs / Outputs
        self.enc_input_name = self.enc_sess.get_inputs()[0].name
        self.enc_output_names = [o.name for o in self.enc_sess.get_outputs()]

        self.dec_input_names = [i.name for i in self.dec_sess.get_inputs()]
        self.dec_output_names = [o.name for o in self.dec_sess.get_outputs()]

        # Déterminer src_maxlen
        self.src_maxlen = self.enc_sess.get_inputs()[0].shape[1]


    def translate(self, sentence):
        """
        Traduit une phrase et retourne la traduction et l'indice de confiance.
        Args:
            sentence (str): La phrase en français à traduire.
        Returns:
            tuple: (traduction en anglais, confiance en log-probabilité)
        """
        # Prétraitement
        source_seq = np.array([preprocess(sentence, self.src_vocab, self.src_maxlen)], dtype=np.float32)
        source_seq = np.squeeze(source_seq) 
        source_seq = np.expand_dims(source_seq, 0)
        # Encoder
        states = self.enc_sess.run(self.enc_output_names, {self.enc_input_name: source_seq})
        state_h, state_c = states

        # Décodage pas-à-pas
        target_seq = np.array([[self.tgt_vocab.SOS_IDX]], dtype=np.float32)
        decoded_sentence = []
        log_probs = []

        for _ in range(self.tgt_maxlen):
            inputs = {
                self.dec_input_names[0]: target_seq,
                self.dec_input_names[1]: state_h,
                self.dec_input_names[2]: state_c
            }
            output_tokens, state_h, state_c = self.dec_sess.run(self.dec_output_names, inputs)

            probs = output_tokens[0, -1, :]
            token_idx = int(np.argmax(probs))
            decoded_word = self.tgt_vocab.idx2word.get(token_idx, self.tgt_vocab.UNK_TOKEN)

            log_probs.append(np.log(probs[token_idx]+1e-9))
            if token_idx == self.tgt_vocab.EOS_IDX:
                break

            decoded_sentence.append(decoded_word)
            target_seq = np.array([[token_idx]], dtype=np.float32)

        confidence = np.mean(log_probs) if log_probs else -np.inf
        return " ".join(decoded_sentence), confidence

__all__ = ["Vocabulary", "Translator", "translate_with_fallback", "preprocess"]
