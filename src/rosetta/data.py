import os
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import spacy
import regex as re

SPACY_MODELS = {"fr": "fr_core_news_sm",
                "en": "en_core_web_sm"}
        

class Data:
    tokens = []
    nlp =  None

    def __init__(self, data_dir, lang):
        self.nlp = spacy.load(SPACY_MODELS[lang])
        data = load_data(data_dir, lang)
        self.nlp.max_length = len(data) + 100
        #data = data.splitlines()
        #data = " ".join(data)
        self.tokens = self.nlp(data)

    




def load_data(data_dir, lang="en"):
    """
    Load data for the specified language.

    Args:
        lang (str): Language code (default is "en").

    Returns:
        dict: Loaded data.
    """
    # Placeholder implementation
    filename = os.path.join(data_dir, f"small_vocab_{lang}.txt")
    with open(filename, "r", encoding="utf-8") as fd:
        data = fd.read()
    return data


def draw_wordcloud(corpus):
    """
    Draw a word cloud from the given corpus.

    Args:
        corpus (str): Text corpus to generate the word cloud from.
    """
    # Génération du nuage de mots
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(corpus)

    # Affichage
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.show()
