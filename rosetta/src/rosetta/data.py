"""
Module for handling datasets and generating words related graphs.

Class Dataset:
    A class to manage datasets, including loading, tokenizing, and analyzing text data.
Functions:
    load_data: Load data for a specified language.
    draw_wordcloud: Generate and display a word cloud from a given vocabulary.  

"""

import os
from keras.layers import TextVectorization
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import pandas as pd
        

class Dataset:
    """
    A class to manage datasets, including loading, tokenizing, and analyzing text data.
    Attributes:
        corpus (list): List of documents in the dataset.
        tokenized_corpus (list): List of tokenized documents.
        nlp (spacy.lang): Spacy language model for tokenization.
        vocabulary_ (dict): Dictionary of words and their frequencies.
    Methods:
        __init__(data_dir, lang): Initialize the Dataset with data directory and language.
        tokenize(filename=None): Tokenize the corpus and optionally save to a file.
        load_tokens(filename): Load tokenized documents from a file.
        vocabulary: Property to get the vocabulary of the dataset.
        top_words(nb_words): Get the top N most frequent words.
        less_words(nb_words): Get the N least frequent words.
    
        
    """

    def __init__(self, data_dir=None):

        documents_fr = load_data(data_dir, lang="fr")
        documents_en = load_data(data_dir, lang="en")
        df = pd.DataFrame({"fr": documents_fr, "en": documents_en})
        df = df.drop_duplicates(keep="first")
        df = df.reset_index(drop=True)
        self.content = df
    
class Preprocessor:
    """
    A class to preprocess text data, including tokenization and cleaning.
    Methods:
        __init__(lang): Initialize the Preprocessor with a specified language.
        preprocess(text): Preprocess a given text string.
    """
    def __init__(self):

        self._vectorizer = TextVectorization(
            max_tokens=None,
            standardize="lower",
            split="whitespace",
            ngrams=None,
            output_mode="int",
            output_sequence_length=None,
            vocabulary=None,
            idf_weights=None,
            sparse=False,
            ragged=False,
            encoding="utf-8",
            name="vectorizer")
    
    def save_vocabulary(self, dir_path):
        """
        Save the vocabulary to a specified directory.
        Args:
            dir_path (str): Directory path to save the vocabulary.
        """
        self._vectorizer.save_assets(dir_path)

    def load_vocabulary(self, dir_path):
        """
        Load the vocabulary from a specified directory.
        Args:
            dir_path (str): Directory path to load the vocabulary.
        """
        self._vectorizer.load_assets(dir_path)


    def extract_vocabulary(self, corpus):
        """
        Extract the vocabulary from a given text corpus.
        Args:
            corpus (list): List of text documents.
        Returns:
            set: A set of unique words in the corpus.
        """
        self._vectorizer.adapt(corpus)

    @property
    def vocabulary(self):
        """
        Property to get the vocabulary of the preprocessor.
        Returns:
            list: List of unique words in the vocabulary.
        """
        return list(map(str,self._vectorizer.get_vocabulary()))

    def vectorize(self, documents):
        """
        Vectorize a given text string.
        Args:
            text (str): The text to vectorize.
        Returns:
            list: The vectorized representation of the text.
        """
        return self._vectorizer(documents)
    
    def unvectorize(self, vectors):
        """
        Convert a vector back to its original text representation.
        Args:
            vector (list): The vector to convert.
        Returns:
            str: The original text representation.
        """
        return [" ".join([self.vocabulary[i] for i in vector])for vector in vectors]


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
        data = fd.read().splitlines()
    return data



def draw_wordcloud(vocabulary):
    """
    Generate and display a word cloud from a given vocabulary.
    Args:
        vocabulary (dict): Dictionary of words and their frequencies.
    """
    # Generate the word cloud
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate_from_frequencies(vocabulary)

    # Display
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud)#, interpolation="bilinear")
    plt.axis("off")
    plt.show()



