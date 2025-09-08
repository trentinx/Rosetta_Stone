"""
Module for handling datasets and generating words related graphs.

Class Dataset:
    A class to manage datasets, including loading, tokenizing, and analyzing text data.
Functions:
    load_data: Load data for a specified language.
    draw_wordcloud: Generate and display a word cloud from a given vocabulary.  

"""

import os
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import spacy
from spacy.tokens import DocBin

SPACY_MODELS = {"fr": "fr_core_news_sm",
                "en": "en_core_web_sm"}
        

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
    corpus = []
    tokenized_corpus = {}
    vocabulary_ = None

    def __init__(self, preprocessor,data_dir=None):
        """
        Initialize the Dataset with data directory and language.
        Args:
            data_dir (str): Directory containing the dataset files.
            lang (str): Language code for the dataset (e.g., "en" for English, "fr" for French).
        """
        self.preprocessor = preprocessor
        lang = preprocessor.lang
        if data_dir:
            self.corpus = load_data(data_dir, lang) 

    def tokenize(self, filename=None):
        """
        Tokenize the corpus using the Spacy language model.
        Optionally save the tokenized documents to a file.
        Args:
            filename (str, optional): Path to save the tokenized documents. Defaults to None.
        """
        nb_docs = 0
        tokenized_corpus = []
        corpus = self.corpus
        doc_bin = filename and DocBin(store_user_data=True)
        while nb_docs < len(corpus):
            print(f"{nb_docs}/{len(corpus)} documents tokenized",end="\r")
            sample = corpus[nb_docs:nb_docs+1000]
            for doc in sample:
                tokens = self.preprocessor.tokenize(doc)
                tokenized_corpus.append(tokens)
                filename and doc_bin.add(tokens)
            nb_docs +=1000
        print(f"{len(corpus)}/{len(corpus)} documents tokenized",end="\r")
        filename and doc_bin.to_disk(filename)
        self.tokenized_corpus = tokenized_corpus


    def load_tokens(self, filename):
        """
        Load tokenized documents from a file.
        Args:
            filename (str): Path to the file containing tokenized documents.
        """
        doc_bin = DocBin().from_disk(filename)
        self.tokenized_corpus = list(doc_bin.get_docs(self.preprocessor.tokenizer.vocab))

    @property
    def vocabulary(self):
        """
        Property to get the vocabulary of the dataset.
        Returns:
            dict: Dictionary of words and their frequencies.
        """
        if not self.vocabulary_:
            vocab = dict()
            if not self.tokenized_corpus:
                print("Must tokenize corpus first")
                self.tokenize()
            for doc in self.tokenized_corpus:
                for token in doc:
                    token = token.text
                    vocab[token] = vocab[token] + 1 if token in vocab else 1
            self.vocabulary_ =  dict(sorted(vocab.items(),key=lambda x:x[1], reverse=True))
        return self.vocabulary_

    @property
    def indexes(self):
        return list(self.vocabulary.keys())
    
    def get_index(self, word):
        """
        Get the index of a word in the vocabulary.
        Args:
            word (str): The word to look up.
        Returns:
            int: The index of the word, or -1 if not found.
        """
        try:
            return self.indexes.index(word)
        except ValueError:
            return -1
        
    def top_words(self, nb_words):
        """
        Get the top N most frequent words.
        Args:
            nb_words (int): Number of top words to retrieve.
        Returns:
            dict: Dictionary of the top N words and their frequencies.
        """
        output = sorted(self.vocabulary.items(),key=lambda x:x[1], reverse=True)[:nb_words]
        return dict(output)

    
    def less_words(self, nb_words):
        """ 
        Get the N least frequent words.
        Args:
            nb_words (int): Number of least frequent words to retrieve.
        Returns:
            dict: Dictionary of the N least frequent words and their frequencies."""
        output = sorted(self.vocabulary.items(),key=lambda x:x[1])[:nb_words]
        return dict(output)
    
class Preprocessor:
    """
    A class to preprocess text data, including tokenization and cleaning.
    Methods:
        __init__(lang): Initialize the Preprocessor with a specified language.
        preprocess(text): Preprocess a given text string.
    """
    def __init__(self, lang):
        try:
            tokenizer = spacy.load(SPACY_MODELS[lang])
        except OSError as e:
            try :
                spacy.cli.download(SPACY_MODELS[lang])
            except Exception as e:
                print("Spacy cli needs pip to install models, please run :")
                print("python -m ensurepip --upgrade")
            tokenizer = spacy.load(SPACY_MODELS[lang])
        self.tokenizer = tokenizer
        self.indexes = None
        self.lang = lang

    def set_indexes(self, indexes):
        self.indexes = indexes

    def save_indexes(self, filename):
        if self.indexes:
            with open(filename,"w",encoding="utf-8") as fd:
                for index in self.indexes:
                    fd.write(f"{index}\n")
        else:
            print("No indexes to save, please set them first")

    def load_indexes(self, filename):
        if os.path.exists(filename):
            with open(filename,"r",encoding="utf-8") as fd:
                self.indexes = [line.strip() for line in fd.readlines()]
        else:
            print(f"File {filename} does not exist")
    
    def tokenize(self, text):
        """
        Tokenize a given text string.
        Args:
            text (str): The text to tokenize.
        Returns:
            str: The tokenized text.
        """
        return  self.tokenizer(text)

    def vectorize(self, text):
        """
        Vectorize a given text string.
        Args:
            text (str): The text to vectorize.
        Returns:
            list: The vectorized representation of the text.
        """
        tokens = self.tokenize(text)
        return [self.indexes.index(token.text) if token.text in self.indexes else -1 for token in tokens]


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

def load_and_save_dataset(data_dir,lang):
    """
    Load and save the dataset for a specified language.
    Args:
        data_dir (str): Directory containing the dataset files.
        lang (str): Language code (e.g., "en" for English, "fr" for French).
    Returns:
        Dataset: The loaded and tokenized dataset.
    """
    preprocessor = Preprocessor(lang)
    dataset = Dataset(preprocessor,data_dir)
    dataset.tokenize(os.path.join(data_dir,f"tokenized_corpus_{lang}"))
    return dataset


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



if __name__ == "__main__":
    data_dir = "data"
    langs = ["fr","en"]
    for lang in langs:
        print(f"Loading dataset for language: {lang}")
        dataset = load_and_save_dataset(data_dir, lang)
        print(f"Dataset loaded with {len(dataset.corpus)} documents.")
        print(f"Vocabulary size: {len(dataset.vocabulary)} words.")
        print("-"*40)
