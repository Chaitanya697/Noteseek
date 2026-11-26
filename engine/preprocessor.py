"""
Unit 5 - Text Retrieval & NLP Techniques
Covers: Tokenization, Stopword Removal, Stemming, Lemmatization,
        N-gram Models, Token Recognition, Text Cleaning
"""

import os
import re
from collections import Counter

import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, SnowballStemmer
from nltk.stem import WordNetLemmatizer
from nltk.util import ngrams

# NLTK data the pipeline needs: (path checked by nltk.data.find, package name to download)
NLTK_DATA = [
    ('tokenizers/punkt', 'punkt'),
    ('tokenizers/punkt_tab', 'punkt_tab'),
    ('corpora/stopwords', 'stopwords'),
    ('corpora/wordnet', 'wordnet'),
    ('corpora/omw-1.4', 'omw-1.4'),
    ('taggers/averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger_eng'),
]


def ensure_nltk_data():
    """Download any missing NLTK packages once; fail with a clear message if that isn't possible."""
    missing = []
    for path, package in NLTK_DATA:
        try:
            nltk.data.find(path)
        except LookupError:
            # prefer NLTK_DATA (e.g. a folder inside the project on a host), then NLTK's default location
            target = os.getenv('NLTK_DATA')
            if not (target and nltk.download(package, quiet=True, download_dir=target)) \
                    and not nltk.download(package, quiet=True):
                missing.append(package)
    if missing:
        raise RuntimeError(
            'Missing NLTK data: ' + ', '.join(missing) + '. Connect to the internet and restart, '
            'or install it manually with: python -m nltk.downloader ' + ' '.join(missing)
        )


ensure_nltk_data()


class Preprocessor:
    """
    Central NLP preprocessing pipeline for NoteSeek.
    Every technique in Unit 5 of the IRT syllabus is implemented here.
    """

    def __init__(self, use_stemming=True, use_lemmatization=True,
                 remove_stopwords=True, ngram_range=(1, 2)):
        self.use_stemming = use_stemming
        self.use_lemmatization = use_lemmatization
        self.remove_stopwords = remove_stopwords
        self.ngram_range = ngram_range

        # Stemmers
        self.porter_stemmer = PorterStemmer()
        self.snowball_stemmer = SnowballStemmer("english")

        # Lemmatizer
        self.lemmatizer = WordNetLemmatizer()

        # Stopwords (Unit 5: stopword removal)
        self.stop_words = set(stopwords.words('english'))
        # Add domain-specific stopwords for IR notes
        extra_stops = {'also', 'may', 'well', 'one', 'two', 'three',
                       'many', 'much', 'often', 'without', 'within',
                       'among', 'however', 'therefore', 'thus'}
        self.stop_words.update(extra_stops)

    # Tokenization (Unit 5)

    def tokenize(self, text):
        """
        Word tokenization using NLTK's Punkt tokenizer.
        Handles contractions, punctuation, and whitespace.
        """
        if not text:
            return []
        tokens = word_tokenize(text.lower())
        return tokens

    def sentence_tokenize(self, text):
        """
        Sentence tokenization — splits a paragraph into individual sentences.
        Used for passage-level retrieval.
        """
        if not text:
            return []
        return sent_tokenize(text)

    def token_recognition(self, text):
        """
        Token Recognition (Unit 5): identifies meaningful tokens,
        filters out pure punctuation and numbers.
        """
        tokens = self.tokenize(text)
        recognized = []
        for token in tokens:
            # Keep only alphabetic tokens of length >= 2
            if token.isalpha() and len(token) >= 2:
                recognized.append(token)
        return recognized

    # Stopword removal (Unit 5)

    def remove_stop_words(self, tokens):
        """
        Removes common stopwords that carry low retrieval value.
        Uses NLTK English stopwords + custom additions.
        """
        if not self.remove_stopwords:
            return tokens
        return [t for t in tokens if t not in self.stop_words]

    # Stemming (Porter) (Unit 5)

    def stem(self, tokens, method='porter'):
        """
        Stemming reduces words to their base/root form using suffix stripping.
        - Porter Stemmer: most widely used English stemmer.
        - Snowball Stemmer: improved version of Porter.
        """
        if not self.use_stemming:
            return tokens
        if method == 'snowball':
            return [self.snowball_stemmer.stem(t) for t in tokens]
        return [self.porter_stemmer.stem(t) for t in tokens]

    # Lemmatization (WordNet) (Unit 5)

    def lemmatize(self, tokens):
        """
        Lemmatization reduces tokens to their dictionary base form (lemma).
        Uses WordNet to find the correct lemma based on POS context.
        More accurate than stemming — 'better' → 'good', 'mice' → 'mouse'.
        """
        if not self.use_lemmatization:
            return tokens
        try:
            pos_tags = nltk.pos_tag(tokens)
            lemmatized = []
            for token, pos in pos_tags:
                wn_pos = self._get_wordnet_pos(pos)
                lemma = self.lemmatizer.lemmatize(token, pos=wn_pos)
                lemmatized.append(lemma)
            return lemmatized
        except Exception:
            # Fallback: lemmatize without POS
            return [self.lemmatizer.lemmatize(t) for t in tokens]

    def _get_wordnet_pos(self, treebank_tag):
        """Maps Penn Treebank POS tags to WordNet POS tags."""
        from nltk.corpus import wordnet
        if treebank_tag.startswith('J'):
            return wordnet.ADJ
        elif treebank_tag.startswith('V'):
            return wordnet.VERB
        elif treebank_tag.startswith('N'):
            return wordnet.NOUN
        elif treebank_tag.startswith('R'):
            return wordnet.ADV
        else:
            return wordnet.NOUN

    # N-gram models (Unit 5)

    def generate_ngrams(self, tokens, n):
        """
        Generates n-grams from a list of tokens.
        Unigrams (n=1), Bigrams (n=2), Trigrams (n=3).
        N-gram models capture local word context and phrase patterns.
        """
        return list(ngrams(tokens, n))

    def get_ngram_features(self, tokens):
        """
        Returns n-gram features for a token list based on ngram_range.
        Combines unigrams and bigrams by default for richer representation.
        """
        features = []
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            if len(tokens) >= n:
                grams = self.generate_ngrams(tokens, n)
                features.extend([' '.join(g) for g in grams])
        return features

    def ngram_frequency(self, text, n=2):
        """
        Computes frequency distribution of n-grams in a text.
        Useful for language model estimation.
        """
        tokens = self.preprocess(text)
        gram_list = self.generate_ngrams(tokens, n)
        return Counter(gram_list)

    # Full pipeline

    def preprocess(self, text, method='lemmatize'):
        """
        Full preprocessing pipeline:
        1. Tokenize
        2. Token Recognition (filter punctuation/numbers)
        3. Stopword Removal
        4. Lemmatization OR Stemming
        Returns a list of clean, normalized tokens.
        """
        if not text:
            return []

        # Tokenize
        tokens = self.token_recognition(text)

        # Remove stopwords
        tokens = self.remove_stop_words(tokens)

        # Normalize — lemmatize first, then optionally stem
        if method == 'lemmatize' and self.use_lemmatization:
            tokens = self.lemmatize(tokens)
        if self.use_stemming:
            tokens = self.stem(tokens)

        return tokens

    def preprocess_text_only(self, text):
        """
        Light preprocessing: lowercase + tokenize only (no stemming/lemma).
        Used for display snippets and Boolean matching.
        """
        tokens = self.tokenize(text)
        tokens = [t for t in tokens if t.isalpha() and len(t) >= 2]
        tokens = self.remove_stop_words(tokens)
        return tokens

    def clean_text(self, text):
        """
        Cleans raw text: removes special characters, extra spaces, URLs.
        """
        if not text:
            return ''
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        # Remove non-alphanumeric characters (keep spaces)
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text.lower()

    def get_vocabulary(self, documents):
        """
        Builds vocabulary from a list of raw text documents.
        Returns a sorted list of unique terms.
        """
        vocab = set()
        for doc in documents:
            tokens = self.preprocess(doc)
            vocab.update(tokens)
        return sorted(vocab)

    def compute_term_stats(self, text):
        """
        Returns basic term statistics: token count, unique terms,
        top 10 frequent terms, and bigrams.
        Useful for IR analysis and debugging.
        """
        tokens = self.preprocess(text)
        freq = Counter(tokens)
        bigrams = self.ngram_frequency(text, n=2)
        return {
            'token_count': len(tokens),
            'unique_terms': len(freq),
            'top_terms': freq.most_common(10),
            'top_bigrams': bigrams.most_common(5)
        }