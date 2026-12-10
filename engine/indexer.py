"""
Unit 3 — Indexing and Data Mining Techniques
Covers: Inverted Files, Dictionaries, Encoding, Static & Dynamic Inverted Indices,
        Scalable Indexing, Index Compression, TF-IDF Term Weighting (Unit 2)
"""

import logging
import json
import math
import os
import pickle
from collections import defaultdict, Counter

from .preprocessor import Preprocessor

log = logging.getLogger(__name__)


class Indexer:
    """
    Builds and manages an inverted index over the notes.json database.
    Implements TF-IDF weighting, inverted file structure, and index compression.
    """

    def __init__(self, data_path='data/notes.json', documents=None):
        self.data_path = data_path
        self.preprocessor = Preprocessor()

        # Core index structures
        self.documents = []               # Raw document list
        self.inverted_index = defaultdict(list)  # term -> [(doc_id, tf, positions)]
        self.tfidf_matrix = {}            # doc_id -> {term: tfidf_weight}
        self.doc_lengths = {}             # doc_id -> vector magnitude (for cosine)
        self.doc_freq = defaultdict(int)  # term -> number of docs containing term
        self.term_freq = {}               # doc_id -> {term: raw_count}
        self.vocabulary = set()           # All unique terms
        self.total_docs = 0

        # Compressed index (gap encoding)
        self.compressed_index = {}

        # Load (or take the given documents) and build the index immediately
        if documents is None:
            self.load_documents()
        else:
            self.documents = list(documents)
            self.total_docs = len(self.documents)
        self._by_id = {}
        self.build_index()

    # Document loading

    def load_documents(self):
        """Loads documents from notes.json into memory."""
        try:
            with open(self.data_path, 'r', encoding='utf-8') as f:
                self.documents = json.load(f)
            self.total_docs = len(self.documents)
            log.info(f"Loaded {self.total_docs} documents from {self.data_path}")
        except FileNotFoundError:
            log.error(f"{self.data_path} not found.")
            self.documents = []
            self.total_docs = 0

    def get_documents(self):
        return self.documents

    # Inverted index construction (Unit 3)

    def build_index(self):
        """
        Builds the inverted index from all documents.
        Inverted Index: dictionary of terms → postings list (doc_id, tf, positions)
        Also computes TF-IDF weights for all term-document pairs.
        """
        self._by_id = {d['id']: d for d in self.documents}
        if not self.documents:
            return

        log.info("Building inverted index...")
        # Reset structures
        self.inverted_index = defaultdict(list)
        self.doc_freq = defaultdict(int)
        self.term_freq = {}
        self.vocabulary = set()

        # Process each document — build postings
        for doc in self.documents:
            doc_id = doc['id']
            full_text = doc['topic'] + ' ' + doc['content'] + ' ' + doc.get('unit', '')
            tokens = self.preprocessor.preprocess(full_text)

            # Compute term frequency for this document
            tf_counts = Counter(tokens)
            self.term_freq[doc_id] = dict(tf_counts)

            # Track positions for each term
            term_positions = defaultdict(list)
            for pos, token in enumerate(tokens):
                term_positions[token].append(pos)

            # Update inverted index with (doc_id, tf, positions)
            for term, count in tf_counts.items():
                self.inverted_index[term].append({
                    'doc_id': doc_id,
                    'tf': count,
                    'positions': term_positions[term]
                })
                self.doc_freq[term] += 1
                self.vocabulary.add(term)

        # Compute TF-IDF weights
        self._compute_tfidf()

        # Build compressed index (gap encoding)
        self._build_compressed_index()

        log.info(f"Index built. Vocabulary size: {len(self.vocabulary)}")
    # TF-IDF term weighting (Unit 2)

    def _compute_tfidf(self):
        """
        Computes TF-IDF weights for all (term, document) pairs.

        TF (Term Frequency) — normalized: tf(t,d) = count(t,d) / max_count(d)
        IDF (Inverse Document Frequency): idf(t) = log(N / df(t))
        TF-IDF: tfidf(t,d) = tf(t,d) * idf(t)
        """
        self.tfidf_matrix = {}
        self.doc_lengths = {}

        for doc in self.documents:
            doc_id = doc['id']
            tf_counts = self.term_freq.get(doc_id, {})

            if not tf_counts:
                self.tfidf_matrix[doc_id] = {}
                self.doc_lengths[doc_id] = 0
                continue

            max_tf = max(tf_counts.values()) if tf_counts else 1
            tfidf_scores = {}

            for term, raw_tf in tf_counts.items():
                # Normalized TF
                tf = raw_tf / max_tf
                # IDF with +1 smoothing to avoid division by zero
                df = self.doc_freq.get(term, 1)
                idf = math.log((self.total_docs + 1) / (df + 1)) + 1
                tfidf_scores[term] = round(tf * idf, 6)

            self.tfidf_matrix[doc_id] = tfidf_scores

            # Compute document vector magnitude for cosine normalization
            magnitude = math.sqrt(sum(w ** 2 for w in tfidf_scores.values()))
            self.doc_lengths[doc_id] = magnitude if magnitude > 0 else 1.0

    # Index compression (gap encoding) (Unit 3)

    def _build_compressed_index(self):
        """
        Gap (Delta) Encoding: stores gaps between consecutive doc IDs
        instead of absolute IDs, producing smaller numbers that compress better.
        Example: [3, 7, 12, 20] → gaps: [3, 4, 5, 8]
        """
        self.compressed_index = {}
        for term, postings in self.inverted_index.items():
            doc_ids = sorted([p['doc_id'] for p in postings])
            gaps = []
            prev = 0
            for doc_id in doc_ids:
                gaps.append(doc_id - prev)
                prev = doc_id
            self.compressed_index[term] = gaps

    def decode_compressed_postings(self, term):
        """Decodes gap-encoded postings back to absolute doc IDs."""
        if term not in self.compressed_index:
            return []
        gaps = self.compressed_index[term]
        doc_ids = []
        current = 0
        for gap in gaps:
            current += gap
            doc_ids.append(current)
        return doc_ids

    # Static and dynamic index operations (Unit 3)

    def add_document(self, new_doc):
        """
        Dynamic Index Update: adds a new document to the existing index.
        Implements incremental update without full rebuild.
        """
        self.documents.append(new_doc)
        self._by_id[new_doc['id']] = new_doc
        self.total_docs += 1
        doc_id = new_doc['id']

        full_text = new_doc['topic'] + ' ' + new_doc['content'] + ' ' + new_doc.get('unit', '')
        tokens = self.preprocessor.preprocess(full_text)
        tf_counts = Counter(tokens)
        self.term_freq[doc_id] = dict(tf_counts)

        term_positions = defaultdict(list)
        for pos, token in enumerate(tokens):
            term_positions[token].append(pos)

        for term, count in tf_counts.items():
            self.inverted_index[term].append({
                'doc_id': doc_id,
                'tf': count,
                'positions': term_positions[term]
            })
            self.doc_freq[term] += 1
            self.vocabulary.add(term)

        # Recompute TF-IDF for the new document only (partial update)
        max_tf = max(tf_counts.values()) if tf_counts else 1
        tfidf_scores = {}
        for term, raw_tf in tf_counts.items():
            tf = raw_tf / max_tf
            df = self.doc_freq.get(term, 1)
            idf = math.log((self.total_docs + 1) / (df + 1)) + 1
            tfidf_scores[term] = round(tf * idf, 6)
        self.tfidf_matrix[doc_id] = tfidf_scores
        magnitude = math.sqrt(sum(w ** 2 for w in tfidf_scores.values()))
        self.doc_lengths[doc_id] = magnitude if magnitude > 0 else 1.0

        log.info(f"Dynamic update: added document id={doc_id}")
    # Lookup methods

    def get_postings(self, term):
        """Returns postings list for a term from the inverted index."""
        tokens = self.preprocessor.preprocess(term)
        if not tokens:
            return []
        stemmed_term = tokens[0]
        return self.inverted_index.get(stemmed_term, [])

    def get_tfidf_vector(self, doc_id):
        """Returns the TF-IDF vector for a given document."""
        return self.tfidf_matrix.get(doc_id, {})

    def get_doc_by_id(self, doc_id):
        """Retrieves a document by its ID."""
        return self._by_id.get(doc_id)

    def get_index_stats(self):
        """Returns statistics about the current index."""
        total_postings = sum(len(v) for v in self.inverted_index.values())
        avg_postings = total_postings / len(self.inverted_index) if self.inverted_index else 0
        return {
            'total_documents': self.total_docs,
            'vocabulary_size': len(self.vocabulary),
            'total_postings': total_postings,
            'avg_postings_per_term': round(avg_postings, 2),
            'compressed_index_terms': len(self.compressed_index)
        }

    def save_index(self, path='data/index.pkl'):
        """Serializes the index to disk for persistence."""
        with open(path, 'wb') as f:
            pickle.dump({
                'inverted_index': dict(self.inverted_index),
                'tfidf_matrix': self.tfidf_matrix,
                'doc_lengths': self.doc_lengths,
                'doc_freq': dict(self.doc_freq),
                'vocabulary': self.vocabulary,
                'total_docs': self.total_docs
            }, f)
        log.info(f"Index saved to {path}")
    def load_index(self, path='data/index.pkl'):
        """Loads a serialized index from disk."""
        if not os.path.exists(path):
            log.info(f"No saved index found at {path}. Building fresh.")
            return False
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.inverted_index = defaultdict(list, data['inverted_index'])
        self.tfidf_matrix = data['tfidf_matrix']
        self.doc_lengths = data['doc_lengths']
        self.doc_freq = defaultdict(int, data['doc_freq'])
        self.vocabulary = data['vocabulary']
        self.total_docs = data['total_docs']
        log.info(f"Index loaded from {path}")
        return True