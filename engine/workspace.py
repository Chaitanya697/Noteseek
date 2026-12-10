"""
Workspaces: one set of IR models over one document collection.

The bundled course notes form a shared, read-only base workspace. A visitor who
uploads a file gets a private workspace (base notes + their uploads), so one
visitor's uploads never show up in another visitor's results. Private
workspaces are rebuilt from scratch on every upload, so every model (VSM, BM25,
language model, classifiers, clusters, recommender) sees the new documents.
They live in memory only, expire after an idle period, and are capped in number
and size to fit a small server.
"""

import copy
import os
import logging
import threading
import time
from collections import OrderedDict

from .boolean_model import BooleanModel
from .classifier import Classifier
from .clusterer import Clusterer
from .indexer import Indexer
from .language_model import LanguageModel
from .recommender import Recommender
from .retriever import Retriever

log = logging.getLogger(__name__)


class Workspace:
    """All engine components built over one list of documents."""

    def __init__(self, documents, data_path=None):
        if documents is None:
            self.indexer = Indexer(data_path)
        else:
            self.indexer = Indexer(data_path, documents=documents)
        self.retriever = Retriever(self.indexer)
        self.boolean = BooleanModel(self.indexer)
        self.lang_model = LanguageModel(self.indexer)
        self.classifier = Classifier(self.indexer)
        self.clusterer = Clusterer(self.indexer)
        self.recommender = Recommender(self.indexer)


class PrivateWorkspace:
    def __init__(self, base_docs, uploaded_docs, upload_history):
        self.uploaded_docs = uploaded_docs
        self.upload_history = upload_history
        self.last_used = time.monotonic()
        self.models = Workspace(copy.deepcopy(base_docs) + copy.deepcopy(uploaded_docs))


class WorkspaceManager:
    def __init__(self, data_path, max_workspaces=20, ttl_seconds=3600,
                 max_files=5, max_sections=300):
        self.base = Workspace(None, data_path)
        self.base_docs = copy.deepcopy(self.base.indexer.documents)
        self.max_workspaces = max_workspaces
        self.ttl = ttl_seconds
        self.max_files = max_files
        self.max_sections = max_sections
        self._private = OrderedDict()   # sid -> PrivateWorkspace, least recently used first
        self._lock = threading.Lock()
        # One rebuild at a time keeps peak memory predictable on a 512 MB host.
        self._build_slot = threading.Semaphore(1)

    def _expire(self):
        now = time.monotonic()
        for sid in [s for s, w in self._private.items() if now - w.last_used > self.ttl]:
            del self._private[sid]

    def get(self, sid):
        """Models for this visitor: their private workspace if they have one, else the shared base."""
        if not sid:
            return self.base
        with self._lock:
            self._expire()
            ws = self._private.get(sid)
            if ws is None:
                return self.base
            ws.last_used = time.monotonic()
            self._private.move_to_end(sid)
            return ws.models

    def private(self, sid):
        with self._lock:
            self._expire()
            return self._private.get(sid)

    def quota_left(self, sid):
        ws = self.private(sid)
        files = len(ws.upload_history) if ws else 0
        sections = len(ws.uploaded_docs) if ws else 0
        return self.max_files - files, self.max_sections - sections

    def add_upload(self, sid, filename, extract):
        """
        extract(start_id, max_sections) -> list of new docs. Rebuilds the visitor's
        workspace with them. Returns the created docs.
        """
        files_left, sections_left = self.quota_left(sid)
        if files_left <= 0 or sections_left <= 0:
            raise QuotaExceeded(
                f'Upload limit reached ({self.max_files} files / {self.max_sections} sections per visitor).')

        with self._build_slot:
            existing = self.private(sid)
            uploaded = list(existing.uploaded_docs) if existing else []
            history = list(existing.upload_history) if existing else []
            start_id = max([d['id'] for d in self.base_docs + uploaded], default=0) + 1
            new_docs = extract(start_id, sections_left)
            if not new_docs:
                return []
            history.append({'filename': filename, 'type': os.path.splitext(filename)[1].lower(), 'sections_extracted': len(new_docs)})
            ws = PrivateWorkspace(self.base_docs, uploaded + new_docs, history)

            with self._lock:
                self._private[sid] = ws
                self._private.move_to_end(sid)
                while len(self._private) > self.max_workspaces:
                    self._private.popitem(last=False)
                    log.info('Evicted least recently used upload workspace')
            return new_docs

    def uploaded(self, sid):
        ws = self.private(sid)
        if not ws:
            return [], []
        return ws.uploaded_docs, ws.upload_history

    def clear(self, sid):
        with self._lock:
            self._private.pop(sid, None)


class QuotaExceeded(Exception):
    pass
