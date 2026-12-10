# NoteSeek

**Live:** https://noteseek.onrender.com (free Render instance: the first visit after 15 idle minutes takes about a minute to wake up)

A search engine for study notes. Ask a doubt in plain English and NoteSeek finds the most relevant notes, using the retrieval, classification and clustering techniques from an Information Retrieval course, implemented from scratch where it matters and with scikit-learn where it doesn't.

The bundled collection is 42 notes covering five units of an IR syllabus. You can add your own notes by uploading a PDF or PPTX; they are split into sections and indexed live in a private workspace that only your browser session can see.

## Features

**Retrieval**
- Vector Space Model: TF-IDF weights and cosine similarity
- BM25 (k1 = 1.5, b = 0.75)
- Boolean retrieval with `AND`, `OR`, `NOT` over postings lists
- Query-likelihood language model with Jelinek-Mercer (λ = 0.7), Laplace or Dirichlet (μ = 2000) smoothing

**Indexing**
- Inverted index with document frequencies and gap-encoded (compressed) postings
- Per-visitor workspaces: uploads are indexed together with the course notes and every model (VSM, BM25, LM, classifiers, clusters, recommender) is rebuilt to include them

**Classification and clustering**
- k-NN (manual implementation), Multinomial Naive Bayes and linear SVM, predicting which unit a question belongs to
- K-means (manual and scikit-learn) and agglomerative clustering, with silhouette score

**Evaluation and recommendations**
- Precision, recall, F-measures, Precision@k, average precision and NDCG, plus a precision-recall curve, computed only from relevance judgments you make in the UI (no assumed labels)
- Content-based, item-item collaborative (from the notes you opened in this session) and hybrid recommendations

**Preprocessing**
- Tokenisation, stop-word removal, Porter/Snowball stemming, POS-aware WordNet lemmatisation and n-grams (NLTK)

The engine also includes Rocchio query expansion (`Retriever.rocchio_expand`), which is not yet exposed in the UI.

## Getting started

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000.

On first start NoteSeek downloads the NLTK data it needs (tokenizer, stop words, WordNet and POS tagger, about 60 MB) into your user folder. This needs an internet connection once; after that it starts offline in a few seconds.

Set `FLASK_DEBUG=true` to run with the debugger and auto-reload.

## Deploy for free (Render)

The repo includes a `render.yaml` blueprint. On [render.com](https://render.com), choose **New → Blueprint** and pick this repository; no other settings are needed (Render generates `SECRET_KEY`). The build installs the packages and downloads the NLTK data, and the app is served by gunicorn on the free plan (about 400 MB of the 512 MB limit).

Free services sleep after 15 minutes without traffic, so the first visit after a quiet period takes about a minute. Uploads live in memory only: they are removed after an hour of inactivity, when the service restarts, or when the visitor clicks *Remove my uploads*.

## Security

- No accounts, so no passwords or 2FA to manage; visitors get an anonymous random id in a signed, HttpOnly, SameSite=Lax session cookie (`SECRET_KEY` is required in production).
- Uploads: extension allow-list, real file-signature check (PDF header / PPTX zip structure), 10 MB limit, zip-bomb guard, page/slide caps, random temp names deleted right after extraction, per-visitor quotas (5 files / 300 sections) and at most 20 live private workspaces (least recently used are evicted).
- Cross-site POSTs are rejected by an Origin/Referer check; requests are rate limited per IP (uploads: 6 per 10 minutes).
- Content-Security-Policy, `X-Frame-Options: DENY`, `nosniff`, Referrer-Policy and HSTS headers; internal errors are logged, never returned to the client.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover the preprocessing and evaluation code and every API endpoint, including malformed requests.

## Project structure

```
app.py                  Flask app and JSON API
engine/
  preprocessor.py       tokenisation, stop words, stemming, lemmatisation, n-grams
  indexer.py            inverted index, TF-IDF, gap encoding, dynamic updates
  retriever.py          VSM, BM25, Rocchio
  boolean_model.py      Boolean query parsing and postings merges
  language_model.py     query likelihood with three smoothing methods
  classifier.py         k-NN, Naive Bayes, SVM
  clusterer.py          K-means and agglomerative clustering
  evaluator.py          precision, recall, F-measure, AP, NDCG
  recommender.py        content-based, collaborative and hybrid recommendations
  uploader.py           PDF/PPTX text extraction and section splitting
  workspace.py          shared base models + private per-visitor upload workspaces
data/notes.json         the note collection
templates/, static/     web UI
tests/                  pytest suite
uploads/                temporary upload files (deleted after extraction)
```

## API

All POST endpoints take and return JSON.

| Endpoint | Method | Body | Returns |
|---|---|---|---|
| `/search` | POST | `query`, `model` (`vsm` or `bm25`), `top_k` | ranked notes, weighted query terms, recommendations |
| `/boolean_search` | POST | `query` | matching notes and a step-by-step explanation |
| `/language_model_search` | POST | `query`, `smoothing` | ranked notes |
| `/classify` | POST | `text`, `method` (`knn`, `nb`, `svm` or `all`) | predicted unit per classifier |
| `/cluster` | POST | `method` (`kmeans` or `hierarchical`), `k` (2–10) | clusters with top terms |
| `/evaluate` | POST | `query`, `relevant_ids` | without `relevant_ids`: the ranked list to judge; with them: metrics and precision-recall curve |
| `/recommend` | POST | `mode` (`content`, `collaborative`, `hybrid`, `unit`), `doc_id`, `query`, `unit` | recommended notes |
| `/upload` | POST | multipart `file` (PDF/PPTX, max 10 MB), optional `subject` | sections added to your private index |
| `/uploaded_docs` | GET | | your uploads, history and remaining quota |
| `/uploaded_docs/clear` | POST | | removes your uploads |
| `/healthz` | GET | | health check |
| `/documents` | GET | | all notes |
| `/document/<id>` | GET | | one note and similar notes |
| `/index_stats` | GET | | index statistics |

## Example queries

- Search: `tf idf weighting`, `inverted index compression`, `web crawler politeness`
- Boolean: `index AND compression`, `crawler OR spider`, `retrieval AND NOT boolean`
- Classify: `pagerank hubs and authorities link analysis`
