"""
NoteSeek — Student Doubt Search Engine
Flask application server with routes for all IRT features.
"""

import logging
import os
import secrets
import tempfile
import threading
import time
import zipfile
from collections import defaultdict, deque
from urllib.parse import urlparse

from flask import Flask, render_template, request, jsonify, session
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.utils import secure_filename

from engine.evaluator import Evaluator
from engine.uploader import Uploader
from engine.workspace import WorkspaceManager, QuotaExceeded

logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
log = logging.getLogger('noteseek')

app = Flask(__name__)
# Render (and most PaaS hosts) sit behind one reverse proxy.
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

IS_PRODUCTION = os.getenv('FLASK_ENV', os.getenv('APP_ENV', '')).lower() == 'production'
secret = os.getenv('SECRET_KEY')
if not secret:
    if IS_PRODUCTION:
        raise RuntimeError('SECRET_KEY must be set in production')
    secret = secrets.token_hex(32)   # dev only: sessions reset on restart
app.config.update(
    SECRET_KEY=secret,
    MAX_CONTENT_LENGTH=10 * 1024 * 1024,   # 10 MB max upload
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=IS_PRODUCTION,
    PERMANENT_SESSION_LIFETIME=24 * 3600,
)

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {'pdf', 'pptx'}   # python-pptx cannot read legacy .ppt files
MAX_PPTX_UNCOMPRESSED = 60 * 1024 * 1024
HISTORY_LEN = 20


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def payload():
    """JSON body of the request, or {} if it is missing or malformed."""
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def text_param(data, key, default='', max_len=500):
    value = data.get(key, default)
    return value.strip()[:max_len] if isinstance(value, str) else default


def int_param(data, key, default, lo, hi):
    """Read an integer parameter, falling back to the default and clamping to [lo, hi]."""
    try:
        value = int(data.get(key, default))
    except (TypeError, ValueError):
        value = default
    return max(lo, min(hi, value))


# Visitor identity: an anonymous random id in a signed session cookie

def visitor_id(create=False):
    sid = session.get('sid')
    if not sid and create:
        sid = secrets.token_urlsafe(16)
        session['sid'] = sid
        session.permanent = True
    return sid


def models():
    return workspaces.get(visitor_id())


def record_view(doc_id):
    history = [d for d in session.get('history', []) if d != doc_id]
    history.append(doc_id)
    session['history'] = history[-HISTORY_LEN:]
    visitor_id(create=True)


# Simple in-process rate limiting (one gunicorn worker, so one process holds all counters)

class RateLimiter:
    def __init__(self):
        self.hits = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key, limit, window):
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            if len(self.hits) > 10000:   # drop idle keys
                for k in [k for k, v in self.hits.items() if not v or now - v[-1] > window]:
                    del self.hits[k]
            return True


limiter = RateLimiter()
LIMITS = {'/upload': (6, 600)}          # path -> (requests, seconds)
DEFAULT_LIMIT = (120, 60)


@app.before_request
def protect():
    if request.method == 'POST':
        # CSRF: state-changing requests must come from this site.
        origin = request.headers.get('Origin') or request.headers.get('Referer')
        if origin:
            o = urlparse(origin)
            if f'{o.scheme}://{o.netloc}' != request.host_url.rstrip('/'):
                return jsonify({'error': 'Cross-site request rejected'}), 403
        elif request.path == '/upload' and not app.testing:
            return jsonify({'error': 'Missing Origin header'}), 403

        limit, window = LIMITS.get(request.path, DEFAULT_LIMIT)
        if not limiter.allow((request.remote_addr, request.path), limit, window):
            return jsonify({'error': 'Too many requests, please slow down.'}), 429


@app.after_request
def security_headers(resp):
    resp.headers['Content-Security-Policy'] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; "
        "connect-src 'self'; object-src 'none'; base-uri 'self'; "
        "form-action 'self'; frame-ancestors 'none'"
    )
    resp.headers['X-Content-Type-Options'] = 'nosniff'
    resp.headers['X-Frame-Options'] = 'DENY'
    resp.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    resp.headers['Permissions-Policy'] = 'camera=(), microphone=(), geolocation=()'
    if IS_PRODUCTION:
        resp.headers['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'
    return resp


# Initialize the shared engine on startup

log.info('Building indexes and models...')

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'notes.json')

workspaces = WorkspaceManager(DATA_PATH)
evaluator = Evaluator()
uploader = Uploader()

log.info('Ready.')

# Routes

def doc_preview(d):
    content = d['content']
    return {
        'id': d['id'],
        'topic': d['topic'],
        'unit': d['unit'],
        'source': d.get('source', ''),
        'source_type': d.get('source_type', ''),
        'page': d.get('page') or d.get('slide'),
        'content_preview': content[:150] + '...' if len(content) > 150 else content,
    }


@app.route('/')
def index():
    """Main search page."""
    return render_template('index.html', stats=models().indexer.get_index_stats())


@app.route('/healthz')
def healthz():
    return jsonify({'status': 'ok'})


@app.route('/search', methods=['POST'])
def search():
    """
    Main VSM / BM25 search endpoint.
    Accepts: { query, model, top_k }
    Returns: ranked list of matching notes with scores.
    """
    data = payload()
    query = text_param(data, 'query')
    model = data.get('model', 'vsm')
    if model not in ('vsm', 'bm25'):
        model = 'vsm'
    top_k = int_param(data, 'top_k', 10, 1, 50)

    if not query:
        return jsonify({'results': [], 'query_terms': [], 'error': 'Empty query'})

    m = models()
    results = m.retriever.search(query, top_k=top_k, model=model)
    query_terms = m.retriever.get_query_terms(query)

    # The top hit counts as a view for this visitor's collaborative recommendations
    if results:
        record_view(results[0]['id'])

    recommendations = m.recommender.recommend_by_query(query, top_n=3)

    return jsonify({
        'results': results,
        'query_terms': [{'term': t, 'weight': round(w, 4)} for t, w in query_terms[:8]],
        'recommendations': recommendations,
        'total': len(results),
        'model_used': model.upper()
    })


@app.route('/boolean_search', methods=['POST'])
def boolean_search():
    """Boolean retrieval endpoint. Supports AND, OR, NOT."""
    query = text_param(payload(), 'query')
    if not query:
        return jsonify({'results': [], 'explanation': []})

    m = models()
    results = m.boolean.retrieve_with_docs(query)
    return jsonify({
        'results': results,
        'explanation': m.boolean.explain_query(query),
        'total': len(results)
    })


@app.route('/language_model_search', methods=['POST'])
def language_model_search():
    """Query-likelihood retrieval with jelinek_mercer, laplace or dirichlet smoothing."""
    data = payload()
    query = text_param(data, 'query')
    smoothing = data.get('smoothing', 'jelinek_mercer')
    if smoothing not in ('jelinek_mercer', 'laplace', 'dirichlet'):
        smoothing = 'jelinek_mercer'

    if not query:
        return jsonify({'results': []})

    results = models().lang_model.retrieve_with_docs(query, top_k=8, smoothing=smoothing)
    return jsonify({'results': results, 'smoothing': smoothing, 'total': len(results)})


@app.route('/classify', methods=['POST'])
def classify():
    """Predicts the syllabus unit of a text with KNN, Naive Bayes and SVM."""
    data = payload()
    text = text_param(data, 'text', max_len=5000)
    method = data.get('method', 'all')
    if method not in ('all', 'knn', 'nb', 'svm'):
        method = 'all'

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    m = models()
    return jsonify({
        'classification': m.classifier.classify(text, method=method),
        'top_terms_per_unit': m.classifier.get_top_terms_per_class(top_n=5)
    })


@app.route('/cluster', methods=['POST'])
def cluster():
    """K-Means or hierarchical clustering of the collection."""
    data = payload()
    method = data.get('method', 'kmeans')
    k = int_param(data, 'k', 5, 2, 10)

    m = models()
    if method == 'hierarchical':
        return jsonify(m.clusterer.hierarchical_cluster(n_clusters=k))
    return jsonify(m.clusterer.kmeans_cluster(k=k))


@app.route('/evaluate', methods=['POST'])
def evaluate():
    """
    Evaluation endpoint.
    Accepts: { query, relevant_ids }
    Metrics need real relevance judgments: without relevant_ids the endpoint only
    returns the ranked list for the user to judge, never made-up scores.
    """
    data = payload()
    query = text_param(data, 'query')
    if not query:
        return jsonify({'error': 'No query provided'}), 400

    m = models()
    vsm_results = m.retriever.search(query, top_k=10, model='vsm')
    retrieved_ids = [r['id'] for r in vsm_results]

    raw = data.get('relevant_ids') or []
    relevant_ids = []
    if isinstance(raw, list):
        for x in raw[:200]:
            try:
                doc_id = int(x)
            except (TypeError, ValueError):
                continue
            if m.indexer.get_doc_by_id(doc_id) and doc_id not in relevant_ids:
                relevant_ids.append(doc_id)

    retrieved = [{'id': r['id'], 'topic': r['topic'], 'unit': r['unit'], 'score': r['score']}
                 for r in vsm_results]
    if not relevant_ids:
        return jsonify({'needs_judgments': True, 'retrieved': retrieved, 'retrieved_ids': retrieved_ids})

    eval_report = evaluator.evaluate(retrieved_ids, relevant_ids, retrieved_ids)
    pr_curve = evaluator.precision_recall_curve(retrieved_ids, relevant_ids)
    return jsonify({
        'metrics': eval_report,
        'pr_curve': pr_curve,
        'interpolated_pr': evaluator.interpolated_precision(pr_curve),
        'retrieved': retrieved,
        'retrieved_ids': retrieved_ids,
        'relevant_ids': relevant_ids
    })


@app.route('/recommend', methods=['POST'])
def recommend():
    """
    Recommendation endpoint.
    Accepts: { doc_id, query, mode }
    mode: content | collaborative | hybrid | unit
    """
    data = payload()
    query = text_param(data, 'query')
    mode = data.get('mode', 'content')
    unit = text_param(data, 'unit', max_len=50)
    doc_id = data.get('doc_id')
    doc_id = doc_id if isinstance(doc_id, int) else None
    history = session.get('history', [])

    rec = models().recommender
    if mode == 'collaborative':
        recs = rec.collaborative_recommend(None, top_n=5, history=history)
    elif mode == 'hybrid':
        recs = rec.hybrid_recommend(query, top_n=5, history=history)
    elif mode == 'unit' and unit:
        recs = rec.get_unit_recommendations(unit, top_n=5)
    elif doc_id:
        recs = rec.get_similar_docs(doc_id, top_n=5)
    else:
        recs = rec.recommend_by_query(query, top_n=5)

    return jsonify({'recommendations': recs, 'history_size': len(history)})


@app.route('/index_stats')
def index_stats():
    return jsonify(models().indexer.get_index_stats())


@app.route('/documents')
def all_documents():
    """All documents this visitor can see: the course notes plus their own uploads."""
    docs = [doc_preview(d) for d in models().indexer.documents]
    return jsonify({'documents': docs, 'total': len(docs)})


@app.route('/document/<int:doc_id>')
def get_document(doc_id):
    m = models()
    doc = m.indexer.get_doc_by_id(doc_id)
    if not doc:
        return jsonify({'error': 'Document not found'}), 404
    record_view(doc_id)
    return jsonify({'document': doc, 'similar': m.recommender.get_similar_docs(doc_id, top_n=4)})


def looks_like(path, ext):
    """Checks the file's real format, not just its name."""
    with open(path, 'rb') as f:
        head = f.read(5)
    if ext == 'pdf':
        return head.startswith(b'%PDF-')
    if not head.startswith(b'PK\x03\x04') or not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        total = sum(i.file_size for i in z.infolist())
    return '[Content_Types].xml' in names and any(n.startswith('ppt/') for n in names) \
        and total <= MAX_PPTX_UNCOMPRESSED


@app.route('/upload', methods=['POST'])
def upload_file():
    """
    multipart/form-data with 'file' (+ optional 'subject'). Extracts text from the
    PDF/PPTX into sections and adds them to this visitor's private index only.
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    subject = (request.form.get('subject', '') or '').strip()[:80] or 'Uploaded Notes'

    if not file.filename:
        return jsonify({'error': 'No file selected'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Only PDF and PPTX files are supported'}), 400

    filename = secure_filename(file.filename) or 'upload'
    ext = filename.rsplit('.', 1)[-1].lower()
    sid = visitor_id(create=True)

    fd, tmp_path = tempfile.mkstemp(suffix='.' + ext, dir=UPLOAD_FOLDER)
    os.close(fd)
    try:
        file.save(tmp_path)
        if not looks_like(tmp_path, ext):
            return jsonify({'error': f'This file is not a valid .{ext} document'}), 400

        created_docs = workspaces.add_upload(
            sid, filename,
            lambda start_id, max_sections: uploader.extract_sections(
                tmp_path, filename, subject, start_id=start_id, max_sections=max_sections))
        if not created_docs:
            return jsonify({'error': 'No readable text was found in this file (scanned PDFs are not supported)'}), 400

        return jsonify({
            'success': True,
            'filename': filename,
            'sections_extracted': len(created_docs),
            'subject': subject,
            'docs': [doc_preview(d) for d in created_docs],
            'new_index_stats': models().indexer.get_index_stats()
        })
    except QuotaExceeded as e:
        return jsonify({'error': str(e)}), 429
    except Exception:
        log.exception('Upload processing failed')
        return jsonify({'error': 'Could not process this file. Please try a different PDF or PPTX.'}), 500
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


@app.route('/uploaded_docs')
def uploaded_docs():
    """This visitor's uploaded documents (private, kept in memory for up to an hour of inactivity)."""
    docs, history = workspaces.uploaded(visitor_id())
    files_left, sections_left = workspaces.quota_left(visitor_id())
    return jsonify({
        'documents': [doc_preview(d) for d in docs],
        'upload_history': history,
        'quota': {'files_left': max(0, files_left), 'sections_left': max(0, sections_left)},
    })


@app.route('/uploaded_docs/clear', methods=['POST'])
def clear_uploads():
    workspaces.clear(visitor_id())
    return jsonify({'success': True})


@app.errorhandler(413)
def too_large(_e):
    return jsonify({'error': 'File too large (max 10 MB)'}), 413


if __name__ == '__main__':
    app.run(debug=os.getenv('FLASK_DEBUG', 'false').lower() == 'true', port=5000)
