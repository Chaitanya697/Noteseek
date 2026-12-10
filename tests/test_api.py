import pytest


def post(client, path, body):
    r = client.post(path, json=body)
    return r.status_code, r.get_json()


def test_home_page(client):
    assert client.get('/').status_code == 200


@pytest.mark.parametrize('model', ['vsm', 'bm25'])
def test_ranked_search_finds_the_right_note(client, model):
    status, data = post(client, '/search', {'query': 'inverted index compression', 'model': model})
    assert status == 200
    topics = [r['topic'] for r in data['results'][:3]]
    assert 'Index Compression Techniques' in topics
    scores = [r['score'] for r in data['results']]
    assert scores == sorted(scores, reverse=True)


def test_boolean_operators(client):
    _, both = post(client, '/boolean_search', {'query': 'index AND compression'})
    _, either = post(client, '/boolean_search', {'query': 'crawler OR spider'})
    assert both['total'] >= 1
    assert either['total'] >= 1


@pytest.mark.parametrize('smoothing', ['jelinek_mercer', 'laplace', 'dirichlet', 'not-a-method'])
def test_language_model_search(client, smoothing):
    status, data = post(client, '/language_model_search', {'query': 'page rank', 'smoothing': smoothing})
    assert status == 200 and data['total'] > 0
    assert data['smoothing'] in ('jelinek_mercer', 'laplace', 'dirichlet')


def test_classification_returns_a_unit(client):
    status, data = post(client, '/classify', {'text': 'pagerank hubs and authorities link analysis'})
    assert status == 200
    assert data['classification']['final_prediction'].startswith('Unit')


@pytest.mark.parametrize('method', ['kmeans', 'hierarchical'])
def test_clustering_assigns_every_document(client, method):
    status, data = post(client, '/cluster', {'method': method, 'k': 4})
    assert status == 200
    assigned = sum(len(c['documents']) for c in data['clusters'])
    assert assigned == client.get('/index_stats').get_json()['total_documents']


def test_evaluation_never_invents_relevance(client):
    status, data = post(client, '/evaluate', {'query': 'web crawler'})
    assert status == 200
    assert data['needs_judgments'] is True and 'metrics' not in data
    assert len(data['retrieved']) > 0


def test_evaluation_metrics_from_user_judgments(client):
    _, first = post(client, '/evaluate', {'query': 'web crawler'})
    top = first['retrieved_ids'][0]
    status, data = post(client, '/evaluate', {'query': 'web crawler', 'relevant_ids': [top, 'junk', 99999]})
    assert status == 200
    assert data['relevant_ids'] == [top]
    m = data['metrics']
    for key in ('precision', 'recall', 'f1_score', 'average_precision', 'ndcg'):
        assert 0.0 <= m[key] <= 1.0
    assert m['recall'] == 1.0 and m['true_positives'] == 1


@pytest.mark.parametrize('mode', ['content', 'collaborative', 'hybrid', 'unit'])
def test_recommendations(client, mode):
    status, data = post(client, '/recommend', {'query': 'indexing', 'mode': mode, 'doc_id': 1, 'unit': 'Unit 3'})
    assert status == 200 and len(data['recommendations']) > 0


def test_document_lookup(client):
    assert client.get('/document/1').status_code == 200
    assert client.get('/document/999999').status_code == 404


def test_bad_input_does_not_crash(client):
    assert client.post('/search', data='not json').status_code == 200
    assert client.post('/cluster', json={'k': 'abc'}).status_code == 200
    assert client.post('/classify', json={}).status_code == 400
    assert client.post('/upload').status_code == 400


def test_cross_site_post_is_rejected(client):
    r = client.post('/search', json={'query': 'index'}, headers={'Origin': 'https://evil.example'})
    assert r.status_code == 403


def test_security_headers(client):
    r = client.get('/')
    assert "frame-ancestors 'none'" in r.headers['Content-Security-Policy']
    assert r.headers['X-Content-Type-Options'] == 'nosniff'


def test_upload_rejects_fake_pdf(client):
    import io
    r = client.post('/upload', data={'file': (io.BytesIO(b'not really a pdf'), 'notes.pdf')},
                    content_type='multipart/form-data')
    assert r.status_code == 400


def _make_pptx(text):
    import io
    from pptx import Presentation
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = 'Zebra Quokka Slide'
    slide.placeholders[1].text = text
    buf = io.BytesIO()
    prs.save(buf)
    buf.seek(0)
    return buf


def test_uploads_are_private_to_the_uploader():
    import app as noteseek
    a = noteseek.app.test_client()
    b = noteseek.app.test_client()
    body = 'zebraquokka ' * 30 + 'is a made up term used only by this test to check upload isolation.'
    r = a.post('/upload', data={'file': (_make_pptx(body), 'mine.pptx'), 'subject': 'Test'},
               content_type='multipart/form-data')
    assert r.status_code == 200, r.get_json()
    assert r.get_json()['sections_extracted'] == 1

    hits_a = a.post('/search', json={'query': 'zebraquokka'}).get_json()['results']
    hits_b = b.post('/search', json={'query': 'zebraquokka'}).get_json()['results']
    assert hits_a and not hits_b

    # every model sees the upload in the uploader's workspace
    lm = a.post('/language_model_search', json={'query': 'zebraquokka'}).get_json()['results']
    assert lm[0]['topic'] == 'Zebra Quokka Slide'
    total_a = a.get('/index_stats').get_json()['total_documents']
    clusters = a.post('/cluster', json={'k': 3}).get_json()['clusters']
    assert sum(len(c['documents']) for c in clusters) == total_a
    assert b.get('/uploaded_docs').get_json()['documents'] == []

    a.post('/uploaded_docs/clear', json={})
    assert not a.post('/search', json={'query': 'zebraquokka'}).get_json()['results']
