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


def test_evaluation_metrics_are_in_range(client):
    status, data = post(client, '/evaluate', {'query': 'web crawler'})
    assert status == 200
    for key in ('precision', 'recall', 'f1_score', 'average_precision', 'ndcg'):
        assert 0.0 <= data['metrics'][key] <= 1.0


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
