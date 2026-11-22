from engine.evaluator import Evaluator
from engine.preprocessor import Preprocessor


def test_preprocessing_removes_stopwords_and_normalises():
    tokens = Preprocessor().preprocess('The crawlers are crawling the web pages')
    assert 'the' not in tokens and 'are' not in tokens
    assert any(t.startswith('crawl') for t in tokens)


def test_precision_recall_and_average_precision():
    ev = Evaluator()
    report = ev.evaluate([1, 2, 3, 4], [1, 3], [1, 2, 3, 4])
    assert report['precision'] == 0.5
    assert report['recall'] == 1.0
    # relevant docs at ranks 1 and 3: AP = (1/1 + 2/3) / 2
    assert abs(report['average_precision'] - (1 + 2 / 3) / 2) < 1e-3
