import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope='session')
def client():
    import app as noteseek   # builds the index once for the whole test session
    noteseek.app.config['TESTING'] = True
    return noteseek.app.test_client()
