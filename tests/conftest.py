import sys, os, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@pytest.fixture(autouse=True)
def clear_sentiment_pipeline_cache():
    import tools.sentiment as sent_module
    original = sent_module._pipeline
    yield
    sent_module._pipeline = original
