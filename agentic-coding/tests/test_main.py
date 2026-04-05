
from agentic_coding import Args


def test_get_models():
    from agentic_coding import get_models

    models = get_models()
    assert isinstance(models, list)
    assert len(models) > 0
    assert all(isinstance(m, str) for m in models)


def test_args_class():

    assert Args is not None
