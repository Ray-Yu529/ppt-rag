import pytest

from ppt_rag.inventory import load_corpus
from ppt_rag.synth import build


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    res = build(d)
    slides, meta = load_corpus(d)
    return dict(dir=d, slides=slides, meta=meta, questions=res["questions"],
                by_id={s.slide_id: s for s in slides})
