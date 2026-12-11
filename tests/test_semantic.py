import numpy as np

from ultron.knowledge import KnowledgeBase

# A toy "meaning" space: words that mean the same thing share a dimension.
CONCEPTS = {
    "gbp": 0, "pounds": 0, "sterling": 0, "uk": 0,
    "vban": 1, "virtual": 1, "reactivate": 1, "reactivation": 1, "dormant": 1,
    "kyc": 2, "documents": 2, "verification": 2,
    "dog": 3, "biscuit": 3,
}


class FakeEmbedder:
    def __init__(self, name="fake-v1", fail=False):
        self.name, self.fail, self.calls = name, fail, 0

    def encode(self, texts):
        if self.fail:
            raise OSError("no network")
        self.calls += 1
        out = np.zeros((len(texts), 5), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().replace("?", " ").split():
                out[row, CONCEPTS.get(word, 4)] += 1 if word in CONCEPTS else 0.01
        return out / np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-9)


def kb_with_docs(embedder):
    kb = KnowledgeBase(":memory:", embedder=embedder)
    kb.add_text("multi", "## Multi-currency requests\n\nOpen a GBP account for UK clients.", title="multi.md")
    kb.add_text("react", "## Account reactivation\n\nReactivate the dormant VBAN via Postman.", title="react.md")
    kb.add_text("kyc", "## KYC\n\nPAN card and bank details are required.", title="kyc.md")
    return kb


def test_meaning_finds_passage_keywords_miss():
    kb = kb_with_docs(FakeEmbedder())
    question = "customer wants pounds"
    assert kb.keyword_search(question) == []  # no shared words
    assert kb.search(question, k=1)[0].source == "multi"


def test_hybrid_keeps_keyword_matches():
    kb = kb_with_docs(FakeEmbedder())
    assert kb.search("PAN card", k=1)[0].source == "kyc"


def test_vectors_follow_documents():
    emb = FakeEmbedder()
    kb = kb_with_docs(emb)
    count = lambda: kb.conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
    assert count() == 3
    kb.remove("react")
    assert count() == 2
    kb.add_text("kyc", "## KYC\n\nPAN, Aadhaar and bank details.", title="kyc.md")  # update
    assert count() == 2


def test_new_model_reembeds_existing_passages(tmp_path):
    db = tmp_path / "kb.db"
    kb_with_docs(FakeEmbedder("fake-v1")).conn.close()
    with KnowledgeBase(db, embedder=FakeEmbedder("fake-v1")) as kb:
        kb.add_text("multi", "Open a GBP account for UK clients.", title="multi.md")
    v2 = FakeEmbedder("fake-v2")
    with KnowledgeBase(db, embedder=v2) as kb:
        assert kb.search("pounds", k=1)[0].source == "multi"
        models = {r[0] for r in kb.conn.execute("SELECT model FROM vectors")}
    assert models == {"fake-v2"}


def test_falls_back_to_keywords_if_model_unavailable():
    kb = kb_with_docs(FakeEmbedder(fail=True))
    assert kb.search("customer wants pounds") == []
    assert kb.search("PAN card", k=1)[0].source == "kyc"


def test_semantic_off_by_setting():
    kb = KnowledgeBase(":memory:")  # conftest sets ULTRON_SEMANTIC=off
    assert kb.embedder is None


def test_hybrid_interleaves_keyword_and_meaning_results():
    kb = kb_with_docs(FakeEmbedder())
    # "PAN" only matches kyc by keyword; "pounds" only matches multi by meaning. Both must appear.
    sources = [h.source for h in kb.search("PAN pounds", k=2)]
    assert set(sources) == {"kyc", "multi"}
