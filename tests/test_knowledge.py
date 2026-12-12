from types import SimpleNamespace

from ultron.knowledge import KnowledgeBase, ask
from ultron.knowledge.chunker import chunk_text


def test_chunker_covers_text_and_respects_size():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(20))
    chunks = chunk_text(text, target_chars=800, overlap_chars=200)
    assert len(chunks) > 1
    assert all(len(c.text) <= 800 for c in chunks)
    assert "Paragraph 0" in chunks[0].text and "Paragraph 19" in chunks[-1].text
    for c in chunks:
        assert text[c.start:].startswith(c.text[:20])


def test_chunker_hard_splits_long_paragraph():
    chunks = chunk_text("x" * 5000, target_chars=1000, overlap_chars=100)
    assert all(len(c.text) <= 1000 for c in chunks)
    assert len(chunks) >= 5


def test_add_search_update_remove(tmp_path):
    (tmp_path / "pets.md").write_text("# Pets\n\nOur office dog is named Biscuit.\n\nShe likes walks.")
    (tmp_path / "ops.txt").write_text("Deploys happen every Tuesday after standup.")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "secret.md").write_text("ignored")

    with KnowledgeBase(tmp_path / "kb.db") as kb:
        res = kb.add_path(tmp_path)
        assert sorted(r.status for r in res) == ["added", "added"]
        assert [r.status for r in kb.add_path(tmp_path)] == ["unchanged", "unchanged"]

        hits = kb.search("what is the dog called?")
        assert hits and hits[0].source.endswith("pets.md")
        assert kb.search("when do deploys happen")[0].source.endswith("ops.txt")
        assert kb.search("???") == []

        (tmp_path / "ops.txt").write_text("Deploys now happen on Thursdays.")
        assert {r.status for r in kb.add_path(tmp_path / "ops.txt")} == {"updated"}
        assert "Thursdays" in kb.search("deploys")[0].text
        assert not kb.search("Tuesday")

        assert kb.remove(str(tmp_path / "pets.md"))
        assert not kb.search("Biscuit")
        assert len(kb.documents()) == 1


def test_ask_maps_citations_to_sources():
    kb = KnowledgeBase(":memory:")
    kb.add_text("handbook", "Our office dog is named Biscuit.", title="handbook.md")

    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        cite = SimpleNamespace(document_index=0, cited_text="Our office dog is named Biscuit.")
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[
                SimpleNamespace(type="thinking"),
                SimpleNamespace(type="text", text="The dog is Biscuit.", citations=[cite]),
            ],
        )

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    ans = ask(kb, "what is the dog's name", client=client, provider="anthropic")
    assert ans.text == "The dog is Biscuit."
    assert ans.citations[0].source == "handbook"
    doc = captured["messages"][0]["content"][0]
    assert doc["type"] == "document" and doc["citations"] == {"enabled": True}


def _fake_client(text, citations=(), captured=None):
    def create(**kwargs):
        if captured is not None:
            captured.update(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=text, citations=list(citations))],
        )

    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))


def test_off_topic_question_gets_witty_reply_without_sources():
    kb = KnowledgeBase(":memory:")
    kb.add_text("handbook", "Our office dog is named Biscuit.", title="handbook.md")
    captured = {}
    client = _fake_client("I only know Infinity's docs, not the weather. Try me on those!", captured=captured)
    ans = ask(kb, "will it rain tomorrow", client=client, provider="anthropic")
    assert not ans.on_topic and ans.citations == []
    # No documents matched, so Claude gets no documents and low effort.
    content = captured["messages"][0]["content"]
    assert [b["type"] for b in content] == ["text"]
    assert "No documents matched" in content[0]["text"]
    assert captured["output_config"]["effort"] == "low"
    assert "Rules for jokes" in captured["system"]


def test_refusal_is_reported():
    kb = KnowledgeBase(":memory:")
    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(stop_reason="refusal", content=[]))))
    assert ask(kb, "x", client=client, provider="anthropic").refused


# ---- Groq ---------------------------------------------------------------------


def _groq_client(reply, captured=None):
    def create(**kwargs):
        if captured is not None:
            captured.update(kwargs)
        msg = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_groq_answer_with_numbered_sources():
    kb = KnowledgeBase(":memory:")
    kb.add_text("handbook", "Our office dog is named Biscuit.", title="handbook.md")
    captured = {}
    client = _groq_client("The office dog is *Biscuit* ([1]).\nSOURCES: 1, 1, 9", captured)
    ans = ask(kb, "what is the dog called", client=client, provider="groq")
    assert ans.text == "The office dog is *Biscuit*."
    assert [c.title for c in ans.citations] == ["handbook.md"]  # duplicate and out-of-range numbers dropped
    assert ans.on_topic
    user = captured["messages"][1]["content"]
    assert "[1] (handbook.md)" in user and "Biscuit" in user
    assert "SOURCES:" in captured["messages"][0]["content"]
    assert captured["reasoning_effort"] == "medium" and captured["include_reasoning"] is False


def test_groq_off_topic_is_witty_and_has_no_sources():
    kb = KnowledgeBase(":memory:")
    captured = {}
    client = _groq_client("I'm an SOP nerd, not a weatherman :umbrella:\nSOURCES: none", captured)
    ans = ask(kb, "will it rain", client=client, provider="groq")
    assert ans.text == "I'm an SOP nerd, not a weatherman :umbrella:"
    assert not ans.on_topic
    assert "No documents matched" in captured["messages"][1]["content"]
    assert captured["reasoning_effort"] == "low"


def test_groq_missing_sources_line_means_no_sources():
    kb = KnowledgeBase(":memory:")
    kb.add_text("handbook", "Our office dog is named Biscuit.", title="handbook.md")
    ans = ask(kb, "dog", client=_groq_client("Biscuit."), provider="groq")
    assert ans.text == "Biscuit." and not ans.citations


def test_groq_answer_containing_the_word_resources_is_not_cut():
    kb = KnowledgeBase(":memory:")
    kb.add_text("handbook", "Our office dog is named Biscuit.", title="handbook.md")
    reply = "See Resources: the HR portal, step 2.\nOpen sources: none."
    ans = ask(kb, "dog", client=_groq_client(reply + "\n**SOURCES:** 1"), provider="groq")
    assert ans.text == reply
    assert len(ans.citations) == 1


def test_groq_empty_reply_gets_a_fallback():
    kb = KnowledgeBase(":memory:")
    for reply in ("", None):
        ans = ask(kb, "dog", client=_groq_client(reply), provider="groq")
        assert "drew a blank" in ans.text and not ans.on_topic


def test_groq_sources_without_a_line_break_or_a_joke():
    from ultron.knowledge.answer import FALLBACK_JOKES

    kb = KnowledgeBase(":memory:")
    kb.add_text("handbook", "Our office dog is named Biscuit.", title="handbook.md")
    for reply, text, cited in [
        ("No clue. SOURCES: none", "No clue.", 0),
        ("It's Biscuit. SOURCES: 1", "It's Biscuit.", 1),
        ("List your sources: 1, 2", "List your sources: 1, 2", 0),
    ]:
        ans = ask(kb, "dog", client=_groq_client(reply), provider="groq")
        assert (ans.text, len(ans.citations)) == (text, cited)
    assert ask(kb, "dog", client=_groq_client("SOURCES: none"), provider="groq").text in FALLBACK_JOKES


def test_groq_rate_limit_tells_daily_from_per_minute():
    import groq
    import httpx
    import pytest

    from ultron.knowledge.answer import LLMBusy

    def busy(message, headers):
        def handler(request):
            return httpx.Response(429, headers=headers, json={"error": {"message": message}})

        client = groq.Groq(api_key="test", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        with pytest.raises(LLMBusy) as e:
            ask(KnowledgeBase(":memory:"), "hi", client=client, provider="groq")
        return e.value.daily, e.value.retry_after

    assert busy("Limit reached on tokens per minute (TPM)", {"retry-after": "12"}) == (False, 12)
    assert busy("Limit reached", {"retry-after": "5400"}) == (True, 5400)
    assert busy("Limit reached on tokens per day (TPD)", {"retry-after": "45"}) == (True, 45)
    assert busy("Limit reached", {}) == (False, None)


def test_long_answer_without_sources_is_replaced_by_a_joke():
    from ultron.knowledge.answer import FALLBACK_JOKES

    kb = KnowledgeBase(":memory:")
    essay = "Paris is the capital of France. " * 20
    for reply in (essay, essay + "\nSOURCES: none"):
        ans = ask(kb, "capital of France", client=_groq_client(reply), provider="groq")
        assert ans.text in FALLBACK_JOKES and not ans.on_topic


def test_custom_replies():
    from ultron.knowledge.answer import FALLBACK_JOKES, custom_replies

    custom = custom_replies()
    assert all(c["when"] and c["replies"] for c in custom.values())
    kb = KnowledgeBase(":memory:")
    kb.add_text("handbook", "Our office dog is named Biscuit.", title="handbook.md")

    def reply(text):
        return ask(kb, "dog", client=_groq_client(text), provider="groq")

    captured = {}
    ask(kb, "dog", client=_groq_client("x", captured), provider="groq")
    assert custom["food"]["when"] in captured["messages"][0]["content"]
    for text in ("TOPIC: leave", "**TOPIC: Leave**\nSOURCES: none", "Ha ha.\nTOPIC: leave\nSOURCES: none"):
        assert reply(text).text in custom["leave"]["replies"]
    assert reply("TOPIC: food\nSOURCES: none").text in custom["food"]["replies"]
    assert reply("TOPIC: salary\nSOURCES: none").text in FALLBACK_JOKES  # no such topic
    ans = reply("It's Biscuit.\nTOPIC: food\nSOURCES: 1")  # the document's answer wins
    assert ans.text == "It's Biscuit." and ans.on_topic


def test_painful_messages_never_get_a_joke():
    from ultron.knowledge.answer import KIND_REPLY, custom_replies

    kb = KnowledgeBase(":memory:")
    kb.add_text("handbook", "For an emergency payout, call the bank.", title="handbook.md")

    def reply(question, text="TOPIC: leave\nSOURCES: none"):
        return ask(kb, question, client=_groq_client(text), provider="groq").text

    for q in ("my father is in hospital, I need leave", "papa bimar hai, chutti chahiye", "I am sick, need leave",
              "a colleague is harassing me", "my grandmother passed away"):
        assert reply(q) == KIND_REPLY
    assert reply("a colleague is harassing me", "Ha ha.\nSOURCES: none") == KIND_REPLY
    assert reply("how many sick leaves do I get?") in custom_replies()["leave"]["replies"]
    # An answer from the documents still gets through.
    assert reply("emergency payout?", "Call the bank.\nSOURCES: 1") == "Call the bank."


def test_closing_mistakes_list_is_dropped_unless_asked_for():
    kb = KnowledgeBase(":memory:")
    kb.add_text("sop", "Reactivate the account.", title="sop.md")
    steps = "1. Reactivate it.\n2. Check the API response."
    reply = steps + "\n\n*Common mistakes to avoid*, don't verify the API response.\n\u2022 More\nSOURCES: 1"
    assert ask(kb, "reactivate account", client=_groq_client(reply), provider="groq").text == steps
    asked = ask(kb, "common mistakes when I reactivate", client=_groq_client(reply), provider="groq").text
    assert "Common mistakes" in asked


def test_unknown_provider():
    import pytest

    with pytest.raises(ValueError):
        ask(KnowledgeBase(":memory:"), "x", provider="nope")


def test_markdown_export_is_cleaned(tmp_path):
    from ultron.knowledge.loaders import load_text

    f = tmp_path / "faq.md"
    f.write_text("\\## 4. Linked accounts?\n\nOnly \\*\\*one\\*\\* INR account.\n\n\\---\n\n| A | B |\n| --- | --- |\n| x | y |\n<br/><br/>\\# Next")
    text = load_text(f)
    assert "## 4. Linked accounts?" in text and "**one**" in text
    assert "\\" not in text and "<br" not in text and "---" not in text
    assert "| x | y |" in text
