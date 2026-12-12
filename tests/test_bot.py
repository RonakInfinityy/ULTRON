import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from slack_sdk import WebClient
from slack_sdk.web import SlackResponse
from slack_bolt.authorization import AuthorizeResult
from slack_bolt.request import BoltRequest

from ultron import bot
from ultron.knowledge import KnowledgeBase
from ultron.knowledge.answer import Answer, Citation


class Recorder:
    """Captures every Slack Web API call instead of sending it."""

    def __init__(self):
        self.calls = []
        self.users = {}  # user ID -> extra users.info fields
        self.fail = set()  # API methods that should raise

    def posts(self):
        return [args["text"] for m, args in self.calls if m == "chat.postMessage"]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("ULTRON_KB", str(tmp_path / "kb.db"))
    monkeypatch.setenv("ULTRON_ADMIN_IDS", "UADMIN")
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    with KnowledgeBase(tmp_path / "kb.db") as kb:
        kb.add_text("slack:handbook.md", "Our office dog is named Biscuit.", title="handbook.md")
    asked = []

    def fake_ask(kb, question, slack=False, **kw):
        asked.append(question)
        if "dog" in question:
            return Answer("The dog is *Biscuit*.", [Citation("slack:handbook.md", "handbook.md", "Biscuit")])
        return Answer("I'm a knowledge bot, not a weather bot :sun_small_cloud:")

    monkeypatch.setattr(bot, "ask", fake_ask)
    monkeypatch.setattr(bot, "_members", {})
    client = Recorder()

    def api_call(self, api_method, *, http_verb="POST", files=None, data=None, params=None, json=None,
                 headers=None, auth=None):
        args = json or data or params or {}
        client.calls.append((api_method, args))
        if api_method in client.fail:
            raise RuntimeError(f"{api_method} failed")
        reply = {"ok": True}
        if api_method == "auth.test":
            reply["team_id"] = "T1"
        if api_method == "users.info":
            reply["user"] = {"team_id": "T1", **client.users.get(args["user"], {})}
        return SlackResponse(client=self, http_verb=http_verb, api_url=api_method, req_args={},
                             data=reply, headers={}, status_code=200)

    monkeypatch.setattr(WebClient, "api_call", api_call)
    app = bot.build_app(
        client=WebClient(token="xoxb-test"),
        request_verification_enabled=False,
        authorize=lambda **kw: AuthorizeResult(enterprise_id=None, team_id="T1", bot_token="xoxb-test",
                                               bot_id="B1", bot_user_id="UBOT"),
    )
    return app, client, asked


def dispatch(app, event):
    body = {"type": "event_callback", "team_id": "T1", "api_app_id": "A1", "event_id": "Ev1",
            "event": event, "authorizations": [{"user_id": "UBOT", "is_bot": True}]}
    app.dispatch(BoltRequest(body=json.dumps(body), mode="socket_mode"))
    # Listeners run in a thread pool; wait for them, then give the app a fresh pool.
    runner = app.listener_runner
    runner.listener_executor.shutdown(wait=True)
    runner.listener_executor = ThreadPoolExecutor()


def test_mention_answers_in_thread_with_sources(env):
    app, client, asked = env
    dispatch(app, {"type": "app_mention", "user": "U1", "channel": "C1", "ts": "1.0",
                   "text": "<@UBOT> what is the dog called?"})
    assert asked == ["what is the dog called?"]
    (reply,) = client.posts()
    assert "Biscuit" in reply and "_Sources: handbook_" in reply
    post = next(a for m, a in client.calls if m == "chat.postMessage")
    assert post["thread_ts"] == "1.0"


def test_off_topic_dm_gets_witty_reply_without_sources(env):
    app, client, _ = env
    dispatch(app, {"type": "message", "channel_type": "im", "user": "U1", "channel": "D1", "ts": "2.0",
                   "text": "will it rain?"})
    (reply,) = client.posts()
    assert "weather bot" in reply and "Sources" not in reply


def test_non_admin_cannot_upload(env):
    app, client, _ = env
    dispatch(app, {"type": "message", "subtype": "file_share", "channel_type": "im", "user": "U1",
                   "channel": "D1", "ts": "3.0", "text": "",
                   "files": [{"name": "x.md", "url_private_download": "https://files.slack.com/x"}]})
    assert "Only Ultron's admins" in client.posts()[0]


def test_admin_commands(env, tmp_path):
    app, client, asked = env
    dispatch(app, {"type": "message", "channel_type": "im", "user": "UADMIN", "channel": "D1", "ts": "4.0", "text": "docs"})
    assert "handbook.md" in client.posts()[-1]
    with KnowledgeBase(tmp_path / "kb.db") as kb:
        assert bot.admin_command(kb, "remove handbook.md") == "Removed *handbook.md*."
        assert "don't have" in bot.admin_command(kb, "remove handbook.md")
        assert bot.admin_command(kb, "what's the dog called?") is None
    assert asked == []


def test_ingest_file(tmp_path):
    with KnowledgeBase(tmp_path / "kb.db") as kb:
        assert bot.ingest_file(kb, "faq.md", b"# FAQ\n\nLunch is at 1pm.").startswith("Added *faq.md*")
        assert "hasn't changed" in bot.ingest_file(kb, "faq.md", b"# FAQ\n\nLunch is at 1pm.")
        assert bot.ingest_file(kb, "faq.md", b"Lunch is at 2pm.").startswith("Updated")
        assert "can't read" in bot.ingest_file(kb, "photo.png", b"\x89PNG")
        assert "2pm" in kb.search("lunch")[0].text


def test_strip_mentions():
    assert bot.strip_mentions("<@U123ABC>  hello <@U9>") == "hello"


def test_rate_limit_gets_friendly_reply(env, monkeypatch):
    app, client, _ = env

    def busy(*a, **kw):
        raise bot.LLMBusy("429")

    monkeypatch.setattr(bot, "ask", busy)
    dispatch(app, {"type": "message", "channel_type": "im", "user": "U1", "channel": "D1", "ts": "5.0",
                   "text": "how do I raise an invoice?"})
    assert "Give me a minute" in client.posts()[-1]


@pytest.mark.parametrize("text", [
    "What all do u have in vault ?>",
    "what do you know?",
    "what can I ask",
    "list your topics",
    "show me the SOPs",
    "what's in your knowledge base",
    "what topics do you cover?",
    "docs",
    "Topics?",
    "Hey Ultron, what’s in your docs?",
    "can you tell me what topics you cover please",
    "Which documents do you have?",
    "show me all the files you have",
    "what can I ask you about?",
])
def test_topics_questions_are_recognised(text):
    assert bot.is_topics_question(text)


@pytest.mark.parametrize("text", [
    "how do i take signups ?",
    "what about kyc?",
    "what do you know about KYC?",
    "what do you have on refunds",
    "what docs do I need for KYC",
    "hii",
    "What can I ask HR when I resign?",
    "List documents required to open an account",
    "show me the files needed to onboard a merchant",
    "what documents do you have to collect from a trust?",
    "what files are needed to close an account",
    "what is in the documents section of the Xflow form?",
])
def test_real_questions_are_not_topics_questions(text):
    assert not bot.is_topics_question(text)


@pytest.mark.parametrize("error, expected", [
    (bot.LLMBusy("429", 20), "Give me a minute"),
    (bot.LLMBusy("429", 610, daily=True), "daily AI limit :zzz: Please try again in about 11 min."),
    (bot.LLMBusy("429", 3 * 3600, daily=True), "in about 3 hours"),
    (bot.LLMBusy("429", None, daily=True), "later today or tomorrow"),
])
def test_busy_reply_says_how_long_to_wait(error, expected):
    assert expected in bot.busy_reply(error)


def test_topics_reply_lists_titles(tmp_path):
    with KnowledgeBase(tmp_path / "kb.db") as kb:
        assert "empty" in bot.topics_reply(kb)
        kb.add_text("slack:KYC_Process.pdf", "KYC steps.", title="KYC_Process.pdf")
        kb.add_text("slack:signups.md", "Signup steps.", title="signups.md")
        reply = bot.topics_reply(kb)
    assert "2 documents" in reply and "• KYC Process" in reply and "• signups" in reply


def test_anyone_can_ask_for_topics(env):
    app, client, asked = env
    dispatch(app, {"type": "message", "channel_type": "im", "user": "U1", "channel": "D1", "ts": "6.0",
                   "text": "What all do u have in vault ?"})
    dispatch(app, {"type": "app_mention", "user": "U2", "channel": "C1", "ts": "7.0",
                   "text": "<@UBOT> what can I ask?"})
    replies = client.posts()
    assert len(replies) == 2 and all("• handbook" in r for r in replies)
    assert asked == []  # answered from the list, no AI call


@pytest.mark.parametrize("before, after", [
    ("Not in my playbook—ask me about KYC", "Not in my playbook, ask me about KYC"),
    ("Fee is 0.5% – flat - always", "Fee is 0.5%, flat, always"),
    ("Steps:\n- Open the form\n  - Submit", "Steps:\n• Open the form\n  • Submit"),
    ("Takes 2–3 days", "Takes 2 to 3 days"),
    ("1. *Ask why* — note it\n• *Verify:* - check", "1. *Ask why:* note it\n• *Verify:* check"),
    ("It is *flat* — always", "It is *flat*, always"),
    ("An 8-11 character code, 24\u201148 hours", "An 8 to 11 character code, 24 to 48 hours"),
    ("Run the request\u202f—\u202fdo not alter it", "Run the request, do not alter it"),
    ("Dated 2024-01-05, ref 12-34-56, 021-000", "Dated 2024-01-05, ref 12-34-56, 021-000"),
    ("Multi\u2011currency, INV-2024-01, https://a.co/x-y, *-5*", "Multi-currency, INV-2024-01, https://a.co/x-y, *-5*"),
])
def test_dashes_are_removed_but_hyphens_stay(before, after):
    assert bot.format_reply(Answer(before)) == after


def test_custom_replies_are_sent_word_for_word():
    from ultron.knowledge.answer import custom_replies

    for topic in custom_replies().values():
        for text in topic["replies"]:
            assert bot.format_reply(Answer(text)) == text


def test_source_names_have_no_dashes():
    title = "Infinity - Sales & Ops SOP and FAQ.md"
    reply = bot.format_reply(Answer("0.5%", [Citation("s", title, "q")]))
    assert reply.endswith("_Sources: Infinity Sales & Ops SOP and FAQ_")


def test_reply_uses_slack_formatting():
    ans = Answer("## Steps\n• **Identify** the signup\n*Ask **Sourav***",
                 [Citation("slack:SOP_Sales.md", "SOP_Sales.md", "x")])
    reply = bot.format_reply(ans)
    assert "**" not in reply and "*Identify*" in reply and "*Steps*" in reply
    assert reply.endswith("_Sources: SOP Sales_")


MENTION = {"type": "app_mention", "channel": "C1", "ts": "1.0", "text": "<@UBOT> what is the dog called?"}
DM = {"type": "message", "channel_type": "im", "channel": "D1", "ts": "1.0", "text": "what is the dog called?"}


@pytest.mark.parametrize("event", [MENTION, DM])
@pytest.mark.parametrize("info", [
    {"is_restricted": True}, {"is_ultra_restricted": True}, {"is_stranger": True}, {"team_id": "TOTHER"},
])
def test_guests_and_outsiders_get_nothing(env, event, info):
    app, client, asked = env
    client.users["UGUEST"] = info
    dispatch(app, {**event, "user": "UGUEST"})
    assert asked == [] and client.posts() == []


def test_other_bots_are_ignored(env):
    app, client, asked = env
    dispatch(app, {**MENTION, "user": "U1", "bot_id": "B2"})
    assert asked == [] and client.posts() == []


def test_too_long_question_is_not_sent_to_the_ai(env):
    app, client, asked = env
    dispatch(app, {**DM, "user": "U1", "text": "dog " * 1000})
    assert asked == []
    assert "shorten it" in client.posts()[0]


def test_thinking_emoji_removed_even_if_reply_fails(env):
    app, client, _ = env
    client.fail.add("chat.postMessage")
    dispatch(app, {**DM, "user": "U1"})
    assert "reactions.remove" in [m for m, _ in client.calls]


def test_damaged_pdf_gets_a_reply(tmp_path):
    with KnowledgeBase(tmp_path / "kb.db") as kb:
        assert "Couldn't read *bad.pdf*" in bot.ingest_file(kb, "bad.pdf", b"not really a pdf")


def test_locked_pdf_gets_a_reply(tmp_path):
    import io

    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.encrypt("secret", algorithm="RC4-128")
    buf = io.BytesIO()
    writer.write(buf)
    with KnowledgeBase(tmp_path / "kb.db") as kb:
        assert "Couldn't read *locked.pdf*" in bot.ingest_file(kb, "locked.pdf", buf.getvalue())


def test_one_failed_upload_does_not_stop_the_rest(env, monkeypatch):
    app, client, _ = env

    def ingest(kb, f):
        if f["name"] == "bad.md":
            raise RuntimeError("boom")
        return f"Added {f['name']}"

    monkeypatch.setattr(bot, "_ingest_slack_file", ingest)
    dispatch(app, {**DM, "user": "UADMIN", "text": "", "files": [{"name": "bad.md"}, {"name": "good.md"}]})
    assert client.posts() == ["Something went wrong adding *bad.md*.", "Added good.md"]


@pytest.mark.parametrize("text", ["hi", "Hii!!", "hey ultron", "Hello :wave:", "good morning bhai \U0001f44b", "namaste"])
def test_greetings_get_a_hello_without_the_ai(env, text):
    app, client, asked = env
    dispatch(app, {**DM, "user": "U1", "text": text})
    dispatch(app, {**DM, "user": "UADMIN", "text": text})
    dispatch(app, {**MENTION, "user": "U1", "text": f"<@UBOT> {text}"})
    assert client.posts() == [bot.HELP_USER] * 3 and asked == []


@pytest.mark.parametrize("text", ["hi, what is the dog called?", "hey how do I do KYC", "high value payments"])
def test_questions_that_start_with_hi_are_still_answered(text):
    assert not bot.is_greeting(text)


@pytest.mark.parametrize("text", ["okay", "Ok!", "okk", "k", "ok thanks", "Thank you so much ultron :pray:", "got it \U0001f44d", "theek hai bhai"])
def test_okay_and_thanks_get_a_ready_reply_without_the_ai(env, text):
    app, client, asked = env
    dispatch(app, {**DM, "user": "U1", "text": text})
    dispatch(app, {**DM, "user": "UADMIN", "text": text})
    dispatch(app, {**MENTION, "user": "U1", "text": f"<@UBOT> {text}"})
    assert len(client.posts()) == 3 and all(r in bot.ACK_REPLIES for r in client.posts()) and asked == []


@pytest.mark.parametrize("text", ["ok so how do I do KYC?", "is it okay to edit an invoice?", "thanks, what about PG?", "done with KYC, what next?"])
def test_questions_containing_okay_are_still_answered(text):
    assert bot.small_talk_reply(text) is None
