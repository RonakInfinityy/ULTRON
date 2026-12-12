"""Ultron on Slack.

- Anyone in the workspace: @mention Ultron in a channel, or DM it, to ask a question.
  Answers come only from the knowledge base; anything else gets a witty reply.
- Admins only (ULTRON_ADMIN_IDS): DM Ultron a file to add it to the knowledge base,
  or send `docs` / `remove <file name>` to manage it.

Runs in Socket Mode, so it needs no public URL. Required environment variables:
  SLACK_BOT_TOKEN    xoxb-...  (OAuth & Permissions → Bot User OAuth Token)
  SLACK_APP_TOKEN    xapp-...  (Basic Information → App-Level Token with connections:write)
  GROQ_API_KEY       Groq API key (default AI provider; or set ULTRON_LLM=anthropic + ANTHROPIC_API_KEY)
  ULTRON_ADMIN_IDS   comma-separated Slack user IDs allowed to feed the knowledge base
Optional:
  ULTRON_KB          path to the knowledge base file (default ~/.ultron/knowledge.db)
"""

from __future__ import annotations

import logging
import math
import os
import random
import re
import tempfile
import urllib.request
from pathlib import Path

from .knowledge import KnowledgeBase, ask
from .knowledge.answer import Answer, LLMBusy, provider_name
from .knowledge.loaders import SUPPORTED_EXTS, load_text
from .knowledge.store import DEFAULT_DB

log = logging.getLogger("ultron.bot")

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_QUESTION_CHARS = 1500
THINKING_EMOJI = "hourglass_flowing_sand"

HELP_USER = (
    "Hi, I'm *Ultron* :robot_face: Ask me anything about what's in my knowledge base.\n"
    "• In a channel: mention me, e.g. `@Ultron what documents does a freelancer need for KYC?`\n"
    "• Or just DM me your question.\n"
    "• Ask `what do you know?` to see the topics I cover."
)
HELP_ADMIN = HELP_USER + (
    "\n\n*Admin*\n"
    "• DM me a file (PDF, Markdown, text, HTML, CSV…) to add it. Sending a file with the same name replaces it.\n"
    "• `docs`: list what I know\n"
    "• `remove <file name>`: forget a document"
)


# ---- pure helpers (unit-tested) ---------------------------------------------


def admin_ids() -> set[str]:
    return {u.strip() for u in os.environ.get("ULTRON_ADMIN_IDS", "").split(",") if u.strip()}


def db_path() -> Path:
    return Path(os.environ.get("ULTRON_KB", DEFAULT_DB)).expanduser()


def strip_mentions(text: str) -> str:
    return re.sub(r"<@[A-Z0-9]+>", "", text or "").strip()


# These must match the *whole* message (after tidying), so a real question that merely contains
# "list documents" or "what can I ask" goes to the AI instead of getting the topic list.
_NOUN = r"(?:topics?|sops?|docs?|documents?|files?|knowledge)"
_YOU_KNOW = r"(?:you|u|ultron)(?: all)? (?:have|know|cover|contain)"
_IN_KB = r"(?:in|inside)(?: (?:your|ur|the))? (?:vault|knowledge(?: base)?|kb|brain|memory|database|docs?|documents)"
_TOPICS_QUESTION = re.compile(
    "|".join([
        rf"(?:what|which)(?: all)?(?: {_NOUN})?(?: all)?(?: (?:do|can|did))? {_YOU_KNOW}(?: {_IN_KB}| about)?",
        rf"what(?: all)? is(?: there)? {_IN_KB}",
        rf"(?:what|which)(?: all)? {_NOUN}(?: are(?: there| available| {_IN_KB}))?",
        rf"(?:list|show)(?: me)?(?: all)?(?: (?:your|ur|the))? {_NOUN}(?: {_YOU_KNOW})?(?: {_IN_KB})?",
        r"what(?: all)? can i ask(?: (?:you|u|ultron))?(?: about)?",
        r"topics|sops|docs|documents",
    ])
)
_FILLER_START = re.compile(r"^(?:(?:hi+|hey|hello|ok|so|ultron|please|pls|(?:can|could) (?:you|u)|tell me) )+")
_FILLER_END = re.compile(r"(?: (?:please|pls|thanks|ultron|right now|now|currently))+$")

_GREETING = re.compile(
    r"(?:hi+|he+y+|hello+|helo|hola|yo|namaste|gm|good (?:morning|afternoon|evening))"
    r"(?: (?:hi+|hello|ultron|there|bro|bhai|bhaiya|buddy|team|all|everyone))*"
)


_ACK = r"(?:o+k+|k+|oka+y+|okie|alright|cool|nice|great|perfect|awesome|got it|understood|done|noted|thik hai|theek hai|accha|acha|thanks?|thank (?:you|u)|thanku|thx|ty|shukriya)"
_ACKNOWLEDGEMENT = re.compile(
    rf"{_ACK}(?: (?:{_ACK}|ultron|bro|bhai|bhaiya|buddy|so much|a lot|very much))*"
)
ACK_REPLIES = (
    "Done! Kuch aur poochna ho toh main yahin hoon. 🤖",
    "Anytime! Kahin atko toh bata dena. 👍",
    "Badhiya! Agla sawaal jab mann kare. 😄",
)


def _plain(text: str) -> str:
    """Lowercase words only: no punctuation, emoji or Slack emoji codes like :wave:."""
    low = re.sub(r":[a-z0-9_+-]+:", " ", text.lower())
    return " ".join(re.sub(r"[^\w\s]", " ", low).split())


def is_greeting(text: str) -> bool:
    """True when the whole message is just a hello, e.g. "Hii ultron!" or "good morning :wave:"."""
    return bool(_GREETING.fullmatch(_plain(text)))


def small_talk_reply(text: str) -> str | None:
    """A ready reply to a message that is only a hello, okay or thanks. It costs no AI quota."""
    if is_greeting(text):
        return HELP_USER
    if _ACKNOWLEDGEMENT.fullmatch(_plain(text)):
        return random.choice(ACK_REPLIES)
    return None


MAX_TOPICS_SHOWN = 40


def is_topics_question(text: str) -> bool:
    """True for questions like "what all do you have in your vault?" or "what can I ask?"."""
    low = re.sub(r"\bwhat['’]?s\b", "what is", text.lower())
    low = " ".join(re.sub(r"[^\w\s]", " ", low).split())
    low = _FILLER_END.sub("", _FILLER_START.sub("", low))
    return bool(_TOPICS_QUESTION.fullmatch(low))


def topics_reply(kb: KnowledgeBase) -> str:
    """The list of documents Ultron can answer from, for anyone who asks."""
    titles = sorted({doc_name(d["title"]) for d in kb.documents()}, key=str.lower)
    if not titles:
        return "My knowledge base is empty right now :empty_nest: Check back once the SOPs are loaded!"
    shown = titles[:MAX_TOPICS_SHOWN]
    lines = "\n".join(f"• {t}" for t in shown)
    more = f"\n…and {len(titles) - len(shown)} more." if len(titles) > len(shown) else ""
    return f"Here's what I know about ({len(titles)} documents):\n{lines}{more}\n\nAsk me anything from these!"


def to_slack_markdown(text: str) -> str:
    """Slack bold is *x*, not **x**; Slack has no headings."""
    text = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)
    text = re.sub(r"\*{2,}", "*", text)  # e.g. "***" left over from bold inside italics
    return re.sub(r"(?m)^#{1,6}\s+(.+)$", r"*\1*", text)


def remove_dashes(text: str) -> str:
    """Replace dashes used as punctuation or bullets. Hyphens inside words, codes and links stay."""
    text = text.replace("\u2011", "-")  # the model likes non-breaking hyphens
    sp = r"[^\S\n]"  # any space but a line break, including the narrow ones the model uses
    text = re.sub(rf"(?m)^({sp}*)[-–—]{sp}+", r"\1• ", text)  # bullets
    text = re.sub(rf"(?<=\d){sp}*–{sp}*(?=\d)", " to ", text)  # ranges: 2–3 days
    # Ranges typed with a hyphen (8-11 characters), but not dates or reference numbers.
    text = re.sub(
        r"(?<![\w./-])([1-9]\d{0,2})-([1-9]\d{0,2})(?![\w/-])",
        lambda m: f"{m[1]} to {m[2]}" if int(m[1]) < int(m[2]) else m[0],
        text,
    )
    dash = rf"(?:{sp}*[–—]{sp}*|{sp}+--?{sp}+)"
    text = re.sub(rf"(?m)^({sp}*(?:•|\d+[.)]){sp}+\*[^*\n]+?):?\*{dash}", r"\1:* ", text)  # "1. *Label* — text"
    return re.sub(dash, ", ", text)


def doc_name(title: str) -> str:
    """A document's name as shown to people: no extension, underscores or dashes."""
    return re.sub(r"\s+[-–—]\s+", " ", Path(title).stem.replace("_", " "))


def format_reply(ans: Answer) -> str:
    text = remove_dashes(to_slack_markdown(ans.text))
    if not ans.on_topic:
        return text
    names = list(dict.fromkeys(doc_name(c.title) for c in ans.citations))
    return f"{text}\n\n_Sources: {', '.join(names)}_"


def busy_reply(e: LLMBusy) -> str:
    """Tell people whether to wait a minute or come back much later."""
    if not e.daily:
        return "I'm fielding a lot of questions right now :sweat_smile: Give me a minute and ask again."
    if e.retry_after is None:
        when = "later today or tomorrow"
    elif e.retry_after < 90 * 60:
        when = f"in about {max(1, math.ceil(e.retry_after / 60))} min"
    else:
        when = f"in about {math.ceil(e.retry_after / 3600)} hours"
    return f"I've hit my daily AI limit :zzz: Please try again {when}."


def admin_command(kb: KnowledgeBase, text: str) -> str | None:
    """Handle an admin DM command. Returns the reply, or None if `text` isn't a command."""
    cmd = text.strip()
    low = cmd.lower()
    if low in {"help", "/help"}:
        return HELP_ADMIN
    if low in {"docs", "list", "documents"}:
        docs = kb.documents()
        if not docs:
            return "My knowledge base is empty. DM me a file to add one."
        lines = [f"• {d['title']} ({d['chunks']} parts)" for d in docs]
        return f"*{len(docs)} documents:*\n" + "\n".join(lines)
    m = re.match(r"(?i)^(remove|delete|forget)\s+(.+)$", cmd)
    if m:
        name = m.group(2).strip().strip("`")
        if kb.remove(f"slack:{name}") or kb.remove(name):
            return f"Removed *{name}*."
        return f"I don't have a document called *{name}*. Send `docs` to see the list."
    return None


def ingest_file(kb: KnowledgeBase, name: str, data: bytes) -> str:
    """Add an uploaded file to the knowledge base. Returns a reply for the admin."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_EXTS:
        return f"I can't read *{name}* ({suffix or 'no extension'}). Try PDF, Markdown, text, HTML or CSV."
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(name).name
        path.write_bytes(data)
        try:
            text = load_text(path)
        except Exception as e:  # pypdf raises many error types for damaged or locked PDFs
            log.exception("could not read %s", name)
            return f"Couldn't read *{name}*: {e}"
    res = kb.add_text(f"slack:{name}", text, title=name)
    if res.status == "skipped":
        return f"*{name}* has no readable text (a scanned PDF needs OCR first)."
    if res.status == "unchanged":
        return f"I already have *{name}* and it hasn't changed."
    verb = "Updated" if res.status == "updated" else "Added"
    return f"{verb} *{name}* ({res.chunks} parts). Ask away!"


# ---- Slack app ---------------------------------------------------------------


_members: dict[str, bool] = {}  # user ID -> is a full member; cached until restart


def is_member(client, user: str | None) -> bool:
    """True for full members of our workspace; False for guests and Slack Connect outsiders."""
    if not user:
        return False
    if user not in _members:
        info = client.users_info(user=user)["user"]
        home = client.auth_test()["team_id"]
        guest = any(info.get(k) for k in ("is_restricted", "is_ultra_restricted", "is_stranger"))
        _members[user] = info.get("team_id") == home and not guest
    return _members[user]


def build_app(**app_kwargs):
    from slack_bolt import App

    if "authorize" not in app_kwargs:
        app_kwargs.setdefault("token", os.environ.get("SLACK_BOT_TOKEN"))
    app = App(**app_kwargs)

    def answer(client, channel: str, ts: str, thread_ts: str, question: str) -> None:
        if len(question) > MAX_QUESTION_CHARS:
            client.chat_postMessage(
                channel=channel, thread_ts=thread_ts,
                text=f"That's a long one! Please shorten it to under {MAX_QUESTION_CHARS:,} characters.",
            )
            return
        try:
            client.reactions_add(channel=channel, timestamp=ts, name=THINKING_EMOJI)
        except Exception:
            pass
        try:
            with KnowledgeBase(db_path()) as kb:
                reply = format_reply(ask(kb, question, slack=True))
        except LLMBusy as e:
            log.warning("AI provider rate limit hit (daily=%s, retry after %s s): %s", e.daily, e.retry_after, e)
            reply = busy_reply(e)
        except Exception:
            log.exception("answer failed")
            reply = "My circuits hiccuped :zap: Please try again in a moment."
        try:
            client.chat_postMessage(channel=channel, thread_ts=thread_ts, text=reply)
        except Exception:
            log.exception("could not post reply")
        try:
            client.reactions_remove(channel=channel, timestamp=ts, name=THINKING_EMOJI)
        except Exception:
            pass

    @app.event("app_mention")
    def on_mention(event, client):
        if event.get("bot_id") or not is_member(client, event.get("user")):
            return
        question = strip_mentions(event.get("text", ""))
        thread_ts = event.get("thread_ts") or event["ts"]
        if not question or question.lower() == "help":
            client.chat_postMessage(channel=event["channel"], thread_ts=thread_ts, text=HELP_USER)
            return
        if reply := small_talk_reply(question):
            client.chat_postMessage(channel=event["channel"], thread_ts=thread_ts, text=reply)
            return
        if is_topics_question(question):
            with KnowledgeBase(db_path()) as kb:
                reply = topics_reply(kb)
            client.chat_postMessage(channel=event["channel"], thread_ts=thread_ts, text=reply)
            return
        answer(client, event["channel"], event["ts"], thread_ts, question)

    @app.event("message")
    def on_message(event, client, say):
        # Only direct messages from people; channel messages arrive via app_mention.
        if event.get("channel_type") != "im" or event.get("bot_id"):
            return
        if event.get("subtype") not in (None, "file_share"):
            return
        user = event.get("user")
        if not is_member(client, user):
            return
        is_admin = user in admin_ids()
        text = strip_mentions(event.get("text", ""))

        files = event.get("files") or []
        if files:
            if not is_admin:
                say("Only Ultron's admins can add documents. Ask them to add it for you!")
                return
            with KnowledgeBase(db_path()) as kb:
                for f in files:
                    try:
                        reply = _ingest_slack_file(kb, f)
                    except Exception:
                        log.exception("upload failed")
                        reply = f"Something went wrong adding *{f.get('name') or 'that file'}*."
                    say(reply)
            return

        if not text:
            return
        if reply := small_talk_reply(text):
            say(reply)
            return
        if is_admin:
            with KnowledgeBase(db_path()) as kb:
                reply = admin_command(kb, text)
            if reply:
                say(reply)
                return
        elif text.lower() in {"help", "/help"}:
            say(HELP_USER)
            return
        if is_topics_question(text):
            with KnowledgeBase(db_path()) as kb:
                say(topics_reply(kb))
            return
        answer(client, event["channel"], event["ts"], event.get("thread_ts"), text)

    return app


def _ingest_slack_file(kb: KnowledgeBase, f: dict) -> str:
    name = f.get("name") or "upload"
    if f.get("size", 0) > MAX_FILE_BYTES:
        return f"*{name}* is too big (max {MAX_FILE_BYTES // (1024 * 1024)} MB)."
    url = f.get("url_private_download")
    if not url:
        return f"Couldn't download *{name}*."
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['SLACK_BOT_TOKEN']}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read(MAX_FILE_BYTES + 1)
    except OSError as e:
        log.exception("download failed")
        return f"Couldn't download *{name}*: {e}"
    if len(data) > MAX_FILE_BYTES:
        return f"*{name}* is too big (max {MAX_FILE_BYTES // (1024 * 1024)} MB)."
    return ingest_file(kb, name, data)


def main() -> None:
    try:
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(usecwd=True))
    except ImportError:
        pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    llm = provider_name()
    llm_key = {"groq": "GROQ_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "claude": "ANTHROPIC_API_KEY"}.get(llm)
    if llm_key is None:
        raise SystemExit(f"Unknown ULTRON_LLM={llm!r}: use 'groq' or 'anthropic'")
    missing = [v for v in ("SLACK_BOT_TOKEN", "SLACK_APP_TOKEN", llm_key) if not os.environ.get(v)]
    if missing:
        raise SystemExit(f"Missing environment variables: {', '.join(missing)} (see .env.example)")
    if not admin_ids():
        log.warning("ULTRON_ADMIN_IDS is empty: nobody can add documents from Slack")

    from slack_bolt.adapter.socket_mode import SocketModeHandler

    log.info("Ultron starting; AI provider %s; knowledge base at %s", llm, db_path())
    # Load the search model and build any missing passage vectors now, not on the first question.
    with KnowledgeBase(db_path()) as kb:
        mode = "hybrid (keyword + meaning)" if kb._sync_vectors() else "keyword only"
    log.info("search mode: %s", mode)
    SocketModeHandler(build_app(), os.environ["SLACK_APP_TOKEN"]).start()


if __name__ == "__main__":
    main()
