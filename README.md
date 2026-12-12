# Ultron

A Slack bot for the team at Infinity. It answers questions **only from its knowledge base**, citing the documents it used. Ask it anything else and you get a witty brush-off instead of an answer.

- **Everyone:** mention `@Ultron` in a channel (it replies in a thread), or DM it.
- **Admins only:** DM Ultron a file to add it (same name replaces it), `docs` to list what it knows, `remove <file name>` to delete one.
- **Storage:** one SQLite file. No other database or service needed.
- **Search:** hybrid. Keyword search (section headings count extra) plus meaning-based search from a small local model (`minishlab/potion-base-8M`, ~30 MB, downloaded once). Nothing leaves the machine for search. Set `ULTRON_SEMANTIC=off` for keyword-only.
- **Answers:** an AI model reads the best-matching passages and answers from them. Default: **Groq's free tier** (`openai/gpt-oss-120b`). Set `ULTRON_LLM=anthropic` to use Claude instead.

## Setup

Needs Python 3.10+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[pdf,dev]"
```

### 1. Create the Slack app (once)

1. Go to https://api.slack.com/apps → **Create New App** → **From a manifest** → pick the Infinity workspace → paste [slack-manifest.yml](slack-manifest.yml) → **Create**.
2. **Basic Information → App-Level Tokens → Generate**: add scope `connections:write`. Copy the `xapp-…` token.
3. **Install App → Install to Workspace**. Copy the **Bot User OAuth Token** (`xoxb-…`).
4. Find your Slack member ID: your profile → ⋮ → **Copy member ID**.

### 2. Configure

```bash
cp .env.example .env
```

Fill in `SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`, `GROQ_API_KEY` (free at console.groq.com → API Keys) and `ULTRON_ADMIN_IDS` (your member ID; comma-separate several).

**Groq free-tier limits:** about 30 questions a minute and 1,000 a day, but only ~8,000 tokens a minute and 200,000 a day, which is roughly 2 answers a minute and 45 a day across everyone. When the limit is hit, Ultron asks people to try again in a minute. Check current limits at console.groq.com.

### 3. Run

```bash
ultron-bot
```

It uses Slack's Socket Mode, so it needs no public URL. Invite it to channels with `/invite @Ultron`.

## Feeding the knowledge base

DM Ultron files from Slack (PDF, Markdown, text, HTML, CSV, JSON…; up to 20 MB), or from a terminal on the machine running the bot:

```bash
ultron-kb add ~/infinity-docs      # a folder or files
ultron-kb list
ultron-kb ask "What's the leave policy?"   # test an answer without Slack (needs GROQ_API_KEY)
```

Both use the same file (`~/.ultron/knowledge.db`, or `ULTRON_KB`).

## Custom replies

`ultron/custom_replies.json` holds the team's own replies for some off-topic questions, like leave and food. Each topic says when to use it (`when`) and lists its `replies`; Ultron sends one at random, word for word. Changes apply to the next question, no restart needed. If a document answers the question, the document wins.

## Layout

| File | What it does |
|---|---|
| `ultron/bot.py` | The Slack bot: mentions, DMs, admin uploads and commands |
| `ultron/knowledge/answer.py` | AI (Groq or Claude) answers from retrieved passages; witty reply when off-topic |
| `ultron/knowledge/store.py` | Knowledge base: add / update / remove / list / hybrid search |
| `ultron/knowledge/embeddings.py` | Local meaning-based search model (model2vec) |
| `ultron/knowledge/chunker.py` | Splits documents into overlapping passages |
| `ultron/knowledge/loaders.py` | Reads files as plain text |
| `ultron/knowledge/cli.py` | `ultron-kb` command for testing and bulk loading |
| `slack-manifest.yml` | Slack app definition (scopes, events, Socket Mode) |

Run tests with `pytest`. They never contact Slack, Groq or Claude.

See [ROADMAP.md](ROADMAP.md) for what's left before going live.
