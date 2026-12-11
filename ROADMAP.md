# Ultron — Roadmap: from start to live on Slack

Ultron is a **Slack bot** for the team at Infinity. You feed it one shared knowledge base; anyone in the workspace can ask it questions. It answers only from that knowledge base and gives a witty reply to anything else.

Tick boxes as you go (`[ ]` → `[x]`).

---

## Decisions ✅

- [x] Chat app: **Slack**
- [x] Users: **everyone in the Infinity workspace**
- [x] Knowledge: **one shared knowledge base, fed only by admins (you)**
- [x] Off-topic questions: **witty reply, no answer**
- [x] AI provider: **Groq free tier** for now (Claude can be switched on later with one setting)
- [ ] Monthly budget for hosting

---

## Phase 0 — Foundation ✅

- [x] Python project (`.venv` on Python 3.15)
- [x] Knowledge base: add / update / remove / list / search (SQLite file)
- [x] AI answers from documents with sources
- [x] `ultron-kb` command-line tool

## Phase 1 — Slack bot ✅ (built, not yet run against real Slack)

- [x] Answer when @mentioned in a channel (replies in a thread) or DM'd
- [x] Answers list their sources; off-topic questions get a witty line, no sources
- [x] ⏳ reaction while thinking
- [x] Admins DM files to add them; same name replaces; `docs` and `remove <name>` commands
- [x] Non-admins can't upload
- [x] Slack app manifest (`slack-manifest.yml`), `.env.example`
- [x] Groq as the default AI, with numbered sources; friendly reply when Groq's rate limit is hit
- [x] Infinity Sales & Ops SOP + FAQ loaded (78 passages)
- [x] Hybrid search: keyword + meaning (local model). 18/18 test questions and 16/16 reworded ones reach the right section
- [x] 43 tests passing (Slack, the AI and the search model faked)

## Phase 2 — First real run (on your laptop)

- [ ] Put the project under git; push to a **private** GitHub repo (`.env` is already ignored)
- [ ] Create a free Groq API key at console.groq.com → API Keys
- [ ] Read Groq's data-use terms before loading internal SOPs
- [ ] Create the Slack app from `slack-manifest.yml` (may need a Slack workspace admin to approve it)
- [ ] Fill in `.env` and run `ultron-bot`
- [ ] DM Ultron your first documents
- [ ] Try it: a question the docs answer, a follow-up, an off-topic question, `docs`, `remove`
- [ ] Write 20–30 real questions with known answers; check Ultron gets them right
- [ ] Tune the witty-reply tone and answer length in `ultron/knowledge/answer.py` if needed

## Phase 3 — Polish (optional before launch)

- [ ] Follow-up questions in a thread use the earlier messages as context
- [x] Better matching when questions use different words than the documents (hybrid search)
- [ ] Hinglish and heavy typos (a multilingual search model, or the AI rewriting the question first)
- [ ] Per-person daily question limit, so one person can't use up Groq's free daily quota
- [ ] Log questions, errors and tokens used; weekly summary of unanswered questions (shows what docs to add)
- [ ] Scanned PDFs (need OCR)

## Phase 4 — Go live 🚀

1. [ ] **Package it:** `Dockerfile` that runs `ultron-bot`
2. [ ] **Pick hosting** that keeps it running 24/7: Railway, Render (background worker), Fly.io, or a small VPS (~$5/month). Socket Mode means no public URL or domain needed
3. [ ] **Persistent disk/volume** for the knowledge base file; set `ULTRON_KB` to a path on it
4. [ ] **Set secrets** on the host: `SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`, `GROQ_API_KEY`, `ULTRON_ADMIN_IDS`
5. [ ] **Stop the laptop copy** (two running copies would both reply), then deploy
6. [ ] **Re-feed documents** by DMing them to Ultron (or copy your local `knowledge.db` to the volume)
7. [ ] **Monitoring:** the host restarts it if it crashes; alert if it's down
8. [ ] **Daily backup** of the knowledge base file; test restoring it
9. [ ] **Live check** from your phone: mention in a channel, DM, off-topic question
10. [ ] **Soft launch** in one channel with a few teammates; collect feedback
11. [ ] **Announce** to everyone at Infinity: what Ultron knows and how to ask

## Phase 5 — After launch

- [ ] Weekly: check costs, errors, and unanswered questions; add missing documents
- [ ] If Groq's free limits get too tight: Groq paid tier, or switch to Claude (`ULTRON_LLM=anthropic`)
- [ ] Slack App Home tab showing what Ultron knows
