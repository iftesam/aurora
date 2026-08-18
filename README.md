# Aurora — a self-hosted LLM platform that puts reasoning in code, not weights

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Dependencies](https://img.shields.io/badge/runtime%20dependencies-zero-brightgreen) ![License](https://img.shields.io/badge/license-MIT-lightgrey) ![Backend](https://img.shields.io/badge/backend-stdlib%20only-orange)

Aurora is a **multi-user, self-hosted LLM chat platform** originally built for internal use in a university research lab. It runs entirely against local models served by [Ollama](https://ollama.com) on a lab GPU VM — no data ever leaves the network — and it is written with **zero third-party runtime dependencies**: one ~2,500-line Python stdlib backend and one ~2,700-line single-file SPA.

The interesting part is not the chat UI. It is the answer to this question:

> **How do you make a 3B-parameter local model answer compositional, time-sensitive factual questions correctly?**

Aurora's answer: **don't ask the model to reason — ask it to fill templates, and do the reasoning in deterministic code.** Query decomposition, Wikidata knowledge-graph traversal, set-logic composition, self-consistency voting, and claim verification all execute in the orchestration harness. The model only writes prose. The facts are resolved by the system.

| | |
|---|---|
| ![Login](docs/screenshots/login.png) | ![Welcome](docs/screenshots/welcome.png) |

![Chat — multi-hop answer with knowledge-graph grounding, dark theme](docs/screenshots/chat.png)

*(Screenshots from a local demo instance with a demo account.)*

## Feature highlights

- **Multi-hop question answering over Wikidata** — "Who is the CEO of the company that makes the PlayStation?" is decomposed into `seed + [manufacturer, CEO]`, resolved hop-by-hop through exact knowledge-graph triples with beam traversal, typed reverse lookups, and a grounding invariant that *refuses to answer* rather than guess when no hop can be grounded.
- **Superlative resolution off live ranked lists** — "the most populous country" is read from the #1 row of the *current* Wikipedia ranked table, so a stale model can't answer from an outdated training snapshot.
- **Fact-checked web research** — a 5-provider search fallback chain (Brave → SearXNG → DuckDuckGo → Wikipedia → Ollama), an iterative research director that issues follow-up queries until claims are cross-source corroborated, supersession reconciliation ("X overtook Y" sources outrank stale ranking tables), and a strict claim verifier that audits every drafted answer against its own cited sources.
- **Per-user RAG knowledge base** — document upload (PDF/DOCX/text), chunking with overlap, `nomic-embed-text` embeddings, cosine-similarity retrieval.
- **Teaching Mode** — intent detection recognizes "teach me…" requests, generates a progressive multi-lesson curriculum, teaches step by step, and quizzes strictly on the material actually taught.
- **Long-term memory with real deletion** — a background profile is distilled from chats (durable personal facts only); deleting a chat wipes and re-derives the profile from surviving conversations only.
- **Teacher→student distillation** — when a stronger model rescues a failed question, a one-line reusable *approach* is distilled, embedded, and retrieved for similar future questions; the same store doubles as an SFT dataset.
- **Multi-user security** — salted PBKDF2-HMAC-SHA256 (200k iterations), HttpOnly session cookies, forced first-login password change, per-user data isolation, fail-closed account seeding.
- **Vision** — a hidden LLaVA pass describes uploaded images for whichever text model the user selected.

## Architecture at a glance

```mermaid
flowchart LR
    B[Browser SPA<br/>single-file index.html] -->|streaming NDJSON| S[server.py<br/>Python stdlib ThreadingHTTPServer]
    S -->|/api/chat proxy| O[Ollama<br/>local GPU models]
    S -->|optional -cloud models| OC[ollama.com]
    S --> W[Wikidata<br/>exact triples]
    S --> WP[Wikipedia<br/>ranked lists + API]
    S --> WS[Web search<br/>Brave / SearXNG / DDG]
    S --> D[(data/<br/>users · sessions · chats<br/>memory · kb · lessons)]
```

Every chat turn flows through a **fused planner**: a JSON-schema-constrained routing call decides search depth, calculator use, document retrieval, and multi-hop decomposition — and deterministic regex force-rules override the model wherever the pattern is unambiguous, because small models route badly and code doesn't.

**→ The [project wiki](../../wiki) documents every subsystem in depth**, with architecture diagrams, worked examples, and a full API reference:

- [Architecture](../../wiki/Architecture) · [Request Pipeline](../../wiki/Request-Pipeline) · [Knowledge-Graph Engine](../../wiki/Knowledge-Graph-Engine)
- [Fact-Checking & Web Search](../../wiki/Fact-Checking-and-Web-Search) · [RAG & Memory](../../wiki/RAG-and-Memory) · [Teaching Mode](../../wiki/Teaching-Mode)
- [Security & Multi-User Design](../../wiki/Security-and-Multi-User-Design) · [Deployment & Infrastructure](../../wiki/Deployment-and-Infrastructure)
- [API Reference](../../wiki/API-Reference) · [Examples & Walkthroughs](../../wiki/Examples-and-Walkthroughs)

## Quickstart

```bash
# prerequisites: Python 3.10+, an Ollama endpoint with at least one chat model
git clone https://github.com/iftesam/aurora.git
cd aurora
python server.py 8080
# open http://localhost:8080 — sign in as "demo" / "demo" and change the password
```

Configuration is environment-driven:

| Variable | Default | Purpose |
|---|---|---|
| `AURORA_OLLAMA` | `http://127.0.0.1:11434` | Ollama endpoint |
| `AURORA_DATA` | `./data` | data directory (users, sessions, chats, memory, kb) |
| `AURORA_USERS` | `demo` | comma-separated seed accounts (initial password = username, forced change on first login) |

Optional `config.json` (see `config.example.json`): Brave search API key, SearXNG URL, Ollama cloud key.

## Deployment

The original deployment target is a lab GPU VM (oVirt/KVM, NVIDIA Tesla K80 via PCIe passthrough) where git is not installed — so versions live in this repo and `deploy.py` pushes a checked-out version live over SSH/SFTP (Paramiko), restarts the app, and health-checks it. Rollback is `git checkout <tag> && python deploy.py`. Connection settings come from `AURORA_DEPLOY_*` environment variables — see [Deployment & Infrastructure](../../wiki/Deployment-and-Infrastructure).

Tagged releases are verified against a **frozen regression suite** of compound questions on the live `/api/multihop` endpoint before going out.

## Why zero dependencies?

The deployment target is a locked-down Windows VM with no package mirror access and a pinned legacy CUDA stack. Everything — HTTP server, auth, embeddings client, HTML/PDF/DOCX extraction, Wikidata client, AST-whitelist calculator — is implemented on the Python standard library so the entire platform deploys as **two files**. Constraints are a feature: they force the design to stay small enough to reason about.

## License

MIT © 2026 Iftesam Nabi

*This is the public snapshot of a platform built for internal lab use; the production deployment details (hosts, accounts, keys) live outside the repo.*
