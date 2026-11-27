# ADR 0002: Free-tier hosted LLM for the prototype (temporary exception)

Status: accepted (supersedes the "local LLM only" part of ADR 0001)

## Context
Development happens on a Windows machine; the app is run on a MacBook Air (16 GB, no GPU).
Local models of that size are too weak for good codebase Q&A in a demo.

## Decision
- Answer generation may use a **free-tier** hosted API (Groq or Google Gemini).
  No paid APIs are used; the original no-paid-services rule stands.
- Talk to the provider through one small HTTP client (httpx, no vendor SDK) using the
  OpenAI-compatible endpoints both providers offer. Provider, base URL, model and key are
  configuration (CODESENSE_* environment variables), so Ollama or a bigger local model
  can be swapped in later without code changes.
- **Embeddings stay local** (small model via Ollama, e.g. nomic-embed-text): Groq has no
  embeddings API and small embedding models run fine on CPU.
- API keys exist only in a `.env` file (git-ignored) on the machine that runs the app.
  Never in code, tests, logs or commits.

## Consequences
- Retrieved source snippets are sent to a third party. Use only repositories that are
  fine to share; free tiers can have weaker privacy terms (check current provider terms).
- Free tiers are rate limited: the client needs retry with backoff, and prompts stay compact.
- Revisit and prefer local inference once a more powerful machine is available.
