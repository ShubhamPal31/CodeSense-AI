# ADR 0004: HTTP API, web page and their security limits

Status: accepted

## Context
The command line was complete and measured (ADRs 0001 to 0003). Using it from a browser, or from
other programs, needs an HTTP API. Anything that can reach an API that indexes folders and sends
code to a hosted model can read files and use the key, so the API needs limits.

## Decisions
- **A thin API over the existing functions.** `POST /index`, `GET /search`, `POST /ask`, and one
  `GET` per graph command. Each returns the same plain-text report the CLI prints next to
  structured fields, so the two cannot drift apart.
- **A folder allowlist** (`CODESENSE_API_ALLOWED_ROOTS`, a JSON list; empty by default, which
  refuses everything). Paths are resolved first, so a symlink out of an allowed folder is
  refused. The command line is not limited: the person running it is the owner.
- **A request size limit** (64 KB, from Content-Length) and input limits on every parameter.
- **An optional shared token** (`CODESENSE_API_TOKEN`), sent as a Bearer header and compared in
  constant time. It guards every data endpoint. The page, `/health` and `/docs` stay public.
  With no token the API is open, which is acceptable only on localhost.
- **A web page with no build step**: one HTML file, one script and one stylesheet served by the
  API. Chosen over React/TypeScript/Tailwind because there is no Node toolchain to install on two
  machines, no extra dependencies to license-check, and the API stays the only interface.
- **Untrusted text never becomes markup.** Code from the repository and answers from the model
  are written with `textContent` or built into elements (bold, code, bullets); a test fails if the
  script ever uses `innerHTML` or similar. The page also sends a Content-Security-Policy that
  allows only its own script and styles.
- **The API token is kept per browser tab** (`sessionStorage`), never across visits.

## Consequences and limits
- No TLS, accounts, per-user permissions or rate limiting. It protects a single trusted user, not
  an open network. Exposing it needs HTTPS in front and a long random token.
- Free-tier model limits and the retrieved-code privacy note in the README still apply.
- Moving to a richer front end later changes only the page; the API and its limits stay.
