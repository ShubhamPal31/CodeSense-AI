"use strict";

// Everything shown comes from the server (repository code, model answers). It is untrusted, so
// the page only ever writes it with textContent / createTextNode, never as HTML.

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

class ApiError extends Error {
  constructor(status, detail) {
    super(typeof detail === "string" ? detail : "request failed");
    this.status = status;
    this.detail = detail;
  }
}

async function api(path, { method = "GET", params, body } = {}) {
  const url = new URL(path, window.location.origin);
  for (const [key, value] of Object.entries(params || {})) {
    if (value !== "" && value !== null && value !== undefined) url.searchParams.set(key, value);
  }
  const options = { method, headers: {} };
  const token = $("token").value.trim();
  if (token) options.headers.authorization = "Bearer " + token;
  if (body !== undefined) {
    options.headers["content-type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    throw new ApiError(0, "Could not reach the server. Is it running?");
  }
  let data = null;
  try {
    data = await response.json();
  } catch (error) {
    data = null;
  }
  if (!response.ok) throw new ApiError(response.status, data ? data.detail : response.statusText);
  return data;
}

// Turn an error into readable lines: plain text, a "several matches" answer, or validation errors.
function describeError(error) {
  const lines = [];
  if (!(error instanceof ApiError)) return [String(error.message || error)];
  const detail = error.detail;
  if (typeof detail === "string") {
    lines.push(detail);
  } else if (Array.isArray(detail)) {
    for (const item of detail) lines.push(item && item.msg ? item.msg : JSON.stringify(item));
  } else if (detail && detail.message) {
    lines.push(detail.message);
    for (const candidate of detail.candidates || []) lines.push("  " + candidate);
  } else {
    lines.push("Request failed");
  }
  if (error.status) lines[0] = "(" + error.status + ") " + lines[0];
  return lines;
}

function showError(target, error) {
  clear(target);
  const box = el("div", "error");
  for (const line of describeError(error)) box.appendChild(el("div", "", line));
  target.appendChild(box);
}

function showBusy(target, message) {
  clear(target);
  target.appendChild(el("div", "muted", message));
}

async function run(button, target, busyMessage, work) {
  button.disabled = true;
  showBusy(target, busyMessage);
  try {
    await work();
  } catch (error) {
    showError(target, error);
  } finally {
    button.disabled = false;
  }
}

function rootValue() {
  const value = $("root").value.trim();
  if (!value) throw new ApiError(0, "Enter the folder of the repository first.");
  try {
    window.localStorage.setItem("codesense.root", value);
    // the token is a secret: keep it only for this browser tab, and forget it when the tab closes
    window.sessionStorage.setItem("codesense.token", $("token").value.trim());
  } catch (error) {
    // remembering the folder and token is a convenience only
  }
  return value;
}

// --- showing a model's answer ---------------------------------------------------------
// Answers come with light Markdown (**bold**, `code`, "- " bullets). This builds page elements
// for just those, from text, so nothing the model writes is ever interpreted as HTML.

function inline(parent, text) {
  for (const part of text.split(/(\*\*[^*]+\*\*|`[^`]+`)/)) {
    if (!part) continue;
    if (part.length > 4 && part.startsWith("**") && part.endsWith("**")) {
      parent.appendChild(el("strong", "", part.slice(2, -2)));
    } else if (part.length > 2 && part.startsWith("`") && part.endsWith("`")) {
      parent.appendChild(el("code", "", part.slice(1, -1)));
    } else {
      parent.appendChild(document.createTextNode(part));
    }
  }
}

function formatted(text) {
  const root = el("div", "answer-text");
  let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trimEnd();
    const bullet = /^\s*[-*]\s+(.*)$/.exec(line);
    if (bullet) {
      if (!list) {
        list = el("ul", "answer-list");
        root.appendChild(list);
      }
      const item = el("li");
      inline(item, bullet[1]);
      list.appendChild(item);
      continue;
    }
    list = null;
    if (!line.trim()) continue;
    const paragraph = el("p");
    inline(paragraph, line);
    root.appendChild(paragraph);
  }
  return root;
}

// --- index ----------------------------------------------------------------------------

async function doIndex() {
  const target = $("index-status");
  await run($("index-button"), target, "Indexing... this can take a while with embeddings.", async () => {
    const data = await api("/index", { method: "POST", body: { root: rootValue(), embed: $("embed").checked } });
    clear(target);
    target.appendChild(el("div", "ok", "Indexed (repository " + data.repository_id + ")"));
    for (const key of ["scan", "analysis", "index", "embeddings"]) {
      if (data[key]) target.appendChild(el("div", "muted small", key + ": " + data[key]));
    }
  });
}

// --- ask ------------------------------------------------------------------------------

async function doAsk() {
  const target = $("answer");
  await run($("ask-button"), target, "Thinking...", async () => {
    const question = $("question").value.trim();
    if (!question) throw new ApiError(0, "Type a question first.");
    const data = await api("/ask", { method: "POST", body: { root: rootValue(), question } });
    clear(target);
    target.appendChild(formatted(data.text));
    if (data.citations.length) {
      target.appendChild(el("h3", "", "Sources cited"));
      const list = el("ul", "citations");
      for (const c of data.citations) {
        list.appendChild(el("li", "", "[" + c.number + "] " + c.location + "  " + c.label + " (" + c.kind + ")"));
      }
      target.appendChild(list);
    }
    for (const warning of data.warnings) target.appendChild(el("div", "warning", "Warning: " + warning));
    if (data.model) target.appendChild(el("div", "muted small", "Model: " + data.model));
  });
}

// --- search ---------------------------------------------------------------------------

const SNIPPET_LINES = 12;

async function doSearch() {
  const target = $("search-results");
  await run($("search-button"), target, "Searching...", async () => {
    const q = $("query").value.trim();
    if (!q) throw new ApiError(0, "Type something to search for.");
    const data = await api("/search", { params: { root: rootValue(), q, limit: 10 } });
    clear(target);
    target.appendChild(el("div", "muted small", "Mode: " + data.mode + (data.mode === "lexical" ? " (no embeddings found)" : "")));
    if (!data.results.length) target.appendChild(el("div", "", "No matches."));
    for (const hit of data.results) {
      const card = el("article", "hit");
      card.appendChild(el("div", "hit-title", hit.path + ":" + hit.start_line + "-" + hit.end_line + "  " + hit.kind + "  " + hit.label));
      card.appendChild(el("div", "muted small", "found by: " + hit.found_by.join(" + ")));
      const lines = hit.text.split("\n");
      const shown = lines.slice(0, SNIPPET_LINES).join("\n") + (lines.length > SNIPPET_LINES ? "\n..." : "");
      card.appendChild(el("pre", "", shown));
      target.appendChild(card);
    }
  });
}

// --- code graph -----------------------------------------------------------------------

async function doGraph() {
  const target = $("graph-result");
  await run($("graph-button"), target, "Looking...", async () => {
    const name = $("name").value.trim();
    if (!name) throw new ApiError(0, "Enter a function, class or file name.");
    const kind = $("kind").value;
    const params = { root: rootValue(), name, depth: $("depth").value };
    if ($("no-tests").checked) params.include_tests = "false";  // the API ignores it where it has no meaning
    const data = await api("/" + kind, { params });
    clear(target);
    target.appendChild(el("pre", "report", data.report));
    if (data.tests_to_run && data.tests_to_run.length) {
      target.appendChild(el("div", "muted small", data.tests_to_run.length + " test file(s) to run"));
    }
  });
}

// --- start ----------------------------------------------------------------------------

function start() {
  try {
    const saved = window.localStorage.getItem("codesense.root");
    if (saved) $("root").value = saved;
    const token = window.sessionStorage.getItem("codesense.token");
    if (token) $("token").value = token;
  } catch (error) {
    // no saved folder; nothing to do
  }
  $("index-button").addEventListener("click", doIndex);
  $("ask-button").addEventListener("click", doAsk);
  $("search-button").addEventListener("click", doSearch);
  $("graph-button").addEventListener("click", doGraph);
  $("question").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) doAsk();
  });
  $("query").addEventListener("keydown", (event) => {
    if (event.key === "Enter") doSearch();
  });
  $("name").addEventListener("keydown", (event) => {
    if (event.key === "Enter") doGraph();
  });
}

start();
