/* chat.js — the Chat pane; the Settings pane's read-only frame (step 5B makes it editable).
   app.js owns the tab shell, the API key and the header builder; this file owns #p-chat and #p-settings.
   Every server/model/user string reaches the DOM through esc() or md(), both of which escape first.
   Colours are app.css's :root tokens (var(--...)); this file declares no palette and no hex values. */
(() => {
"use strict";
const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
const $ = (s, r = document) => r.querySelector(s);
const LS_CHATS = "strata.chats.v1", LS_CFG = "strata.chat.cfg.v1", LS_EXTRAS = "strata.chat.extras.v1";
const EFFORTS = ["auto", "none", "minimal", "low", "medium", "high", "xhigh", "max"];
/* null temperature/top_p and 0 max_tokens mean "not overridden": the server's model card decides.
   An explicit 0 for temperature or top_p is a real greedy value, not an override-to-default, so it is kept. */
const DEFAULTS = { effort: "auto", temperature: null, top_p: null, max_tokens: 0, system: "" };
const EXTRA_DEFAULTS = { webSearch: false, mcpTools: false, lastEffort: "medium", reasoning_budget_tokens: 0, top_k: null, min_p: null, repeat_penalty: null, seed: null, autoCollapseThink: true, jsonMode: "off", jsonSchema: "" };
const IMAGE = /^image\/(png|jpe?g|webp|gif)$/i;
const DOC_EXT_LIST = ["pdf", "docx", "pptx", "xlsx", "txt", "md", "markdown", "py", "js", "ts", "tsx", "jsx", "json", "yml", "yaml", "csv", "log", "ini", "toml", "sh", "bash", "c", "h", "cpp", "hpp", "rs", "go", "java", "rb", "php", "sql", "html", "htm", "css", "xml"];
const DOC_EXT = new RegExp(`\\.(${DOC_EXT_LIST.join("|")})$`, "i");
const FILE_ACCEPT = ["image/*", ...DOC_EXT_LIST.map(ext => "." + ext)].join(",");
const MAX_FILE = 12 * 1024 * 1024;
const headers = extra => ({ ...(typeof window.strataHeaders === "function" ? window.strataHeaders() : { "Content-Type": "application/json" }), ...extra });
function showAuth(on) {
  const form = $("#auth"), badge = $("#keyed");
  if (form) form.hidden = !on;
  if (badge) badge.hidden = !on;
}
async function apiJson(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: headers(opts.headers) });
  let body = {};
  try { body = await r.json(); }
  catch (_) { if (r.ok) throw new Error("Server returned an unreadable response"); }
  if (r.status === 401) { showAuth(true); const err = new Error("API key required: enter this server's key above."); err.status = 401; throw err; }
  if (!r.ok) { const err = new Error((body.error && body.error.message) || `HTTP ${r.status}`); err.status = r.status; throw err; }
  return body;
}
const loadLS = (key, fallback) => { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } };
const saveLS = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; } };
const state = { chats: [], activeId: null, cfg: null, extras: null, health: null, mcp: null, webTools: null, files: [], busy: false, ctrl: null, streamId: null, thinking: false };
const refs = {};
let uid = 0, pendingScroll = 0, armedDelete = 0, armedTimer = 0, armedClear = 0, armedClearTimer = 0, lastTab = null;
let answerInflight = false;   /* an answer-now call is on its way: the button keeps its label until it lands */

const blankChat = () => ({ id: "c" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6), title: "New chat", messages: [] });
const active = () => state.chats.find(c => c.id === state.activeId) || state.chats[0];
function loadChats() {
  const saved = loadLS(LS_CHATS, null);
  if (saved && Array.isArray(saved.chats) && saved.chats.length) {
    state.chats = saved.chats.filter(c => c && typeof c.id === "string").map(c => ({
      id: c.id, title: typeof c.title === "string" ? c.title : "New chat",
      messages: Array.isArray(c.messages) ? c.messages.filter(m => m && (m.role === "user" || m.role === "assistant")) : [],
    }));
    if (!state.chats.length) state.chats = [blankChat()];
    state.activeId = saved.active && state.chats.some(c => c.id === saved.active) ? saved.active : state.chats[0].id;
  } else { state.chats = [blankChat()]; state.activeId = state.chats[0].id; saveChats(); }
}
function stripAttachments(chats) {
  return chats.map(c => ({
    ...c,
    messages: c.messages.map(m => {
      const copy = { ...m };
      if (Array.isArray(m.attachments) && m.attachments.length) {
        copy.attachments = m.attachments.map(a => {
          if (!a || (!a.dataUrl && !(Array.isArray(a.images) && a.images.length))) return a;
          const copy = { ...a };
          delete copy.dataUrl;
          if (Array.isArray(copy.images) && copy.images.length) copy.images = [];
          copy.stripped = true;
          return copy;
        });
      }
      if (Array.isArray(m.tool_events)) {
        copy.tool_events = m.tool_events.map(event => ({
          ...event,
          text: typeof event.text === "string" ? event.text.slice(0, 4000) : event.text,
        }));
      }
      return copy;
    }),
  }));
}
function saveChats() {
  const payload = { active: state.activeId, chats: stripAttachments(state.chats) };
  if (saveLS(LS_CHATS, payload)) return true;
  banner("This conversation is too large for local storage; it is kept for this tab only.", "warn");
  return false;
}
function loadCfg() {
  const raw = loadLS(LS_CFG, {}) || {};
  /* "" and a missing value both mean "let the model card decide"; 0 survives as an explicit value. */
  const num = (v, d, lo, hi) => { if (v === null || v === undefined || v === "") return d; const n = Number(v); return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : d; };
  state.cfg = {
    effort: EFFORTS.includes(raw.effort) ? raw.effort : DEFAULTS.effort,
    temperature: num(raw.temperature, DEFAULTS.temperature, 0, 2),
    top_p: num(raw.top_p, DEFAULTS.top_p, 0, 1),
    max_tokens: num(raw.max_tokens, DEFAULTS.max_tokens, 0, 131072),
    system: typeof raw.system === "string" ? raw.system : "",
  };
}
function healthLine() {
  const h = state.health;
  if (!h) return "server health unavailable";
  const bits = [h.model || "no model", `${Math.round((h.max_context || 0) / 1024)}K ctx`, h.images ? "vision" : "no vision"];
  if (h.loaded === false) bits.push("not loaded");
  return bits.join(" · ");
}
function loadExtras() {
  const raw = loadLS(LS_EXTRAS, {}) || {};
  const num = (v, d, lo, hi) => {
    if (v === null || v === undefined || v === "") return d;
    const n = Number(v);
    return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : d;
  };
  state.extras = {
    ...EXTRA_DEFAULTS,
    webSearch: raw.webSearch === true,
    mcpTools: raw.mcpTools === true,
    lastEffort: EFFORTS.includes(raw.lastEffort) && raw.lastEffort !== "none" && raw.lastEffort !== "auto" ? raw.lastEffort : "medium",
    reasoning_budget_tokens: num(raw.reasoning_budget_tokens, 0, 0, 131072),
    top_k: num(raw.top_k, null, 0, 100000),
    min_p: num(raw.min_p, null, 0, 1),
    repeat_penalty: num(raw.repeat_penalty, null, 0, 2),
    seed: num(raw.seed, null, -2147483648, 2147483647),
    autoCollapseThink: raw.autoCollapseThink !== false,
    jsonMode: ["off", "json_object", "json_schema"].includes(raw.jsonMode) ? raw.jsonMode : "off",
    jsonSchema: typeof raw.jsonSchema === "string" ? raw.jsonSchema : "",
  };
}
function mcpLine() {
  const m = state.mcp;
  if (!m) return "MCP unavailable";
  const servers = Array.isArray(m.servers) ? m.servers : [];
  const failed = servers.filter(s => s.error).length;
  return `${servers.length} MCP server${servers.length === 1 ? "" : "s"} · ${m.tools || 0} tools${failed ? ` · ${failed} with errors` : ""}`;
}
const hintText = () => state.health ? `${healthLine()} · ${mcpLine()}` : "Connecting to the server…";
function renderHint() { if (refs.hint && !state.busy) refs.hint.textContent = hintText(); }
async function loadHealth() {
  try { state.health = await apiJson("health"); } catch { state.health = null; }
  if (!refs.thread) return;
  syncEffortNote();
  renderHint();
  if (!active().messages.length) renderThread();
}
async function loadMcp() {
  const [mcp, toolsResp] = await Promise.all([
    apiJson("mcp").catch(() => null),
    apiJson("api/tools").catch(() => null),
  ]);
  const wt = toolsResp && toolsResp.web_tools ? toolsResp.web_tools : toolsResp;
  state.mcp = mcp || (toolsResp && toolsResp.mcp) || null;
  state.webTools = wt && typeof wt.available === "boolean" ? wt : null;
  webToolsData = state.webTools;
  if (!refs.thread) return;
  syncQuickbar();
  renderHint();
  if (!active().messages.length) renderThread();
}

function mountChat() {
  const pane = $("#p-chat");
  if (!pane || pane.dataset.mounted) return;
  pane.dataset.mounted = "1";
  loadChats(); loadCfg(); loadExtras();
  pane.innerHTML = `
<div class="chat-bar"><select class="chat-sel" aria-label="Conversation">${state.chats.map(c => `<option value="${esc(c.id)}">${esc(c.title)}</option>`).join("")}</select>
<button type="button" class="chat-btn chat-mini" data-bar="new">+ New</button><button type="button" class="chat-btn chat-mini" data-bar="rename">Rename</button><button type="button" class="chat-btn chat-mini" data-bar="delete">Delete</button></div>
<dialog id="chat-rename-dlg" class="price" aria-labelledby="chat-rename-title">
<form method="dialog">
<div class="price-head"><h3 id="chat-rename-title">Rename conversation</h3><button type="button" class="chat-btn chat-mini" data-rename-close aria-label="Close">×</button></div>
<div class="price-grid"><div class="settings-field"><label for="chat-rename-input">Name</label><input id="chat-rename-input" type="text" maxlength="80" autocomplete="off" placeholder="Conversation name"></div></div>
<div class="price-foot"><button type="button" class="chat-btn price-ghost" data-rename-close>Cancel</button><button type="submit" class="chat-btn price-save" data-rename-save>Save</button></div>
</form>
</dialog>
<details class="chat-cfg"><summary>Sampling &amp; system <span class="chat-cfg-indicator" data-cfg-active hidden>Overrides active</span></summary><div class="chat-cfg-grid">
 <div class="settings-field"><label for="chat-effort">Reasoning effort</label><select id="chat-effort" data-cfg="effort">${EFFORTS.map(e => `<option value="${e}">${e}</option>`).join("")}</select></div>
 <p class="chat-effort-note chat-wide" data-effort-note hidden></p>
 <div class="settings-field"><label for="chat-temp">Temperature</label><input id="chat-temp" type="number" min="0" max="2" step="0.05" inputmode="decimal" data-cfg="temperature" placeholder="model default"></div>
 <div class="settings-field"><label for="chat-topp">Top p</label><input id="chat-topp" type="number" min="0" max="1" step="0.05" inputmode="decimal" data-cfg="top_p" placeholder="model default"></div>
 <div class="settings-field"><label for="chat-maxtok">Max tokens (0: context)</label><input id="chat-maxtok" type="number" min="0" max="131072" step="1" inputmode="numeric" data-cfg="max_tokens" placeholder="0: context"></div>
 <div class="settings-field"><label for="chat-budget">Thinking budget</label><input id="chat-budget" type="number" min="0" max="131072" step="1" inputmode="numeric" data-extra="reasoning_budget_tokens" placeholder="model default"></div>
 <div class="settings-field"><label for="chat-topk">Top k</label><input id="chat-topk" type="number" min="0" step="1" inputmode="numeric" data-extra="top_k" placeholder="model default"></div>
 <div class="settings-field"><label for="chat-minp">Min p</label><input id="chat-minp" type="number" min="0" max="1" step="0.01" inputmode="decimal" data-extra="min_p" placeholder="model default"></div>
 <div class="settings-field"><label for="chat-repeat">Repeat penalty</label><input id="chat-repeat" type="number" min="0" max="2" step="0.01" inputmode="decimal" data-extra="repeat_penalty" placeholder="model default"></div>
 <div class="settings-field"><label for="chat-seed">Seed</label><input id="chat-seed" type="number" step="1" inputmode="numeric" data-extra="seed" placeholder="random"></div>
 <div class="settings-field"><label for="chat-json-mode">Structured output</label><select id="chat-json-mode" data-extra="jsonMode"><option value="off">Off</option><option value="json_object">JSON object</option><option value="json_schema">JSON schema</option></select></div>
 <div class="settings-field chat-wide" data-json-schema-wrap hidden><label for="chat-json-schema">JSON schema</label><textarea id="chat-json-schema" rows="4" data-extra="jsonSchema" placeholder='{"type":"object","properties":{}}'></textarea></div>
 <label class="chat-check chat-wide"><input type="checkbox" data-extra="autoCollapseThink"> Auto-collapse thinking</label>
 <div class="settings-field chat-wide"><label for="chat-system">System prompt</label><textarea id="chat-system" rows="2" data-cfg="system" placeholder="Optional instructions sent first in every request"></textarea></div>
 <div class="chat-actions chat-wide"><button type="button" class="chat-btn chat-mini" data-cfg-reset>Reset defaults</button><span class="chat-hint" data-cfg-note></span></div></div></details>
<div class="chat-scroll" role="log" aria-live="off" aria-label="Conversation" tabindex="0"></div>
<form class="chat-compose"><div class="chat-banner" hidden></div><div class="chat-files" hidden></div>
<div class="chat-quickbar" aria-label="Chat controls">
 <button type="button" class="chat-pill" data-quick="thinking" aria-pressed="false">Thinking: On (auto)</button>
 <button type="button" class="chat-pill" data-quick="web-search" aria-pressed="false">Web Search</button>
 <button type="button" class="chat-pill" data-quick="mcp" aria-pressed="false">MCP Tools (0)</button>
 <button type="button" class="chat-pill" data-quick="settings" aria-pressed="false">Settings<span class="chat-quick-dot" data-active="false"></span></button>
</div>
<textarea rows="2" aria-label="Message" placeholder="Ask anything. Enter sends, Shift+Enter adds a line."></textarea>
<div class="chat-actions"><button type="button" class="chat-btn chat-mini" data-attach>+ Attach</button>
<input type="file" hidden multiple accept="${esc(FILE_ACCEPT)}">
<button type="submit" class="chat-btn" data-primary>Send</button><button type="button" class="chat-btn" data-send="stop" hidden>Stop</button>
<button type="button" class="chat-btn" data-send="answer-now" hidden>Answer now</button>
<button type="button" class="chat-btn chat-mini" data-send="clear" id="chat-clear">Clear</button><span class="chat-hint" data-hint role="status" aria-live="polite"></span></div></form>`;
  refs.thread = $(".chat-scroll", pane); refs.sessions = $(".chat-sel", pane); refs.hint = $("[data-hint]", pane);
  refs.form = $(".chat-compose", pane); refs.input = $("textarea", refs.form); refs.send = $('[type="submit"]', refs.form);
  refs.stop = $('[data-send="stop"]', refs.form); refs.answerNow = $('[data-send="answer-now"]', refs.form);
  refs.banner = $(".chat-banner", pane); refs.files = $(".chat-files", refs.form);
  refs.fileInput = $('input[type="file"]', pane); refs.bar = Array.from(pane.querySelectorAll("[data-bar]"));
  refs.quickbar = $(".chat-quickbar", pane); refs.cfg = $(".chat-cfg", pane);
  refs.clear = $("#chat-clear", pane); refs.rename = $("#chat-rename-dlg", pane);
  refs.renameInput = $("#chat-rename-input", refs.rename);
  refs.sessions.addEventListener("change", () => { state.activeId = refs.sessions.value; answerNowHide(); renderThread(); updateSendState(); });
  $(".chat-bar", pane).addEventListener("click", e => { const b = e.target.closest("[data-bar]"); if (b) barAction(b.dataset.bar, b); });
  refs.rename.addEventListener("click", e => {
    if (e.target === refs.rename || (e.target.closest && e.target.closest("[data-rename-close]"))) refs.rename.close();
  });
  $("form", refs.rename).addEventListener("submit", e => { e.preventDefault(); commitRename(); });
  refs.cfg.addEventListener("input", cfgChanged);
  refs.cfg.addEventListener("input", extraChanged);
  refs.cfg.addEventListener("change", extraChanged);
  refs.cfg.addEventListener("input", syncQuickbar);
  refs.cfg.addEventListener("toggle", syncQuickbar);
  $("#chat-effort", pane).addEventListener("change", () => {
    const e = state.cfg && state.cfg.effort;
    if (state.extras && e && e !== "auto" && e !== "none") { state.extras.lastEffort = e; saveLS(LS_EXTRAS, state.extras); }
    syncQuickbar();
  });
  refs.quickbar.addEventListener("click", quickbarClick);
  $("[data-cfg-reset]", pane).addEventListener("click", () => {
    state.cfg = { ...DEFAULTS }; state.extras = { ...EXTRA_DEFAULTS };
    saveLS(LS_CFG, state.cfg); saveLS(LS_EXTRAS, state.extras);
    syncCfg(); syncExtras(); syncQuickbar(); note("Defaults restored");
  });
  refs.form.addEventListener("submit", e => { e.preventDefault(); send(); });
  refs.input.addEventListener("keydown", e => {
    if (e.key !== "Enter" || e.shiftKey || e.isComposing) return;
    e.preventDefault();
    if (state.busy) { if (refs.hint) refs.hint.textContent = "Wait for the answer or press Stop."; return; }
    send();
  });
  refs.input.addEventListener("input", updateSendState);
  refs.stop.addEventListener("click", () => { if (state.ctrl) state.ctrl.abort(); });
  refs.answerNow.addEventListener("click", answerNowClick);
  $("[data-attach]", pane).addEventListener("click", () => refs.fileInput.click());
  refs.fileInput.addEventListener("change", () => { addFiles(refs.fileInput.files); refs.fileInput.value = ""; });
  refs.clear.addEventListener("click", clearClick);
  refs.files.addEventListener("click", filesClick); refs.thread.addEventListener("click", turnClick);
  refs.banner.addEventListener("click", e => { if (e.target.closest("[data-banner-close]")) refs.banner.hidden = true; });
  pane.addEventListener("dragover", e => { e.preventDefault(); pane.classList.add("chat-drop"); });
  pane.addEventListener("dragleave", e => { if (!pane.contains(e.relatedTarget)) pane.classList.remove("chat-drop"); });
  pane.addEventListener("drop", e => { e.preventDefault(); pane.classList.remove("chat-drop"); if (e.dataTransfer && e.dataTransfer.files.length) addFiles(e.dataTransfer.files); });
  syncCfg(); syncExtras(); syncQuickbar(); renderFiles(); renderThread(); renderHint(); updateSendState();
}

function openRename() {
  const c = active();
  if (!c || !refs.rename) return;
  refs.renameInput.value = c.title;
  if (!refs.rename.open) refs.rename.showModal();
  refs.renameInput.focus();
  refs.renameInput.select();
}
function commitRename() {
  const c = active();
  if (!c) return;
  const name = String((refs.renameInput && refs.renameInput.value) || "").trim().slice(0, 80);
  if (refs.rename && refs.rename.open) refs.rename.close();
  if (!name) return;
  c.title = name;
  saveChats(); renderSessions();
  if (refs.sessions) refs.sessions.value = c.id;
}
function updateSendState() {
  if (!refs.send) return;
  const hasText = refs.input ? refs.input.value.trim() !== "" : false;
  const hasFiles = state.files.length > 0;
  refs.send.disabled = !state.busy && !hasText && !hasFiles;
}
function clearClick() {
  if (!refs.clear) return;
  if (!armedClear) {
    armedClear = 1; refs.clear.textContent = "Sure? Click Clear again";
    clearTimeout(armedClearTimer);
    armedClearTimer = setTimeout(() => { armedClear = 0; if (refs.clear) refs.clear.textContent = "Clear"; }, 4000);
    return;
  }
  clearTimeout(armedClearTimer); armedClear = 0; refs.clear.textContent = "Clear";
  clearChat();
}

function barAction(act, btn) {
  if (state.busy) return;
  if (act === "new") {
    const c = blankChat(); state.chats.push(c); state.activeId = c.id;
    saveChats(); renderSessions(); renderThread(); refs.input.focus();
  } else if (act === "rename") {
    openRename();
  } else if (act === "delete") {
    if (!armedDelete) {
      armedDelete = 1; btn.textContent = "Delete?";
      clearTimeout(armedTimer); armedTimer = setTimeout(() => { armedDelete = 0; btn.textContent = "Delete"; }, 4000);
      return;
    }
    clearTimeout(armedTimer); armedDelete = 0; btn.textContent = "Delete";
    state.chats = state.chats.filter(c => c.id !== state.activeId);
    if (!state.chats.length) state.chats = [blankChat()];
    state.activeId = state.chats[0].id; saveChats(); renderSessions(); renderThread();
  }
}
function renderSessions() {
  if (!refs.sessions) return;
  refs.sessions.innerHTML = state.chats.map(c => `<option value="${esc(c.id)}"${c.id === state.activeId ? " selected" : ""}>${esc(c.title)}</option>`).join("");
}
function clearChat() { const c = active(); if (!c.messages.length) return; c.messages = []; saveChats(); renderThread(); renderSessions(); }
function cfgChanged(e) {
  const key = e.target.dataset.cfg;
  if (!key) return;
  if (key === "effort") state.cfg.effort = EFFORTS.includes(e.target.value) ? e.target.value : DEFAULTS.effort;
  else if (key === "system") state.cfg.system = e.target.value;
  else if (key === "temperature" || key === "top_p") {
    /* An empty field means "use the model card"; "0" stays greedy 0. */
    const raw = e.target.value;
    const n = e.target.valueAsNumber;
    state.cfg[key] = raw === "" || raw === null || !Number.isFinite(n) ? null : n;
  } else {
    const raw = e.target.value;
    const n = e.target.valueAsNumber;
    state.cfg[key] = raw === "" || raw === null || !Number.isFinite(n) ? DEFAULTS[key] : n;
  }
  saveLS(LS_CFG, state.cfg);
}
function syncCfg() {
  const pane = $("#p-chat"); if (!pane) return;
  for (const el of pane.querySelectorAll("[data-cfg]")) {
    const key = el.dataset.cfg, v = state.cfg[key];
    el.value = key === "effort" || key === "system" ? String(v ?? "") : (v === null || v === undefined ? "" : String(v));
  }
  syncEffortNote();
  syncQuickbar();
  note("");
}
function extraChanged(e) {
  const el = e.target, key = el && el.dataset && el.dataset.extra;
  if (!key || !state.extras) return;
  if (key === "autoCollapseThink") state.extras[key] = !!el.checked;
  else if (key === "jsonMode" || key === "jsonSchema") state.extras[key] = el.value;
  else {
    const raw = el.value, n = el.valueAsNumber;
    state.extras[key] = raw === "" || !Number.isFinite(n) ? (key === "reasoning_budget_tokens" ? 0 : null) : n;
  }
  saveLS(LS_EXTRAS, state.extras);
  const schema = $("[data-json-schema-wrap]", $("#p-chat"));
  if (schema) schema.hidden = state.extras.jsonMode !== "json_schema";
  syncQuickbar();
}
function syncExtras() {
  const pane = $("#p-chat");
  if (!pane || !state.extras) return;
  for (const el of pane.querySelectorAll("[data-extra]")) {
    const key = el.dataset.extra, value = state.extras[key];
    if (key === "autoCollapseThink") el.checked = value !== false;
    else el.value = value == null ? "" : String(value);
  }
  const schema = $("[data-json-schema-wrap]", pane);
  if (schema) schema.hidden = state.extras.jsonMode !== "json_schema";
  syncEffortNote();
  syncQuickbar();
}
function syncEffortNote() {
  const noteEl = $("[data-effort-note]", $("#p-chat"));
  if (!noteEl) return;
  const gemma = /gemma/i.test(String(state.health && state.health.model || ""));
  noteEl.hidden = !gemma;
  if (gemma) noteEl.textContent = "Gemma 4: low, medium, and high all enable thinking; none disables it. Thinking budget caps reasoning length.";
}
function hasActiveOverrides() {
  const c = state.cfg || DEFAULTS, x = state.extras || EXTRA_DEFAULTS;
  return c.effort !== "auto" || c.temperature != null || c.top_p != null || c.max_tokens > 0 || !!String(c.system || "").trim() ||
    x.reasoning_budget_tokens > 0 || x.top_k != null || x.min_p != null || x.repeat_penalty != null || x.seed != null || x.jsonMode !== "off";
}
function syncQuickbar() {
  const bar = refs.quickbar;
  if (!bar || !state.cfg || !state.extras) return;
  const set = (name, label, pressed, disabled) => {
    const btn = $(`[data-quick="${name}"]`, bar);
    if (!btn) return;
    if (label) btn.textContent = label;
    btn.setAttribute("aria-pressed", String(!!pressed));
    btn.disabled = !!disabled;
  };
  const effort = state.cfg.effort;
  set("thinking", effort === "none" ? "Thinking: Off" : `Thinking: On (${effort})`, effort !== "none");
  const webUnavailable = !!(state.webTools && state.webTools.available === false);
  set("web-search", state.extras.webSearch ? "Web Search: On" : "Web Search", state.extras.webSearch, webUnavailable);
  const mcpTools = Number(state.mcp && state.mcp.tools) || 0;
  set("mcp", `MCP Tools (${mcpTools})${state.extras.mcpTools ? ": On" : ""}`, state.extras.mcpTools, !mcpTools);
  const settings = $("[data-quick='settings']", bar);
  if (settings) {
    settings.setAttribute("aria-pressed", String(!!(refs.cfg && refs.cfg.open)));
    const dot = $(".chat-quick-dot", settings);
    if (dot) dot.dataset.active = String(hasActiveOverrides());
  }
  const indicator = $("[data-cfg-active]", refs.cfg || document);
  if (indicator) indicator.hidden = !hasActiveOverrides();
}
function toggleThinkingState() {
  if (state.cfg.effort !== "none") {
    if (state.cfg.effort !== "auto") state.extras.lastEffort = state.cfg.effort;
    state.cfg.effort = "none";
  } else {
    state.cfg.effort = state.extras.lastEffort || "medium";
  }
  saveLS(LS_CFG, state.cfg);
  saveLS(LS_EXTRAS, state.extras);
  return state.cfg.effort;
}
function quickbarClick(e) {
  const btn = e.target.closest("[data-quick]");
  if (!btn || btn.disabled) return;
  if (btn.dataset.quick === "thinking") {
    toggleThinkingState(); syncCfg(); syncQuickbar();
  } else if (btn.dataset.quick === "web-search") {
    state.extras.webSearch = !state.extras.webSearch; saveLS(LS_EXTRAS, state.extras); syncQuickbar();
  } else if (btn.dataset.quick === "mcp") {
    state.extras.mcpTools = !state.extras.mcpTools; saveLS(LS_EXTRAS, state.extras); syncQuickbar();
  } else if (btn.dataset.quick === "settings") {
    if (refs.cfg) refs.cfg.open = !refs.cfg.open;
    syncQuickbar();
  }
}
function extraBody() {
  const x = state.extras || EXTRA_DEFAULTS, body = {};
  if (x.webSearch) body.strata_web_search = true;
  if (x.mcpTools && Number(state.mcp && state.mcp.tools) > 0) body.strata_mcp = true;
  if (x.reasoning_budget_tokens > 0) body.reasoning_budget_tokens = x.reasoning_budget_tokens;
  for (const key of ["top_k", "min_p", "repeat_penalty", "seed"]) if (x[key] != null) body[key] = x[key];
  if (x.jsonMode === "json_object") body.response_format = { type: "json_object" };
  else if (x.jsonMode === "json_schema") {
    body.response_format = { type: "json_schema", json_schema: { name: "response", schema: JSON.parse(x.jsonSchema) } };
  }
  return body;
}
function note(text) { const n = $("[data-cfg-note]", $("#p-chat")); if (n) n.textContent = text; }
function banner(message, kind = "error") {
  if (!refs.banner) return;
  refs.banner.hidden = false; refs.banner.dataset.state = kind;
  refs.banner.innerHTML = `<span>${esc(message)}</span><button type="button" class="chat-btn chat-mini" data-banner-close aria-label="Dismiss">×</button>`;
}

const readFile = (file, asBuffer) => new Promise((resolve, reject) => {
  const r = new FileReader();
  r.onload = () => resolve(asBuffer ? r.result : String(r.result || ""));
  r.onerror = () => reject(r.error || new Error(`could not read ${file.name}`));
  if (asBuffer) r.readAsArrayBuffer(file); else r.readAsDataURL(file);
});
async function addFiles(list) {
  for (const f of Array.from(list || [])) {
    if (f.size > MAX_FILE) { banner(`${f.name}: larger than 12 MB, not attached.`, "warn"); continue; }
    if (IMAGE.test(f.type) || /\.(png|jpe?g|webp|gif)$/i.test(f.name)) {
      if (state.health && state.health.images === false) banner(`${f.name} is attached, but this server has no vision model (health.images is false); the request may fail.`, "warn");
      try {
        const dataUrl = await readFile(f, false);
        state.files.push({ kind: "image", filename: f.name, mime: f.type || "image/png", dataUrl }); renderFiles();
      } catch (e) { banner(`${f.name}: ${e.message}`, "error"); }
      continue;
    }
    if (!DOC_EXT.test(f.name)) { banner(`${f.name}: unsupported. Attach an image or a document (PDF, DOCX, PPTX, XLSX, text, code, CSV, JSON, YAML, log).`, "warn"); continue; }
    try {
      const dataUrl = await readFile(f, false);
      const doc = await apiJson("api/documents/parse", { method: "POST", body: JSON.stringify({ filename: f.name, mime: f.type || "", data_base64: dataUrl.slice(dataUrl.indexOf(",") + 1) }) });
      state.files.push({ kind: "document", filename: doc.filename || f.name, mime: doc.mime || f.type || "", text: doc.text || "", pages: doc.pages || "", images: Array.isArray(doc.images) ? doc.images : [] });
      renderFiles();
    } catch (e) {
      banner(e && e.status === 404 ? `${f.name}: document parsing is not available on this server yet (api/documents/parse returned 404).` : `${f.name}: ${e.message}`, "error");
    }
  }
}
function chipHTML(a, index) {
  const kind = a.kind === "image" ? "image" : a.pages ? `pages ${a.pages}` : "document";
  return `<span class="chat-chip"><span class="chat-chip-k">${esc(kind)}</span>${esc(a.filename)}${index == null ? "" : `<button type="button" class="chat-chip-x" data-file="${index}" aria-label="Remove ${esc(a.filename)}">×</button>`}</span>`;
}
function renderFiles() {
  if (!refs.files) return;
  refs.files.hidden = !state.files.length;
  refs.files.innerHTML = state.files.map((a, i) => chipHTML(a, i)).join("");
  updateSendState();
}
function filesClick(e) { const b = e.target.closest("[data-file]"); if (!b) return; state.files.splice(Number(b.dataset.file), 1); renderFiles(); }

function emptyHTML() {
  const h = state.health;
  return `<div class="chat-empty"><b>${esc(h && h.model ? h.model : "No model reported")}</b>
<p>${esc(healthLine())}</p><p>${esc(mcpLine())}</p><p class="dim">Ask about the run, paste a prompt, or attach a file. Enter sends, Shift+Enter adds a line.</p></div>`;
}
function renderThread() {
  if (!refs.thread) return;
  const list = active().messages;
  let lastAsst = -1;
  for (let i = list.length - 1; i >= 0; i--) if (list[i].role === "assistant") { lastAsst = i; break; }
  refs.thread.innerHTML = list.length ? list.map((m, i) => turnHTML(m, i, i === lastAsst)).join("") : emptyHTML();
  scroll(true);
}
function turnHTML(m, i, lastAsst) {
  const user = m.role === "user";
  const files = user && Array.isArray(m.attachments) && m.attachments.length ? `<div class="chat-files">${m.attachments.map(a => chipHTML(a, null)).join("")}</div>` : "";
  const thinkLabel = m.thinkMs != null ? `Thought for ${(m.thinkMs / 1000).toFixed(1)}s` : "Thinking";
  const thinkOpen = !state.extras?.autoCollapseThink || m.thinkTouched ? " open" : "";
  const think = !user && m.reasoning ? `<details class="chat-meta chat-fold"${thinkOpen}><summary>${thinkLabel}</summary><div class="chat-fold-body">${esc(m.reasoning)}</div></details>` : "";
  const toolCalls = !user && Array.isArray(m.tool_calls) && m.tool_calls.length ? toolsHTML(m.tool_calls) : "";
  const toolEvents = !user && Array.isArray(m.tool_events) && m.tool_events.length ? toolEventsHTML(m.tool_events) : "";
  const tools = toolCalls || toolEvents ? `<div class="chat-tools">${toolEvents}${toolCalls}</div>` : "";
  const stats = !user && m.stats ? `<div class="chat-meta chat-stats">${esc(m.stats)}</div>` : "";
  const body = user ? esc(m.content) : (md(m.content) || `<p class="dim">No content.</p>`);
  const actions = [
    `<button type="button" class="chat-btn chat-mini" data-turn="copy" data-i="${i}">Copy</button>`,
    user ? `<button type="button" class="chat-btn chat-mini" data-turn="edit" data-i="${i}">Edit</button>` : "",
    !user && lastAsst >= 0 ? `<button type="button" class="chat-btn chat-mini" data-turn="regen" data-i="${i}">Regenerate</button>` : "",
  ].join("");
  return `<article class="chat-turn" data-index="${i}" data-role="${user ? "user" : "assistant"}" data-state="${esc(m.state || "done")}">
<div class="chat-role">${user ? "You" : "Assistant"}</div>${files}${think}${tools}
<div class="chat-body${user ? "" : " chat-md"}">${body}</div>${stats}
<div class="chat-actions chat-turn-actions">${actions}</div></article>`;
}
function statsOf(m) {
  const u = m.usage || {}, t = m.timings || {}, parts = [];
  const out = u.completion_tokens ?? t.predicted_n;
  if (out) parts.push(`${out} tokens`);
  if (t.predicted_per_second) parts.push(`${t.predicted_per_second} tok/s`);
  if (u.prompt_tokens) parts.push(`${u.prompt_tokens} prompt`);
  const cached = u.prompt_tokens_details && u.prompt_tokens_details.cached_tokens;
  if (cached) parts.push(`${cached} cached`);
  return parts.join(" · ");
}
function prettyJson(raw) {
  if (typeof raw !== "string") { try { return JSON.stringify(raw, null, 2); } catch { return String(raw); } }
  try { return JSON.stringify(JSON.parse(raw), null, 2); } catch { return raw; }
}
function toolHTML(t) {
  const name = t.name || (t.function && t.function.name) || "tool";
  const raw = t.arguments != null ? t.arguments : ((t.function && t.function.arguments) ?? "");
  return `<div class="chat-tool"><b>${esc(name)}</b><pre>${esc(prettyJson(raw))}</pre></div>`;
}
function toolsHTML(calls) {
  return `<details class="chat-meta chat-fold" open><summary>Tool calls (${calls.length})</summary>${calls.map(toolHTML).join("")}</details>`;
}
function toolEventSummary(t) {
  const args = t.arguments && typeof t.arguments === "object" ? t.arguments : (() => {
    try { return JSON.parse(t.arguments || "{}"); } catch { return {}; }
  })();
  return String(args.query || args.url || args.q || "").slice(0, 180);
}
function toolEventStatus(t) {
  if (t.state === "writing") return "Writing…";
  if (t.state === "running") return "Running…";
  if (t.state === "skipped") return "Skipped";
  if (t.state === "error" || t.ok === false) return "Error";
  return t.ms == null ? "OK" : `OK · ${Math.max(0, Number(t.ms) || 0)}ms`;
}
function safeTextLinks(text) {
  return esc(text).replace(/https?:\/\/[^\s<>"']+/gi, raw => {
    const url = raw.replace(/[.,;:!?)\]}]+$/g, "");
    const tail = raw.slice(url.length);
    if (!/^https?:\/\//i.test(url)) return raw;
    return `<a href="${url}" target="_blank" rel="noopener noreferrer">${url}</a>${tail}`;
  });
}
function toolEventHTML(t) {
  const name = String(t.tool || "tool");
  const web = t.server === "web" || /^(web_search|web_fetch)$/i.test(name);
  const args = t.arguments == null ? "" : prettyJson(t.arguments);
  const text = typeof t.text === "string" ? t.text.slice(0, 4000) : "";
  const summary = toolEventSummary(t);
  return `<details class="chat-tool-card" data-tool-id="${esc(t.id || name)}" data-state="${esc(t.state || "writing")}"><summary class="chat-tool-head"><span class="chat-tool-badge">${web ? "WEB" : "MCP"}</span><b>${esc(name)}</b>${summary ? `<span class="chat-tool-summary">${esc(summary)}</span>` : ""}<span class="chat-tool-status">${esc(toolEventStatus(t))}</span></summary><div class="chat-tool-details">${args ? `<b>Arguments</b><pre>${esc(args)}</pre>` : ""}${text ? `<b>Result</b><pre>${safeTextLinks(text)}</pre>` : ""}${t.chars != null ? `<span class="chat-tool-sources">${esc(String(t.chars))} chars${t.truncated ? " · truncated" : ""}</span>` : ""}</div></details>`;
}
function toolEventsHTML(events) {
  return events.map(toolEventHTML).join("");
}
function codeHTML(body, lang) {
  const id = "chat-code-" + (++uid);
  return `<div class="chat-code"><div class="chat-code-head"><span>${esc(lang || "code")}</span><button type="button" class="chat-btn chat-mini" data-copy="${id}">Copy</button></div><pre id="${id}"><code>${esc(body)}</code></pre></div>`;
}
function md(text, streaming = false) {
  const lines = String(text ?? "").replace(/\r\n?/g, "\n").split("\n"), out = [];
  const inline = value => {
    const codes = [], anchors = [];
    let t = esc(value).replace(/`([^`\n]+)`/g, (_, code) => {
      codes.push(`<code>${code}</code>`);
      return `\u0001${codes.length - 1}\u0001`;
    });
    t = t.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/gi, (_, label, href) => {
      const link = `<a href="${href}" target="_blank" rel="noopener noreferrer">${label}</a>`;
      anchors.push(link);
      return `\u0002${anchors.length - 1}\u0002`;
    });
    t = t.replace(/\*\*([^*]+)\*\*|__([^_]+)__/g, (_, a, b) => `<strong>${a || b}</strong>`)
      .replace(/~~([^~]+)~~/g, "<del>$1</del>")
      .replace(/(^|[\s(])\*([^*\s][^*\n]*)\*/g, "$1<em>$2</em>")
      .replace(/(^|[\s(])_([^_\s][^_\n]*)_/g, "$1<em>$2</em>");
    t = t.replace(/https?:\/\/[^\s<>"']+/gi, raw => {
      const url = raw.replace(/[.,;:!?)\]}]+$/g, ""), tail = raw.slice(url.length);
      if (!url) return raw;
      anchors.push(`<a href="${url}" target="_blank" rel="noopener noreferrer">${url}</a>`);
      return `\u0002${anchors.length - 1}\u0002${tail}`;
    }).replace(/\n/g, "<br>");
    return t.replace(/\u0001(\d+)\u0001/g, (_, i) => codes[Number(i)])
      .replace(/\u0002(\d+)\u0002/g, (_, i) => anchors[Number(i)]);
  };
  const isList = line => /^\s*(?:[-*+]\s+|\d+[.)]\s+)/.test(line);
  const renderList = start => {
    const roots = [], stack = [];
    let i = start;
    while (i < lines.length) {
      const match = /^(\s*)([-*+]|\d+[.)])\s+(.+)$/.exec(lines[i]);
      if (!match) break;
      const indent = match[1].replace(/\t/g, "  ").length, type = /^\d/.test(match[2]) ? "ol" : "ul";
      const node = { type, text: match[3], children: [] };
      while (stack.length && stack[stack.length - 1].indent >= indent) stack.pop();
      if (!stack.length) roots.push(node);
      else stack[stack.length - 1].node.children.push(node);
      stack.push({ indent, node });
      i++;
    }
    const renderNodes = nodes => {
      const groups = [];
      for (const node of nodes) {
        let group = groups[groups.length - 1];
        if (!group || group.type !== node.type) groups.push(group = { type: node.type, nodes: [] });
        group.nodes.push(node);
      }
      return groups.map(group => `<${group.type}>${group.nodes.map(node => `<li>${inline(node.text)}${node.children.length ? renderNodes(node.children) : ""}</li>`).join("")}</${group.type}>`).join("");
    };
    return { html: renderNodes(roots), next: i };
  };
  const tableCells = line => line.trim().replace(/^\||\|$/g, "").split("|").map(cell => cell.trim());
  const isTableSep = line => /^\s*\|?[\s:|-]+\|[\s:|-]*\|?\s*$/.test(line) && tableCells(line).every(cell => /^:?-{3,}:?$/.test(cell));
  const blocks = [];
  for (let i = 0; i < lines.length;) {
    const line = lines[i];
    const fence = /^\s*```([\w+#.-]*)\s*$/.exec(line);
    if (fence) {
      const body = []; i++;
      while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) body.push(lines[i++]);
      if (i < lines.length) i++;
      blocks.push(codeHTML(body.join("\n"), fence[1].slice(0, 24)));
      continue;
    }
    const heading = /^(#{1,6})\s+(.+)$/.exec(line);
    if (heading) { const n = Math.min(4, heading[1].length); blocks.push(`<h${n}>${inline(heading[2])}</h${n}>`); i++; continue; }
    if (/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(line)) { blocks.push("<hr>"); i++; continue; }
    if (i + 1 < lines.length && line.includes("|") && isTableSep(lines[i + 1])) {
      const heads = tableCells(line), aligns = tableCells(lines[i + 1]).map(cell => cell.startsWith(":") && cell.endsWith(":") ? "center" : cell.endsWith(":") ? "right" : "left");
      const rows = [];
      i += 2;
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) { rows.push(tableCells(lines[i])); i++; }
      const cell = (value, n, tag) => `<${tag} class="chat-align-${aligns[n] || "left"}">${inline(value || "")}</${tag}>`;
      blocks.push(`<div class="chat-table-wrap"><table><thead><tr>${heads.map((v, n) => cell(v, n, "th")).join("")}</tr></thead><tbody>${rows.map(row => `<tr>${heads.map((_, n) => cell(row[n], n, "td")).join("")}</tr>`).join("")}</tbody></table></div>`);
      continue;
    }
    if (/^\s*>/.test(line)) {
      const quote = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) quote.push(lines[i++].replace(/^\s*> ?/, ""));
      blocks.push(`<blockquote>${md(quote.join("\n"), streaming)}</blockquote>`);
      continue;
    }
    if (isList(line)) {
      const list = renderList(i);
      blocks.push(list.html); i = list.next; continue;
    }
    if (!line.trim()) { i++; continue; }
    const para = [line.trim()]; i++;
    while (i < lines.length && lines[i].trim() && !/^\s*```/.test(lines[i]) && !/^(#{1,6})\s+/.test(lines[i]) && !isList(lines[i]) && !/^\s*>/.test(lines[i]) && !/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(lines[i])) {
      if (i + 1 < lines.length && lines[i].includes("|") && isTableSep(lines[i + 1])) break;
      para.push(lines[i].trim()); i++;
    }
    blocks.push(`<p>${inline(para.join("\n"))}</p>`);
  }
  return blocks.join("");
}

function scroll(force) {
  const t = refs.thread; if (!t) return;
  if (force || t.scrollHeight - t.scrollTop - t.clientHeight < 120) t.scrollTop = t.scrollHeight;
}
function scrollSoon() {
  if (pendingScroll) return;
  pendingScroll = requestAnimationFrame(() => { pendingScroll = 0; scroll(false); });
}
function legacyCopy(text) {
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.top = "-1000px";
    ta.style.left = "-1000px";
    ta.style.opacity = "0";
    document.body.append(ta);
    ta.select();
    ta.setSelectionRange(0, ta.value.length);
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch (_) { return false; }
}
async function copyText(text, btn) {
  const value = String(text ?? "");
  let ok = false;
  try {
    if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(value); ok = true; }
  } catch (_) { ok = false; }
  if (!ok) ok = legacyCopy(value);
  if (!ok) { banner("Copy failed: the browser blocked clipboard access on this page.", "error"); return; }
  if (!btn) return;
  const old = btn.textContent;
  btn.textContent = "Copied";
  setTimeout(() => { btn.textContent = old; }, 1200);
}
function turnClick(e) {
  const summary = e.target.closest && e.target.closest(".chat-fold > summary");
  if (summary) {
    const fold = summary.closest(".chat-fold");
    if (fold) fold.dataset.touched = "1";
    const article = summary.closest(".chat-turn"), index = article ? Number(article.dataset.index) : NaN;
    const message = Number.isInteger(index) ? active().messages[index] : null;
    if (message) message.thinkTouched = true;
    return;
  }
  const btn = e.target.closest("button"); if (!btn) return;
  if (btn.dataset.copy) { const node = document.getElementById(btn.dataset.copy); copyText(node ? node.textContent : "", btn); return; }
  const act = btn.dataset.turn, i = Number(btn.dataset.i), c = active(), m = c.messages[i];
  if (!act || !m) return;
  if (act === "copy") copyText(m.content || "", btn);
  else if (act === "edit" && !state.busy) {
    refs.input.value = m.content || "";
    state.files = Array.isArray(m.attachments) ? m.attachments.slice() : [];
    c.messages.splice(i); saveChats(); renderFiles(); renderThread(); refs.input.focus();
  } else if (act === "regen" && !state.busy) {
    if (!c.messages.some(x => x.role === "user")) return;
    c.messages.splice(i); saveChats(); renderThread(); run(c);
  }
}

function toApi(messages) {
  return messages.map(m => {
    if (m.role !== "user" || !Array.isArray(m.attachments) || !m.attachments.length) return { role: m.role, content: m.content };
    const parts = [];
    if (m.content) parts.push({ type: "text", text: m.content });
    for (const a of m.attachments) {
      if (a.kind === "image") {
        if (a.dataUrl) parts.push({ type: "image_url", image_url: { url: a.dataUrl } });
        else if (a.stripped) parts.push({ type: "text", text: `[image not stored after reload: ${a.filename}]` });
        continue;
      }
      parts.push({ type: "text", text: `--- ${a.filename}${a.pages ? ` (pages ${a.pages})` : ""} ---\n${a.text || ""}` });
      for (const src of a.images || []) parts.push({ type: "image_url", image_url: { url: src } });
    }
    if (!parts.length) return { role: "user", content: m.content };
    return { role: "user", content: parts };
  });
}
function sampling() {
  const c = state.cfg, out = {};
  /* Omit rather than send a default: the server's model card is the source of truth when the user is silent. */
  if (c.temperature != null) out.temperature = c.temperature;
  if (c.top_p != null) out.top_p = c.top_p;
  if (c.max_tokens > 0) out.max_tokens = c.max_tokens;
  if (c.effort !== "auto") out.reasoning_effort = c.effort;
  return out;
}
function send() {
  if (state.busy) return;
  const text = refs.input.value.trim();
  if (!text && !state.files.length) return;
  const mcpActive = !!(state.extras.mcpTools && Number(state.mcp && state.mcp.tools) > 0);
  if (state.extras.jsonMode !== "off" && (state.extras.webSearch || mcpActive)) {
    banner("Structured JSON output cannot be used with Web Search or MCP tools — turn one off first.", "warn");
    return;
  }
  if (state.extras.jsonMode === "json_schema") {
    try { JSON.parse(state.extras.jsonSchema); }
    catch (_) { banner("JSON schema must be valid JSON before sending.", "warn"); return; }
  }
  const c = active();
  c.messages.push({ role: "user", content: text, attachments: state.files.slice() });
  if (c.title === "New chat") c.title = (text || state.files[0].filename).replace(/\s+/g, " ").slice(0, 48);
  state.files = []; refs.input.value = ""; renderFiles(); saveChats(); renderSessions(); updateSendState(); renderThread();
  run(c);
}
/* ---- Answer now: end the thinking early and start the answer while the stream is still open ----
   The control exists only while the reply is thinking (reasoning has arrived, no content and no tool call yet).
   The first content or tool delta hides it, and so does the end of the stream or a conversation switch. */
function answerNowHide() { if (refs.answerNow) refs.answerNow.hidden = true; }
function emitChatState() {
  if (typeof document !== "undefined" && typeof CustomEvent === "function") {
    document.dispatchEvent(new CustomEvent("strata:chatstate", { detail: { busy: !!state.busy, thinking: !!state.thinking } }));
  }
}
function answerNowSync() {
  emitChatState();
  if (!refs.answerNow || answerInflight) return;
  refs.answerNow.hidden = !(state.busy && state.thinking);
}
function answerNowIdle() {                       /* back to a clickable "Answer now", or gone when thinking is over */
  if (!refs.answerNow || answerInflight) return;
  refs.answerNow.textContent = "Answer now";
  refs.answerNow.disabled = false;
  answerNowSync();
}
async function answerNowClick() {
  const session = state.streamId;                /* the conversation that is streaming right now, not the selected one */
  if (!refs.answerNow || answerInflight || !state.busy || !session) return;
  answerInflight = true;
  refs.answerNow.disabled = true;
  refs.answerNow.textContent = "Ending thinking...";
  if (refs.hint) refs.hint.textContent = "Ending thinking… answering now";
  try {
    const r = await fetch("v1/answer_now", { method: "POST", headers: headers({ "X-Session-Id": session }),
      body: JSON.stringify({ session }) });
    if (r.status === 401) {
      showAuth(true);
      const err = new Error("API key required: enter this server's key above."); err.status = 401; throw err;
    }
    if (r.status === 404 || r.status === 409) {
      /* Nothing left to steer: the thinking ended on its own, or the request is already gone. Not a failure. */
      state.thinking = false; answerNowHide();
      if (refs.hint && state.busy) refs.hint.textContent = "Thinking already ended";
      return;
    }
    if (!r.ok) {
      let body = {};
      try { body = await r.json(); } catch (_) { /* the status alone is enough to report */ }
      throw new Error((body.error && body.error.message) || `HTTP ${r.status}`);
    }
    if (refs.hint && state.busy) refs.hint.textContent = "Answering now — thinking is ending";
  } catch (e) {
    if (e.name !== "AbortError") banner(e.message, "error");
  } finally {
    answerInflight = false;
    answerNowIdle();
  }
}
function setBusy(on) {
  emitChatState();
  answerNowIdle();                               /* never carries a stale label or an open button across a run */
  if (refs.send) refs.send.disabled = on;
  if (refs.stop) refs.stop.hidden = !on;
  if (refs.sessions) refs.sessions.disabled = on;
  if (refs.clear) refs.clear.disabled = on;
  for (const b of refs.bar || []) b.disabled = on;
  if (on && refs.hint) refs.hint.textContent = "Streaming… press Stop to end the answer";
  if (!on) updateSendState();
}
function appendTurn() {
  const el = document.createElement("article");
  el.className = "chat-turn"; el.dataset.role = "assistant"; el.dataset.state = "streaming";
  el.innerHTML = `<div class="chat-role">Assistant</div>
<details class="chat-meta chat-fold" hidden><summary>Thinking…</summary><div class="chat-fold-body"></div></details>
<div class="chat-tools" hidden></div><div class="chat-status-pulse">Waiting for model…</div><div class="chat-body chat-md chat-plain"></div><div class="chat-meta chat-stats"></div>`;
  refs.thread.append(el);
  return { el, body: $(".chat-body", el), think: $(".chat-fold", el), thinkBody: $(".chat-fold-body", el), tools: $(".chat-tools", el), status: $(".chat-status-pulse", el), stats: $(".chat-stats", el) };
}
function mergeCall(calls, tc) {
  const i = Number.isInteger(tc.index) ? tc.index : calls.length;
  const c = calls[i] || (calls[i] = { id: "", name: "", arguments: "" });
  if (tc.id) c.id = tc.id;
  if (tc.function && tc.function.name) c.name += tc.function.name;
  if (tc.function && tc.function.arguments) c.arguments += tc.function.arguments;
}
function reduceToolEvent(asst, frame) {
  const event = frame && frame.strata_mcp ? frame.strata_mcp : frame;
  if (!event || typeof event !== "object") return null;
  const kind = String(event.event || event.type || "").toLowerCase();
  if (!Array.isArray(asst.tool_events)) asst.tool_events = [];
  if (kind === "limit") {
    const limitEvent = { id: String(event.id || `limit-${event.round ?? asst.tool_events.length}`), state: "skipped",
      server: event.server || "mcp", tool: event.tool || "tool limit", round: event.round, text: event.text || event.message || "Tool round limit reached." };
    asst.tool_events.push(limitEvent);
    return limitEvent;
  }
  const id = String(event.id || event.call_id || event.tool_call_id || `${event.server || "mcp"}-${event.tool || "tool"}-${event.round ?? 0}`);
  let item = asst.tool_events.find(x => x.id === id);
  if (!item) {
    item = { id, state: "writing", server: "", tool: "", arguments: "", round: null, ok: null, text: "", chars: null, truncated: false, ms: null };
    asst.tool_events.push(item);
  }
  if (event.server != null) item.server = String(event.server);
  if (event.tool != null || event.name != null) item.tool = String(event.tool || event.name);
  if (event.arguments != null || event.args != null) item.arguments = event.arguments ?? event.args;
  if (event.round != null) item.round = event.round;
  if (event.ms != null || event.duration_ms != null) item.ms = event.ms ?? event.duration_ms;
  if (event.chars != null) item.chars = event.chars;
  if (event.truncated != null) item.truncated = !!event.truncated;
  if (kind === "start") item.state = "writing";
  else if (kind === "call") item.state = "running";
  else if (kind === "result") {
    item.ok = event.ok !== false && event.success !== false && !event.error;
    item.state = item.ok ? "done" : "error";
    const resultText = event.text ?? event.result ?? event.error ?? "";
    item.text = (typeof resultText === "string" ? resultText : prettyJson(resultText)).slice(0, 4000);
    if (item.chars == null) item.chars = event.chars ?? item.text.length;
  }
  return item;
}
function chatRequestBody(messages) {
  const body = { stream: true, messages, ...sampling(), ...extraBody() };
  if (state.cfg.effort === "none") body.enable_thinking = false;
  else if (state.cfg.effort !== "auto") body.enable_thinking = true;
  return body;
}
async function stream(c, asst, turn, signal) {
  const messages = toApi(c.messages.slice(0, -1));
  if (state.cfg.system.trim()) messages.unshift({ role: "system", content: state.cfg.system.trim() });
  const body = chatRequestBody(messages);
  if (state.health && state.health.model) body.model = state.health.model;
  /* The conversation id travels as a header, so the server can steer this request while it streams. */
  const r = await fetch("v1/chat/completions", { method: "POST", headers: headers(c && c.id ? { "X-Session-Id": c.id } : undefined),
    body: JSON.stringify(body), signal });
  if (r.status === 401) { showAuth(true); throw new Error("API key required: enter this server's key above."); }
  if (!r.ok) { const b = await r.json().catch(() => ({})); throw new Error((b.error && b.error.message) || `HTTP ${r.status}`); }
  if (!r.body) throw new Error("this browser cannot read a streamed answer");
  const reader = r.body.getReader(), dec = new TextDecoder();
  let buf = "", lastMdRender = 0, mdTimer = 0, thinkStartedAt = 0;
  const renderMarkdown = streaming => {
    if (!asst.content) return;
    turn.body.innerHTML = md(asst.content, streaming);
    turn.body.classList.remove("chat-plain");
    scrollSoon();
  };
  const queueMarkdown = () => {
    const now = Date.now(), wait = Math.max(0, 85 - (now - lastMdRender));
    if (!wait) { lastMdRender = now; renderMarkdown(true); }
    else if (!mdTimer) mdTimer = setTimeout(() => { mdTimer = 0; lastMdRender = Date.now(); renderMarkdown(true); }, wait);
  };
  const finishThink = () => {
    if (!thinkStartedAt) return;
    asst.thinkMs = (asst.thinkMs || 0) + Math.max(0, Date.now() - thinkStartedAt);
    thinkStartedAt = 0;
    const summary = $("summary", turn.think);
    if (summary) summary.textContent = `Thought for ${(asst.thinkMs / 1000).toFixed(1)}s`;
    if (state.extras.autoCollapseThink && !turn.think.dataset.touched) turn.think.open = false;
  };
  const renderToolPane = () => {
    if (!turn.tools) return;
    const opened = new Set(Array.from(turn.tools.querySelectorAll(".chat-tool-card[open][data-tool-id]")).map(el => el.dataset.toolId));
    turn.tools.innerHTML = `${toolEventsHTML(asst.tool_events || [])}${asst.tool_calls.length ? toolsHTML(asst.tool_calls) : ""}`;
    if (opened.size) for (const el of turn.tools.querySelectorAll(".chat-tool-card[data-tool-id]")) if (opened.has(el.dataset.toolId)) el.open = true;
  };
  const handle = frame => {
    for (const line of frame.split("\n")) {
      const t = line.replace(/\r$/, "");
      if (!t.startsWith("data:")) continue;
      const data = t.slice(5).trim();
      if (!data || data === "[DONE]") continue;
      let j; try { j = JSON.parse(data); } catch { continue; }
      if (j.error) throw new Error((j.error && j.error.message) || "stream error");
      const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
      if (d.reasoning_content) {
        if (!thinkStartedAt) {
          thinkStartedAt = Date.now();
          const summary = $("summary", turn.think);
          if (summary) summary.textContent = "Thinking…";
        }
        asst.reasoning += d.reasoning_content;
        turn.think.hidden = false;
        if (!turn.think.dataset.touched) turn.think.open = true;
        if (turn.status) turn.status.textContent = "Thinking…";
        turn.thinkBody.append(document.createTextNode(d.reasoning_content));
      }
      if (d.content) {
        finishThink();
        if (turn.status) turn.status.hidden = true;
        asst.content += d.content;
        queueMarkdown();
      }
      if (Array.isArray(d.tool_calls)) {
        finishThink();
        if (turn.status) { turn.status.hidden = false; turn.status.textContent = "Running tool…"; }
        for (const tc of d.tool_calls) mergeCall(asst.tool_calls, tc);
        turn.tools.hidden = false;
        renderToolPane();
      }
      if (j.strata_mcp) {
        const event = reduceToolEvent(asst, j.strata_mcp);
        if (event) {
          finishThink();
          if (turn.status) { turn.status.hidden = false; turn.status.textContent = "Running tool…"; }
          turn.tools.hidden = false;
          renderToolPane();
        }
      }
      if (j.usage) asst.usage = j.usage;
      if (j.timings) asst.timings = j.timings;
      if (j.usage || j.timings) turn.stats.textContent = statsOf(asst);
      scrollSoon();
    }
    /* Thinking, with nothing visible yet: that is the one moment "Answer now" applies. */
    state.thinking = !!(asst.reasoning && !asst.content && !(asst.tool_calls && asst.tool_calls.length) && !(asst.tool_events && asst.tool_events.length));
    answerNowSync();
    emitChatState();
  };
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let at;
      while ((at = buf.indexOf("\n\n")) >= 0) { const frame = buf.slice(0, at); buf = buf.slice(at + 2); handle(frame); }
    }
    if (buf.trim()) handle(buf);
  } finally {
    if (mdTimer) { clearTimeout(mdTimer); mdTimer = 0; }
    finishThink();
    if (asst.content) renderMarkdown(false);
    if (turn.status) turn.status.hidden = true;
    try { await reader.cancel(); } catch (_) {}
  }
}
async function run(c) {
  if (state.busy) return;
  state.busy = true; state.streamId = c.id; state.thinking = false; setBusy(true);
  const asst = { role: "assistant", content: "", reasoning: "", tool_calls: [], state: "streaming" };
  c.messages.push(asst);
  const empty = $(".chat-empty", refs.thread); if (empty) empty.remove();
  const turn = appendTurn(); turn.el.dataset.index = String(c.messages.length - 1); scroll(true);
  const ctl = new AbortController(); state.ctrl = ctl;
  try { await stream(c, asst, turn, ctl.signal); asst.state = "done"; }
  catch (e) {
    if (e.name === "AbortError") { asst.state = "done"; asst.content += (asst.content ? "\n\n" : "") + "*(stopped)*"; }
    else { asst.state = "error"; asst.content += (asst.content ? "\n\n" : "") + "Error: " + e.message; banner(e.message, "error"); }
  } finally {
    state.busy = false; state.ctrl = null; state.streamId = null; state.thinking = false;
    emitChatState();
    asst.stats = statsOf(asst); setBusy(false);
    saveChats(); renderSessions(); renderThread(); renderHint(); updateSendState();
  }
}

/* ---- Settings: run config editor, MCP viewer, server capabilities ---- */
const CFG_GROUPS = [
  ["Sampling", k => /^sampling\./i.test(k) || k === "max_tokens"],
  ["Engine & context", k => !/^sampling\./i.test(k) && k !== "max_tokens" && !/(^|[._-])(server|servers|safety|host|port|bind|cors|origin|auth|api|key|secret|token|public|allow|deny|rate)/i.test(k)],
  ["Server & safety", k => !/^sampling\./i.test(k) && k !== "max_tokens" && /(^|[._-])(server|servers|safety|host|port|bind|cors|origin|auth|api|key|secret|token|public|allow|deny|rate)/i.test(k)],
];
const CFG_GROUP_ORDER = ["Sampling", "Reasoning & Context", "Memory & Experts", "Diagnostics", "Server"];
let cfgData = null, cfgMissing = false, mcpData = null, webToolsData = null, healthData = null;
let runtimeData = null;

const cfgId = key => "cfg-" + String(key).replace(/[^A-Za-z0-9_-]/g, "-");
const asList = v => Array.isArray(v) ? v.map(String) : (v == null ? [] : String(v).split(",").map(s => s.trim()).filter(Boolean));
function sameVal(kind, a, b) {
  if (kind === "names") return JSON.stringify(asList(a)) === JSON.stringify(asList(b));
  if (kind === "number") {
    if (a == null || b == null) return a == null && b == null;
    return Number(a) === Number(b);
  }
  if (kind === "bool") return Boolean(a) === Boolean(b);
  return (a == null ? null : String(a)) === (b == null ? null : String(b));
}
function cfgOrigins() {
  const map = {};
  if (cfgData && Array.isArray(cfgData.keys)) for (const k of cfgData.keys) if (k && typeof k.key === "string") map[k.key] = k.value;
  return map;
}
function collectCfg(pane) {
  const draft = {}, kinds = {};
  let invalid = null;
  for (const el of pane.querySelectorAll("[data-cfg-key]")) {
    const key = el.dataset.cfgKey, kind = el.dataset.cfgKind;
    let v;
    if (kind === "bool") v = el.checked;
    else if (kind === "enum") v = el.value === "" ? null : el.value;
    else if (kind === "number") {
      const raw = el.value.trim();
      if (!raw) v = null;
      else {
        v = Number(raw);
        if (!Number.isFinite(v)) { invalid = key; el.setAttribute("aria-invalid", "true"); continue; }
      }
      el.removeAttribute("aria-invalid");
    } else if (kind === "names") {
      const list = el.value.split(",").map(s => s.trim()).filter(Boolean);
      v = list.length ? list : null;
    } else {
      v = el.value.trim() || null;
    }
    draft[key] = v; kinds[key] = kind;
  }
  return { draft, kinds, invalid };
}
function updateCfgDirty() {
  const pane = $("#p-settings");
  if (!pane) return;
  const { draft, kinds, invalid } = collectCfg(pane);
  const orig = cfgOrigins();
  let n = 0;
  for (const k of Object.keys(draft)) if (!sameVal(kinds[k], orig[k], draft[k])) n++;
  const save = $('[data-action="cfg-save"]', pane), dirtyEl = $('[data-set="cfg-dirty"]', pane);
  if (save) save.disabled = Boolean(invalid) || n === 0;
  if (dirtyEl) {
    dirtyEl.textContent = invalid ? `${invalid} is not a number` : n ? `${n} unsaved change${n === 1 ? "" : "s"}` : "";
    if (invalid) dirtyEl.dataset.state = "error"; else delete dirtyEl.dataset.state;
  }
}
function setCfgState(kind, text) {
  const el = $('#p-settings [data-set="cfg-state"]');
  if (!el) return;
  el.textContent = text;
  if (kind) el.dataset.state = kind; else delete el.dataset.state;
}
function cfgControl(k) {
  const id = cfgId(k.key), kind = k.kind, val = k.value;
  if (kind === "bool") return `<input id="${id}" type="checkbox" data-cfg-key="${esc(k.key)}" data-cfg-kind="bool"${val ? " checked" : ""}>`;
  if (kind === "enum") {
    const choices = (Array.isArray(k.choices) ? k.choices : []).map(String);
    if (val != null && !choices.includes(String(val))) choices.push(String(val));
    const opts = [`<option value=""${val == null ? " selected" : ""}>(default)</option>`].concat(
      choices.map(c => `<option value="${esc(c)}"${val != null && String(val) === c ? " selected" : ""}>${esc(c)}</option>`));
    return `<select id="${id}" data-cfg-key="${esc(k.key)}" data-cfg-kind="enum">${opts.join("")}</select>`;
  }
  if (kind === "number") return `<input id="${id}" type="number" step="any" inputmode="decimal" placeholder="default" value="${val == null ? "" : esc(String(val))}" data-cfg-key="${esc(k.key)}" data-cfg-kind="number">`;
  if (kind === "names") {
    const text = Array.isArray(val) ? val.join(", ") : String(val ?? "");
    return `<input id="${id}" type="text" placeholder="default" value="${esc(text)}" data-cfg-key="${esc(k.key)}" data-cfg-kind="names">`;
  }
  return `<input id="${id}" type="text" placeholder="default" value="${esc(String(val ?? ""))}" data-cfg-key="${esc(k.key)}" data-cfg-kind="text">`;
}
function cfgRow(k) {
  const id = cfgId(k.key), help = k.help ? `<p class="settings-note">${esc(k.help)}</p>` : "";
  return `<div class="settings-row"><label class="settings-label" for="${id}">${esc(k.key)}</label><div class="settings-field">${cfgControl(k)}</div>${help}</div>`;
}
function renderConfig() {
  const pane = $("#p-settings");
  if (!pane) return;
  const body = $('[data-set="cfg-body"]', pane), fileEl = $('[data-set="cfg-file"]', pane), noteEl = $('[data-set="cfg-note"]', pane);
  if (!body) return;
  if (!cfgData) {
    if (fileEl) fileEl.textContent = cfgMissing ? "No run config attached" : "Run config unavailable";
    if (noteEl) { noteEl.textContent = ""; noteEl.hidden = true; }
    body.innerHTML = `<p class="settings-state">${cfgMissing ? "This server was started without a run config (GET config returned 404), so there is nothing to edit here. Start it with a run config to manage one from this pane." : "The run config could not be read."}</p>`;
    updateCfgDirty();
    return;
  }
  const keys = (Array.isArray(cfgData.keys) ? cfgData.keys : []).filter(k => k && typeof k.key === "string");
  if (fileEl) fileEl.textContent = `${cfgData.file || "run config"} · ${keys.length} editable key${keys.length === 1 ? "" : "s"}`;
  if (noteEl) { noteEl.textContent = cfgData.note || ""; noteEl.hidden = !cfgData.note; }
  let html = "";
  const grouped = new Map(), fallback = keys.filter(k => !(typeof k.group === "string" && k.group.trim()));
  for (const k of keys) {
    if (typeof k.group !== "string" || !k.group.trim()) continue;
    const title = k.group.trim();
    if (!grouped.has(title)) grouped.set(title, []);
    grouped.get(title).push(k);
  }
  const groupOrder = CFG_GROUP_ORDER.concat([...grouped.keys()].filter(title => !CFG_GROUP_ORDER.includes(title)).sort((a, b) => a.localeCompare(b)));
  for (const title of groupOrder) {
    const list = grouped.get(title) || [];
    if (!list.length) continue;
    html += `<h4 class="settings-sub">${esc(title)} <span>${list.length}</span></h4><div class="settings-list">${list.map(cfgRow).join("")}</div>`;
  }
  for (const [title, test] of CFG_GROUPS) {
    const list = fallback.filter(k => test(k.key));
    if (!list.length) continue;
    html += `<h4 class="settings-sub">${esc(title)} <span>${list.length}</span></h4><div class="settings-list">${list.map(cfgRow).join("")}</div>`;
  }
  body.innerHTML = html || `<p class="settings-state">This run config exposes no editable keys.</p>`;
  updateCfgDirty();
}
async function loadConfig() {
  const pane = $("#p-settings");
  if (!pane) return;
  const save = $('[data-action="cfg-save"]', pane);
  if (save) save.disabled = true;
  setCfgState("loading", "Loading run config…");
  try {
    cfgData = await apiJson("config");
    cfgMissing = false;
    renderConfig();
    setCfgState("ok", "Run config loaded.");
  } catch (e) {
    cfgData = null;
    cfgMissing = Boolean(e && e.status === 404);
    renderConfig();
    if (cfgMissing) setCfgState("", "No run config was supplied at launch (GET config returned 404).");
    else setCfgState("error", (e && e.message) || "Run config unavailable.");
  }
}
async function saveConfig() {
  const pane = $("#p-settings");
  if (!pane) return;
  const { draft, kinds, invalid } = collectCfg(pane);
  if (invalid) { setCfgState("error", `${invalid} is not a valid number.`); return; }
  const orig = cfgOrigins(), set = {};
  for (const [k, v] of Object.entries(draft)) if (!sameVal(kinds[k], orig[k], v)) set[k] = v;
  const keys = Object.keys(set);
  if (!keys.length) { setCfgState("", "No changes to save."); return; }
  const save = $('[data-action="cfg-save"]', pane);
  if (save) save.disabled = true;
  setCfgState("loading", `Saving ${keys.length} key${keys.length === 1 ? "" : "s"}…`);
  try {
    const view = await apiJson("config", { method: "POST", body: JSON.stringify({ set }) });
    cfgData = view; cfgMissing = false;
    renderConfig();
    const changed = Array.isArray(view.changed) && view.changed.length ? view.changed : keys;
    setCfgState("ok", `Saved ${changed.length} key${changed.length === 1 ? "" : "s"}: ${changed.join(", ")}. Applied now for sampling/settings; engine CLI flags take effect on reload/restart.`);
  } catch (e) {
    setCfgState("error", `Save failed: ${(e && e.message) || "unknown error"}`);
    updateCfgDirty();
  }
}
function setPanelState(set, kind, text) {
  const el = $(`#p-settings [data-set="${set}"]`);
  if (!el) return;
  el.textContent = text;
  if (kind) el.dataset.state = kind; else delete el.dataset.state;
}
function serverCard(s) {
  const status = String(s.status || "idle"), tools = Array.isArray(s.tools) ? s.tools : [];
  const list = tools.length ? `<details><summary>${tools.length} tool${tools.length === 1 ? "" : "s"}</summary><ul class="mcp-tools">${tools.map(t => {
    const name = t.name || t.tool || "tool";
    return `<li><span class="mcp-tool-name">${esc(name)}</span>${t.tool && t.tool !== name ? ` <span class="mcp-transport">${esc(t.tool)}</span>` : ""}<div class="mcp-tool-desc">${esc(t.description || "No description.")}</div></li>`;
  }).join("")}</ul></details>` : `<p class="settings-state">No tools exposed.</p>`;
  return `<div class="mcp-card"><div class="mcp-head"><span class="mcp-name">${esc(s.name || "unnamed server")}</span><span class="mcp-transport">${esc(s.transport || "unknown transport")}</span><span class="mcp-pill" data-status="${esc(status)}">${esc(status)}</span></div>${s.error ? `<p class="mcp-err">${esc(s.error)}</p>` : ""}${list}</div>`;
}
function renderMcp() {
  const pane = $("#p-settings");
  if (!pane) return;
  const body = $('[data-set="mcp-body"]', pane), summary = $('[data-set="mcp-summary"]', pane);
  if (!body) return;
  if (!mcpData && !webToolsData) {
    if (summary) summary.textContent = "MCP information is unavailable.";
    body.innerHTML = "";
    return;
  }
  const servers = Array.isArray(mcpData && mcpData.servers) ? mcpData.servers : [];
  const nTools = Number(mcpData && mcpData.tools) || 0;
  if (summary) summary.textContent = `${servers.length} server${servers.length === 1 ? "" : "s"} · ${nTools} tool${nTools === 1 ? "" : "s"}`;
  const st = mcpData && mcpData.settings || {};
  const limits = [
    ["Timeout", st.timeout_s == null ? "—" : `${st.timeout_s} s`],
    ["Max result size", st.max_result_chars == null ? "—" : `${st.max_result_chars} characters`],
    ["Max rounds", st.max_rounds == null ? "—" : String(st.max_rounds)],
  ];
  const limitRows = limits.map(([label, value]) => `<div class="settings-row"><span class="settings-label">${esc(label)}</span><span class="settings-value">${esc(value)}</span></div>`).join("");
  const web = webToolsData ? (() => {
    const tools = Array.isArray(webToolsData.tools) ? webToolsData.tools.map(t => typeof t === "string" ? t : t && (t.name || t.tool)).filter(Boolean) : ["web_search", "web_fetch"];
    const ready = webToolsData.available !== false;
    return `<div class="mcp-card chat-webtools"><div class="mcp-head"><span class="mcp-name">Built-in Web Tools</span><span class="mcp-transport">${esc(webToolsData.provider || webToolsData.search_provider || "web provider")}</span><span class="mcp-pill" data-status="${ready ? "ready" : "failed"}">${ready ? "ready" : "unavailable"}</span></div><p class="mcp-tool-desc">${tools.map(esc).join(" · ") || "web_search · web_fetch"}</p></div>`;
  })() : "";
  body.innerHTML = `${web ? `<h4 class="settings-sub">Built-in Web Tools</h4><div class="settings-list">${web}</div>` : ""}
<h4 class="settings-sub">Global limits</h4><div class="settings-list">${limitRows}</div>
<h4 class="settings-sub">Servers</h4><div class="settings-list">${servers.length ? servers.map(serverCard).join("") : `<p class="settings-state">No MCP servers are configured on this server.</p>`}</div>`;
}
async function loadMcpTab() {
  const pane = $("#p-settings");
  if (!pane) return;
  setPanelState("mcp-state", "loading", "Refreshing MCP servers…");
  const [mcp, toolsResp] = await Promise.all([
    apiJson("mcp").catch(() => null),
    apiJson("api/tools").catch(() => null),
  ]);
  try {
    mcpData = mcp || (toolsResp && toolsResp.mcp) || null;
    const wt = toolsResp && toolsResp.web_tools ? toolsResp.web_tools : toolsResp;
    webToolsData = wt && typeof wt.available === "boolean" ? wt : null;
    state.mcp = mcpData;
    state.webTools = webToolsData;
    if (!mcpData && !webToolsData) throw new Error("MCP and web tools unavailable.");
    renderMcp(); renderHint();
    syncQuickbar();
    setPanelState("mcp-state", "ok", "Updated.");
  } catch (e) {
    renderMcp();
    setPanelState("mcp-state", "error", (e && e.message) || "MCP unavailable.");
  }
}
function renderHealth() {
  const pane = $("#p-settings");
  if (!pane) return;
  const body = $('[data-set="health-body"]', pane), summary = $('[data-set="health-summary"]', pane);
  if (!body) return;
  const h = healthData;
  if (!h) {
    if (summary) summary.textContent = "Server capabilities are unavailable.";
    body.innerHTML = "";
    return;
  }
  const status = String(h.status || "unknown");
  if (summary) summary.innerHTML = `<span class="mcp-pill" data-status="${esc(status === "ok" ? "ready" : "failed")}">${esc(status)}</span>`;
  const boolVal = v => v === true ? "yes" : v === false ? "no" : "unknown";
  const rows = [
    ["Model", h.model || "no model"],
    ["Context window", `${Number(h.max_context) || 0} tokens`],
    ["Model loaded", boolVal(h.loaded)],
    ["Vision (images)", boolVal(h.images)],
    ["Image generation", boolVal(h.image_generation)],
    ["API monitor", boolVal(h.api_monitor)],
    ["API key required", boolVal(h.api_key)],
    ["Service", h.service || "strata"],
  ].map(([label, value]) => {
    const on = value === "yes" ? ' data-on="true"' : value === "no" ? ' data-on="false"' : "";
    return `<div class="settings-row"><span class="settings-label">${esc(label)}</span><span class="settings-value"${on}>${esc(value)}</span></div>`;
  }).join("");
  body.innerHTML = `<h4 class="settings-sub">Capabilities</h4><div class="settings-list">${rows}</div>
<h4 class="settings-sub">Documents</h4><div class="settings-list"><div class="settings-row"><span class="settings-label">Parsing</span><span class="settings-value">.docx, .pptx, .xlsx, plain text and code are read directly; PDFs need the optional pypdf package.</span></div></div>`;
}
async function loadHealthTab() {
  const pane = $("#p-settings");
  if (!pane) return;
  setPanelState("health-state", "loading", "Refreshing capabilities…");
  try {
    healthData = await apiJson("health");
    state.health = healthData;
    renderHealth(); renderHint(); syncEffortNote();
    setPanelState("health-state", "ok", "Updated.");
  } catch (e) {
    healthData = null;
    renderHealth();
    setPanelState("health-state", "error", (e && e.message) || "Health unavailable.");
  }
}
function runtimeText(value) {
  if (value == null) return "—";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}
function renderRuntime() {
  const pane = $("#p-settings");
  if (!pane) return;
  const body = $('[data-set="rt-body"]', pane), summary = $('[data-set="rt-summary"]', pane);
  if (!body) return;
  if (!runtimeData) {
    if (summary) summary.textContent = "Runtime status is unavailable.";
    body.innerHTML = "";
    return;
  }
  const vram = runtimeData.vram && typeof runtimeData.vram === "object" ? runtimeData.vram : {};
  if (summary) summary.textContent = `Loaded: ${runtimeText(runtimeData.loaded)} · Asleep: ${runtimeText(runtimeData.asleep)} · Can sleep: ${runtimeText(runtimeData.can_sleep)} · VRAM elastic: ${runtimeText(vram.elastic)} · Pending: ${runtimeText(vram.pending)} · Applied: ${runtimeText(vram.applied)} · Error: ${runtimeText(vram.error)}`;
  const rows = [
    ["Loaded", runtimeData.loaded],
    ["Asleep", runtimeData.asleep],
    ["Can sleep", runtimeData.can_sleep],
    ["VRAM elastic", vram.elastic],
    ["VRAM pending", vram.pending],
    ["VRAM applied", vram.applied],
    ["VRAM error", vram.error],
  ].map(([label, value]) => `<div class="settings-row"><span class="settings-label">${esc(label)}</span><span class="settings-value">${esc(runtimeText(value))}</span></div>`).join("");
  const reserve = vram.elastic == null ? "" : runtimeText(vram.elastic);
  body.innerHTML = `<h4 class="settings-sub">Live status</h4><div class="settings-list">${rows}</div>
<h4 class="settings-sub">VRAM reserve</h4><div class="settings-row rt-vram-row"><label class="settings-label" for="rt-vram-mib">VRAM reserve (MiB)</label><div class="settings-field"><input id="rt-vram-mib" type="number" min="0" step="1" inputmode="numeric" value="${esc(reserve)}"><button class="settings-btn" type="button" data-action="rt-vram-apply">Apply</button><button class="settings-btn" type="button" data-action="rt-vram-reset">Reset</button></div></div>`;
}
async function loadRuntimeTab() {
  const pane = $("#p-settings");
  if (!pane) return;
  setPanelState("rt-state", "loading", "Refreshing runtime status…");
  try {
    runtimeData = await apiJson("v1/status");
    renderRuntime();
    setPanelState("rt-state", "ok", "Updated.");
  } catch (e) {
    runtimeData = null;
    renderRuntime();
    setPanelState("rt-state", "error", (e && e.message) || "Runtime status unavailable.");
  }
}
function settingsClick(e) {
  const btn = e.target && e.target.closest ? e.target.closest("[data-action]") : null;
  if (!btn) return;
  const act = btn.dataset.action;
  if (act === "cfg-save") saveConfig();
  else if (act === "cfg-reload") loadConfig();
  else if (act === "mcp-refresh") loadMcpTab();
  else if (act === "health-refresh") loadHealthTab();
  else if (act === "rt-refresh") loadRuntimeTab();
  else if (act === "rt-sleep") (async () => {
    setPanelState("rt-state", "loading", "Putting GPU to sleep…");
    try {
      await apiJson("sleep", { method: "POST", body: "{}" });
      await loadRuntimeTab();
      setPanelState("rt-state", "ok", "GPU sleep requested; runtime status refreshed.");
      window.refreshHeaderOnce?.();
    } catch (err) {
      setPanelState("rt-state", "error", (err && err.message) || "Could not put GPU to sleep.");
    }
  })();
  else if (act === "rt-wake") (async () => {
    setPanelState("rt-state", "loading", "Waking GPU…");
    try {
      await apiJson("wake", { method: "POST", body: "{}" });
      await loadRuntimeTab();
      setPanelState("rt-state", "ok", "GPU wake requested; runtime status refreshed.");
      window.refreshHeaderOnce?.();
    } catch (err) {
      setPanelState("rt-state", "error", (err && err.message) || "Could not wake GPU.");
    }
  })();
  else if (act === "rt-vram-apply") (async () => {
    const input = $("#rt-vram-mib"), raw = input ? input.value.trim() : "";
    const val = Number(raw);
    if (!raw || !Number.isInteger(val) || val < 0) {
      setPanelState("rt-state", "error", "VRAM reserve must be a non-negative integer.");
      return;
    }
    setPanelState("rt-state", "loading", "Applying VRAM reserve…");
    try {
      const result = await apiJson("v1/vram", { method: "POST", body: JSON.stringify({ reserve_mib: val }) });
      await loadRuntimeTab();
      const pending = Number(result && result.status) === 202 || result?.pending === true || result?.state === "pending" || result?.status === "pending";
      setPanelState("rt-state", pending ? "loading" : "ok", pending ? `VRAM reserve ${val} MiB accepted and pending application.` : `VRAM reserve ${val} MiB applied.`);
    } catch (err) {
      setPanelState("rt-state", "error", (err && err.message) || "Could not apply VRAM reserve.");
    }
  })();
  else if (act === "rt-vram-reset") (async () => {
    setPanelState("rt-state", "loading", "Resetting VRAM reserve…");
    try {
      await apiJson("v1/vram", { method: "POST", body: JSON.stringify({ reserve_mib: null }) });
      await loadRuntimeTab();
      setPanelState("rt-state", "ok", "VRAM reserve reset; runtime status refreshed.");
    } catch (err) {
      setPanelState("rt-state", "error", (err && err.message) || "Could not reset VRAM reserve.");
    }
  })();
  else if (act === "rt-trace") (async () => {
    setPanelState("rt-state", "loading", "Dumping runtime trace…");
    try {
      const result = await apiJson("v1/trace", { method: "POST", body: "{}" });
      setPanelState("rt-state", "ok", result && result.path ? `Trace saved: ${result.path}` : "Trace dumped.");
    } catch (err) {
      setPanelState("rt-state", "error", (err && err.message) || "Trace dump refused or unavailable.");
    }
  })();
}
function settingsEdit(e) {
  const el = e.target;
  if (el && el.matches && el.matches("[data-cfg-key]")) updateCfgDirty();
}
function renderSettings() {
  const pane = $("#p-settings");
  if (!pane) return;
  if (!pane.dataset.mounted) {
    pane.dataset.mounted = "1";
    pane.innerHTML = `<div class="settings-group">
<h3>Run config</h3>
<p data-set="cfg-file">Loading the run config…</p>
<p class="settings-note" data-set="cfg-note" hidden></p>
<div data-set="cfg-body"></div>
<div class="settings-actions">
  <button class="settings-btn" type="button" data-action="cfg-save" data-primary disabled>Save changes</button>
  <button class="settings-btn" type="button" data-action="cfg-reload">Reload</button>
  <span class="settings-state" data-set="cfg-dirty"></span>
  <span class="settings-state" data-set="cfg-state" role="status" aria-live="polite"></span>
</div>
</div>
<div class="settings-group">
<h3>Runtime controls</h3>
<p data-set="rt-summary">Loading runtime status…</p>
<div data-set="rt-body"></div>
<div class="settings-actions">
  <button class="settings-btn" type="button" data-action="rt-sleep">Sleep GPU</button>
  <button class="settings-btn" type="button" data-action="rt-wake">Wake GPU</button>
  <button class="settings-btn" type="button" data-action="rt-trace">Dump trace</button>
  <button class="settings-btn" type="button" data-action="rt-refresh">Refresh</button>
  <span class="settings-state" data-set="rt-state" role="status" aria-live="polite"></span>
</div>
</div>
<div class="settings-group">
<h3>MCP servers &amp; tools</h3>
<p data-set="mcp-summary">Loading MCP servers…</p>
<div data-set="mcp-body"></div>
<div class="settings-actions">
  <button class="settings-btn" type="button" data-action="mcp-refresh">Refresh</button>
  <span class="settings-state" data-set="mcp-state" role="status" aria-live="polite"></span>
</div>
</div>
<div class="settings-group">
<h3>Server capabilities</h3>
<p data-set="health-summary">Loading server capabilities…</p>
<div data-set="health-body"></div>
<div class="settings-actions">
  <button class="settings-btn" type="button" data-action="health-refresh">Refresh</button>
  <span class="settings-state" data-set="health-state" role="status" aria-live="polite"></span>
</div>
</div>`;
    pane.addEventListener("click", settingsClick);
    pane.addEventListener("input", settingsEdit);
    pane.addEventListener("change", settingsEdit);
  }
}
async function loadSettings() {
  const pane = $("#p-settings");
  if (!pane) return;
  await Promise.all([loadConfig(), loadMcpTab(), loadHealthTab(), loadRuntimeTab()]);
}

function onTab(tab) {
  if (!tab || tab === lastTab) return;
  lastTab = tab;
  if (tab === "chat") { mountChat(); loadHealth(); loadMcp(); }
  else if (tab === "settings") { renderSettings(); loadSettings(); }
}
document.addEventListener("strata:tabchange", e => onTab(e.detail && e.detail.tab));
// a model switch made in the header: every request from this pane names the model, so its facts must follow the server
// (an old name would switch the server back under switch_on_request), and so must the settings pane when it is open
document.addEventListener("strata:model", () => {
  loadHealth(); loadCfg(); loadExtras(); loadMcp();
  if (lastTab === "settings") loadSettings();
});
const startTab = typeof window.strataTab === "function" ? window.strataTab() : null;
if (startTab === "chat" || startTab === "settings") onTab(startTab);
const authForm = document.getElementById("auth");
if (authForm) authForm.addEventListener("submit", () => setTimeout(() => { if (refs.thread) { loadHealth(); loadMcp(); } }, 0));
})();
