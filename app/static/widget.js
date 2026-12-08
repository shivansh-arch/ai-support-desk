/*
 * Embeddable support chat. One tag on any website:
 *   <script src="https://YOUR-APP/static/widget.js" data-company="Acme" data-email="help@acme.com"></script>
 * Optional: data-api (defaults to this script's origin), data-color, data-open="true",
 * data-suggestions="Question one|Question two".
 * Renders inside Shadow DOM so the host site's CSS can't break it (and it can't break theirs).
 */
(() => {
  const script = document.currentScript;
  if (!script || window.__aiSupportWidget) return;
  window.__aiSupportWidget = true;

  const cfg = {
    api: (script.dataset.api || new URL(script.src, location.href).origin).replace(/\/$/, ""),
    company: script.dataset.company || "Support",
    email: script.dataset.email || "",
    color: script.dataset.color || "#2742c2",
    open: script.dataset.open === "true",
    suggestions: (script.dataset.suggestions || "").split("|").map((s) => s.trim()).filter(Boolean),
  };

  const CSS = `
    :host { all: initial; font-family: inherit; }
    * { box-sizing: border-box; }
    .wrap { position: fixed; right: 20px; bottom: 20px; z-index: 2147483000; color: #18223a;
      font: 15px/1.5 inherit; font-family: inherit; }
    .bubble { width: 58px; height: 58px; border-radius: 50%; border: 0; background: var(--c); color: #fff;
      cursor: pointer; display: grid; place-items: center; box-shadow: 0 6px 20px rgba(24, 34, 58, .28); }
    .bubble:hover { filter: brightness(1.08); }
    .bubble:focus-visible, button:focus-visible, a:focus-visible { outline: 3px solid var(--c); outline-offset: 3px; }
    .panel { position: absolute; right: 0; bottom: 74px; width: 372px; height: min(570px, calc(100vh - 120px));
      background: #fff; border: 1px solid #d6dce6; border-radius: 16px; box-shadow: 0 18px 50px rgba(24, 34, 58, .22);
      display: flex; flex-direction: column; overflow: hidden; transform-origin: bottom right; }
    .panel[hidden] { display: none; }
    .panel.opening { animation: open .22s ease-out; }
    @keyframes open { from { opacity: 0; transform: translateY(10px) scale(.96); } to { opacity: 1; transform: none; } }
    header { padding: 14px 12px 12px 16px; border-bottom: 1px solid #e3e7ee; display: flex; align-items: center;
      justify-content: space-between; gap: 8px; }
    header strong { display: block; font-size: 15.5px; }
    header span { font-size: 13px; color: #4a5670; }
    .close { border: 0; background: transparent; width: 36px; height: 36px; border-radius: 8px; cursor: pointer;
      color: #4a5670; display: grid; place-items: center; }
    .close:hover { background: #f2f4f8; color: #18223a; }
    .log { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
    .msg { max-width: 88%; padding: 10px 13px; border-radius: 14px; white-space: pre-wrap; overflow-wrap: anywhere; font-size: 15px; }
    .user { align-self: flex-end; background: var(--c); color: #fff; border-bottom-right-radius: 4px; }
    .bot { align-self: flex-start; background: #f2f4f8; border-bottom-left-radius: 4px; }
    .cite { font-size: 11px; font-weight: 700; vertical-align: super; line-height: 0; color: var(--c); margin-left: 1px; }
    .sources { margin-top: 8px; padding-top: 8px; border-top: 1px solid #dde2ea; display: grid; gap: 4px; white-space: normal; }
    .sources summary { cursor: pointer; color: #4a5670; font-size: 13px; }
    .sources p { margin: 4px 0 4px 14px; color: #4a5670; font-size: 13px; }
    .note { font-size: 12.5px; color: #4a5670; margin-top: 6px; white-space: normal; }
    .handoff { display: block; width: fit-content; margin-top: 10px; padding: 7px 12px; border-radius: 999px; background: var(--c);
      color: #fff; text-decoration: none; font-weight: 700; font-size: 13.5px; white-space: normal; }
    .suggest { display: flex; flex-wrap: wrap; gap: 8px; }
    .suggest button { border: 1.5px solid var(--c); color: var(--c); background: #fff; border-radius: 999px;
      padding: 6px 12px; font: inherit; font-size: 13.5px; cursor: pointer; text-align: left; }
    .suggest button:hover { background: color-mix(in srgb, var(--c) 8%, #fff); }
    form { border-top: 1px solid #e3e7ee; padding: 10px; display: flex; gap: 8px; align-items: flex-end; }
    textarea { flex: 1; resize: none; border: 1px solid #c9d1de; border-radius: 10px; padding: 10px 12px;
      font: inherit; font-size: 15px; color: inherit; min-height: 44px; max-height: 120px; }
    textarea:focus-visible { outline: 2px solid var(--c); outline-offset: 1px; }
    .send { border: 0; background: var(--c); color: #fff; border-radius: 10px; padding: 0 16px; height: 44px;
      font: inherit; font-weight: 700; cursor: pointer; }
    .send:disabled { opacity: .5; cursor: progress; }
    .dots { display: inline-flex; gap: 4px; padding: 4px 0; }
    .dots i { width: 7px; height: 7px; border-radius: 50%; background: #8a94a8; animation: blink 1s infinite; }
    .dots i:nth-child(2) { animation-delay: .15s; } .dots i:nth-child(3) { animation-delay: .3s; }
    @keyframes blink { 0%, 80%, 100% { opacity: .3; } 40% { opacity: 1; } }
    .sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
    @media (prefers-reduced-motion: reduce) { .panel.opening { animation: none; } .dots i { animation: none; } }
    @media (max-width: 480px) {
      .wrap { right: 12px; bottom: 12px; }
      .panel { position: fixed; left: 8px; right: 8px; bottom: 82px; width: auto; height: min(72vh, 570px); }
    }`;

  const host = document.createElement("div");
  host.setAttribute("data-ai-support-widget", "");
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `
    <style>${CSS}</style>
    <div class="wrap">
      <section class="panel" role="dialog" aria-labelledby="w-title" hidden>
        <header>
          <div><strong id="w-title"></strong><span>Answers from our help pages</span></div>
          <button class="close" type="button" aria-label="Close chat">
            <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M4 4l10 10M14 4L4 14" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
          </button>
        </header>
        <div class="log" role="log" aria-live="polite"></div>
        <form>
          <label class="sr" for="w-q">Your question</label>
          <textarea id="w-q" rows="1" maxlength="500" placeholder="Ask a question"></textarea>
          <button class="send" type="submit">Send</button>
        </form>
      </section>
      <button class="bubble" type="button" aria-label="Open support chat" aria-expanded="false">
        <svg width="26" height="26" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3h11A2.5 2.5 0 0 1 20 5.5v8a2.5 2.5 0 0 1-2.5 2.5H10l-4.2 3.6c-.5.4-1.3.1-1.3-.6V16A2.5 2.5 0 0 1 4 13.5z" fill="currentColor"/></svg>
      </button>
    </div>`;
  document.body.append(host);

  const $ = (sel) => root.querySelector(sel);
  const wrap = $(".wrap"), panel = $(".panel"), log = $(".log"), form = $("form");
  const input = $("textarea"), send = $(".send"), bubble = $(".bubble");
  wrap.style.setProperty("--c", cfg.color);
  $("#w-title").textContent = cfg.company;

  const history = [];
  let busy = false;
  let greeted = false;

  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  };
  const scrollDown = () => { log.scrollTop = log.scrollHeight; };

  function openPanel(focus = true) {
    if (!panel.hidden) return;
    panel.hidden = false;
    panel.classList.add("opening");
    panel.addEventListener("animationend", () => panel.classList.remove("opening"), { once: true });
    bubble.setAttribute("aria-expanded", "true");
    bubble.setAttribute("aria-label", "Close support chat");
    if (!greeted) greet();
    if (focus) input.focus();
  }

  function closePanel() {
    panel.hidden = true;
    bubble.setAttribute("aria-expanded", "false");
    bubble.setAttribute("aria-label", "Open support chat");
    bubble.focus();
  }

  function greet() {
    greeted = true;
    log.append(el("div", "msg bot", `Hi! I answer questions from ${cfg.company}'s help pages. What can I help with?`));
    if (!cfg.suggestions.length) return;
    const box = el("div", "suggest");
    for (const q of cfg.suggestions) {
      const b = el("button", null, q);
      b.type = "button";
      b.addEventListener("click", () => { box.remove(); ask(q); });
      box.append(b);
    }
    log.append(box);
  }

  // Turn "[1]" markers into small superscript numbers, building DOM nodes (never innerHTML).
  function withCitations(text) {
    const frag = document.createDocumentFragment();
    for (const part of text.split(/(\[\d+\])/)) {
      if (/^\[\d+\]$/.test(part)) frag.append(el("span", "cite", part.slice(1, -1)));
      else if (part) frag.append(document.createTextNode(part));
    }
    return frag;
  }

  function showAnswer(answer, question) {
    const msg = el("div", "msg bot");
    msg.append(withCitations(answer.text));
    if (answer.sources && answer.sources.length) {
      const list = el("div", "sources");
      for (const s of answer.sources) {
        const details = el("details");
        details.append(el("summary", null, `[${s.n}] ${s.title}${s.section ? " › " + s.section : ""}`), el("p", null, s.snippet));
        list.append(details);
      }
      msg.append(list);
    }
    if (answer.mode === "offline") msg.append(el("div", "note", "Quoted straight from the help pages."));
    if (answer.handoff && cfg.email) {
      const link = el("a", "handoff", "Email the team");
      link.href = `mailto:${cfg.email}?subject=${encodeURIComponent("Question from the website")}&body=${encodeURIComponent(question)}`;
      msg.append(link);
    }
    log.append(msg);
  }

  async function ask(raw) {
    const question = raw.trim();
    if (!question || busy) return;
    busy = true;
    send.disabled = true;
    log.append(el("div", "msg user", question));
    const typing = el("div", "msg bot");
    typing.setAttribute("aria-label", "The assistant is typing");
    typing.innerHTML = '<span class="dots"><i></i><i></i><i></i></span>';
    log.append(typing);
    scrollDown();
    try {
      const res = await fetch(`${cfg.api}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history: history.slice(-6) }),
      });
      typing.remove();
      if (res.status === 429) {
        log.append(el("div", "msg bot", "You're sending messages quickly. Wait a minute, then try again."));
      } else if (!res.ok) {
        log.append(el("div", "msg bot", "That question couldn't be answered. Try rephrasing it in a shorter way."));
      } else {
        const answer = await res.json();
        showAnswer(answer, question);
        history.push({ role: "user", content: question }, { role: "assistant", content: answer.text });
      }
    } catch {
      typing.remove();
      log.append(el("div", "msg bot", "The assistant can't be reached. Check your connection and try again."));
    } finally {
      busy = false;
      send.disabled = false;
      scrollDown();
      input.focus();
    }
  }

  const autosize = () => { input.style.height = "auto"; input.style.height = `${Math.min(input.scrollHeight, 120)}px`; };
  form.addEventListener("submit", (e) => { e.preventDefault(); const q = input.value; input.value = ""; autosize(); ask(q); });
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });
  input.addEventListener("input", autosize);
  bubble.addEventListener("click", () => (panel.hidden ? openPanel() : closePanel()));
  $(".close").addEventListener("click", closePanel);
  root.addEventListener("keydown", (e) => { if (e.key === "Escape" && !panel.hidden) closePanel(); });
  window.addEventListener("ai-support:open", () => openPanel());

  if (cfg.open && matchMedia("(min-width: 900px)").matches) setTimeout(() => openPanel(false), 600);
})();
