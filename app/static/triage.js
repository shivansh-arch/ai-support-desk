// Triage dashboard: list of tickets on the left, the agent's decision on the right.
const LABELS = {
  category: {
    order_status: "Order status", refund_return: "Refund or return", damaged_wrong_item: "Damaged or wrong item",
    payment_billing: "Payment or billing", account_privacy: "Account or privacy", general_question: "General question",
    complaint: "Complaint", spam: "Spam", other: "Other",
  },
  action: { auto_reply: "Auto-reply", needs_review: "Needs review", escalate: "Escalate" },
  priority: { low: "Low", normal: "Normal", high: "High", urgent: "Urgent" },
  sentiment: { positive: "Positive", neutral: "Neutral", negative: "Negative", angry: "Angry" },
};
const MEANING = {
  auto_reply: "Safe to send the draft as it is.",
  needs_review: "A person checks the draft before it goes out.",
  escalate: "Goes to a senior person; the draft is only a starting point.",
};
const PRIMARY = { auto_reply: "Send reply", needs_review: "Approve and send", escalate: "Escalate" };
const DONE = {
  auto_reply: "Sent. This is a demo, so no email went out.",
  needs_review: "Approved and sent. This is a demo, so no email went out.",
  escalate: "Escalated to the senior team. This is a demo, so nobody was notified.",
};

const state = { tickets: [], results: new Map(), selectedId: null, busy: false, customCount: 0 };
const $ = (id) => document.getElementById(id);

function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== undefined && value !== null && value !== false) node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child !== null && child !== undefined && child !== false) node.append(child);
  }
  return node;
}

const nameFrom = (email) => email.split("@")[0].split(/[._-]+/).filter(Boolean)
  .map((p) => p[0].toUpperCase() + p.slice(1)).join(" ");

function renderList() {
  const list = $("tickets");
  list.replaceChildren(...state.tickets.map((t) => {
    const result = state.results.get(t.id);
    return h("li", {}, h("button", {
      class: "ticket-btn", type: "button", "aria-current": String(t.id === state.selectedId),
      onclick: () => select(t.id),
    },
    h("span", { class: "t-from" }, nameFrom(t.from_email)),
    result ? h("span", { class: `pill ${result.decision.action}` }, LABELS.action[result.decision.action]) : null,
    h("span", { class: "t-subject" }, t.subject || t.body.slice(0, 60))));
  }));
}

function select(id) {
  state.selectedId = id;
  renderList();
  renderDetail();
}

function fact(label, value) {
  return h("div", {}, h("dt", {}, label), h("dd", {}, value));
}

function callText(step) {
  if (step.tool === "lookup_order") return `lookup_order("${step.arguments.order_id ?? ""}")`;
  if (step.tool === "search_help_docs") return `search_help_docs("${step.arguments.query ?? ""}")`;
  return `${step.tool}(…)`;
}

function stepSummary(step) {
  if (step.tool === "submit_triage") return step.result === "accepted" ? "Decision submitted." : `Rejected: ${step.result}`;
  try {
    const data = JSON.parse(step.result);
    if (step.tool === "lookup_order") {
      if (data.error) return data.message;
      const eta = data.eta ? `, estimate ${data.eta}` : "";
      return `Found it: ${data.status.replaceAll("_", " ")}${eta}, total $${data.total}.`;
    }
    if (step.tool === "search_help_docs") {
      return data.length ? `Read: ${data.map((p) => p.section || p.title).join("; ")}.` : "Nothing relevant found.";
    }
  } catch { /* not JSON: show it raw */ }
  return step.result.slice(0, 160);
}

function renderResult(ticket, result) {
  const d = result.decision;
  const draft = h("textarea", { id: "draft", "aria-label": "Draft reply" });
  draft.value = d.draft_reply;
  const status = h("p", { class: "status-line", role: "status" });

  const notes = result.policy_notes.length
    ? h("aside", { class: "margin-notes", "aria-label": "Guardrails" },
        h("h3", {}, "Guardrails stepped in"),
        h("ul", {}, result.policy_notes.map((n) => h("li", {}, n))))
    : h("p", { class: "no-notes" }, "No guardrails were needed for this ticket.");

  const steps = result.trace.length
    ? h("section", { class: "steps", "aria-label": "Agent steps" },
        h("h3", {}, "What the agent did"),
        h("ol", {}, result.trace.map((s) => h("li", {}, h("code", {}, callText(s)), " ", h("span", { class: "step-result" }, stepSummary(s))))))
    : null;

  return h("div", { class: "verdict" },
    h("p", { class: `verdict-action ${d.action}` }, LABELS.action[d.action]),
    h("p", { class: "verdict-reason" }, `${MEANING[d.action]} ${d.reason}`),
    h("dl", { class: "facts" },
      fact("Category", LABELS.category[d.category]),
      fact("Priority", LABELS.priority[d.priority]),
      fact("Sentiment", LABELS.sentiment[d.sentiment]),
      fact("Order", d.order_id || "None mentioned"),
      fact("Decided by", result.mode === "agent" ? "AI agent" : "Keyword rules")),
    notes,
    steps,
    h("section", { class: "draft", "aria-label": "Draft reply" },
      h("h3", {}, "Draft reply"),
      draft,
      h("div", { class: "actions" },
        h("button", { class: "button", type: "button", onclick: () => { status.textContent = DONE[d.action]; } }, PRIMARY[d.action]),
        h("button", { class: "button secondary", type: "button", onclick: () => { state.results.delete(ticket.id); run(ticket); } }, "Run triage again")),
      status));
}

function renderDetail(error) {
  const detail = $("detail");
  const ticket = state.tickets.find((t) => t.id === state.selectedId);
  if (!ticket) {
    detail.replaceChildren(h("p", { class: "empty" }, "Pick a ticket to see how the agent handles it."));
    return;
  }
  const result = state.results.get(ticket.id);
  // replaceChildren() would print a null child as the text "null", so drop empty slots first.
  detail.replaceChildren(...[
    h("div", { class: "ticket-head" },
      h("h2", {}, ticket.subject || "(no subject)"),
      h("p", { class: "ticket-meta" }, `${ticket.id}, from ${ticket.from_email}`)),
    h("p", { class: "ticket-body" }, ticket.body),
    error ? h("p", { class: "error-line", role: "alert" }, error) : null,
    result ? renderResult(ticket, result)
      : h("div", { class: "run" }, h("button", {
          class: "button", type: "button", id: "run", disabled: state.busy,
          onclick: () => run(ticket),
        }, state.busy ? "Triaging…" : "Triage this ticket")),
  ].filter(Boolean));
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function triageRequest(ticket) {
  for (let attempt = 0; attempt < 3; attempt += 1) {
    const res = await fetch("/api/triage", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(ticket),
    });
    if (res.status === 429) { await sleep(20000); continue; }
    if (!res.ok) throw new Error(`The server rejected this ticket (HTTP ${res.status}). Check the fields and try again.`);
    return res.json();
  }
  throw new Error("Too many requests in a row. Wait a minute, then run it again.");
}

async function run(ticket) {
  if (state.busy) return;
  state.busy = true;
  renderDetail();
  let error;
  try {
    state.results.set(ticket.id, await triageRequest(ticket));
  } catch (err) {
    error = err.message;
  } finally {
    state.busy = false;
    renderList();
    if (state.selectedId === ticket.id) renderDetail(error);
  }
}

async function triageAll() {
  if (state.busy) return;
  const button = $("triage-all");
  const pending = state.tickets.filter((t) => !state.results.has(t.id));
  button.disabled = true;
  state.busy = true;
  try {
    for (const [i, ticket] of pending.entries()) {
      button.textContent = `Triaging ${i + 1} of ${pending.length}…`;
      try { state.results.set(ticket.id, await triageRequest(ticket)); } catch { /* keep going */ }
      renderList();
      if (state.selectedId === ticket.id) renderDetail();
    }
  } finally {
    state.busy = false;
    button.disabled = false;
    button.textContent = "Triage all tickets";
    renderDetail();
  }
}

$("triage-all").addEventListener("click", triageAll);

$("new-ticket").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = new FormData(event.target);
  state.customCount += 1;
  const ticket = {
    id: `T-${String(100 + state.customCount)}`,
    from_email: String(form.get("from_email")).trim(),
    subject: String(form.get("subject") || "").trim(),
    body: String(form.get("body")).trim(),
  };
  state.tickets.unshift(ticket);
  event.target.reset();
  select(ticket.id);
  run(ticket);
});

(async function init() {
  try {
    const health = await (await fetch("/api/health")).json();
    $("mode").textContent = health.llm
      ? "The AI agent is on. Each ticket takes a few seconds."
      : "Offline mode: keyword rules make the calls. Add an LLM key to switch the AI agent on.";
  } catch {
    $("mode").textContent = "The server can't be reached. Start it and reload the page.";
  }
  try {
    state.tickets = await (await fetch("/api/tickets")).json();
  } catch {
    state.tickets = [];
  }
  state.selectedId = state.tickets[0]?.id ?? null;
  renderList();
  renderDetail();
})();
