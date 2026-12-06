import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity, BookOpen, ChevronDown, CircleHelp, CreditCard,
  FlaskConical, Layers3, MessageSquare, PanelLeft, Plus, ReceiptText, RotateCcw, ScanLine, ShieldCheck,
  Send, Sparkles, TicketCheck, Trash2, TrendingUp,
} from "lucide-react";
import "./styles.css";

const scenarios = {
  fee: ReceiptText,
  dispute: ScanLine,
  limit: TrendingUp,
  coverage: CircleHelp,
  draft: ShieldCheck,
};

const quickQuestions = [
  ["Annual fee", "Check if my fee was waived", "Was my annual fee waived?", ReceiptText],
  ["Interest rate", "See my card's monthly rate", "What's my card interest rate?", TrendingUp],
];
const feeFollowups = [
  ["Fee-waiver progress", "See how much more spend would qualify", "How much further to qualify for the waiver?", ReceiptText],
  ["Available credit", "Check what the assistant can verify", "How much can I charge right now?", CreditCard],
];

const faultOptions = {
  normal: "Normal operation",
  timeout: "Account lookup timeout",
  retrieval_miss: "Policy retrieval miss",
  model_down: "Model unavailable",
};

const steps = {
  conversation: "Conversation",
  get_account_state: "Account lookup",
  retrieval: "Hybrid policy search",
  classification: "Intent classification",
  policy_precedence: "Policy precedence",
  grounding: "Evidence check",
  raise_service_request: "Service request",
};

async function request(path, options) {
  const result = await fetch(path, options).catch(() => {
    throw new Error("I couldn't reach the card assistant. Please try again.");
  });
  if (!result.ok) {
    const body = await result.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : "The service couldn't complete your request.");
  }
  return result.json();
}

const progressText = {
  account: "Account check complete…",
  retrieve: "Policy search complete…",
  interpret: "Checking the proposed answer…",
  submit_request: "Service request recorded…",
  validate: "Evidence checked…",
};

async function streamChat(payload, onProgress) {
  const response = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).catch(() => { throw new Error("I couldn't reach the card assistant. Please try again."); });
  if (!response.ok || !response.body) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : "I couldn't complete this turn.");
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.type === "complete") return event.turn;
        if (event.type === "error") throw new Error(event.message);
        if (progressText[event.stage]) onProgress(progressText[event.stage]);
      }
    }
    throw new Error("The response was interrupted. You can retry this turn.");
  } finally {
    reader.releaseLock();
  }
}

function Select({ children, ...props }) {
  return <div className="select-wrap">
    <select {...props}>{children}</select>
    <ChevronDown size={15} aria-hidden="true" />
  </div>;
}

function SidePanel({ config, customer, onCustomer, activeScenario, onScenario, onReset, busy, open,
  recent, conversationId, onOpenConversation, onRequestDelete, historyError }) {
  return <aside className="sidebar" data-open={open}>
    <button className="new-chat" onClick={onReset} disabled={busy}><Plus size={17} /> New conversation</button>
    <div className="sidebar-group">
      <p className="section-label">Recent conversations</p>
      {historyError && <p role="status" className="metadata error-text">{historyError}</p>}
      {customer && !recent.length && !historyError && <p className="metadata">No saved conversations.</p>}
      <nav aria-label="Recent conversations" className="recent-list">
        {recent.map((thread) => <div key={thread.id} className="history-row">
          <button className="scenario history-item"
            aria-current={conversationId === thread.id ? "true" : undefined}
            onClick={() => onOpenConversation(customer, thread.id)} disabled={busy}>
            <MessageSquare size={16} /><span title={thread.title}>{thread.title}</span>
          </button>
          <button className="history-delete" aria-label={"Delete conversation " + thread.title}
            title="Delete conversation" onClick={() => onRequestDelete({ ...thread, owner: customer })} disabled={busy}>
            <Trash2 size={16} aria-hidden="true" />
          </button>
        </div>)}
      </nav>
    </div>
    <div className="sidebar-group">
      <label className="section-label" htmlFor="customer">Demo customer</label>
      <Select id="customer" value={customer} onChange={(event) => onCustomer(event.target.value)} disabled={busy || !config}>
        {!config && <option value="">Loading customers…</option>}
        {config?.customers.map(({ id, product }) => <option key={id} value={id}>{id} · {product}</option>)}
      </Select>
    </div>
    <div className="sidebar-group">
      <p className="section-label">Demo scenarios</p>
      <nav aria-label="Demo scenarios">
        {config?.scenarios.map((scenario) => {
          const Icon = scenarios[scenario.id] || CircleHelp;
          return <button key={scenario.id} className="scenario" aria-pressed={activeScenario === scenario.id}
            onClick={() => onScenario(scenario)} disabled={busy}>
            <Icon size={18} /> <span>{scenario.label}</span>
          </button>;
        })}
      </nav>
    </div>
  </aside>;
}

function setConversationUrl(customer, conversationId) {
  const url = new URL(window.location.href);
  url.searchParams.set("customer", customer);
  if (conversationId) url.searchParams.set("chat", conversationId);
  else url.searchParams.delete("chat");
  window.history.replaceState(null, "", url);
}

function DeleteConversationDialog({ target, onCancel, onConfirm, busy, error }) {
  const dialog = useRef(null);
  useEffect(() => {
    dialog.current.showModal();
  }, []);
  return <dialog ref={dialog} className="delete-dialog" aria-labelledby="delete-title"
    aria-describedby="delete-description" onCancel={(event) => { event.preventDefault(); if (!busy) onCancel(); }}>
    <h2 id="delete-title">Delete this conversation?</h2>
    <p id="delete-description">This permanently deletes the saved messages in “{target.title}”.</p>
    <p>Service requests created in the chat stay in the service queue.</p>
    {error && <p className="error-text" role="alert">{error}</p>}
    <div className="dialog-actions">
      <button className="dialog-cancel" autoFocus disabled={busy} onClick={onCancel}>Cancel</button>
      <button className="dialog-delete" disabled={busy} onClick={onConfirm}>{busy ? "Deleting…" : "Delete chat"}</button>
    </div>
  </dialog>;
}

function Receipt({ receipt, slaLabel }) {
  const days = receipt.sla_hours / 24;
  const target = slaLabel ?? (receipt.sla_hours >= 24
    ? `${days} working ${days === 1 ? "day" : "days"}` : `${receipt.sla_hours} hours`);
  return <div className="receipt">
    <TicketCheck size={20} />
    <div>
      <strong>Service request recorded</strong>
      <p>{receipt.queue} · {target}</p>
      <code>{receipt.request_id}</code>
    </div>
  </div>;
}

function QuickQuestions({ onAsk, disabled, questions = quickQuestions }) {
  return <div className="quick-questions">
    {questions.map(([title, description, question, Icon]) => (
      <button key={title} disabled={disabled} onClick={() => onAsk(question)}>
        <Icon size={19} className="quick-icon" />
        <span><strong>{title}</strong><small>{description}</small></span>
      </button>
    ))}
  </div>;
}

function Turn({ turn, selected, onInspect }) {
  const { response, question } = turn;
  const { service_request: receipt, service_requests, claims, sources } = response || {};
  const receipts = service_requests ?? (receipt ? [receipt] : []);
  const hasAcceptedDraft = Boolean(response?.message && turn.trace?.events?.some(
    (event) => event.stage === "answer_generation" && event.decision === "accepted"
  ));
  return <article className="turn">
    <div className="question">{question}</div>
    <div className="answer-row">
      <div className="assistant-icon"><Sparkles size={17} /></div>
      <div className="answer">
        <div className="speaker">Card assistant</div>
        {turn.error && <p className="error-text">{turn.error}</p>}
        {response?.message && <p>{response.message}</p>}
        {claims?.filter((claim) => !claim.citations.some((id) => id.startsWith("raise_service_request:receipt"))).map((claim, index) => (
          <div className="claim" key={index}>
            {!hasAcceptedDraft && claim.text.trim() !== response?.message?.trim() && <p>{claim.text}</p>}
            {claim.citations.filter((id) => sources[id]?.kind === "policy").map((id) => (
              <button className="citation" title="Inspect policy source" key={id}
                onClick={() => onInspect(turn, "sources", id)}><BookOpen size={13} />{id}</button>
            ))}
          </div>
        ))}
        {receipts.map((item) => <Receipt key={item.request_id} receipt={item}
          slaLabel={sources?.[`raise_service_request:receipt:${item.request_id}`]?.sla_label} />)}
        {turn.trace && <button className={selected ? "inspect-button selected" : "inspect-button"}
          onClick={() => onInspect(turn, "activity")}><Activity size={14} /> Inspect this turn</button>}
      </div>
    </div>
  </article>;
}

function Evidence({ response, sourceId }) {
  const sources = Object.entries(response?.sources || {});
  if (!sources.length) {
    return <div className="panel-empty"><BookOpen size={21} /><p>Policy passages and verified account facts will appear here when used in a reply.</p></div>;
  }
  return <div className="sources">
    {sources.map(([id, item]) => {
      const field = item.field === "vulnerable_flag" ? "Account safeguard" : item.field?.replaceAll("_", " ");
      return <details key={id} className="source" open={id === sourceId}>
        <summary><span>{item.kind === "policy" ? id : field}</span><ChevronDown size={15} /></summary>
        {item.kind === "policy" ? <div>
          <span className="metadata">Policy version {item.version.replace(/^Version:?\s+/i, "")}</span>
          <p>{item.excerpt}</p>
        </div>
          : <p>{String(item.value ?? (id === "raise_service_request:receipt"
            ? response.service_request?.request_id : "Verified account evidence"))}</p>}
      </details>;
    })}
  </div>;
}

function ActivityPanel({ trace }) {
  if (!trace) return <div className="panel-empty"><Activity size={21} /><p>Run a question to inspect retrieval results, tool calls, and timings.</p></div>;
  const tokens = trace.input_tokens == null || trace.output_tokens == null ? "—" : trace.input_tokens + trace.output_tokens;
  return <div className="activity">
    <div className="metrics">
      <div><span>Latency</span><strong>{Math.round(trace.latency_ms)} ms</strong></div>
      <div><span>Tokens</span><strong>{tokens}</strong></div>
    </div>
    <ol className="steps">
      {trace.events.map((event, index) => <li key={index}>
        <div className="step-heading"><span>{steps[event.stage] || event.stage}</span>
          {event.latency_ms != null && <small>{Math.round(event.latency_ms)} ms</small>}</div>
        {event.error && <p className="error-text">{event.error.replace(/([a-z])([A-Z])/g, "$1 $2")}</p>}
        {event.engine && <p>{event.intent} · {event.engine.replaceAll("_", " ")}</p>}
        {event.model_intent && <p>Model suggested {event.model_intent}. The workflow used {event.intent}.</p>}
        {event.stage === "retrieval" && <details>
          <summary>Search rankings</summary>
          {[["Combined", "passages"], ["BM25", "keyword_matches"], ["Chroma", "semantic_matches"],
            ["Excluded drafts", "rejected_documents"]].map(([label, key]) => (
            <div className="search-rank" key={key}><strong>{label}</strong><p>{event[key].slice(0, 5).join(", ") || "None"}</p></div>
          ))}
        </details>}
        {event.stage === "policy_precedence" && <details>
          <summary>Compare policy excerpts</summary>
          <p>{event.governing} governs over {event.superseded_for_this_rule}.</p>
          {event.passages.map((passage) => <p key={passage}>{passage}</p>)}
        </details>}
      </li>)}
    </ol>
    <p className="metadata">Prompt {trace.prompt_version} · {trace.trace_id.slice(0, 10)}</p>
  </div>;
}

function Inspector({ turn, tab, setTab, sourceId, fault, setFault, onRetry, busy, open, panelRef }) {
  return <aside className="inspector" data-open={open} aria-label="Evidence and trace" ref={panelRef}>
    <div className="inspector-title"><Layers3 size={19} /><h2>Evidence &amp; trace</h2></div>
    <div className="tabs" aria-label="Inspector views">
      <button aria-pressed={tab === "sources"} onClick={() => setTab("sources")}>Sources</button>
      <button aria-pressed={tab === "activity"} onClick={() => setTab("activity")}>Activity</button>
    </div>
    {tab === "sources" ? <Evidence response={turn?.response} sourceId={sourceId} /> : <ActivityPanel trace={turn?.trace} />}
    <div className="simulation">
      <label htmlFor="fault" className="section-label"><FlaskConical size={15} /> Test a failure</label>
      <Select id="fault" value={fault} onChange={(event) => setFault(event.target.value)} disabled={busy}>
        {Object.entries(faultOptions).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
      </Select>
      {turn && <button className="retry" onClick={() => onRetry(turn)} disabled={busy}>
        <RotateCcw size={14} /> Retry in normal mode
      </button>}
    </div>
  </aside>;
}

function App() {
  const [config, setConfig] = useState(null);
  const [configError, setConfigError] = useState("");
  const [customer, setCustomer] = useState("");
  const [conversationId, setConversationId] = useState(null);
  const [turns, setTurns] = useState([]);
  const [pending, setPending] = useState(null);
  const [recent, setRecent] = useState({ customer: "", items: [] });
  const [historyError, setHistoryError] = useState("");
  const [historyRevision, setHistoryRevision] = useState(0);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState("");
  const [draft, setDraft] = useState("");
  const [fault, setFault] = useState("normal");
  const [activeScenario, setActiveScenario] = useState(null);
  const [selected, setSelected] = useState(null);
  const [tab, setTab] = useState("sources");
  const [sourceId, setSourceId] = useState(null);
  const [controlsOpen, setControlsOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const inFlight = useRef(false);
  const tail = useRef(null);
  const inspectorPanel = useRef(null);
  const activeCustomer = config?.customers.find(({ id }) => id === customer);
  const selectedTurn = turns.find(({ id }) => id === selected) ?? turns.at(-1);
  const latestTurn = turns.at(-1);
  const feeClarification = latestTurn?.topic === "annual" && latestTurn.trace?.events.some(
    (event) => ["fee_clarify", "clarify_fee_followup"].includes(event.intent),
  );
  const busy = !!pending || loadingHistory || deleting;

  useEffect(() => {
    request("/api/demo").then((data) => {
      const query = new URLSearchParams(window.location.search);
      const requestedCustomer = data.customers.find(({ id }) => id === query.get("customer"));
      const currentCustomer = requestedCustomer?.id ?? data.customers[0]?.id ?? "";
      setConfig(data);
      setCustomer(currentCustomer);
      if (requestedCustomer && query.get("chat")) void openConversation(currentCustomer, query.get("chat"));
    }).catch((error) => setConfigError(error.message));
  }, []);

  useEffect(() => {
    if (!customer) return;
    const controller = new AbortController();
    request("/api/conversations?" + new URLSearchParams({ customer_id: customer }), { signal: controller.signal })
      .then((items) => {
        if (!controller.signal.aborted) setRecent({ customer, items });
      })
      .catch((error) => {
        if (!controller.signal.aborted) setHistoryError(error.message);
      });
    return () => controller.abort();
  }, [customer, historyRevision]);

  useEffect(() => {
    if (turns.length || pending) tail.current?.scrollIntoView({ block: "nearest" });
  }, [turns, pending]);

  useEffect(() => {
    if (inspectorOpen && window.matchMedia("(max-width: 860px)").matches) {
      inspectorPanel.current?.scrollIntoView({ block: "start" });
    }
  }, [inspectorOpen]);

  function clearConversation() {
    setTurns([]);
    setConversationId(null);
    setSelected(null);
    setSourceId(null);
    setDraft("");
    setActiveScenario(null);
  }

  function changeCustomer(value) {
    setCustomer(value);
    setHistoryError("");
    clearConversation();
    setConversationUrl(value, null);
  }

  function startConversation() {
    clearConversation();
    setConversationUrl(customer, null);
    setControlsOpen(false);
  }

  async function openConversation(owner, id) {
    if (inFlight.current) return;
    inFlight.current = true;
    setLoadingHistory(true);
    setHistoryError("");
    try {
      const thread = await request("/api/conversations/" + encodeURIComponent(id) + "?" +
        new URLSearchParams({ customer_id: owner }));
      clearConversation();
      setConversationId(id);
      setTurns(thread.turns);
      setConversationUrl(owner, id);
      setControlsOpen(false);
    } catch (error) {
      setHistoryError(error.message);
      setControlsOpen(true);
    } finally {
      setLoadingHistory(false);
      inFlight.current = false;
    }
  }

  async function deleteConversation() {
    if (!deleteTarget || inFlight.current) return;
    inFlight.current = true;
    setDeleting(true);
    setDeleteError("");
    const { id, owner } = deleteTarget;
    try {
      await request("/api/conversations/" + encodeURIComponent(id) + "?" +
        new URLSearchParams({ customer_id: owner }), { method: "DELETE" });
      setRecent((list) => ({ ...list, items: list.items.filter((thread) => thread.id !== id) }));
      setHistoryRevision((revision) => revision + 1);
      if (conversationId === id) {
        clearConversation();
        setConversationUrl(customer, null);
      }
      setDeleteTarget(null);
    } catch (error) {
      setDeleteError(error.message);
    } finally {
      setDeleting(false);
      inFlight.current = false;
    }
  }

  async function send(question, options = {}) {
    const message = question.trim();
    const requestCustomer = options.customer ?? customer;
    if (!message || !requestCustomer || inFlight.current) return;
    inFlight.current = true;
    const threadId = (requestCustomer === customer ? conversationId : null) ?? crypto.randomUUID();
    const turn = { id: options.turnId ?? crypto.randomUUID(), question: message };
    setConversationId(threadId);
    setHistoryError("");
    setDraft("");
    setPending(turn);
    try {
      const result = await streamChat({
        question: message, customer_id: requestCustomer, conversation_id: threadId,
        turn_id: turn.id, retry_of: options.retryOf, fault: options.fault ?? fault,
      }, (status) => setPending((current) => current ? { ...current, status } : current));
      Object.assign(turn, result);
      setConversationUrl(requestCustomer, threadId);
      setHistoryRevision((revision) => revision + 1);
    } catch (error) {
      turn.error = error.message;
    } finally {
      setTurns((current) => current.some((item) => item.id === turn.id)
        ? current.map((item) => item.id === turn.id ? turn : item) : [...current, turn]);
      setSelected(turn.id);
      setPending(null);
      inFlight.current = false;
    }
  }

  function runScenario(scenario) {
    if (scenario.customer_id !== customer) changeCustomer(scenario.customer_id);
    setActiveScenario(scenario.id);
    setControlsOpen(false);
    void send(scenario.question, { customer: scenario.customer_id });
  }

  function retry(turn) {
    setFault("normal");
    void send(turn.question, { turnId: turn.error ? turn.id : undefined,
      retryOf: turn.error ? undefined : turn.id, fault: "normal" });
  }

  function inspect(turn, pane, source = null) {
    setSelected(turn.id);
    setTab(pane);
    setSourceId(source);
    setInspectorOpen(true);
    if (inspectorOpen && window.matchMedia("(max-width: 860px)").matches) {
      inspectorPanel.current?.scrollIntoView({ block: "start" });
    }
  }

  function submit(event) {
    event.preventDefault();
    void send(draft);
  }

  return <div className="workspace">
    <header className="topbar">
      <div className="brand"><span className="brand-mark"><CreditCard size={20} /></span><strong>Card Service Desk</strong></div>
      <div className="topbar-controls">
        <span className="demo-marker"><span /> Synthetic data</span>
        <button className="mobile-control" aria-label="Show demo controls" aria-expanded={controlsOpen}
          onClick={() => setControlsOpen(!controlsOpen)}><PanelLeft size={19} /></button>
        <button className="mobile-control" aria-label="Show evidence and trace" aria-expanded={inspectorOpen}
          onClick={() => setInspectorOpen(!inspectorOpen)}><Layers3 size={19} /></button>
      </div>
    </header>
    <div className="layout">
      <SidePanel config={config} customer={customer} onCustomer={changeCustomer} onScenario={runScenario}
        activeScenario={activeScenario} onReset={startConversation} busy={busy} open={controlsOpen}
        recent={recent.customer === customer ? recent.items : []} conversationId={conversationId}
        onOpenConversation={openConversation} historyError={historyError}
        onRequestDelete={(target) => { setDeleteError(""); setDeleteTarget(target); }} />
      <main className="conversation" aria-label="Card assistant chat">
        <div className="conversation-heading">
          <h1>Conversation</h1>
          {activeCustomer && <span className="customer-tag">{activeCustomer.id} · {activeCustomer.product}</span>}
        </div>
        <div className="chat-scroll" role="log" aria-label="Conversation messages" aria-live="polite">
          {loadingHistory && <p className="metadata">Loading conversation…</p>}
          {!turns.length && !busy && <div className="welcome">
            <div className="welcome-icon"><Sparkles size={26} /></div>
            <h2>{activeCustomer?.first_name
              ? <>Hi, {activeCustomer.first_name}. How can I help?</>
              : "How can I help with your card?"}</h2>
            <p>Ask about fees, a transaction, or your credit limit.</p>
            <QuickQuestions disabled={!config} onAsk={send} />
            {configError && <p role="alert" className="error-text">{configError}</p>}
          </div>}
          {turns.map((turn) => <Turn key={turn.id} turn={turn} selected={turn.id === selectedTurn?.id} onInspect={inspect} />)}
          {!pending && ["conversation", "clarify"].includes(latestTurn?.response?.outcome) &&
            <QuickQuestions onAsk={send} questions={feeClarification ? feeFollowups : quickQuestions} />}
          {pending && <article className="turn">
            <div className="question">{pending.question}</div>
            <div className="answer-row"><div className="assistant-icon"><Sparkles size={17} /></div>
              <div className="answer pending-text">{pending.status ?? "Looking into that…"}</div>
            </div>
          </article>}
          <div ref={tail} />
        </div>
        <form className="composer" onSubmit={submit}>
          <textarea aria-label="Ask about your card" placeholder="Ask about your card…" rows={1}
            value={draft} maxLength={2000} onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                void send(draft);
              }
            }} />
          <button type="submit" aria-label="Send message" disabled={!draft.trim() || !customer || busy}><Send size={18} /></button>
        </form>
      </main>
      <Inspector turn={selectedTurn} tab={tab} setTab={setTab} sourceId={sourceId} fault={fault} setFault={setFault}
        onRetry={retry} busy={busy} open={inspectorOpen} panelRef={inspectorPanel} />
    </div>
    {deleteTarget && <DeleteConversationDialog target={deleteTarget} busy={deleting} error={deleteError}
      onCancel={() => setDeleteTarget(null)} onConfirm={deleteConversation} />}
  </div>;
}

createRoot(document.getElementById("root")).render(<App />);
