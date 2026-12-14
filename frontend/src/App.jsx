import { useEffect, useState } from "react";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

const TERMINAL_STATUSES = new Set([
  "awaiting_approval",
  "waiting_approval",
  "submitted",
  "failed",
  "completed",
]);

const GRAPH_NODES = [
  { id: "ingest", label: "Ingest", detail: "Loading claim documents" },
  { id: "classify", label: "Classify", detail: "Classifying denial reason" },
  { id: "retrieve", label: "Retrieve", detail: "Searching policy clauses" },
  { id: "draft", label: "Draft", detail: "Drafting appeal letter" },
  { id: "critique", label: "Critique", detail: "Checking draft quality" },
  { id: "interrupt_review", label: "Review", detail: "Waiting for user review" },
  { id: "submit", label: "Submit", detail: "Submitting appeal" },
];

const DOC_TYPES = [
  {
    key: "denial",
    title: "1. Denial Letter",
    hint: "Paste denial text/JSON or upload a PDF to inspect first.",
    placeholder: "Paste denial text or JSON...",
  },
  {
    key: "eob",
    title: "2. EOB Document",
    hint: "Paste EOB text/JSON or upload a PDF to inspect first.",
    placeholder: "Paste EOB text or JSON...",
  },
  {
    key: "policy",
    title: "3. Policy Document",
    hint: "Paste policy text/JSON or upload a PDF to inspect first.",
    placeholder: "Paste policy text or JSON...",
  },
];

const STYLES = `
* {
  box-sizing: border-box;
}

body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: #f4f5f7;
  color: #1c222b;
  line-height: 1.45;
}

.page {
  max-width: 1360px;
  margin: 0 auto;
  padding: 20px;
}

.topbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding-bottom: 14px;
  border-bottom: 1px solid #d7dce3;
}

.topbar h1 {
  margin: 0;
  font-size: 20px;
}

.status-banner {
  margin-top: 14px;
  padding: 10px 12px;
  border-radius: 6px;
  background: #e9eef8;
  border: 1px solid #c6d4f0;
  font-size: 14px;
}

.grid-3 {
  display: grid;
  grid-template-columns: 1fr;
  gap: 18px;
  margin-top: 18px;
}

@media (min-width: 1050px) {
  .grid-3 {
    grid-template-columns: 1fr 0.85fr 1.25fr;
    align-items: start;
  }
}

.col {
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-width: 0;
}

.card {
  background: #ffffff;
  border: 1px solid #d7dce3;
  border-radius: 8px;
  padding: 16px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 8px;
  margin-bottom: 6px;
}

.card h2,
.card h3 {
  margin: 0;
  font-size: 16px;
}

.hint {
  margin: 0 0 10px;
  font-size: 13px;
  color: #5a6472;
}

textarea.doc-input {
  width: 100%;
  min-height: 92px;
  padding: 10px;
  border: 1px solid #b8c0cc;
  border-radius: 6px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12.5px;
  resize: vertical;
}

textarea.letter-input {
  width: 100%;
  min-height: 360px;
  padding: 12px;
  border: 1px solid #b8c0cc;
  border-radius: 6px;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 14.5px;
  line-height: 1.6;
  resize: vertical;
}

textarea.letter-input:disabled {
  background: #f0f2f5;
  color: #3b4350;
}

.doc-footer {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 10px;
  font-size: 12.5px;
}

.saved-tag {
  font-size: 12px;
  color: #1b6b3a;
  background: #e4f4ea;
  padding: 2px 8px;
  border-radius: 999px;
  font-weight: 600;
}

button {
  padding: 7px 12px;
  border-radius: 6px;
  border: 1px solid #b8c0cc;
  background: #ffffff;
  color: #1c222b;
  font-size: 13.5px;
  cursor: pointer;
}

button:hover:not(:disabled) {
  background: #f2f4f7;
}

button:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

button.primary {
  background: #2447c7;
  border-color: #2447c7;
  color: #ffffff;
  font-weight: 600;
}

button.primary:hover:not(:disabled) {
  background: #1c39a3;
}

button.full-width {
  width: 100%;
  padding: 10px 14px;
}

.timeline {
  list-style: none;
  margin: 12px 0 14px;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.step-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding: 8px 10px;
  border-radius: 6px;
  border: 1px solid #e2e6ec;
  background: #fafbfc;
  font-size: 13px;
}

.step-row.done {
  border-color: #b7dfc6;
  background: #f2fbf5;
}

.step-row.active {
  border-color: #9cb4f0;
  background: #eef3ff;
  font-weight: 600;
}

.step-row.waiting {
  border-color: #ecc87a;
  background: #fff9eb;
  font-weight: 600;
}

.step-row.failed {
  border-color: #e5a39e;
  background: #fdf2f1;
}

.step-sub {
  font-size: 11.5px;
  font-weight: 400;
  color: #5a6472;
}

.step-badge {
  font-size: 12px;
  white-space: nowrap;
}

.submit-row {
  display: flex;
  justify-content: flex-end;
  margin-top: 10px;
}
`;

function getStepStatus(stepId, appeal) {
  if (!appeal) return "pending";
  const completed = new Set(appeal.completed_nodes || []);
  const current = appeal.current_node;
  const status = appeal.status;

  if (status === "submitted" && stepId === "submit") return "done";
  if (completed.has(stepId)) return "done";
  if (status === "failed" && current === stepId) return "failed";
  if (
    (status === "awaiting_approval" || status === "waiting_approval") &&
    stepId === "interrupt_review"
  ) {
    return "waiting";
  }
  if (current === stepId) return "active";
  return "pending";
}

function stepLabelText(state) {
  if (state === "done") return "✓ Done";
  if (state === "active") return "• Running";
  if (state === "waiting") return "• Review";
  if (state === "failed") return "✕ Failed";
  return "Pending";
}

export default function App() {
  const [tenantId, setTenantId] = useState(() => crypto.randomUUID());

  const [texts, setTexts] = useState({
    denial: "",
    eob: "",
    policy: "",
  });

  const [docIds, setDocIds] = useState({
    denial: "",
    eob: "",
    policy: "",
  });

  const [docBusy, setDocBusy] = useState(null);
  const [isSubmittingAppeal, setIsSubmittingAppeal] = useState(false);

  const [appeal, setAppeal] = useState(null);
  const [draft, setDraft] = useState("");
  const [message, setMessage] = useState("");

  function newSession() {
    setTenantId(crypto.randomUUID());
    setTexts({ denial: "", eob: "", policy: "" });
    setDocIds({ denial: "", eob: "", policy: "" });
    setDocBusy(null);
    setAppeal(null);
    setDraft("");
    setIsSubmittingAppeal(false);
    setMessage("Started new session.");
  }

  function updateText(docType, value) {
    setTexts((prev) => ({ ...prev, [docType]: value }));
  }

  async function saveTextDoc(docType) {
    const content = texts[docType];
    setMessage("");
    setDocBusy(`${docType}:saving`);

    try {
      const res = await fetch(`${API}/docs`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Tenant-ID": tenantId,
        },
        body: JSON.stringify({
          doc_type: docType,
          source_name: `${docType}_input.txt`,
          content,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        setMessage(`Error: ${data.detail || "Could not save document"}`);
        return;
      }

      setDocIds((prev) => ({ ...prev, [docType]: data.id }));
      setMessage(`Saved ${docType} document.`);
    } catch (err) {
      setMessage(`Network error saving ${docType}: ${err.message}`);
    } finally {
      setDocBusy(null);
    }
  }

  async function loadPdfIntoTextBox(docType, file) {
    if (!file) return;
    setMessage("");
    setDocBusy(`${docType}:ocr`);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch(`${API}/docs/ocr`, {
        method: "POST",
        headers: { "X-Tenant-ID": tenantId },
        body: formData,
      });

      const data = await res.json();
      if (!res.ok) {
        setMessage(`Error: ${data.detail || "Could not OCR PDF"}`);
        return;
      }

      updateText(docType, data.extracted_text || "");
      setMessage(`Loaded text from ${data.filename} into ${docType} box for review.`);
    } catch (err) {
      setMessage(`Network error reading PDF: ${err.message}`);
    } finally {
      setDocBusy(null);
    }
  }

  async function handleStartAppeal() {
    if (!docIds.denial || !docIds.eob || !docIds.policy || isSubmittingAppeal) {
      return;
    }

    setMessage("");
    setDraft("");
    setAppeal(null);
    setIsSubmittingAppeal(true);

    try {
      const res = await fetch(`${API}/appeal/start`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Tenant-ID": tenantId,
        },
        body: JSON.stringify({
          denial_id: docIds.denial,
          eob_id: docIds.eob,
          policy_id: docIds.policy,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        setMessage(`Error starting appeal: ${data.detail || "Request failed"}`);
        setIsSubmittingAppeal(false);
        return;
      }

      setAppeal(data);
      setMessage("Appeal queued. Waiting for workflow to start...");
    } catch (err) {
      setMessage(`Network error starting appeal: ${err.message}`);
      setIsSubmittingAppeal(false);
    }
  }

  useEffect(() => {
    if (!appeal?.appeal_id || TERMINAL_STATUSES.has(appeal.status)) {
      setIsSubmittingAppeal(false);
      return;
    }

    let cancelled = false;
    const startedAt = Date.now();
    const MAX_POLL_MS = 180_000;

    const pollStatus = async () => {
      if (cancelled) return;

      if (Date.now() - startedAt > MAX_POLL_MS) {
        cancelled = true;
        setIsSubmittingAppeal(false);
        setMessage("Timed out waiting for appeal workflow status.");
        return;
      }

      try {
        const res = await fetch(`${API}/appeal/${appeal.appeal_id}/status`, {
          headers: { "X-Tenant-ID": tenantId },
        });
        if (!res.ok) return;

        const latest = await res.json();
        if (cancelled) return;

        setAppeal(latest);

        if (typeof latest.draft === "string") {
          setDraft(latest.draft);
        }

        if (TERMINAL_STATUSES.has(latest.status)) {
          setIsSubmittingAppeal(false);
          if (latest.status === "failed") {
            setMessage(`Appeal failed: ${latest.error_message || "Worker error"}`);
          } else if (latest.status === "submitted") {
            setMessage("Appeal submitted.");
          } else {
            setMessage("Draft ready for review.");
          }
        }
      } catch {
        // Keep polling across transient network blips
      }
    };

    pollStatus();
    const timerId = setInterval(pollStatus, 2000);

    return () => {
      cancelled = true;
      clearInterval(timerId);
    };
  }, [appeal?.appeal_id, appeal?.status, tenantId]);

  async function handleSubmitAppeal() {
    if (!appeal?.appeal_id || isSubmittingAppeal) return;

    setMessage("");
    setIsSubmittingAppeal(true);

    try {
      const res = await fetch(`${API}/appeal/${appeal.appeal_id}/approve`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Tenant-ID": tenantId,
        },
        body: JSON.stringify({
          approved: true,
          letter: draft,
          draft_text: draft,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        setMessage(`Error: ${data.detail || "Could not submit appeal"}`);
        setIsSubmittingAppeal(false);
        return;
      }

      const nextStatus = TERMINAL_STATUSES.has(data.status) ? "running" : data.status;
      setAppeal({ ...data, status: nextStatus });
      setMessage("Submitting appeal...");
    } catch (err) {
      setMessage(`Network error submitting appeal: ${err.message}`);
      setIsSubmittingAppeal(false);
    }
  }

  const allDocsSaved = Boolean(docIds.denial && docIds.eob && docIds.policy);
  const isSubmitted = appeal?.status === "submitted";
  const isLocked = isSubmittingAppeal || isSubmitted;

  return (
    <div className="page">
      <style>{STYLES}</style>

      <header className="topbar">
        <h1>ICAE-Cloud Claims Appeal</h1>
        <button type="button" onClick={newSession}>
          Reset Session
        </button>
      </header>

      {message && <div className="status-banner">{message}</div>}

      <div className="grid-3">
        {/* Column 1: Document Uploads / Text */}
        <div className="col">
          {DOC_TYPES.map((doc) => {
            const busyState =
              docBusy === `${doc.key}:saving`
                ? "saving"
                : docBusy === `${doc.key}:ocr`
                ? "ocr"
                : null;

            return (
              <section className="card" key={doc.key}>
                <div className="card-header">
                  <h2>{doc.title}</h2>
                  {docIds[doc.key] && <span className="saved-tag">Saved</span>}
                </div>
                <p className="hint">{doc.hint}</p>

                <textarea
                  className="doc-input"
                  rows={4}
                  value={texts[doc.key]}
                  onChange={(e) => updateText(doc.key, e.target.value)}
                  placeholder={doc.placeholder}
                  disabled={Boolean(busyState)}
                />

                <div className="doc-footer">
                  <button
                    type="button"
                    onClick={() => saveTextDoc(doc.key)}
                    disabled={!texts[doc.key].trim() || Boolean(busyState)}
                  >
                    {busyState === "saving" ? "Saving..." : `Save ${doc.key.toUpperCase()} Text`}
                  </button>

                  <span>PDF:</span>
                  <input
                    type="file"
                    accept=".pdf"
                    disabled={Boolean(busyState)}
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      e.target.value = "";
                      loadPdfIntoTextBox(doc.key, file);
                    }}
                  />
                  {busyState === "ocr" && <span>Running OCR...</span>}
                </div>
              </section>
            );
          })}
        </div>

        {/* Column 2: Graph Progress */}
        <div className="col">
          <section className="card">
            <div className="card-header">
              <h3>Graph Timeline</h3>
              <span>{appeal ? appeal.status : "idle"}</span>
            </div>
            <p className="hint">Live workflow progress.</p>

            <ul className="timeline">
              {GRAPH_NODES.map((node, index) => {
                const state = getStepStatus(node.id, appeal);
                return (
                  <li key={node.id} className={`step-row ${state}`}>
                    <div>
                      <div>
                        {index + 1}. {node.label}
                      </div>
                      <div className="step-sub">{node.detail}</div>
                    </div>
                    <span className="step-badge">{stepLabelText(state)}</span>
                  </li>
                );
              })}
            </ul>

            <button
              type="button"
              className="primary full-width"
              onClick={handleStartAppeal}
              disabled={!allDocsSaved || isSubmittingAppeal}
            >
              {isSubmittingAppeal
                ? `Processing (${appeal?.status || "queued"})...`
                : appeal
                ? "Run Appeal Again"
                : "Start Appeal Workflow"}
            </button>
          </section>
        </div>

        {/* Column 3: Appeal Letter */}
        <div className="col">
          <section className="card">
            <div className="card-header">
              <h2>Appeal Letter</h2>
              <span>{appeal ? appeal.status : "not started"}</span>
            </div>
            <p className="hint">
              {!appeal
                ? "Start the appeal workflow to generate a draft letter."
                : isSubmitted
                ? "Appeal submitted and locked."
                : "Review or edit the letter below before submitting."}
            </p>

            <textarea
              className="letter-input"
              rows={16}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              disabled={!appeal || isLocked}
              placeholder="Draft appeal letter will appear here once generated..."
            />

            <div className="submit-row">
              <button
                type="button"
                className="primary"
                onClick={handleSubmitAppeal}
                disabled={!appeal || isLocked || !draft.trim()}
              >
                {isSubmitted ? "Submitted" : "Submit Appeal"}
              </button>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}