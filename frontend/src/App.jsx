import { useState, useRef } from 'react';
import {
  request, createOperationRunner, normalizeQueryResult, normalizeTelemetry,
  MAX_QUERY_LENGTH, MAX_PDF_BYTES,
} from './api.js';

const EXAMPLES = [
  ['Find a fact', 'What request header does a 411 Length Required response say is missing?'],
  ['Compare rules', 'Compare RFC 2616 and RFC 9110 on automatically following a 301 response to a POST. What changed about confirmation and converting POST to GET?'],
  ['Check for missing evidence', 'What is the orbital period of Jupiter in Earth days?'],
];

function AnswerCard({ chat }) {
  const { answer, citations, contradictions, retrieved_chunks: passages, status } = chat.result;
  const insufficient = status === 'insufficient_evidence';
  const conflict = contradictions.length > 0;
  const affectsAnswer = contradictions.some((pair) => citations.includes(pair.source_1) && citations.includes(pair.source_2));
  const label = insufficient ? 'Insufficient evidence' : affectsAnswer ? 'Provisional answer' : 'Answer';
  const [activeSource, setActiveSource] = useState(citations[0] || null);
  const selected = passages.find((passage) => passage.source === activeSource);

  return (
    <article className="chat-item">
      <h2 className="question-heading">{chat.query}</h2>
      <div className="result-card evidence-layout">
        <div className="answer-panel">
          <h3 className={`answer-state ${status}`}>{label}</h3>
          {affectsAnswer && !insufficient ? (
            <details className="draft-answer">
              <summary>View the draft answer</summary>
              <p className="answer-text">{answer}</p>
            </details>
          ) : <p className="answer-text">{answer}</p>}
          {conflict && <section className="conflict-section" aria-label="Compare source passages">
            <h3>{affectsAnswer ? 'Possible disagreement in cited sources' : 'Possible disagreement in retrieved passages'}</h3>
            <p>Compare the passages before drawing a conclusion.</p>
            {contradictions.map((pair, index) => (
              <details className="conflict-comparison" key={index} open={index === 0 ? true : undefined}>
                <summary>{pair.source_1} and {pair.source_2}</summary>
                <div className="conflict-grid">
                  <blockquote><cite>{pair.source_1}</cite>{pair.text_1}</blockquote>
                  <blockquote><cite>{pair.source_2}</cite>{pair.text_2}</blockquote>
                </div>
              </details>
            ))}
          </section>}
        </div>
        <aside className="source-panel" aria-label="Sources for this answer">
          <h3>Sources</h3>
          {citations.length ? (
            <><ul className="source-list">
              {citations.map((citation) => <li key={citation}>
                <button type="button" aria-pressed={activeSource === citation} onClick={() => setActiveSource(citation)}>{citation}</button>
              </li>)}
            </ul>
            {selected && <blockquote className="source-excerpt" aria-label="Retrieved passage from selected page">{selected.text}</blockquote>}</>
          ) : <p>No sources cited.</p>}
          {passages.length > 0 && <details className="retrieved-panel">
            <summary>All retrieved passages ({passages.length})</summary>
            {passages.map((passage, index) => (
              <blockquote key={index}><cite>{passage.source}</cite>{passage.text}</blockquote>
            ))}
          </details>}
        </aside>
      </div>
    </article>
  );
}

function App() {
  const [query, setQuery] = useState('');
  const [chatHistory, setChatHistory] = useState([]);
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState('');
  const [uploadStatus, setUploadStatus] = useState('');
  const [summaries, setSummaries] = useState([]);
  const fileInputRef = useRef(null);
  const queryInputRef = useRef(null);
  const runExclusive = useRef(createOperationRunner());
  const [showTelemetry, setShowTelemetry] = useState(false);
  const [telemetry, setTelemetry] = useState(null);
  const [telemetryError, setTelemetryError] = useState('');
  const [loadingTelemetry, setLoadingTelemetry] = useState(false);
  const telemetryRequest = useRef(0);

  const fetchTelemetry = async () => {
    const requestId = ++telemetryRequest.current;
    setLoadingTelemetry(true);
    setTelemetryError('');
    try {
      const data = normalizeTelemetry(await request('/system_telemetry'));
      if (requestId === telemetryRequest.current) setTelemetry(data);
    } catch (failure) {
      if (requestId === telemetryRequest.current) {
        setTelemetry(null);
        setTelemetryError(failure.message);
      }
    } finally {
      if (requestId === telemetryRequest.current) setLoadingTelemetry(false);
    }
  };

  const performOperation = async (name, action) => {
    try {
      await runExclusive.current(name, async () => {
        setBusy(name);
        setError('');
        try {
          await action();
        } finally {
          setBusy(null);
        }
      });
    } catch (failure) {
      setError(failure.message);
    }
  };

  const handleClearMemory = async () => {
    if (busy || !window.confirm('Clear all indexed documents, summaries, and answers from this session?')) return;
    await performOperation('clearing', async () => {
      await request('/clear_memory', { method: 'DELETE' });
      setUploadStatus('Database memory cleared.');
      setChatHistory([]);
      setSummaries([]);
      if (showTelemetry) await fetchTelemetry();
    });
  };

  const handleUpload = async (event) => {
    const files = Array.from(event.target.files || []);
    if (!files.length) return;
    await performOperation('indexing', async () => {
      setUploadStatus('Uploading and indexing...');
      try {
        for (const [index, file] of files.entries()) {
          setUploadStatus((previous) => previous.replace(/^.*?(?=\n|$)/, `Indexing ${index + 1} of ${files.length}`));
          try {
            if (!file.name.toLowerCase().endsWith('.pdf')) throw new Error('Only PDF files are allowed.');
            if (file.size > MAX_PDF_BYTES) throw new Error('PDF exceeds the 20 MiB upload limit.');
            const formData = new FormData();
            formData.append('file', file);
            const data = await request('/upload_pdf', { method: 'POST', body: formData });
            if (!data?.result || data.result.status === 'error') {
              throw new Error(data?.result?.message || 'The document could not be indexed.');
            }
            const result = data.result;
            const label = result.status === 'already processed' ? 'Already indexed' : 'Indexed';
            setUploadStatus((previous) => `${previous}\n${label}: ${file.name}`);
            if (typeof result.summary === 'string' && result.summary) {
              setSummaries((previous) => [
                { filename: data.filename || file.name, summary: result.summary },
                ...previous.filter((item) => item.filename !== (data.filename || file.name)),
              ]);
            }
          } catch (failure) {
            setUploadStatus((previous) => `${previous}\n${file.name}: ${failure.message}`);
          }
        }
        setUploadStatus((previous) => previous.replace(/^.*?(?=\n|$)/, 'Upload batch complete.'));
        if (showTelemetry) await fetchTelemetry();
      } finally {
        if (fileInputRef.current) fileInputRef.current.value = '';
      }
    });
  };

  const handleSearch = async (event) => {
    event.preventDefault();
    const currentQuery = query.trim();
    if (!currentQuery || busy) return;
    await performOperation('answering', async () => {
      const data = normalizeQueryResult(await request('/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: currentQuery }),
      }));
      setChatHistory((previous) => [{ id: crypto.randomUUID(), query: currentQuery, result: data }, ...previous]);
      setQuery('');
    });
  };

  const toggleTelemetry = () => {
    setShowTelemetry(!showTelemetry);
    if (!showTelemetry) void fetchTelemetry();
  };

  return (
    <div className="app-container">
      <aside className="sidebar" aria-label="Knowledge base">
        <div className="brand"><span aria-hidden="true">S</span> Sentinel</div>
        <h2>Documents</h2>
        <p>Add searchable PDFs up to 20 MiB each.</p>
        <div className="file-input-wrapper">
          <label className="file-input" htmlFor="pdf-upload">
            {busy === 'indexing' ? 'Indexing...' : 'Select PDFs'}
            <input id="pdf-upload" type="file" multiple accept=".pdf,application/pdf"
              onChange={handleUpload} disabled={Boolean(busy)} ref={fileInputRef} />
          </label>
        </div>
        {uploadStatus && <div className="status-box upload-status" role="status">{uploadStatus}</div>}
        {summaries.length > 0 && (
          <section className="document-summaries" aria-label="Document summaries">
            <h2>Summaries</h2>
            {summaries.map((item) => (
              <details key={item.filename}>
                <summary>{item.filename}</summary>
                <p>{item.summary}</p>
              </details>
            ))}
          </section>
        )}
        <div className="clear-control">
          <button className="btn-secondary danger-button" onClick={handleClearMemory} disabled={Boolean(busy)}>
            {busy === 'clearing' ? 'Clearing...' : 'Clear workspace'}
          </button>
        </div>
        <div className="telemetry-control">
          <button className="btn-secondary" onClick={toggleTelemetry} aria-expanded={showTelemetry} aria-controls="system-telemetry">
            {showTelemetry ? 'Hide System Telemetry' : 'View System Telemetry'}
          </button>
        </div>
      </aside>

      <main className="main-content" aria-busy={Boolean(busy)}>
        <header className="header">
          <h1>Research workspace</h1>
          <p>Ask a question, inspect the source pages, and compare what your documents say.</p>
        </header>
        {showTelemetry && (
          <section className="telemetry-box" id="system-telemetry" aria-labelledby="telemetry-heading" aria-busy={loadingTelemetry}>
            <div className="telemetry-header">
              <h2 id="telemetry-heading">Backend Telemetry &amp; Memory State</h2>
              <button className="btn-secondary" onClick={fetchTelemetry} disabled={loadingTelemetry}>Refresh</button>
            </div>
            {loadingTelemetry && <p role="status">Refreshing telemetry...</p>}
            {telemetryError && <p role="alert">{telemetryError}</p>}
            {telemetry && (
              <div className="telemetry-grid">
                <div className="tel-stat"><strong>Status:</strong> {telemetry.status}</div>
                <div className="tel-stat"><strong>Total Indexed Files:</strong> {telemetry.documents_indexed}</div>
                <div className="tel-stat"><strong>Total Chunks in RAM:</strong> {telemetry.total_chunks_in_memory}</div>
                <div className="tel-stat"><strong>FAISS Index Size:</strong> {telemetry.faiss_index_size}</div>
                <div className="tel-stat document-names"><strong>Document Names:</strong> {telemetry.document_names.join(', ') || 'None'}</div>
              </div>
            )}
          </section>
        )}

        {error && <div className="error-box" role="alert">{error}</div>}
        <form className="question-form" onSubmit={handleSearch}>
          <label className="query-label" htmlFor="research-query">Ask about your documents</label>
          <div className="search-container">
            <input id="research-query" type="text" className="search-input" ref={queryInputRef}
              placeholder="What do these papers say about...?" value={query}
              onChange={(event) => setQuery(event.target.value)} disabled={Boolean(busy)}
              maxLength={MAX_QUERY_LENGTH} aria-describedby="query-help" required />
            <button type="submit" className="btn-primary" disabled={Boolean(busy) || !query.trim()}>
              {busy === 'answering' ? 'Checking sources…' : 'Ask question'}
            </button>
          </div>
          <p id="query-help" className="query-help">{busy === 'answering' ? 'Searching documents and checking the draft against the evidence.' : 'Review the cited excerpts before relying on an answer.'}</p>
        </form>
        {!chatHistory.length && <div className="example-questions" aria-label="Example questions for the HTTP RFC demo">
          <span>HTTP RFC demo questions</span>
          {EXAMPLES.map(([label, question]) => <button key={label} type="button" disabled={Boolean(busy)}
            onClick={() => { setQuery(question); queryInputRef.current?.focus(); }}>{label}</button>)}
        </div>}
        <p className="sr-only" role="status">{busy ? `${busy} in progress.` : ''}</p>

        <div className="chat-history" aria-label="Answers">
          {!chatHistory.length && <p className="empty-state">Upload a PDF, then ask a question to see answers and supporting passages here.</p>}
          {chatHistory.map((chat) => <AnswerCard key={chat.id} chat={chat} />)}
        </div>
      </main>
    </div>
  );
}

export default App;
