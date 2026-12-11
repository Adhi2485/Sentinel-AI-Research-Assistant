import test from 'node:test';
import assert from 'node:assert/strict';
import { createApiClient, createOperationRunner, normalizeQueryResult, normalizeTelemetry } from '../src/api.js';

test('requests use the same-origin API prefix and preserve the request body', async () => {
  const request = createApiClient({ fetchImpl: async (url, options) => {
    assert.equal(url, '/api/query');
    assert.equal(options.method, 'POST');
    assert.equal(options.body, '{"query":"question"}');
    return Response.json({ answer: 'answer' });
  } });
  assert.deepEqual(await request('/query', { method: 'POST', body: '{"query":"question"}' }), { answer: 'answer' });
});

test('an explicit API origin works without duplicate path separators', async () => {
  const request = createApiClient({ baseUrl: 'http://127.0.0.1:8000/', fetchImpl: async (url) => {
    assert.equal(url, 'http://127.0.0.1:8000/health');
    return Response.json({ status: 'online' });
  } });
  await request('/health');
});

test('server busy, upload-size, and validation errors retain actionable detail', async () => {
  for (const [status, detail] of [[409, 'The service is busy.'], [413, 'PDF too large.'], [422, [{ msg: 'Invalid PDF.' }]]]) {
    const request = createApiClient({ fetchImpl: async () => Response.json({ detail }, { status }) });
    await assert.rejects(request('/upload_pdf'), { message: Array.isArray(detail) ? detail[0].msg : detail });
  }
});

test('non-JSON and network failures produce useful errors', async () => {
  const badGateway = createApiClient({ fetchImpl: async () => new Response('<html>Bad gateway</html>', { status: 502 }) });
  await assert.rejects(badGateway('/query'), /502/);
  const unreadable = createApiClient({ fetchImpl: async () => new Response('not JSON') });
  await assert.rejects(unreadable('/query'), /unreadable response/);
  const offline = createApiClient({ fetchImpl: async () => { throw new TypeError('Failed to fetch'); } });
  await assert.rejects(offline('/query'), /backend is running/);
});

test('offline telemetry remains safe to render', () => {
  const data = normalizeTelemetry({ status: 'offline' });
  assert.equal(data.status, 'offline');
  assert.equal(data.document_names.join(', '), '');
  assert.equal(data.documents_indexed, 0);
  assert.equal(normalizeTelemetry(null).status, 'offline');
});

test('malformed telemetry fields cannot crash names or counts', () => {
  const data = normalizeTelemetry({ status: 'online', document_names: ['paper.pdf', null], documents_indexed: -1 });
  assert.deepEqual(data.document_names, ['paper.pdf']);
  assert.equal(data.documents_indexed, 0);
});

test('empty retrieval results and unavailable scores remain renderable', () => {
  const empty = normalizeQueryResult({ answer: 'Upload documents first.' });
  assert.deepEqual(empty.retrieved_chunks, []);
  assert.deepEqual(empty.citations, []);
  assert.equal(normalizeQueryResult({ answer: 'Unknown', status: 'insufficient_evidence' }).status, 'insufficient_evidence');
  assert.equal(normalizeQueryResult({ answer: 'Review both sources', status: 'possible_conflict' }).status, 'possible_conflict');
  const data = normalizeQueryResult({ answer: 'answer', retrieved_chunks: [{ text: 'passage', source: 'paper.pdf', score: null }] });
  assert.equal(data.retrieved_chunks[0].score, null);
  assert.throws(() => normalizeQueryResult({}), /incomplete answer/);
});

test('clear and upload cannot overtake a pending answer, even before a render', async () => {
  const run = createOperationRunner();
  let finish;
  const pending = run('answering', () => new Promise((resolve) => { finish = resolve; }));
  let mutated = false;
  await assert.rejects(run('clearing', () => { mutated = true; }), /wait for answering/);
  await assert.rejects(run('indexing', () => { mutated = true; }), /wait for answering/);
  assert.equal(mutated, false);
  finish();
  await pending;
  await run('clearing', () => { mutated = true; });
  assert.equal(mutated, true);
});

test('a failed operation releases the guard for retry', async () => {
  const run = createOperationRunner();
  await assert.rejects(run('indexing', () => { throw new Error('Invalid PDF'); }), /Invalid PDF/);
  assert.equal(await run('answering', () => 'retried'), 'retried');
});
