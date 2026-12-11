export const MAX_QUERY_LENGTH = 2000;
export const MAX_PDF_BYTES = 20 * 1024 * 1024;

const defaultBaseUrl = import.meta.env?.VITE_API_URL || '/api';

function errorDetail(data, status) {
  if (typeof data?.detail === 'string') return data.detail;
  if (Array.isArray(data?.detail)) {
    return data.detail.map((item) => item.msg).filter(Boolean).join('; ') || `Request failed (${status}).`;
  }
  return `Request failed (${status}). Please try again.`;
}

export function createApiClient({ baseUrl = defaultBaseUrl, fetchImpl = globalThis.fetch } = {}) {
  const base = baseUrl.replace(/\/+$/, '');
  return async function request(path, options = {}) {
    let response;
    try {
      response = await fetchImpl(`${base}${path}`, options);
    } catch (error) {
      if (error.name === 'AbortError') throw error;
      throw new Error('Cannot reach the research service. Check that the backend is running.', { cause: error });
    }
    let data;
    try {
      data = await response.json();
    } catch (error) {
      throw new Error(response.ok
        ? 'The service returned an unreadable response. Please try again.'
        : `Request failed (${response.status}). Check that the backend is running.`, { cause: error });
    }
    if (!response.ok) throw new Error(errorDetail(data, response.status));
    return data;
  };
}

export function normalizeTelemetry(data) {
  const count = (value) => Number.isFinite(value) && value >= 0 ? value : 0;
  return {
    status: typeof data?.status === 'string' ? data.status : 'offline',
    documents_indexed: count(data?.documents_indexed),
    total_chunks_in_memory: count(data?.total_chunks_in_memory),
    faiss_index_size: count(data?.faiss_index_size),
    document_names: Array.isArray(data?.document_names)
      ? data.document_names.filter((name) => typeof name === 'string') : [],
  };
}

export function normalizeQueryResult(data) {
  if (typeof data?.answer !== 'string') throw new Error('The service returned an incomplete answer. Please try again.');
  return {
    answer: data.answer,
    status: ['answered', 'possible_conflict', 'insufficient_evidence'].includes(data.status)
      ? data.status : 'answered',
    citations: Array.isArray(data.citations) ? data.citations.filter((item) => typeof item === 'string') : [],
    retrieved_chunks: Array.isArray(data.retrieved_chunks) ? data.retrieved_chunks.filter(
      (item) => item && typeof item.text === 'string' && typeof item.source === 'string',
    ).map((item) => ({ ...item, score: Number.isFinite(item.score) ? item.score : null })) : [],
    contradictions: Array.isArray(data.contradictions) ? data.contradictions.filter(
      (item) => item && ['source_1', 'source_2', 'text_1', 'text_2'].every((key) => typeof item[key] === 'string'),
    ) : [],
  };
}

// A synchronous guard also covers two events dispatched before React re-renders.
export function createOperationRunner() {
  let active = null;
  return async function run(name, task) {
    if (active) throw new Error(`Please wait for ${active} to finish.`);
    active = name;
    try {
      return await task();
    } finally {
      active = null;
    }
  };
}

export const request = createApiClient();
