import { useState } from 'react';

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

async function post(path, body) {
  const res = await fetch(`${API_URL}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

export default function App() {
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [shown, setShown] = useState(null);
  const [error, setError] = useState(null);

  async function handleAsk(e) {
    e.preventDefault();
    if (!question.trim()) return;
    setLoading(true); setError(null); setResult(null); setShown(null);
    try {
      const data = await post('/ask', { question });
      setResult(data);
      setShown(data.exact_text);
    } catch (err) {
      setError(err.message === 'Failed to fetch'
        ? 'Could not reach the server. Is the FastAPI backend running?' : err.message);
    } finally {
      setLoading(false);
    }
  }

  async function showArticle(article_no) {
    try { setShown(await post('/article', { article_no })); }
    catch (err) { setError(err.message); }
  }

  const conf = result?.confidence;
  const isTop = shown && result && shown.article_no === result.exact_text.article_no;

  return (
    <div style={{ maxWidth: 700, margin: '40px auto', fontFamily: 'sans-serif', padding: '0 16px' }}>
      <h1>ArticleWise</h1>
      <p style={{ marginTop: -8, color: '#555' }}>
        Ask about the Constitution of Nepal, or type an article like “Article 20”.
      </p>

      <form onSubmit={handleAsk} style={{ display: 'flex', gap: 8, marginBottom: 24 }}>
        <input type="text" value={question} maxLength={500}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="e.g. Can police arrest me without telling me why?"
          style={{ flex: 1, padding: 10, fontSize: 16 }} />
        <button type="submit" disabled={loading} style={{ padding: '10px 20px' }}>
          {loading ? 'Asking...' : 'Ask'}
        </button>
      </form>

      {error && <p style={{ color: 'crimson' }}>{error}</p>}

      {result && shown && (
        <div>
          {result.route === 'semantic' && conf?.low_confidence && (
            <div style={{ background: '#fff4e5', border: '1px solid #f0b36b', padding: 12, borderRadius: 8, marginBottom: 16 }}>
              <strong>Low confidence.</strong> This article may not answer your question. Check the other
              related articles below, or rephrase.
            </div>
          )}

          <div style={{ background: '#f4f4f4', padding: 16, borderRadius: 8, marginBottom: 16 }}>
            <small style={{ color: '#666' }}>
              {result.route === 'exact' ? 'Exact citation lookup' : 'Best semantic match'} · verbatim text
            </small>
            <h3 style={{ marginTop: 4 }}>Article {shown.article_no}: {shown.title}</h3>
            <p style={{ fontFamily: 'monospace', whiteSpace: 'pre-wrap' }}>{shown.text_en}</p>
          </div>

          {isTop && result.simplified_explanation && (
            <div style={{ background: '#eef6ff', padding: 16, borderRadius: 8, marginBottom: 16 }}>
              <h4 style={{ marginTop: 0 }}>In simple terms (AI-generated):</h4>
              <p>{result.simplified_explanation}</p>
            </div>
          )}
          {isTop && result.explanation_error && <p style={{ color: '#8a6d3b' }}>{result.explanation_error}</p>}

          {result.matched_articles.length > 1 && (
            <details>
              <summary>Other related articles</summary>
              <ul>
                {result.matched_articles.map((a) => (
                  <li key={a.article_no}>
                    <button type="button" onClick={() => showArticle(a.article_no)}
                      style={{ background: 'none', border: 'none', color: '#1a5fb4', cursor: 'pointer', padding: 0 }}>
                      Article {a.article_no}: {a.title}
                    </button>
                    {a.similarity != null && <span style={{ color: '#777' }}> (similarity {a.similarity})</span>}
                  </li>
                ))}
              </ul>
            </details>
          )}

          <p style={{ fontSize: 12, color: '#777', marginTop: 24 }}>{result.disclaimer}</p>
        </div>
      )}
    </div>
  );
}