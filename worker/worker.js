/* RateAttest AI proxy (Cloudflare Workers, free plan).
 *
 * Why: the hosted app runs entirely in the visitor's browser (stlite on GitHub Pages), so the page can
 * never hold an API key. The page sends the same request body it would send to Sarvam or Gemini; this
 * Worker checks it, adds the key, forwards it, and logs the call (no prompt text, no answer).
 *
 * Routes
 *   GET  /health               -> {sarvam, gemini}: which keys are set (true/false, never the key)
 *   POST /sarvam               -> Sarvam chat completions (model must be in SARVAM_MODELS)
 *   POST /gemini/<model>       -> Gemini generateContent (model must be in GEMINI_MODELS)
 *   GET  /usage                -> calls and tokens per provider: today and all time, plus the caps
 *
 * Settings: SARVAM_API_KEY, GEMINI_API_KEY (secrets); ALLOWED_ORIGINS, DAILY_CALLS (default 600),
 *   CLIENT_DAILY_CALLS (default 40) as vars; USAGE = the D1 database (schema.sql).
 * The AI only reads documents and drafts text. It never prices a premium or approves a refund.
 */

const SARVAM_URL = 'https://api.sarvam.ai/v1/chat/completions';
const GEMINI_URL = (m) => `https://generativelanguage.googleapis.com/v1beta/models/${m}:generateContent`;
const SARVAM_MODELS = ['sarvam-105b', 'sarvam-m'];
const GEMINI_MODELS = ['gemini-3.5-flash-lite', 'gemini-3.5-flash'];  // 2.5 is closed to new users (Google, Dec 2026)
const MAX_BODY = 400_000; // bytes; the largest document prompt is well under this
const TIMEOUT_MS = 170_000;

async function sha16(s) {
  const d = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s));
  return [...new Uint8Array(d)].slice(0, 8).map((b) => b.toString(16).padStart(2, '0')).join('');
}

export default {
  async fetch(req, env) {
    const origin = req.headers.get('origin') || '';
    const allowed = (env.ALLOWED_ORIGINS || '').split(',').map((s) => s.trim()).filter(Boolean);
    const okOrigin = allowed.includes(origin);
    const cors = okOrigin
      ? { 'access-control-allow-origin': origin, 'access-control-allow-methods': 'GET,POST,OPTIONS',
          'access-control-allow-headers': 'content-type', 'access-control-max-age': '86400', vary: 'origin' }
      : {};
    const json = (obj, status = 200) =>
      new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json', ...cors } });

    if (req.method === 'OPTIONS') return new Response(null, { status: okOrigin ? 204 : 403, headers: cors });
    const path = new URL(req.url).pathname;

    if (req.method === 'GET' && path === '/health') {
      return json({ sarvam: !!env.SARVAM_API_KEY, gemini: !!env.GEMINI_API_KEY });
    }
    if (req.method === 'GET' && path === '/usage') {
      const day = new Date().toISOString().slice(0, 10);
      const q = (where, ...b) => env.USAGE.prepare(
        `SELECT provider, model, COUNT(*) calls, SUM(status = 200) ok, SUM(COALESCE(prompt_tokens,0)) prompt_tokens,
                SUM(COALESCE(completion_tokens,0)) completion_tokens FROM calls ${where} GROUP BY provider, model`).bind(...b).all();
      const [today, all] = await Promise.all([q('WHERE day = ?', day), q('')]);
      return json({ day_utc: day, daily_cap: Number(env.DAILY_CALLS || 600),
                    per_visitor_daily_cap: Number(env.CLIENT_DAILY_CALLS || 40), today: today.results, all_time: all.results });
    }

    // Only the hosted app may spend credits.
    if (!okOrigin) return json({ error: 'origin not allowed' }, 403);
    if (req.method !== 'POST') return json({ error: 'not found' }, 404);

    let provider, model, url, headers;
    const body = await req.text();
    if (body.length > MAX_BODY) return json({ error: 'request too large' }, 413);
    let parsed;
    try { parsed = JSON.parse(body); } catch { return json({ error: 'body must be JSON' }, 400); }

    if (path === '/sarvam') {
      provider = 'sarvam'; model = parsed.model;
      if (!SARVAM_MODELS.includes(model)) return json({ error: 'model not allowed' }, 400);
      if (!env.SARVAM_API_KEY) return json({ error: 'sarvam not configured' }, 503);
      parsed.max_tokens = Math.min(Number(parsed.max_tokens) || 4096, 16384);
      url = SARVAM_URL;
      headers = { 'api-subscription-key': env.SARVAM_API_KEY, authorization: `Bearer ${env.SARVAM_API_KEY}` };
    } else if (path.startsWith('/gemini/')) {
      provider = 'gemini'; model = path.slice('/gemini/'.length);
      if (!GEMINI_MODELS.includes(model)) return json({ error: 'model not allowed' }, 400);
      if (!env.GEMINI_API_KEY) return json({ error: 'gemini not configured' }, 503);
      const g = parsed.generationConfig || (parsed.generationConfig = {});
      g.maxOutputTokens = Math.min(Number(g.maxOutputTokens) || 4096, 16384);
      url = GEMINI_URL(model);
      headers = { 'x-goog-api-key': env.GEMINI_API_KEY };
    } else {
      return json({ error: 'not found' }, 404);
    }

    // Caps: all visitors together, and each visitor (by a hash of the IP), per UTC day.
    const day = new Date().toISOString().slice(0, 10);
    const client = await sha16(req.headers.get('cf-connecting-ip') || 'unknown');
    const counts = await env.USAGE.prepare(
      'SELECT COUNT(*) total, SUM(client = ?) mine FROM calls WHERE day = ?').bind(client, day).first();
    if ((counts.total || 0) >= Number(env.DAILY_CALLS || 600)) return json({ error: 'daily AI limit reached for the demo' }, 429);
    if ((counts.mine || 0) >= Number(env.CLIENT_DAILY_CALLS || 40)) return json({ error: 'your daily AI limit is reached' }, 429);

    const t0 = Date.now();
    let status = 502, text = JSON.stringify({ error: 'provider unreachable' }), pt = null, ct = null;
    try {
      const r = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json', ...headers },
                                   body: JSON.stringify(parsed), signal: AbortSignal.timeout(TIMEOUT_MS) });
      status = r.status;
      text = await r.text();
      if (status === 200) {
        const d = JSON.parse(text);
        const u = d.usage || d.usageMetadata || {};
        pt = u.prompt_tokens ?? u.promptTokenCount ?? null;
        ct = u.completion_tokens ?? u.candidatesTokenCount ?? null;
      } else {
        text = JSON.stringify({ error: `${provider} returned HTTP ${status}` }); // never echo the provider's raw message
      }
    } catch (e) {
      text = JSON.stringify({ error: `${provider} call failed or timed out` });
    }
    await env.USAGE.prepare(
      'INSERT INTO calls (at, day, client, provider, model, status, prompt_tokens, completion_tokens, ms) VALUES (?,?,?,?,?,?,?,?,?)')
      .bind(new Date().toISOString(), day, client, provider, model, status, pt, ct, Date.now() - t0).run();
    return new Response(text, { status, headers: { 'content-type': 'application/json', ...cors } });
  },
};
