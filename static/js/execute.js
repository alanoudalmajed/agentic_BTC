/* ───────────────────────────────────────────────────────────────────────
   execute.js — pure helpers for the /execute page.

   Pass E1 conservative extraction: only stateless functions live here
   (no DOM access, no shared mutable state). The big SSE-handler / agent-
   rendering / modal / Inspector code stays inline in execute.html because
   it is tightly bound to template DOM ids and would require careful
   rewiring to pull out — leaving it inline keeps the demo safe.

   Loaded by the template BEFORE its inline <script> via:
     <script src="/static/js/execute.js"></script>

   Functions are attached as top-level globals so existing call sites
   inside execute.html resolve to them with no other change required.
   ─────────────────────────────────────────────────────────────────── */

// ── Time formatters ────────────────────────────────────────────────────
function _formatRelativeTime(tsSeconds) {
  const diff = Math.max(0, (Date.now() / 1000) - tsSeconds);
  if (diff < 60)        return 'just now';
  if (diff < 3600)      return `${Math.round(diff / 60)}m ago`;
  if (diff < 86400)     return `${Math.round(diff / 3600)}h ago`;
  return `${Math.round(diff / 86400)}d ago`;
}

function _formatAbsoluteTime(tsSeconds) {
  const d = new Date(tsSeconds * 1000);
  const pad = n => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth()+1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

// ── Inspector value formatters (admin Inspector drawer) ────────────────
// Pretty-format a value for <pre> blocks: strings pass through, objects
// become indented JSON. Used by the admin Inspector and card panels.
function _fmtInspectorValue(v) {
  if (v == null) return null;
  if (typeof v === 'string') return v;
  try { return JSON.stringify(v, null, 2); } catch (e) { return String(v); }
}

// Byte-size estimate (characters, not strict bytes — close enough for the
// admin to spot "this prompt is huge"). Uses TextEncoder when available.
function _approxSize(s) {
  if (s == null || s === '') return null;
  try { return new TextEncoder().encode(s).length; }
  catch (e) { return s.length; }
}

function _humanSize(n) {
  if (n == null) return '--';
  if (n < 1024) return n + 'B';
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + 'KB';
  return (n / 1024 / 1024).toFixed(1) + 'MB';
}

// ── Signal color helper ────────────────────────────────────────────────
// Map a bullish/bearish signal string to a Tailwind text color token.
function sigColor(s) {
  return s === 'bullish' ? 'text-tertiary'
       : s === 'bearish' ? 'text-error'
       :                   'text-ink-secondary';
}

// ── humanizeReason ─────────────────────────────────────────────────────
// Translate technical "reason" strings into plain English the user can
// grasp at a glance. Returns '' when nothing matches — the caller falls
// back to the raw text.
function humanizeReason(reason, action) {
  if (!reason) return '';
  const r = reason.toLowerCase();

  if (r.includes('drawdown')) {
    return "Trading is on pause — losses have reached the limit you set.";
  }
  if (r.includes('daily trade cap') || r.includes('trade cap reached')) {
    return "Already traded today. We only place one trade per day for safety.";
  }
  if (r.includes('daily loss') && r.includes('limit')) {
    return "Today's losses hit the safety limit. Trading paused for the rest of the day.";
  }
  if (r.includes('cooldown') || r.includes('consecutive losses')) {
    return "Recent trades lost money. Pausing briefly to avoid bigger losses.";
  }
  if (r.includes('conflict')) {
    return "The Agents strongly disagreed — one says Up, another says Down. Better to wait than guess.";
  }
  if (r.includes('neutral zone')) {
    return "Signals are mixed — not confidently Up or Down — we'll wait.";
  }
  if (r.includes('bullish') && action === 'BUY') {
    return "Most Agents see BTC moving Up.";
  }
  if (r.includes('bearish') && action === 'SELL') {
    return "Most Agents see BTC moving Down.";
  }
  if (r.includes('manual')) {
    return "You overrode the system's suggestion.";
  }
  return '';
}
