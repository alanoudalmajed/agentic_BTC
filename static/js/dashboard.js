/* ───────────────────────────────────────────────────────────────────────
   dashboard.js — pure helpers for the /dashboard page.

   Pass E3 conservative extraction: only stateless functions live here.
   The big render pipeline (filterByRange, renderStats, render charts,
   renderTable, openModal, loadAdminPerformance, etc.) stays inline in
   dashboard.html because each function is tightly bound to specific DOM
   ids, Chart.js instances, and the shared module-scope state
   (_allRows, _rows, _walletData, _currentRange, etc.).

   Loaded by the template BEFORE its inline <script> via:
     <script src="/static/js/dashboard.js"></script>

   Functions are attached as top-level globals so existing call sites
   inside dashboard.html resolve to them with no other change required.
   ─────────────────────────────────────────────────────────────────── */

// ── Per-agent signal renderers (Past Trades + drawer) ──────────────────
function sigDot(s) {
  if (s === 'bullish') return '<span class="text-tertiary text-label">▲</span>';
  if (s === 'bearish') return '<span class="text-error text-label">▼</span>';
  return '<span class="text-ink-tertiary text-label">−</span>';
}

// Returns a label-color class that matches the agent's signal — applied to
// the agent name in Past Trades so the row scans visually instead of forcing
// a left-to-right read of each (name, arrow) pair.
function sigLabelClass(s) {
  if (s === 'bullish') return 'text-tertiary';
  if (s === 'bearish') return 'text-error';
  return 'text-ink-tertiary';
}

// ── "Updated at HH:MM UTC" formatter for the page header ───────────────
// Absolute UTC time reads as a fact, not a moving target — relative
// "X min ago" labels drift between renders and made staleness ambiguous.
function _formatRelative(at) {
  if (!at) return '';
  const hh = String(at.getUTCHours()).padStart(2, '0');
  const mm = String(at.getUTCMinutes()).padStart(2, '0');
  return `Updated at ${hh}:${mm} UTC`;
}

// ── Sign / percent formatters used across admin and user views ─────────
function _signClass(v) {
  if (v == null) return 'text-ink-secondary';
  return v >= 0 ? 'text-tertiary' : 'text-error';
}

function _pct(v) {
  if (v == null) return '--';
  return (v >= 0 ? '+' : '') + v.toFixed(2) + '%';
}

// ── HTML escaper for user-supplied strings before innerHTML injection ──
// `full_name` has no server-side validation, so a malicious display name
// could otherwise execute script when an admin opens the dashboard.
function _esc(s) {
  if (s == null) return '';
  return String(s).replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}
