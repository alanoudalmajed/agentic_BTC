/* ───────────────────────────────────────────────────────────────────────
   main.js — pure helpers for the / (Overview) page.

   Pass E2 conservative extraction: only stateless / DOM-helper functions
   live here. The big rendering pipeline (fetchHistory, fetchMetaWeights,
   loadCandles, renderHeroReason, etc.) stays inline in main.html because
   each function is tightly bound to template DOM ids and shares state
   with the SSE handler / chart instance.

   Loaded by the template BEFORE its inline <script> via:
     <script src="/static/js/main.js"></script>

   Functions are attached as top-level globals so existing call sites
   inside main.html resolve to them with no other change required.
   ─────────────────────────────────────────────────────────────────── */

// ── Relative-time formatter ────────────────────────────────────────────
// Accepts ISO 8601 ("2026-04-25T12:34:56Z"), SQLite ("2026-04-25 12:34:56"),
// or a bare date ("2026-04-25"). Returns "just now" / "3m ago" / "2h ago"
// / "1d ago" / a YYYY-MM-DD when older than a week.
function relTime(iso) {
  if (!iso) return '--';
  const d = new Date(iso.includes('T') || iso.includes(' ') ? iso : iso + 'T00:00:00Z');
  if (isNaN(d.getTime())) return iso;
  const diffSec = Math.max(0, (Date.now() - d.getTime()) / 1000);
  if (diffSec < 60)        return 'just now';
  if (diffSec < 3600)      return Math.round(diffSec / 60)   + 'm ago';
  if (diffSec < 86400)     return Math.round(diffSec / 3600) + 'h ago';
  if (diffSec < 86400 * 7) return Math.round(diffSec / 86400) + 'd ago';
  return d.toISOString().slice(0, 10);
}

// ── Defensive DOM setters ──────────────────────────────────────────────
// Skip silently if the target element is gone (e.g. .admin-only hid the
// pipeline section but the JS still tries to write into #meta-cal-* etc.).
// `$` is exposed globally by static/js/app.js.
function _setText(id, txt)  { const el = $(id); if (el) el.textContent = txt; }
function _setHTML(id, html) { const el = $(id); if (el) el.innerHTML  = html; }
