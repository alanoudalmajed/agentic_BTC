/* ───────────────────────────────────────────────────────────────────────
   MetaBTC shared frontend utilities.
   Loaded on every page via base.html. Initialises:
     - Auth guard (redirect to /login if needed)
     - User chip + logout dropdown
     - Mobile drawer toggle
     - Dark mode toggle (persisted in localStorage)
     - Toast notifications (with stacking + dismiss)
     - Live BTC price ticker (WebSocket + REST fallback)
   ─────────────────────────────────────────────────────────────────────── */

(function () {
  // ── Globals exposed to per-page scripts ────────────────────────────────
  const $   = id  => document.getElementById(id);
  const fmt = v   => Number(v).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });

  window.$   = $;
  window.fmt = fmt;

  // ── Auth state ─────────────────────────────────────────────────────────
  const Auth = {
    token() { return localStorage.getItem('jwt'); },
    user()  { try { return JSON.parse(localStorage.getItem('user') || 'null'); } catch (e) { return null; } },
    isAuthed() { return !!this.token() && !!this.user(); },
    isAdmin()  { const u = this.user(); return u && u.is_admin; },
    headers()  { return this.token() ? { Authorization: 'Bearer ' + this.token() } : {}; },

    // ── View mode (User vs Admin) ────────────────────────────────────────
    // Persisted preference. Non-admins are always pinned to 'user'. Anything
    // gated on admin view should look at the [data-view-mode="admin"] attribute
    // on <html> (set below) — that lets pure CSS rules in app.css hide
    // admin-only sections without any JS branching.
    viewMode() {
      if (!this.isAdmin()) return 'user';
      return localStorage.getItem('view_mode') === 'admin' ? 'admin' : 'user';
    },
    setViewMode(mode) {
      // Only admins can flip to admin view; everyone else is forced to 'user'.
      const next = (mode === 'admin' && this.isAdmin()) ? 'admin' : 'user';
      localStorage.setItem('view_mode', next);
      // Mirror onto <html> so CSS rules can branch without a re-query.
      document.documentElement.dataset.viewMode = next;
      return next;
    },

    async logout() {
      const token = this.token();
      if (token) {
        try { await fetch('/auth/logout', { method: 'POST', headers: { Authorization: 'Bearer ' + token } }); } catch (e) {}
      }
      localStorage.removeItem('jwt');
      localStorage.removeItem('user');
      localStorage.removeItem('view_mode');
      location.href = '/login';
    },

    /**
     * Re-fetch the user from /auth/me. Stops the cached `is_admin` flag in
     * localStorage from being trusted forever — if the server demoted the user
     * we drop the admin view_mode immediately. The 401 wrapper below already
     * handles the "token expired" path (auto logout).
     */
    async refreshMe() {
      const token = this.token();
      if (!token) return null;
      try {
        const r = await fetch('/auth/me', { headers: { Authorization: 'Bearer ' + token } });
        if (!r.ok) return this.user();
        const fresh = await r.json();
        const prev = this.user() || {};
        localStorage.setItem('user', JSON.stringify(fresh));
        if (!fresh.is_admin && prev.is_admin) localStorage.removeItem('view_mode');
        document.documentElement.dataset.viewMode = this.viewMode();
        return fresh;
      } catch (e) {
        return this.user();
      }
    },
  };
  window.Auth = Auth;

  // Initialise the <html data-view-mode> attribute as early as possible so
  // CSS rules like  [data-view-mode="user"] .admin-only { display: none }
  // take effect before any flash of admin-only UI.
  // Dev/QA override: ?view=user pins user-mode for this page load only (no
  // localStorage write) so admins can spot regressions. ?view=admin is honored
  // only for admins. Non-admins are always pinned to 'user' regardless.
  let _initialMode = Auth.viewMode();
  try {
    const _vp = new URLSearchParams(location.search).get('view');
    if (_vp === 'user') _initialMode = 'user';
    else if (_vp === 'admin' && Auth.isAdmin()) _initialMode = 'admin';
  } catch (e) { /* malformed URL — ignore */ }
  document.documentElement.dataset.viewMode = _initialMode;
  // Track *actual* admin status separately from the view-mode toggle. Lets
  // admin-only chrome that should always be visible to real admins (e.g.
  // Raw API Input on agent cards) bypass the user-preview toggle.
  document.documentElement.dataset.actualAdmin = Auth.isAdmin() ? 'true' : 'false';

  // ── Keys-required gate ─────────────────────────────────────────────────
  // Pages whose data only makes sense once the user has connected their
  // Binance wallet. Logged-in users without keys hitting these are bounced
  // to /settings so they wire up the wallet first. The same flag hides the
  // matching nav links (decorated with [data-requires-keys] in
  // partials/_nav.html and _mobile_drawer.html).
  const KEYS_REQUIRED_PATHS = ['/dashboard', '/meta'];
  function _hasKeys() {
    return !!(Auth.user() || {}).has_binance_keys;
  }
  // Run the redirect BEFORE DOMContentLoaded so we don't paint the gated
  // page first. Skip when not authed — requireAuth handles that path.
  if (Auth.isAuthed() && !_hasKeys() && KEYS_REQUIRED_PATHS.includes(location.pathname)) {
    location.replace('/settings');
  }
  function _hideKeysGatedNav() {
    if (_hasKeys()) return;
    document.querySelectorAll('[data-requires-keys]').forEach(el => el.classList.add('hidden'));
  }

  // Wrap fetch so any 401 from our API bounces to /login. Saves every page
  // from having to handle "token expired" itself.
  const _originalFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    return _originalFetch(input, init).then(res => {
      const url = typeof input === 'string' ? input : (input && input.url) || '';
      if (res.status === 401 && url.startsWith('/api/') && location.pathname !== '/login') {
        localStorage.removeItem('jwt');
        localStorage.removeItem('user');
        location.href = '/login';
      }
      return res;
    });
  };

  /**
   * Page-level auth guard. Call from a page that requires login.
   * Optionally pass { admin: true } to require admin.
   *
   * We also fire a non-blocking /auth/me check so a stale localStorage user
   * (is_admin flipped server-side) is corrected within ~200ms of page load.
   */
  window.requireAuth = function (opts = {}) {
    if (!Auth.isAuthed()) { location.href = '/login'; return false; }
    if (opts.admin && !Auth.isAdmin()) {
      Toast.show('Admin privileges required.', 'error');
      setTimeout(() => location.href = '/', 800);
      return false;
    }
    // Fire-and-forget refresh; the 401 wrapper will redirect on bad tokens.
    Auth.refreshMe().then(fresh => {
      if (opts.admin && fresh && !fresh.is_admin) {
        Toast.show('Admin privileges revoked.', 'error');
        setTimeout(() => location.href = '/', 800);
      }
    });
    return true;
  };

  // ── Toast notifications ────────────────────────────────────────────────
  const Toast = (function () {
    function ensureContainer() {
      let c = $('toast-wrap');
      if (!c) {
        c = document.createElement('div');
        c.id = 'toast-wrap';
        c.className = 'fixed top-16 right-4 z-[100] flex flex-col gap-2 max-w-sm';
        c.setAttribute('role', 'status');
        c.setAttribute('aria-live', 'polite');
        document.body.appendChild(c);
      }
      return c;
    }

    function show(message, type = 'info', opts = {}) {
      const c = ensureContainer();
      const cfg = {
        success: { bg: 'bg-tertiary-soft border-tertiary/40 dark:bg-[#0a1a10] dark:border-tertiary/30',
                   icon: 'check_circle', tc: 'text-tertiary' },
        error:   { bg: 'bg-error-bg border-error/40 dark:bg-[#1a0c0c] dark:border-error/30',
                   icon: 'error',         tc: 'text-error' },
        info:    { bg: 'bg-white border-border-default dark:bg-[#161a1f] dark:border-[#2a2f3a]',
                   icon: 'info',          tc: 'text-ink-secondary' },
        warn:    { bg: 'bg-warn-bg border-warn/40 dark:bg-[#1a170c] dark:border-warn/30',
                   icon: 'warning',       tc: 'text-warn' },
      }[type] || { bg: 'bg-white border-border-default', icon: 'info', tc: 'text-ink-secondary' };

      const duration = opts.duration ?? (type === 'error' ? 6000 : 3500);
      const d = document.createElement('div');
      d.className = `pointer-events-auto flex items-start gap-2 px-4 py-2.5 rounded-lg border shadow-md text-xs font-medium text-ink-primary dark:text-on-surface transition-all duration-300 translate-x-[calc(100%+1rem)] ${cfg.bg}`;
      d.innerHTML = `
        <span class="material-symbols-outlined text-[18px] ${cfg.tc} mt-0.5">${cfg.icon}</span>
        <span class="flex-1 leading-snug">${escapeHtml(message)}</span>
        <button class="material-symbols-outlined text-[16px] text-ink-tertiary hover:text-ink-primary -mr-1 ml-1" aria-label="Dismiss">close</button>`;
      c.appendChild(d);

      const dismiss = () => {
        d.style.transform = 'translateX(calc(100% + 1rem))';
        setTimeout(() => d.remove(), 300);
      };
      d.querySelector('button').onclick = dismiss;

      requestAnimationFrame(() => requestAnimationFrame(() => d.style.transform = 'translateX(0)'));
      setTimeout(dismiss, duration);
    }

    return { show };
  })();
  window.Toast = Toast;
  // Convenience wrapper many pages already call:
  window.toast = (msg, type) => Toast.show(msg, type);

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, c => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));
  }

  // ── Theme (dark / light) ───────────────────────────────────────────────
  const Theme = {
    apply(name) {
      const root = document.documentElement;
      root.classList.toggle('dark',  name === 'dark');
      root.classList.toggle('light', name !== 'dark');
      localStorage.setItem('theme', name);
      const btn = $('theme-toggle');
      if (btn) {
        btn.querySelector('.material-symbols-outlined').textContent =
          (name === 'dark') ? 'light_mode' : 'dark_mode';
      }
    },
    init() {
      // Default to light mode regardless of OS preference. The previous
      // OS-aware fallback meant a user with macOS in dark mode landed on
      // a dark dashboard before they'd even chosen — for a fintech UI
      // where colour-coded P&L matters, light is the more legible
      // default. Saved user preference still wins.
      const saved = localStorage.getItem('theme');
      this.apply(saved || 'light');
    },
    toggle() {
      const next = document.documentElement.classList.contains('dark') ? 'light' : 'dark';
      this.apply(next);
    },
  };
  window.Theme = Theme;

  // ── Mobile drawer ──────────────────────────────────────────────────────
  function toggleMobileDrawer() {
    const drawer = $('mobile-drawer');
    const backdrop = $('mobile-backdrop');
    if (!drawer) return;
    const open = !drawer.classList.contains('open');
    drawer.classList.toggle('open', open);
    if (backdrop) backdrop.classList.toggle('hidden', !open);
  }
  window.toggleMobileDrawer = toggleMobileDrawer;

  // ── User chip + logout dropdown ────────────────────────────────────────
  function initUserChip() {
    const chip = $('user-chip');
    if (!chip) return;
    const u = Auth.user();
    const labelEl = $('user-label');

    if (!u) {
      // Not logged in — chip is a link to /login
      if (labelEl) labelEl.textContent = 'Log in';
      chip.onclick = () => location.href = '/login';
      return;
    }

    // Logged in — show name + dropdown
    if (labelEl) labelEl.textContent = u.email.split('@')[0];

    const menu = $('user-menu');
    if (!menu) return;

    chip.onclick = (e) => {
      e.stopPropagation();
      menu.classList.toggle('hidden');
    };
    document.addEventListener('click', (e) => {
      if (!menu.classList.contains('hidden') && !menu.contains(e.target) && e.target !== chip) {
        menu.classList.add('hidden');
      }
    });

    // Populate menu user details
    const ue = $('menu-email');
    const ur = $('menu-role');
    if (ue) ue.textContent = u.email;
    if (ur) {
      ur.textContent = u.is_admin ? 'Administrator' : 'User';
      ur.className = 'text-[10px] font-bold uppercase ' + (u.is_admin ? 'text-admin' : 'text-ink-secondary');
    }

    // ── View-mode toggle (admins only) ───────────────────────────────────
    const modeWrap = $('menu-view-mode');
    if (modeWrap && Auth.isAdmin()) {
      modeWrap.classList.remove('hidden');

      const userBtn  = $('btn-mode-user');
      const adminBtn = $('btn-mode-admin');

      const ACTIVE_CLS   = 'bg-white dark:bg-dk-card text-ink-primary dark:text-on-surface shadow-sm';
      const INACTIVE_CLS = 'text-ink-secondary';
      const BASE_CLS     = 'flex-1 py-1 text-[11px] font-semibold rounded ';

      function paint() {
        const m = Auth.viewMode();
        if (userBtn)  userBtn.className  = BASE_CLS + (m === 'user'  ? ACTIVE_CLS : INACTIVE_CLS);
        if (adminBtn) adminBtn.className = BASE_CLS + (m === 'admin' ? ACTIVE_CLS : INACTIVE_CLS);
      }
      paint();

      [userBtn, adminBtn].forEach(btn => {
        if (!btn) return;
        btn.addEventListener('click', () => {
          const next = btn.dataset.mode;
          if (Auth.viewMode() === next) return;
          Auth.setViewMode(next);
          paint();
          // CSS handles `.admin-only` / `.user-only` toggling instantly via
          // `html[data-view-mode]` selectors — no full reload needed. Pages
          // that need to re-render dynamic sections can listen for this event.
          document.dispatchEvent(new CustomEvent('metabtc:viewmode', { detail: next }));
          if (window.Toast) Toast.show('Switched to ' + next + ' view', 'info');
        });
      });
    }
  }

  // ── BTC ticker — WebSocket primary, REST fallback ──────────────────────
  const Ticker = (function () {
    let ws = null;
    let restInterval = null;

    function updateChip(price, changePct) {
      const p = $('hdr-price');
      const c = $('hdr-change');
      // Round to whole dollars in the header — sub-dollar precision is
      // glance-noise; users on the live chart already see the cent.
      if (p) p.textContent = '$' + Math.round(Number(price) || 0).toLocaleString('en-US');
      if (c) {
        const up = changePct >= 0;
        c.textContent = (up ? '+' : '') + Number(changePct).toFixed(2) + '%';
        c.className   = 'text-xs font-bold ' + (up ? 'text-tertiary' : 'text-error');
      }
    }

    async function fetchRest() {
      try {
        const d = await fetch('/api/ticker', { headers: Auth.headers() }).then(r => r.json());
        if (d.error) return;
        updateChip(d.price, d.change_pct);
      } catch (e) {}
    }

    function startRestFallback() {
      if (restInterval) return;
      fetchRest();
      restInterval = setInterval(fetchRest, 30000);
    }

    function start() {
      // Always do an immediate REST fetch so the chip isn't blank
      fetchRest();
      try {
        ws = new WebSocket('wss://stream.binance.com:9443/ws/btcusdt@miniTicker');
        ws.onmessage = (ev) => {
          const m = JSON.parse(ev.data);
          // miniTicker fields: c=close, o=open
          const close = parseFloat(m.c), open = parseFloat(m.o);
          const change = open ? ((close - open) / open) * 100 : 0;
          updateChip(close, change);
        };
        ws.onerror   = () => startRestFallback();
        ws.onclose   = () => startRestFallback();
      } catch (e) {
        startRestFallback();
      }
    }

    return { start };
  })();
  window.Ticker = Ticker;

  // ── Clock ───────────────────────────────────────────────────────────────
  function startClock() {
    const el = $('hdr-clock');
    if (!el) return;
    // Compact `HH:MM UTC` — full date dropped from the header (every OS has
    // a clock; trader glance only needs the time portion).
    const tick = () => {
      const d = new Date();
      const hh = String(d.getUTCHours()).padStart(2, '0');
      const mm = String(d.getUTCMinutes()).padStart(2, '0');
      el.textContent = `${hh}:${mm} UTC`;
    };
    tick();
    setInterval(tick, 1000);
  }

  // ── Trading mode (testnet / live) ─────────────────────────────────────
  // Polls /api/system/mode and reflects the result in the nav badge + an
  // optional event so per-page UI (e.g. confirm modal) can react.
  const Mode = (function () {
    let _state = { mode: 'unknown', from_db: false };

    function applyToNavBadge() {
      const el     = $('mode-badge');
      const txtEl  = $('mode-badge-text');
      const iconEl = $('mode-badge-icon');
      if (!el) return;
      const mode = _state.mode;

      // Practice mode is the safe default — we don't decorate the safe state.
      // Only LIVE (real money at risk) and NO KEYS (setup needed) get a badge.
      if (mode === 'testnet') {
        el.className = 'hidden';
        document.dispatchEvent(new CustomEvent('metabtc:mode', { detail: _state }));
        return;
      }

      let text, cls, title, icon;
      if (mode === 'live') {
        text  = 'LIVE';
        cls   = 'bg-error-bg text-error border-error/50 shadow-error/20';
        title = '⚠ Real money is at risk';
        icon  = 'paid';
      } else {
        text  = 'NO KEYS';
        cls   = 'bg-surface dark:bg-dk-bg text-ink-secondary border-border-default dark:border-dk-border';
        title = 'No Binance keys configured';
        icon  = 'key_off';
      }
      el.className =
        'inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md text-xs font-bold uppercase tracking-wider border shadow-sm ' + cls;
      el.title = title;
      if (txtEl)  txtEl.textContent  = text;
      if (iconEl) iconEl.textContent = icon;
      document.dispatchEvent(new CustomEvent('metabtc:mode', { detail: _state }));
    }

    async function refresh() {
      try {
        const r = await fetch('/api/system/mode', { headers: Auth.headers() }).then(r => r.json());
        _state = { mode: r.mode || 'unknown', from_db: !!r.from_db };
      } catch (e) {
        _state = { mode: 'unknown', from_db: false };
      }
      applyToNavBadge();
    }

    return { refresh, get: () => _state };
  })();
  window.Mode = Mode;

  // ── Boot ────────────────────────────────────────────────────────────────
  document.addEventListener('DOMContentLoaded', () => {
    Theme.init();
    initUserChip();
    startClock();
    Ticker.start();
    Mode.refresh();
    _hideKeysGatedNav();

    // Wire shared buttons that exist in base.html
    const drawerBtn = $('btn-drawer');     if (drawerBtn) drawerBtn.onclick = toggleMobileDrawer;
    const backdrop  = $('mobile-backdrop'); if (backdrop)  backdrop.onclick  = toggleMobileDrawer;
    const themeBtn  = $('theme-toggle');   if (themeBtn)  themeBtn.onclick  = () => Theme.toggle();
    const logoutBtn = $('btn-logout');     if (logoutBtn) logoutBtn.onclick = () => Auth.logout();
  });
})();
