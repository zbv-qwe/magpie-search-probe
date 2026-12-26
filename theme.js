/* Read Magpie's theme handoff from the URL and apply it before first paint.
   Loaded by the probe UI pages only. In standalone mode no query is present,
   so nothing changes and the original Codex-style palette stays in effect. */
(function () {
  'use strict';
  var q = new URLSearchParams(location.search);
  var theme = String(q.get('theme') || '').toLowerCase();
  var lang = String(q.get('lang') || '');
  var raw = String(q.get('tokens') || '');
  var root = document.documentElement;
  var tokens = null;

  if (raw) {
    try {
      var b64 = raw.replace(/-/g, '+').replace(/_/g, '/');
      while (b64.length % 4) b64 += '=';
      tokens = JSON.parse(decodeURIComponent(escape(atob(b64))));
    } catch (e) {
      try { tokens = JSON.parse(raw); } catch (e2) { tokens = null; }
    }
  }

  // The boot page sends tokens only when Magpie is the host; window.parent is
  // also an opaque cross-origin frame in that case.
  var embedded = !!tokens || window.parent !== window;
  if (embedded) root.classList.add('in-magpie');

  if (tokens && typeof tokens === 'object') {
    Object.keys(tokens).forEach(function (k) {
      var v = tokens[k];
      if (typeof v === 'string' && v.trim() && /^[a-z][a-z0-9-]*$/i.test(k)) {
        root.style.setProperty('--magpie-' + k, v.trim());
      }
    });
  }
  if (theme === 'dark' || theme === 'light') root.dataset.theme = theme;
  if (lang) root.lang = lang.replace(/[^a-z0-9-]/gi, '');
})();
