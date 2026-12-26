// Boot controller: navigate Magpie's sandboxed frame to the probe service's
// own UI. magpie.service is preferred (magpie web proxy); desktop windows fall
// back to 127.0.0.1:<port>. Theme tokens are handed over as a query parameter.
(async () => {
  const DEFAULT_PORT = 17891;
  const said = document.getElementById('said');
  const targetEl = document.getElementById('target');
  const retry = document.getElementById('retry');

  let port = DEFAULT_PORT;
  let service = '';
  let theme = { dark: false, lang: 'zh', tokens: null };
  const words = {
    zh: {
      title: '协议探测',
      connecting: '正在连接协议探测服务…',
      opening: (s) => `正在打开 ${s}`,
      failed: (p) => `无法连接本地服务 127.0.0.1:${p}。请确认插件已启用且端口未被占用。`,
      retry: '重试 / 手动打开',
    },
    en: {
      title: 'Protocol probe',
      connecting: 'Connecting to the protocol probe service…',
      opening: (s) => `Opening ${s}`,
      failed: (p) => `Cannot reach the local service at 127.0.0.1:${p}. Check the plugin is enabled and the port is free.`,
      retry: 'Retry / open manually',
    },
  };
  let lang = 'zh';
  let target = '';
  let navigated = false;

  function applyWords() {
    const w = words[lang] || words.zh;
    document.title = w.title;
    const b = document.querySelector('.waiting b');
    if (b) b.textContent = w.title;
    retry.textContent = w.retry;
  }

  try {
    const ready = window.magpie && window.magpie.ready;
    const current = ready ? await Promise.race([
      ready,
      new Promise((resolve) => setTimeout(() => resolve(null), 1500)),
    ]) : null;
    if (current) {
      theme = current;
      lang = String(current.lang || navigator.language || 'zh').toLowerCase().startsWith('zh') ? 'zh' : 'en';
    } else {
      lang = String(navigator.language || 'zh').toLowerCase().startsWith('zh') ? 'zh' : 'en';
    }
  } catch {
    lang = String(navigator.language || 'zh').toLowerCase().startsWith('zh') ? 'zh' : 'en';
  }
  applyWords();
  if (said) said.textContent = (words[lang] || words.zh).connecting;

  try {
    const opts = await Promise.race([
      window.magpie && window.magpie.options && window.magpie.options.get
        ? window.magpie.options.get()
        : Promise.resolve(null),
      new Promise((resolve) => setTimeout(() => resolve(null), 1200)),
    ]);
    const n = Number(opts && opts.port);
    if (Number.isInteger(n) && n > 0 && n < 65536) port = n;
  } catch {
    /* keep default port */
  }

  try {
    const s = window.magpie && window.magpie.service;
    if (typeof s === 'string' && s.trim()) {
      const resolved = new URL(s.trim(), location.href);
      if (resolved.protocol === 'http:' || resolved.protocol === 'https:') service = resolved.href;
    }
  } catch {
    /* desktop fallback */
  }

  let targetUrl;
  try {
    // magpie.web proxy address (e.g. .../_magpie/service/) or direct loopback.
    const base = service || `http://127.0.0.1:${port}/`;
    targetUrl = new URL('ui.html', base.endsWith('/') ? base : base + '/');
    targetUrl.searchParams.set('theme', theme && theme.dark ? 'dark' : 'light');
    targetUrl.searchParams.set('lang', lang);
    targetUrl.searchParams.set('_', String(Date.now()));
  } catch {
    targetUrl = new URL(`http://127.0.0.1:${port}/ui.html`);
  }
  const tokens = theme && theme.tokens && typeof theme.tokens === 'object' ? theme.tokens : null;
  if (tokens) {
    try {
      const slim = {};
      for (const [k, v] of Object.entries(tokens)) {
        if (typeof v === 'string' && v.trim()) slim[k] = v.trim();
      }
      if (Object.keys(slim).length) {
        const json = JSON.stringify(slim);
        const b64 = btoa(String.fromCharCode(...new TextEncoder().encode(json)));
        targetUrl.searchParams.set('tokens', b64.replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, ''));
      }
    } catch {
      /* tokens are decorative */
    }
  }
  target = targetUrl.href;
  if (targetEl) targetEl.textContent = target;

  function go() {
    if (navigated) return;
    navigated = true;
    try { location.replace(target); } catch { window.location.href = target; }
  }

  retry.hidden = false;
  retry.addEventListener('click', () => { navigated = false; go(); });

  const w = words[lang] || words.zh;
  if (said) said.textContent = w.opening(service ? service : `127.0.0.1:${port}`);
  setTimeout(go, 120);
  setTimeout(() => {
    if (!navigated && said) said.textContent = w.failed(port);
  }, 5000);
})();
