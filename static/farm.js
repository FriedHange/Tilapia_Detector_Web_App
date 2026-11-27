/* Farm UI: authenticated requests and explicitly enabled automatic production census. */
'use strict';
const $ = id => document.getElementById(id);
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (value, digits = 0) => value == null ? 'N/A' : Number(value).toLocaleString('en-PH', { maximumFractionDigits: digits });
const pct = value => value == null ? 'N/A' : `${Number(value).toFixed(2)}%`;
const money = value => `₱ ${Number(value || 0).toLocaleString('en-PH', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
const paths = {
  dashboard: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  food: '<path d="M7 3h10l-1 4 4 13H4L8 7z"/><path d="M8 7h8M9 13c3-3 6 0 6 0s-3 4-6 0z"/>',
  tanks: '<path d="M3 5h18v14H3zM3 11c3-3 6 3 9 0s6 3 9 0"/><path d="M7 19v2m10-2v2"/>',
  dispersals: '<path d="M3 4h12v13H3zM15 8h4l3 5v4h-7M4 17v-5m4-4h4m-2-2v4"/><circle cx="7" cy="18" r="2"/><circle cx="18" cy="18" r="2"/>',
  analytics: '<path d="M4 3h11l5 5v13H4zM14 3v6h6M8 17v-3m4 3v-6m4 6v-4"/>',
  accounts: '<circle cx="9" cy="7" r="3"/><path d="M3 21v-3a6 6 0 0 1 12 0v3M16 4a3 3 0 0 1 0 6m2 4a5 5 0 0 1 3 4v3"/>',
  benchmarks: '<path d="M4 20V4m0 16h17M8 16v-5m5 5V7m5 9v-8"/><path d="M7 5l3-2"/>',
  settings: '<circle cx="12" cy="12" r="3"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4m0-14.2-1.4 1.4M6.3 17.7l-1.4 1.4"/>',
  fish: '<path d="M4 12c4-8 12-8 16 0-4 8-12 8-16 0zM4 12l-3-4v8z"/><circle cx="16" cy="11" r=".6"/>',
  mortality: '<path d="M12 3l10 18H2zM12 9v5m0 3h.01"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  arrow: '<path d="M5 12h14m-5-5l5 5-5 5"/>',
  camera: '<rect x="3" y="6" width="12" height="12" rx="2"/><path d="M15 10l6-3v10l-6-3"/>',
  play: '<path d="M8 4l12 8-12 8z"/>',
  stop: '<rect x="5" y="5" width="14" height="14" rx="2"/>',
  expand: '<path d="M9 3H3v6m12-6h6v6M3 15v6h6m6 0h6v-6"/>',
  trash: '<path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7"/>',
  edit: '<path d="M16 3l5 5L8 21H3v-5zM13 6l5 5"/>',
  download: '<path d="M12 3v12m-5-5l5 5 5-5M4 16v5h16v-5"/>',
  eye: '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/>',
  eyeOff: '<path d="M3 3l18 18"/><path d="M10.6 10.6a2 2 0 0 0 2.8 2.8"/><path d="M9.9 5.1A10.4 10.4 0 0 1 12 5c6.5 0 10 7 10 7a17.6 17.6 0 0 1-4.3 5.2"/><path d="M6.6 6.6C4 8.4 2 12 2 12s3.5 7 10 7a9.7 9.7 0 0 0 4.6-1.1"/>',
  panelClose: '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18M15 9l-3 3 3 3"/>',
  panelOpen: '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18M13 9l3 3-3 3"/>',
  chartArea: '<path d="M3 19h18"/><path d="M4 16l5-6 4 3 7-8v11H4z"/>',
  chartLine: '<path d="M3 19h18"/><path d="M4 15l5-5 4 3 7-7"/>',
  chartBar: '<path d="M3 19h18"/><rect x="5" y="10" width="3.5" height="6" rx=".5"/><rect x="10.25" y="6" width="3.5" height="10" rx=".5"/><rect x="15.5" y="8" width="3.5" height="8" rx=".5"/>',
  zoomReset: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>'
};
const icon = name => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name] || paths.dashboard}</svg>`;
const State = {
  user: null, csrf: '', farm: '', farms: [], view: 'dashboard', report: null, mortality: null, admin: null, accounts: [], audit: [], engine: null, media: [], generation: 0, refreshing: false, production: {enabled:false}, monitoring: {tanks:[],alerts:[],coverage:[]}, timing: null, demo: null, demoMedia: [],
  filters: { tank_id: 'all', days: 14, severity: 'all', metric: 'mortality_rate' }, streams: new Map(), tankView:'grid', countTank: null, estimate: null, sampleMode: false, sampleSequence: 0,
  chartPrefs: {}, chartRegistry: new Map(), sidebarCollapsed: false
};
let toastTimer;
function toast(message, error = false) { $('toast').hidden = false; $('toast').textContent = message; $('toast').className = `toast${error ? ' error' : ''}`; clearTimeout(toastTimer); toastTimer = setTimeout(() => $('toast').hidden = true, 5000); }
function scopedURL(path) { const url = new URL(path, location.origin); if (State.user?.role === 'admin' && State.farm) url.searchParams.set('farm_id', State.farm); return url.pathname + url.search; }
async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (State.csrf) headers.set('X-CSRF-Token', State.csrf);
  if (State.user?.role === 'admin' && (options.farm_id || State.farm)) headers.set('X-Farm-ID', options.farm_id || State.farm);
  if (options.body && !(options.body instanceof FormData)) { headers.set('Content-Type', 'application/json'); options.body = JSON.stringify(options.body); }
  const response = await fetch(path, { ...options, headers });
  if (response.status === 401) { location.href = '/login'; throw new Error('Your session ended. Sign in again.'); }
  if (!response.ok) { let error; try { error = await response.json(); } catch { error = {}; } const failure=new Error(typeof error.detail === 'string' ? error.detail : `Request failed (${response.status}).`); failure.status=response.status; throw failure; }
  if (options.raw) return response;
  return response.json();
}
const action = (label, name, id = '', style = 'secondary', symbol = '') => `<button class="button ${style}" data-action="${name}" data-id="${escapeHTML(id)}">${symbol ? icon(symbol) : ''}${escapeHTML(label)}</button>`;
const heading = (title, description, actions = '') => `<div class="page-heading"><div><h1>${escapeHTML(title)}</h1><p class="muted">${escapeHTML(description)}</p></div><div class="heading-actions">${actions}</div></div>`;
const empty = (title, description, extra = '') => `<div class="empty-state"><h3>${escapeHTML(title)}</h3><p>${escapeHTML(description)}</p>${extra}</div>`;
const table = (headers, rows, message = 'No records yet.') => rows.length ? `<div class="table-wrap"><table><thead><tr>${headers.map(h => `<th scope="col">${escapeHTML(h)}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>` : empty(message, 'Saved records will appear here.');
const kpi = (label, value, note, symbol, style = '') => `<article class="kpi ${style}"><div class="kpi-top"><span>${escapeHTML(label)}</span><span class="kpi-icon">${icon(symbol)}</span></div><strong>${escapeHTML(value)}</strong><small>${escapeHTML(note)}</small></article>`;
const tankOptions = (selected = '', includeAll = false) => (includeAll ? '<option value="all">All tanks</option>' : '') + (State.report?.tanks || []).filter(t => t.status !== 'inactive').map(t => `<option value="${escapeHTML(t.tank_id)}" ${t.tank_id === selected ? 'selected' : ''}>${escapeHTML(t.name)} (${escapeHTML(t.tank_id)})</option>`).join('');
function download(label, path) { return `<a class="button secondary" href="${escapeHTML(scopedURL(path))}">${icon('download')}${escapeHTML(label)}</a>`; }

async function start() {
  loadSidebarPreference();
  initChartInteractions();
  try {
    const identity = await api('/api/auth/me'); State.user = identity.user; State.csrf = identity.csrf;
    loadDisplayPreferences();
    $('userName').textContent = State.user.display_name; $('avatar').textContent = State.user.display_name.slice(0, 1).toUpperCase();
    $('roleLabel').textContent = State.user.role === 'admin' ? 'Administrator workspace' : 'User · your private farm';
    if (State.user.must_change_password) { renderNavigation(); $('main').innerHTML = empty('Set your own password', 'Change the initial password provided by Admin to open your farm.'); passwordForm(true); return; }
    State.engine = await api('/api/engine');
    if (State.user.role === 'admin') { State.farms = await api('/api/admin/farms'); $('farmSelectorWrap').hidden = false; updateFarmSelector(); }
    else State.farm = State.user.farm_id;
    renderNavigation();
    const requested = location.hash.slice(1); if (['dashboard', 'food', 'tanks', 'dispersals', 'analytics', 'accounts', 'benchmarks', 'settings'].includes(requested) && !(State.user.role !== 'admin' && ['accounts', 'benchmarks'].includes(requested))) State.view = requested;
    await refresh();
    setInterval(updateMonitoringViews, 1000);
    setInterval(() => { if (!document.hidden && !(State.view==='settings' && $('demoClipFile')?.files?.length)) refresh(true); }, 10000);
  } catch (error) { $('main').innerHTML = empty('Unable to open your workspace', error.message); }
}
function updateFarmSelector() { $('farmSelector').innerHTML = '<option value="">All farms overview</option>' + State.farms.map(f => `<option value="${escapeHTML(f.id)}">${f.is_demo ? 'SIMULATED DEMO · ' : ''}${escapeHTML(f.name)}</option>`).join(''); $('farmSelector').value = State.farm; }
function renderNavigation() {
  let nav = [['dashboard', 'Dashboard'], ['food', 'Food Management'], ['tanks', 'Tank Management'], ['dispersals', 'Dispersal Management'], ['analytics', 'Analytics & Reports']];
  if (State.user.role === 'admin') { nav.splice(1, 0, ['accounts', 'Farms & Accounts']); nav.push(['settings', 'Settings']); if (!State.production.enabled) nav.push(['benchmarks', 'Benchmarks']); } else { nav.push(['settings', 'Settings']); }
  $('navigation').innerHTML = nav.map(([name, label]) => `<button class="nav-button${State.view === name ? ' active' : ''}" data-view="${name}" ${State.view === name ? 'aria-current="page"' : ''}>${icon(name)}${label}</button>`).join('');
}
const SIDEBAR_KEY = 'aquatrack-sidebar-collapsed';
function syncSidebarState() {
  const desktop = window.innerWidth > 680;
  const collapsed = desktop && State.sidebarCollapsed;
  document.body.classList.toggle('sidebar-collapsed', State.sidebarCollapsed);
  const sidebar = $('sidebar'), toggle = $('sidebarToggle'), backdrop = $('sidebarBackdrop');
  if (sidebar) {
    sidebar.inert = collapsed;
    if (collapsed) sidebar.setAttribute('aria-hidden', 'true');
    else sidebar.removeAttribute('aria-hidden');
  }
  if (toggle) {
    toggle.setAttribute('aria-expanded', String(!State.sidebarCollapsed));
    const label = State.sidebarCollapsed ? 'Expand side panel' : 'Collapse side panel';
    toggle.setAttribute('aria-label', label);
    toggle.dataset.tooltip = label;
    toggle.innerHTML = icon(State.sidebarCollapsed ? 'panelOpen' : 'panelClose');
  }
  if (backdrop) backdrop.hidden = desktop || !document.body.classList.contains('menu-open');
}
function setSidebarCollapsed(collapsed, persist = true) {
  State.sidebarCollapsed = Boolean(collapsed);
  if (persist) { try { localStorage.setItem(SIDEBAR_KEY, State.sidebarCollapsed ? '1' : '0'); } catch (_) { } }
  syncSidebarState();
}
function loadSidebarPreference() {
  let saved = false;
  try { saved = localStorage.getItem(SIDEBAR_KEY) === '1'; } catch (_) { }
  setSidebarCollapsed(saved, false);
}
function setMobileMenuOpen(open) {
  document.body.classList.toggle('menu-open', Boolean(open));
  $('menuButton')?.setAttribute('aria-expanded', String(Boolean(open)));
  const backdrop = $('sidebarBackdrop');
  if (backdrop) backdrop.hidden = !open || window.innerWidth > 680;
}
async function navigate(view) { if(view!=='tanks')stopSampleCounting(); State.generation++; State.view = view; location.hash = view; setMobileMenuOpen(false); renderNavigation(); await refresh(); }
async function refresh(silent = false) {
  if (State.refreshing) { State.refreshQueued = true; return; }
  State.refreshing = true; const generation = State.generation;
  try {
    const production = await api('/api/production');
    if (production.enabled !== State.production.enabled) { stopSampleCounting(); stopAllMonitoring(true); closeInspector(false); $('formDialog').close(); }
    State.production = production;
    if (State.production.enabled && State.view === 'benchmarks') State.view = 'dashboard';
    if (State.user.role === 'admin' && !State.farm && State.view === 'dashboard') State.admin = await api('/api/admin/dashboard');
    else if (State.view === 'accounts') { const [users, farms, audit] = await Promise.all([api('/api/admin/accounts'), api('/api/admin/farms'), api('/api/admin/audit')]); State.accounts = users; State.farms = farms; State.audit = audit; updateFarmSelector(); }
    else if (State.view === 'settings') {
      if (State.user.role === 'admin') {
        const [timing, demo] = await Promise.all([api('/api/admin/monitoring-settings'), api('/api/admin/demo/status')]);
        State.timing = timing; State.demo = demo; State.demoMedia = demo.farm ? await api('/api/media', {farm_id: demo.farm.id}) : [];
      } else {
        State.timing = await api('/api/monitoring-settings');
      }
    }
    else if (State.view === 'benchmarks') State.benchmarks = await api('/api/evaluation-benchmarks/grouped');
    else if (State.farm) {
      const report = await api('/api/reports');
      if (generation !== State.generation) return;
      State.report = report;
      State.monitoring = await api('/api/monitoring');
      if (State.production.enabled) for (const tank of State.report.tanks) { tank.demonstration_source=tank.camera_source; tank.camera_source = State.monitoring.tanks.find(t => t.tank_id === tank.tank_id)?.live_source || ''; }
      for (const entry of State.streams.values()) if (entry.farm === State.farm && !report.tanks.some(t => t.tank_id === entry.tankId && t.status !== 'inactive')) stopTankMonitoring(entry.tankId);
      if (State.view === 'analytics' || State.view === 'dashboard' || State.view === 'tanks') {
        const params = new URLSearchParams({ tank_id: State.view === 'analytics' ? State.filters.tank_id : 'all', days: String(State.view === 'analytics' ? State.filters.days : 7), severity: State.view === 'analytics' ? State.filters.severity : 'all' });
        State.mortality = await api('/api/analytics/mortality?' + params);
      }
    }
    if (generation === State.generation) render();
  } catch (error) { if (!silent) $('main').innerHTML = empty('Records could not be loaded', error.message, action('Try again', 'refresh')); else toast(error.message, true); }
  finally { State.refreshing = false; if (State.refreshQueued) { State.refreshQueued = false; refresh(); } }
}
function render() {
  const previouslyFocused=document.activeElement;
  const focusKey=previouslyFocused?.dataset.action ? `[data-action="${CSS.escape(previouslyFocused.dataset.action)}"][data-id="${CSS.escape(previouslyFocused.dataset.id || '')}"]` : previouslyFocused?.dataset.displayChoice ? `[data-display-choice="${CSS.escape(previouslyFocused.dataset.displayChoice)}"]` : previouslyFocused?.dataset.openTank ? `[data-open-tank="${CSS.escape(previouslyFocused.dataset.openTank)}"]` : previouslyFocused?.dataset.view ? `[data-view="${CSS.escape(previouslyFocused.dataset.view)}"]` : previouslyFocused?.id ? '#'+CSS.escape(previouslyFocused.id) : '';
  const displayOpen=document.querySelector('.display-options')?.open;
  renderNavigation(); const names = { dashboard: 'Dashboard', accounts: 'Farms & Accounts', food: 'Food Management', tanks: 'Tank Management', dispersals: 'Dispersal Management', analytics: 'Analytics & Reports', benchmarks: 'Benchmarks', settings: 'Settings' };
  $('pageTitle').textContent = names[State.view];
  $('workspaceLabel').textContent = State.user.role === 'admin' ? (State.farms.find(f => f.id === State.farm)?.name || 'Admin · all farms') : 'User · private farm';
  if (State.user.role === 'admin' && !State.farm && !['dashboard', 'accounts', 'benchmarks', 'settings'].includes(State.view)) { $('main').innerHTML = heading(names[State.view], 'Choose a farm in the header to view and manage its records.') + empty('Select a farm', 'Admin can manage one selected farm at a time.'); return; }
  const pages = { dashboard: renderDashboard, accounts: renderAccounts, food: renderFood, tanks: renderTanks, dispersals: renderDispersals, analytics: renderAnalytics, benchmarks: renderBenchmarks, settings: renderSettings };
  $('monitoringDock').append($('countDialog'));
  State.chartRegistry.clear();
  $('main').innerHTML = (State.farms.find(f=>f.id===State.farm)?.is_demo && State.view!=='settings' ? '<p class="service-status" role="status">SIMULATED DEFENSE DEMO · Recorded clips and inventory changes here are rehearsal data.</p>' : '') + pages[State.view]();
  mountInspector();
  if(displayOpen && document.querySelector('.display-options'))document.querySelector('.display-options').open=true;
  document.body.classList.toggle('production-mode',State.production.enabled);
  document.body.classList.toggle('tank-inspecting',State.view==='tanks' && State.tankView==='inspect');
  ensureProductionViews();
  updateMonitoringViews();
  if (focusKey && (!previouslyFocused.isConnected || document.activeElement===document.body)) document.querySelector(focusKey)?.focus({preventScroll:true});
}
function renderDashboard() {
  if (State.user.role === 'admin' && !State.farm) return renderAdminDashboard();
  const s = State.report?.summary || {};
  let trends = (State.report?.daily_trends || []).map(t => ({...t}));
  const isDemo = !State.production?.enabled || State.report?.simulated || State.farms?.find(f => f.id === State.farm)?.is_demo || !trends.some(t => t.population != null);
  if (isDemo) {
    if (!trends.length) {
      trends = Array.from({length: 7}, (_, i) => {
        const d = new Date();
        d.setDate(d.getDate() - (6 - i));
        return {
          date: d.toISOString().slice(0, 10),
          label: d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' }),
          population: null,
          estimated_mortality: null,
          confirmed_mortality: null
        };
      });
    }
    const defaultPop = (s.total_population && s.total_population > 0) ? s.total_population : 10;
    const estLoss = s.estimated_mortality_count || 0;
    const confLoss = s.confirmed_mortality_count || 0;
    trends = trends.map((t, idx, arr) => {
      const isToday = idx === arr.length - 1;
      const pop = (t.population != null && t.population > 0) ? t.population : (isToday ? defaultPop : defaultPop + (isToday ? 0 : estLoss));
      const est = t.estimated_mortality != null ? t.estimated_mortality : (isToday ? estLoss : 0);
      const conf = t.confirmed_mortality != null ? t.confirmed_mortality : (isToday ? confLoss : 0);
      return { ...t, population: pop, estimated_mortality: est, confirmed_mortality: conf };
    });
  }
  const running = State.monitoring.tanks.filter(t => ['running','starting','reconnecting'].includes(t.status)).length;
  const coverage = State.monitoring.coverage.reduce((sum,c) => sum+c.valid_seconds,0), observed = State.monitoring.coverage.reduce((sum,c) => sum+c.observed_seconds,0);
  return heading('Dashboard', 'Understand population changes, losses and feeding needs. Open Tank Management for live cameras.', (s.estimated_mortality_count ? action('Review estimated losses','review-losses','','secondary','mortality') : '')+action('Open tank monitoring','view','tanks','','camera')) + productionPanel() +
    `<div class="kpis">${kpi('Saved population',fmt(s.total_population),State.production.enabled ? 'Automatically reconciled from validated cameras' : 'Saved tank inventory','fish')}${kpi('Estimated mortality today',fmt(s.estimated_mortality_count || 0),'Unexplained population losses; may be corrected','mortality','amber')}${kpi('Confirmed deaths today',fmt(s.confirmed_mortality_count || 0),'Farmer-confirmed records only','mortality','red')}${kpi('Estimated daily feed',fmt(s.total_feed_kg,3)+' kg','Current population x configured feeding inputs','food')}</div>` + engineNotice() +
    `<div class="grid-two"><section class="panel"><div class="panel-header"><h2>Population trend ${isDemo ? '<span class="pill neutral">Demonstration</span>' : ''}</h2></div>${chart(trends.map(t=>t.label),[{name:'Saved population',color:'#087f8c',values:trends.map(t=>t.population)}],'Saved population over seven days','',{id:'dash-population',defaultMode:'area'})}</section><section class="panel"><div class="panel-header"><h2>Mortality trend ${isDemo ? '<span class="pill neutral">Demonstration</span>' : ''}</h2></div>${chart(trends.map(t=>t.label),[{name:'Estimated losses',color:'#a86e0a',values:trends.map(t=>t.estimated_mortality)},{name:'Confirmed deaths',color:'#b44f78',values:trends.map(t=>t.confirmed_mortality)}],'Estimated and confirmed daily losses','',{id:'dash-mortality',defaultMode:'area'})}</section></div>` +
    `<section class="panel"><div class="panel-header"><h2>Farm insights & monitoring health</h2></div><div class="labelled-value"><span>Background monitoring</span><strong>${running} / ${monitorTanks().length} tanks</strong></div><div class="labelled-value"><span>Reliable frames during observed time today</span><strong>${observed ? fmt(coverage/observed*100,1)+'%' : 'No observations'}</strong></div><p>${s.estimated_mortality_count ? 'Some losses are estimated. Record any dispersal to explain removals and correct mortality.' : 'No unexplained losses have been recorded today.'}</p><p>${monitorTanks().some(t=>t.capacity_pct>100) ? 'A tank exceeds its configured capacity. Review its population and planned dispersal.' : 'Saved populations are within configured tank capacities.'}</p><p class="muted">Coverage describes recorded observation time, not a guarantee of an entire day. Daily loss rate includes estimates: ${pct(s.mortality_rate_pct)}.</p></section>` + monitoringAlerts();
}
function productionPanel() { if(State.user.role!=='admin')return ''; const on=State.production.enabled; return `<section class="panel production-panel"><div class="panel-header"><div><h2>Production Mode <span class="pill ${on ? '' : 'neutral'}">${on ? 'On' : 'Off'}</span></h2><p>${on ? 'Aquarium cameras take periodic snapshots even when the browser is closed. Reliable censuses update saved population and estimated losses.' : 'Demonstration sources are available. Camera estimates do not automatically change inventory.'}</p></div>${action(on ? 'Turn Production Mode off' : 'Turn Production Mode on','production-toggle','','secondary','camera')}</div><p class="muted">Adjust snapshot and reconciliation timing in Settings. Windows startup: ${State.production.startup_configured ? 'configured; starts only when Production Mode is on' : 'not configured; Admin setup required'}.</p></section>`; }
function renderSettings() {
  if (State.user.role !== 'admin') return renderUserSettings();
  const t=State.timing?.settings || {}, d=State.demo || {}, setup=d.setup, farm=d.farm;
  const beforeName = (setup?.before_source || '').split(/[\/]/).pop();
  const afterName = (setup?.after_source || '').split(/[\/]/).pop();
  return heading('Settings','Installation-wide snapshot timing and an isolated recorded-video defense rehearsal.') +
    `<section class="panel"><div class="panel-header"><div><h2>Aquarium snapshots</h2><p>One interval applies to live cameras, recorded tank videos, video uploads, and the defense demo.</p></div>${action('Edit timing','timing-edit','','secondary','edit')}</div>
      <div class="labelled-value"><span>Snapshot interval</span><strong>${t.snapshot_seconds || 1} ${(t.snapshot_seconds || 1) === 1 ? 'second' : 'seconds'}</strong></div>
      <div class="labelled-value"><span>Median census window</span><strong>${t.median_window_seconds || 60} seconds</strong></div>
      <div class="labelled-value"><span>Matching windows before reconciliation</span><strong>${t.consistent_windows || 3}</strong></div>
      <div class="labelled-value"><span>Empty-tank windows</span><strong>${t.zero_windows || 10}</strong></div>
      <p class="muted">A reliable changing count can first reconcile after about ${fmt(State.timing?.earliest_reconcile_seconds || 190)} seconds. Poor quality or changing counts postpone it. Estimated losses remain separate from confirmed deaths.</p></section>` +
    renderDisplaySettingsPanel() +
    `<section class="panel"><div class="panel-header"><div><h2>Defense demo <span class="pill amber">SIMULATED</span></h2><p>Two separate top-view clips of the same aquarium, at least 25 seconds each. The first 25 seconds of each clip are processed at recording speed and sampled at the shared interval. Rehearsal records stay in a dedicated demo farm.</p></div>${farm ? action('Reset demo run','demo-reset','','secondary') : action('Create demo farm','demo-initialize','','secondary','plus')}</div>
      <div class="labelled-value"><span>Clip sampling</span><strong>Every ${t.snapshot_seconds || 1} ${(t.snapshot_seconds || 1) === 1 ? 'second' : 'seconds'}</strong></div>
      <div class="labelled-value"><span>After-phase reconciliation delay</span><strong>${t.demo_reconcile_seconds || 30} seconds</strong></div>
      <div class="labelled-value"><span>Run status</span><strong>${escapeHTML((d.phase || 'idle').replaceAll('_',' '))}</strong></div><p>${escapeHTML(d.message || '')}${d.remaining_seconds != null ? ` About ${fmt(d.remaining_seconds)} seconds remain.` : ''}</p>${d.preview_frame ? `<img src="data:image/jpeg;base64,${d.preview_frame}" alt="Latest sampled aquarium frame from the simulated demo" style="max-width:100%;max-height:280px;object-fit:contain">` : ''}
      ${farm ? `<div class="heading-actions">${action('Set up tank and clips','demo-setup','','secondary','edit')}${action('Open demo farm','farm',farm.id,'secondary','arrow')}</div><p class="muted">Upload the before and after clips here. Reset keeps uploads so you can repeat the defense run.</p><label class="field">Upload demo clip<input id="demoClipFile" type="file" accept=".mp4,.avi,.mov,.mkv,.webm,video/*"></label>${action('Upload clip','demo-upload','','secondary')}${setup ? `<div class="labelled-value"><span>Known starting stock</span><strong>${fmt(setup.starting_count)} fish</strong></div><div class="labelled-value"><span>Before clip</span><strong>${escapeHTML(beforeName)}</strong></div><div class="labelled-value"><span>After clip</span><strong>${escapeHTML(afterName)}</strong></div><div class="heading-actions">${d.phase==='before_ready' ? action('Start after phase','demo-after','','secondary','play') : ['idle','held'].includes(d.phase) ? action('Start before phase','demo-before','','secondary','play') : d.phase==='complete' ? '<span class="muted">Reset the completed run to rehearse again.</span>' : '<span class="muted">Processing the current phase…</span>'}</div>` : ''}` : '<p>Create the dedicated demo farm to upload clips.</p>'}
      <p class="muted">Before clip must match independently verified stock. The after clip must be stable and clear; uncertain results hold inventory. A count drop creates an estimated loss, never a confirmed death.</p></section>`;
}
function renderUserSettings() {
  const u = State.user || {};
  const t = State.timing?.settings || {};
  return heading('Settings', 'Account details, camera overlay preferences, and farm monitoring overview.') +
    `<section class="panel"><div class="panel-header"><div><h2>Farmer profile & security</h2><p>Your account information and sign-in credentials.</p></div>${action('Change password', 'password-change', '', 'secondary', 'edit')}</div>
      <div class="labelled-value"><span>Display name</span><strong>${escapeHTML(u.display_name || 'Farmer')}</strong></div>
      <div class="labelled-value"><span>Username</span><strong>${escapeHTML(u.username || '')}</strong></div>
      <div class="labelled-value"><span>Assigned farm</span><strong>${escapeHTML(u.farm_name || 'Private Farm')}</strong></div>
      <div class="labelled-value"><span>Farm identifier</span><small>${escapeHTML(u.farm_id || '')}</small></div>
      <div class="labelled-value"><span>Account role</span><strong>Farmer</strong></div>
      <div class="labelled-value"><span>Member since</span><strong>${escapeHTML(u.created_at || 'Active')}</strong></div>
      <p class="muted">To change your farm name or account details, contact your system administrator.</p></section>` +
    renderDisplaySettingsPanel() +
    `<section class="panel"><div class="panel-header"><div><h2>Aquarium monitoring cadence</h2><p>How live camera snapshots and census windows are configured for your tanks.</p></div></div>
      <div class="labelled-value"><span>Snapshot interval</span><strong>Every ${t.snapshot_seconds || 1} ${(t.snapshot_seconds || 1) === 1 ? 'second' : 'seconds'}</strong></div>
      <div class="labelled-value"><span>Median census window</span><strong>${t.median_window_seconds ? `${t.median_window_seconds} seconds` : '60 seconds'}</strong></div>
      <div class="labelled-value"><span>Matching windows before update</span><strong>${t.consistent_windows ? `${t.consistent_windows} consecutive windows` : '3 consecutive windows'}</strong></div>
      <p class="muted">Camera snapshot timing and census aggregation are configured system-wide by the administrator to balance GPU performance and inventory accuracy. Contact Admin if camera intervals need adjustment.</p></section>`;
}
function renderDisplaySettingsPanel() {
  const p = typeof displayPreferences !== 'undefined' ? displayPreferences : displayDefaults;
  return `<section class="panel"><div class="panel-header"><div><h2>Camera & preview overlays</h2><p>Customise visual overlays drawn over camera snapshots and videos. Preferences are saved privately for this browser.</p></div><div class="heading-actions">${action('Clean preview', 'display-clean', '', 'secondary')}${action('Reset defaults', 'display-reset', '', 'secondary')}</div></div>
    <div class="labelled-value"><div><strong>Bounding boxes</strong><small>Draw colored rectangular boxes around detected fish</small></div><input type="checkbox" data-display-choice="show_boxes" ${p.show_boxes ? 'checked' : ''} style="width:20px;height:20px;accent-color:var(--accent);cursor:pointer"></div>
    <div class="labelled-value"><div><strong>Fish labels</strong><small>Display category tags (\"Tilapia fingerling\") on detections</small></div><input type="checkbox" data-display-choice="show_labels" ${p.show_labels ? 'checked' : ''} style="width:20px;height:20px;accent-color:var(--accent);cursor:pointer"></div>
    <div class="labelled-value"><div><strong>Confidence scores</strong><small>Show AI model detection confidence percentages</small></div><input type="checkbox" data-display-choice="show_conf" ${p.show_conf ? 'checked' : ''} style="width:20px;height:20px;accent-color:var(--accent);cursor:pointer"></div>
    <div class="labelled-value"><div><strong>Motion trails</strong><small>Draw movement tracking trails during video analysis</small></div><input type="checkbox" data-display-choice="show_trails" ${p.show_trails ? 'checked' : ''} style="width:20px;height:20px;accent-color:var(--accent);cursor:pointer"></div>
    <div class="labelled-value"><div><strong>Center dots</strong><small>Mark the center coordinates of detected fish</small></div><input type="checkbox" data-display-choice="show_dots" ${p.show_dots ? 'checked' : ''} style="width:20px;height:20px;accent-color:var(--accent);cursor:pointer"></div>
    <p class="muted" style="margin-top:12px">Display preferences only affect your screen's visual overlay. They do not alter AI counting, detection accuracy, or saved farm inventory.</p></section>`;
}
function timingForm() {
  const t=State.timing.settings;
  const labels={snapshot_seconds:'Shared snapshot interval (seconds)',median_window_seconds:'Median census window (seconds)',consistent_windows:'Matching census windows',zero_windows:'Empty-tank windows',demo_reconcile_seconds:'Demo reconciliation delay (seconds)'};
  openForm('Monitoring timing',Object.keys(labels).map(key=>field(key,labels[key],t[key],'number',`required min="${State.timing.limits[key][0]}" max="${State.timing.limits[key][1]}" step="1"`)).join(''),async form=>{
    const values=Object.fromEntries(Object.entries(Object.fromEntries(new FormData(form))).map(([key,value])=>[key,Number(value)]));
    State.timing=await api('/api/admin/monitoring-settings',{method:'PUT',body:values}); toast('Snapshot timing saved. Active camera windows restarted.'); await refresh();
  },'Save timing');
}
async function demoInitialize() { const farm=await api('/api/admin/demo/initialize',{method:'POST'}); State.farms=await api('/api/admin/farms'); updateFarmSelector(); State.demo=await api('/api/admin/demo/status'); toast('Demo farm created. Upload two clips.'); await refresh(); return farm; }
async function demoUpload() { const file=$('demoClipFile')?.files?.[0], farm=State.demo?.farm; if(!file || !farm)throw new Error('Choose a clip to upload first.'); const body=new FormData();body.append('file',file);await api('/api/tanks/upload-video',{method:'POST',body,farm_id:farm.id});toast('Demo clip uploaded.');await refresh(); }
function demoSetupForm() {
  const d=State.demo, clips=State.demoMedia || [], s=d.setup || {};
  if(clips.length<2){toast('Upload two different clips to the demo farm first.',true);return;}
  const options=selected=>clips.map((c,index)=>`<option value="${escapeHTML(c.source)}" ${selected===c.source?'selected':''}>Uploaded clip ${index+1} · ${escapeHTML(c.name)}</option>`).join('');
  openForm('Set up recorded demo',field('tank_name','Aquarium name',s.tank_name || 'Defense aquarium','text','required maxlength="120"')+field('starting_count','Independently verified starting fish',s.starting_count ?? 0,'number','required min="0" step="1"')+select('before_source','Before clip',options(s.before_source))+select('after_source','After clip',options(s.after_source))+`<label class="field"><span><input type="checkbox" name="whole_view" required> Both clips show the entire same aquarium from above.</span></label><p class="muted">Saving setup resets simulated records and keeps uploaded clips.</p>`,async form=>{
    const data=Object.fromEntries(new FormData(form));data.starting_count=Number(data.starting_count);data.whole_view=form.elements.whole_view.checked;
    State.demo=await api('/api/admin/demo/setup',{method:'POST',body:data});toast('Demo ready. Start the before phase.');await refresh();
  },'Save demo setup');
}
async function demoPhase(phase) { State.demo=await api('/api/admin/demo/phase',{method:'POST',body:{phase}});toast('Demo '+phase+' phase started.');await refresh(); }
async function demoReset() { State.demo=await api('/api/admin/demo/reset',{method:'POST'});toast('Demo run reset. Uploaded clips kept.');await refresh(); }
function monitoringAlerts() { return `<section class="panel"><div class="panel-header"><h2>Monitoring alerts</h2></div>${State.monitoring.alerts.length ? State.monitoring.alerts.slice(0,20).map(a=>`<div class="labelled-value"><div><strong>${escapeHTML(a.message)}</strong><small>${escapeHTML(a.created_at)}${a.tank_id ? ' · '+escapeHTML(a.tank_id) : ''}</small></div><span class="pill ${a.resolved_at ? 'neutral' : 'amber'}">${a.resolved_at ? 'Recovered' : 'Needs attention'}</span></div>`).join('') : '<p class="muted">No monitoring alerts recorded.</p>'}</section>`; }
function engineNotice() { return State.engine?.status==='ready' ? '' : `<p class="service-status" role="status">${State.engine?.status==='degraded' ? 'Counting service: reduced coverage. Ask Admin to check it.' : 'Counting service unavailable. Ask Admin to check it.'}</p>`; }
function renderAdminDashboard() {
  const data = State.admin || { summary: {}, farms: [] }, s = data.summary;
  const farmChart = data.farms.length ? `<section class="panel"><div class="panel-header"><div><h2>Saved fish population by farm</h2><p>Compare stocked fish across all registered farms.</p></div></div>${chart(data.farms.map(f => f.name), [{ name: 'Saved fish', color: '#197a60', values: data.farms.map(f => f.summary.total_population || 0) }], 'Saved fish population by farm', '', { id: 'admin-farms', defaultMode: 'bar', categorical: true, forceDemo: false })}</section>` : '';
  return heading('Farm administration', 'Review all farms, follow recording gaps, and open a farm to manage its records.', action('Create farmer account', 'account-new', '', '', 'plus')) + productionPanel() +
    `<div class="kpis">${kpi('Registered farms', fmt(s.total_farms), 'Includes the preserved existing farm', 'accounts')}${kpi('Saved fish population', fmt(s.total_population), 'Across all farm inventories', 'fish')}${kpi("Today's mortality", pct(s.mortality_rate_pct), 'Includes estimates; weighted across observed farms', 'mortality', 'red')}${kpi('Tanks without observations', fmt(s.missing_checks), 'No recorded mortality observation today', 'analytics', 'amber')}</div>` + engineNotice() +
    farmChart +
    `<section class="panel"><div class="panel-header"><div><h2>Farm overview</h2><p>Only Admin can see this combined view.</p></div>${action('Refresh', 'refresh', '', 'secondary small')}</div>` + table(['Farm', 'Saved fish', 'Estimated feed / day', 'Mortality today', 'Observed tanks', 'Manage'], data.farms.map(f => `<tr><td><strong>${escapeHTML(f.name)}</strong></td><td>${fmt(f.summary.total_population)}</td><td>${fmt(f.summary.total_feed_kg, 3)} kg</td><td>${pct(f.summary.mortality_rate_pct)}</td><td>${f.summary.mortality_checked_tanks}/${f.summary.mortality_expected_tanks}</td><td>${action('Open farm', 'farm', f.id, 'secondary small', 'arrow')}</td></tr>`)) + '</section>';
}
function tankCard(t, full = true) {
  const status = t.status === 'inactive' ? 'Archived' : t.capacity_pct > 100 ? 'Over capacity' : t.status === 'quarantine' ? 'Quarantine' : 'Active';
  return `<article class="tank-card" data-monitor-tank="${escapeHTML(t.tank_id)}"><div class="tank-card-top"><div><h3>${escapeHTML(t.name)}</h3><span class="muted">${escapeHTML(t.tank_id)}</span></div><span class="pill ${status === 'Over capacity' ? 'red' : status === 'Quarantine' ? 'amber' : status === 'Archived' ? 'neutral' : ''}">${status}</span></div><div class="tank-count">${fmt(t.current_count)}<small>saved fish</small></div><div class="capacity-bar"><span style="width:${Math.min(100, Number(t.capacity_pct))}%"></span></div><small class="muted">${fmt(t.current_count)} of ${fmt(t.max_capacity)} capacity · ${fmt(t.capacity_pct, 1)}%</small><div class="tank-details"><div><span>Estimated biomass</span><strong>${fmt(t.biomass_kg, 3)} kg</strong></div><div><span>Daily feed estimate</span><strong>${fmt(t.daily_feed_kg, 3)} kg</strong></div><div><span>Camera-view occupancy</span><strong data-monitor-field="occupancy">${freshMonitoring(tankStream(t.tank_id)) ? fmt((visibleFishCount(tankStream(t.tank_id)) ?? tankStream(t.tank_id).data.live_count) / Math.max(1,t.max_capacity) * 100,1)+'%' : '\u2014'}</strong></div></div><div class="tank-actions">${action('Monitor tank', 'count', t.tank_id, '', 'camera')}${full ? action('Stock fish', 'stock', t.tank_id, 'secondary small') : ''}${action('Mortality check', 'mortality', t.tank_id, 'secondary small')}${full ? action('Edit tank', 'tank-edit', t.tank_id, 'secondary small') : ''}</div></article>`;
}
function renderTanks() {
  const tanks=monitorTanks();
  if(!tanks.some(t=>t.tank_id===State.countTank)) { State.countTank=tanks[0]?.tank_id; if(!State.countTank)State.tankView='grid'; }
  return heading('Tank Management','Click a tank to open its live view. Other cameras keep running.',action('Start all','monitor-all','','','play')+action('Add tank','tank-new','','secondary','plus'))+productionPanel()+
    (State.tankView==='inspect' ? '' : `<div class="tank-view-tools"><span class="muted">Your tank cameras</span>${displayControls()}</div>`)+
    (State.tankView==='inspect' ? '<div id="tankInspectorHost"></div>' : `<div class="monitoring-grid">${tanks.map(monitoringTile).join('') || empty('Create your first tank','Add its starting population and camera.',action('Add tank','tank-new','','','plus'))}</div>`);
}
function renderFood() {
  const tanks = monitorTanks(), total = tanks.reduce((sum,t) => sum+t.daily_feed_kg,0), biomass = tanks.reduce((sum,t) => sum+t.biomass_kg,0);
  const foodChart = tanks.length ? `<section class="panel"><div class="panel-header"><div><h2>Daily feed distribution by tank</h2><p>Compare daily feed requirements across active tanks.</p></div></div>${chart(tanks.map(t => t.name), [{ name: 'Daily feed', color: '#197a60', values: tanks.map(t => Number((t.daily_feed_kg || 0).toFixed(3))) }], 'Daily feed distribution by tank', ' kg', { id: 'food-share', defaultMode: 'bar', categorical: true, forceDemo: false })}</section>` : '';
  return heading('Food Management', 'Plan feed from saved population and your configured feeding settings.', action('Edit tank settings', 'view', 'tanks', 'secondary', 'tanks')) +
    `<div class="kpis">${kpi('Estimated feed today', fmt(total,3)+' kg', 'Total daily requirements across active tanks', 'food')}${kpi('Seven-day feed estimate', fmt(total*7,3)+' kg', 'Assumes unchanged stock, weight and feeding rate', 'food', 'amber')}${kpi('Estimated biomass', fmt(biomass,3)+' kg', 'Saved fish x configured average weight', 'fish')}${kpi('Tanks in the feed plan', fmt(tanks.length), 'Archived tanks are excluded', 'tanks')}</div>` +
    foodChart +
    `<section class="panel"><div class="panel-header"><div><h2>Today's estimated feed requirements</h2><p>Saved fish &times; configured weight &divide; 1,000 &times; daily feeding percentage</p></div></div>${table(['Tank','Saved fish','Configured average weight','Daily rate','Daily requirement','Share of daily feed'], tanks.map(t => `<tr><td><strong>${escapeHTML(t.name)}</strong><small>${escapeHTML(t.tank_id)}</small></td><td>${fmt(t.current_count)}</td><td>${fmt(t.avg_weight_g,3)} g</td><td>${fmt(t.feed_rate_pct*100,1)}%</td><td><strong>${fmt(t.daily_feed_kg,3)} kg</strong></td><td>${total ? fmt(t.daily_feed_kg/total*100,1)+'%' : '\u2014'}</td></tr>`), 'Add a tank to build your feed plan.')}</section>` +
    `<div class="grid-two"><section class="panel"><div class="panel-header"><h2>Feed planning insights</h2></div>${tanks.filter(t => t.current_count>0).sort((a,b) => b.daily_feed_kg-a.daily_feed_kg).map(t => `<div class="labelled-value"><div><strong>${escapeHTML(t.name)}</strong><small>${fmt(t.biomass_kg,3)} kg estimated biomass &middot; ${fmt(t.feed_rate_pct*100,1)}% daily rate</small></div><strong>${fmt(t.daily_feed_kg*7,3)} kg / 7 days</strong></div>`).join('') || empty('No stocked tanks yet','Saved stock provides the basis for feed estimates.')}</section><section class="panel feed-guidance"><h2>Understand your estimate</h2><p>Requirements use saved population. In Production Mode, validated whole-tank cameras automatically reconcile this population.</p><p>Configured average weight is a manual feeding input. Review it when fish grow, and adjust the feeding percentage in Tank Management.</p><p>The seven-day estimate uses today's settings; it does not predict growth or future stock changes.</p></section></div>`;
}
function dispersalTable(records) { return table(['Date', 'Reference', 'Tank', 'Recipient', 'Activity', 'Fish', 'Sales revenue'], records.map(d => `<tr><td>${escapeHTML(d.timestamp)}</td><td>${escapeHTML(d.dispersal_id)}</td><td>${escapeHTML(State.report?.tanks.find(t => t.tank_id === d.tank_id)?.name || d.tank_id)}</td><td>${escapeHTML(d.recipient)}</td><td>${d.type === 'sale' ? 'Sale' : 'Transfer'}</td><td>${fmt(d.count)}</td><td>${d.type === 'sale' ? money(d.total_revenue_php) : '—'}</td></tr>`), 'No dispersals recorded.'); }
function renderDispersals() { const s = State.report?.summary || {}; return heading('Dispersal Management', 'Record sales or transfers. Confirm quantities before fish are deducted from saved stock.', action('Record dispersal', 'dispersal-new', '', '', 'plus')) + `<div class="kpis">${kpi('Fish dispersed', fmt(s.total_dispersed_count), 'All recorded sales and transfers', 'dispersals')}${kpi('Recorded sales revenue', money(s.dispersal_earnings), 'Sales only; transfers do not earn revenue', 'analytics')}${kpi('Saved population', fmt(s.total_population), 'Fish remaining in active tanks', 'fish')}${kpi('Confirmed deaths today', fmt(s.confirmed_mortality_count), 'Deaths are recorded separately from dispersal', 'mortality', 'red')}</div><section class="panel"><div class="panel-header"><h2>Dispersal ledger</h2>${download('Export farm report', '/api/reports/export/csv')}</div>${dispersalTable(State.report?.dispersals || [])}</section>`; }
const CHART_W = 720, CHART_H = 230, CHART_L = 52, CHART_T = 16, CHART_B = 36, CHART_R = 14;
const CHART_PW = CHART_W - CHART_L - CHART_R, CHART_PH = CHART_H - CHART_T - CHART_B;

function chartX(index, count, mode) {
  if (mode === 'bar') return CHART_L + (index + 0.5) * (CHART_PW / Math.max(1, count));
  return CHART_L + (count <= 1 ? CHART_PW / 2 : index * CHART_PW / (count - 1));
}
function chartY(value, max) {
  return CHART_T + CHART_PH - (Math.max(0, value) / Math.max(1e-6, max)) * CHART_PH;
}
function formatChartVal(value, suffix = '') {
  if (value == null) return 'No record';
  const num = Number(value);
  const digits = suffix === '%' ? 2 : (Number.isInteger(num) ? 0 : (Math.abs(num) < 10 ? 3 : 2));
  return fmt(num, digits) + suffix;
}
function buildChartInnerHTML(chartId) {
  const cfg = State.chartRegistry.get(chartId);
  if (!cfg) return '';
  let pref = State.chartPrefs[chartId];
  if (!pref) {
    pref = { mode: cfg.defaultMode || 'area', hidden: new Set(), zoom: null };
    State.chartPrefs[chartId] = pref;
  }
  if (pref.zoom && (pref.zoom[0] < 0 || pref.zoom[1] >= cfg.labels.length || pref.zoom[1] - pref.zoom[0] < 1)) {
    pref.zoom = null;
  }
  const [zStart, zEnd] = pref.zoom || [0, Math.max(0, cfg.labels.length - 1)];
  const vLabels = cfg.labels.slice(zStart, zEnd + 1);
  const vDatasets = cfg.datasets.map((d, idx) => ({
    ...d,
    idx,
    hidden: pref.hidden.has(idx),
    values: d.values.slice(zStart, zEnd + 1)
  }));
  const visibleDatasets = vDatasets.filter(d => !d.hidden);
  const activeDatasets = visibleDatasets.length ? visibleDatasets : vDatasets.slice(0, 1);
  const allVals = activeDatasets.flatMap(d => d.values.filter(v => v != null));
  const rawMax = allVals.length ? Math.max(...allVals) : 1;
  const max = (rawMax > 0 ? rawMax : 1) * 1.12;
  const mode = pref.mode;

  const primary = activeDatasets[0];
  let latestVal = null;
  if (primary) {
    for (let i = primary.values.length - 1; i >= 0; i--) {
      if (primary.values[i] != null) { latestVal = primary.values[i]; break; }
    }
  }
  const peakVal = allVals.length ? Math.max(...allVals) : null;
  const statsHTML = `<div class="chart-summary-stats">` +
    (latestVal != null ? `<span>Latest: <strong>${escapeHTML(formatChartVal(latestVal, cfg.suffix))}</strong></span>` : '') +
    (peakVal != null ? `<span>Peak: <strong>${escapeHTML(formatChartVal(peakVal, cfg.suffix))}</strong></span>` : '') +
    (pref.zoom ? `<span>Showing <strong>${vLabels.length}</strong> of ${cfg.labels.length}</span>` : '') +
    `</div>`;

  const modeButtons = [['area', 'Area', 'chartArea'], ['line', 'Line', 'chartLine'], ['bar', 'Bar', 'chartBar']].map(([m, label, ic]) =>
    `<button type="button" class="chart-mode-btn${mode === m ? ' active' : ''}" data-chart-mode="${m}" aria-pressed="${mode === m}">${icon(ic)}<span>${label}</span></button>`
  ).join('');
  const toolbar = `<div class="chart-toolbar">${statsHTML}<div class="chart-actions">${pref.zoom ? `<button type="button" class="chart-reset-zoom" data-chart-reset="${escapeHTML(chartId)}">${icon('zoomReset')}<span>Reset zoom</span></button>` : ''}<div class="chart-mode-group" role="group" aria-label="Chart style">${modeButtons}</div></div></div>`;

  let svg = `<svg viewBox="0 0 ${CHART_W} ${CHART_H}" role="img" aria-label="${escapeHTML(cfg.description)}"><title>${escapeHTML(cfg.description)}</title>`;
  if (mode === 'area') {
    svg += '<defs>' + activeDatasets.map(d => `<linearGradient id="grad-${escapeHTML(chartId)}-${d.idx}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${d.color}" stop-opacity="0.26"/><stop offset="100%" stop-color="${d.color}" stop-opacity="0.02"/></linearGradient>`).join('') + '</defs>';
  }
  const tickDigits = max < 10 ? 2 : (cfg.suffix ? 1 : 0);
  for (let i = 0; i <= 4; i++) {
    const yy = CHART_T + CHART_PH * i / 4;
    svg += `<line x1="${CHART_L}" y1="${yy.toFixed(1)}" x2="${CHART_W - CHART_R}" y2="${yy.toFixed(1)}" stroke="${i === 4 ? '#cfd9ce' : '#e7eee5'}"/>` +
      `<text x="${CHART_L - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" fill="#718274" font-size="10">${fmt(max * (1 - i / 4), tickDigits)}${cfg.suffix}</text>`;
  }
  const step = Math.max(1, Math.ceil(vLabels.length / 6));
  vLabels.forEach((label, i) => {
    if (i === 0 || i === vLabels.length - 1 || i % step === 0) {
      const shortLabel = label.length > 14 ? label.slice(0, 13) + '…' : label;
      svg += `<text x="${chartX(i, vLabels.length, mode).toFixed(1)}" y="${CHART_H - 9}" text-anchor="middle" fill="#718274" font-size="10">${escapeHTML(shortLabel)}</text>`;
    }
  });

  if (mode === 'bar') {
    const nVis = Math.max(1, activeDatasets.length);
    const slotW = CHART_PW / Math.max(1, vLabels.length);
    const groupW = Math.min(slotW * 0.72, 56);
    const gap = nVis > 1 ? 3 : 0;
    const barW = Math.max(4, (groupW - gap * (nVis - 1)) / nVis);
    const baseY = CHART_T + CHART_PH;
    activeDatasets.forEach((d, vi) => {
      svg += `<g class="chart-series" data-series-idx="${d.idx}">`;
      d.values.forEach((v, i) => {
        if (v == null) return;
        const cx = chartX(i, vLabels.length, 'bar');
        const bx = cx - groupW / 2 + vi * (barW + gap);
        const by = chartY(v, max);
        const bh = Math.max(v > 0 ? 2 : 0, baseY - by);
        svg += `<rect class="chart-bar" data-idx="${i}" x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${d.color}" opacity="0.9" tabindex="0"><title>${escapeHTML(d.name)} · ${escapeHTML(vLabels[i])}: ${escapeHTML(formatChartVal(v, cfg.suffix))}</title></rect>`;
      });
      svg += '</g>';
    });
  } else {
    const baseY = (CHART_T + CHART_PH).toFixed(1);
    activeDatasets.forEach(d => {
      svg += `<g class="chart-series" data-series-idx="${d.idx}">`;
      let segment = [];
      let segXs = [];
      const flush = () => {
        if (segment.length >= 2) {
          if (mode === 'area') {
            svg += `<polygon points="${segXs[0]},${baseY} ${segment.join(' ')} ${segXs[segXs.length - 1]},${baseY}" fill="url(#grad-${escapeHTML(chartId)}-${d.idx})"/>`;
          }
          svg += `<polyline points="${segment.join(' ')}" fill="none" stroke="${d.color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>`;
        }
        segment = [];
        segXs = [];
      };
      d.values.forEach((v, i) => {
        if (v == null) { flush(); return; }
        const px = chartX(i, vLabels.length, mode).toFixed(1);
        const py = chartY(v, max).toFixed(1);
        segment.push(`${px},${py}`);
        segXs.push(px);
      });
      flush();
      d.values.forEach((v, i) => {
        if (v != null) {
          svg += `<circle class="chart-point" data-idx="${i}" cx="${chartX(i, vLabels.length, mode).toFixed(1)}" cy="${chartY(v, max).toFixed(1)}" r="3.8" fill="${d.color}" stroke="white" stroke-width="1.5" tabindex="0"><title>${escapeHTML(d.name)} · ${escapeHTML(vLabels[i])}: ${escapeHTML(formatChartVal(v, cfg.suffix))}</title></circle>`;
        }
      });
      svg += '</g>';
    });
  }

  svg += `<line class="chart-crosshair" x1="0" y1="${CHART_T}" x2="0" y2="${CHART_T + CHART_PH}" hidden/>`;
  svg += `<g class="chart-active-rings"></g>`;
  svg += `<rect class="chart-brush" x="0" y="${CHART_T}" width="0" height="${CHART_PH}" hidden/>`;
  svg += `<rect class="chart-hit-area" x="${CHART_L}" y="${CHART_T}" width="${CHART_PW}" height="${CHART_PH}" fill="transparent" tabindex="0" aria-label="Interactive chart area. Hover or click to inspect values, arrow keys to step, or drag to zoom."/>`;
  svg += '</svg>';

  const legend = `<div class="chart-legend">${vDatasets.map(d => `<button type="button" class="chart-legend-btn${d.hidden ? ' is-hidden' : ''}" data-chart-series="${d.idx}" aria-pressed="${!d.hidden}"><i class="legend-dot" style="background:${d.color}"></i><span>${escapeHTML(d.name)}</span></button>`).join('')}</div>`;
  const caption = cfg.isDemo
    ? 'Demonstration view · hover or click points to inspect, drag to zoom, or switch chart type.'
    : 'Hover or click points to inspect, drag to zoom, or toggle legend items. Gaps indicate unavailable records.';

  cfg.vLabels = vLabels;
  cfg.activeDatasets = activeDatasets;
  cfg.max = max;
  cfg.mode = mode;
  cfg.zStart = zStart;

  return `${toolbar}<div class="charts" data-chart-plot="${escapeHTML(chartId)}">${svg}<div class="chart-tooltip" hidden></div></div>${legend}<p class="chart-caption">${caption}</p>`;
}

function chart(labels, datasets, description, suffix = '', options = {}) {
  let values = datasets.flatMap(d => d.values.filter(v => v != null));
  const isDemo = options.forceDemo !== undefined ? options.forceDemo : (!State.production?.enabled || State.report?.simulated || State.farms?.find(f => f.id === State.farm)?.is_demo || !values.length);
  if (!labels || labels.length === 0) {
    labels = Array.from({length: 7}, (_, i) => {
      const d = new Date();
      d.setDate(d.getDate() - (6 - i));
      return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
    });
  }
  if (!values.length || (isDemo && values.every(v => v === 0) && datasets.some(d => d.name.includes('Saved') || d.name.includes('population')))) {
    if (isDemo) {
      const fallbackPop = (State.report?.summary?.total_population && State.report?.summary?.total_population > 0) ? State.report.summary.total_population : 10;
      datasets = datasets.map(d => ({
        ...d,
        values: labels.map(() => (d.name.includes('Saved') || d.name.includes('population')) ? fallbackPop : 0)
      }));
      values = datasets.flatMap(d => d.values.filter(v => v != null));
    } else {
      return empty('No recorded chart data', 'Missing records are left blank. Enable validated Production monitoring to build trends.');
    }
  }
  const chartId = options.id || ('chart-' + (State.chartRegistry.size + 1));
  State.chartRegistry.set(chartId, {
    id: chartId,
    labels,
    datasets,
    description,
    suffix,
    isDemo,
    defaultMode: options.defaultMode || 'area',
    categorical: Boolean(options.categorical),
    activeIdx: null,
    pinnedIdx: null
  });
  return `<div class="chart-widget" data-chart-id="${escapeHTML(chartId)}">${buildChartInnerHTML(chartId)}</div>`;
}

let chartsInitialized = false;
function initChartInteractions() {
  if (chartsInitialized) return;
  chartsInitialized = true;
  const main = $('main');
  let drag = null;

  function chartMetrics(widget) {
    const chartsEl = widget?.querySelector('.charts');
    const svg = chartsEl?.querySelector('svg');
    if (!chartsEl || !svg) return null;
    const svgRect = svg.getBoundingClientRect();
    const hostRect = chartsEl.getBoundingClientRect();
    const scale = Math.min(svgRect.width / CHART_W, svgRect.height / CHART_H) || 1;
    const vbLeft = svgRect.left + (svgRect.width - CHART_W * scale) / 2;
    const vbTop = svgRect.top + (svgRect.height - CHART_H * scale) / 2;
    return { chartsEl, svg, svgRect, hostRect, scale, vbLeft, vbTop };
  }

  function nearestIdx(widget, cfg, clientX) {
    const m = chartMetrics(widget);
    if (!m || !cfg?.vLabels?.length) return 0;
    const svgX = (clientX - m.vbLeft) / Math.max(0.01, m.scale);
    let best = 0, bestDist = Infinity;
    for (let i = 0; i < cfg.vLabels.length; i++) {
      const dist = Math.abs(chartX(i, cfg.vLabels.length, cfg.mode) - svgX);
      if (dist < bestDist) { bestDist = dist; best = i; }
    }
    return best;
  }

  function showAt(widget, chartId, localIdx, pinned = false) {
    const cfg = State.chartRegistry.get(chartId);
    const m = chartMetrics(widget);
    if (!cfg || !m || !cfg.vLabels?.length) return;
    const idx = Math.max(0, Math.min(cfg.vLabels.length - 1, localIdx));
    cfg.activeIdx = idx;
    const xSvg = chartX(idx, cfg.vLabels.length, cfg.mode);
    const crosshair = m.svg.querySelector('.chart-crosshair');
    if (crosshair) {
      crosshair.setAttribute('x1', xSvg.toFixed(1));
      crosshair.setAttribute('x2', xSvg.toFixed(1));
      crosshair.removeAttribute('hidden');
    }
    const rings = m.svg.querySelector('.chart-active-rings');
    let sumY = 0, countY = 0;
    if (rings) {
      rings.innerHTML = cfg.activeDatasets.map(d => {
        const v = d.values[idx];
        if (v == null) return '';
        const cy = chartY(v, cfg.max);
        sumY += cy; countY++;
        return `<circle class="chart-active-ring" cx="${xSvg.toFixed(1)}" cy="${cy.toFixed(1)}" r="6.5" stroke="${d.color}"/>`;
      }).join('');
    }
    const tooltip = m.chartsEl.querySelector('.chart-tooltip');
    if (!tooltip) return;
    const rows = cfg.activeDatasets.map(d => {
      const v = d.values[idx];
      let deltaHTML = '';
      if (v != null && idx > 0) {
        let prev = null;
        for (let k = idx - 1; k >= 0; k--) {
          if (d.values[k] != null) { prev = d.values[k]; break; }
        }
        if (prev != null) {
          const diff = v - prev;
          if (Math.abs(diff) > 1e-6) {
            const sign = diff > 0 ? '+' : '';
            deltaHTML = `<span class="chart-tooltip-delta ${diff > 0 ? 'up' : 'down'}">(${sign}${escapeHTML(formatChartVal(diff, cfg.suffix))})</span>`;
          }
        }
      }
      return `<div class="chart-tooltip-row"><span class="chart-tooltip-name"><i class="legend-dot" style="background:${d.color}"></i>${escapeHTML(d.name)}</span><span class="chart-tooltip-val">${escapeHTML(formatChartVal(v, cfg.suffix))}${deltaHTML}</span></div>`;
    }).join('');
    tooltip.innerHTML = `<div class="chart-tooltip-head"><span>${escapeHTML(cfg.vLabels[idx])}</span>${pinned ? '<span class="chart-tooltip-pin">Pinned</span>' : ''}</div>${rows}`;
    tooltip.hidden = false;

    const ttRect = tooltip.getBoundingClientRect();
    const xPx = (m.vbLeft - m.hostRect.left) + xSvg * m.scale;
    const avgYSvg = countY ? (sumY / countY) : (CHART_T + CHART_PH / 2);
    const yPx = (m.vbTop - m.hostRect.top) + avgYSvg * m.scale;
    let leftPx = xPx + 14;
    if (leftPx + ttRect.width > m.hostRect.width - 8) leftPx = xPx - ttRect.width - 14;
    leftPx = Math.max(8, Math.min(m.hostRect.width - ttRect.width - 8, leftPx));
    const topPx = Math.max(8, Math.min(m.hostRect.height - ttRect.height - 8, yPx - ttRect.height / 2));
    tooltip.style.left = `${Math.round(leftPx)}px`;
    tooltip.style.top = `${Math.round(topPx)}px`;
  }

  function hideOverlay(widget, chartId) {
    const cfg = State.chartRegistry.get(chartId);
    if (cfg?.pinnedIdx != null) { showAt(widget, chartId, cfg.pinnedIdx, true); return; }
    const crosshair = widget?.querySelector('.chart-crosshair');
    if (crosshair) crosshair.setAttribute('hidden', '');
    const rings = widget?.querySelector('.chart-active-rings');
    if (rings) rings.innerHTML = '';
    const tooltip = widget?.querySelector('.chart-tooltip');
    if (tooltip) tooltip.hidden = true;
  }

  function redrawChart(chartId) {
    const widget = main.querySelector(`[data-chart-id="${CSS.escape(chartId)}"]`);
    if (!widget) return;
    widget.innerHTML = buildChartInnerHTML(chartId);
    const cfg = State.chartRegistry.get(chartId);
    if (cfg?.pinnedIdx != null && cfg.pinnedIdx < cfg.vLabels.length) {
      showAt(widget, chartId, cfg.pinnedIdx, true);
    }
  }

  main.addEventListener('click', e => {
    const modeBtn = e.target.closest('[data-chart-mode]');
    if (modeBtn) {
      const widget = modeBtn.closest('[data-chart-id]');
      const chartId = widget?.dataset.chartId;
      if (!chartId || !State.chartRegistry.has(chartId)) return;
      State.chartPrefs[chartId].mode = modeBtn.dataset.chartMode;
      State.chartRegistry.get(chartId).pinnedIdx = null;
      redrawChart(chartId);
      return;
    }
    const resetBtn = e.target.closest('[data-chart-reset]');
    if (resetBtn) {
      const chartId = resetBtn.dataset.chartReset;
      if (!chartId || !State.chartPrefs[chartId]) return;
      State.chartPrefs[chartId].zoom = null;
      if (State.chartRegistry.has(chartId)) State.chartRegistry.get(chartId).pinnedIdx = null;
      redrawChart(chartId);
      return;
    }
    const legendBtn = e.target.closest('[data-chart-series]');
    if (legendBtn) {
      const widget = legendBtn.closest('[data-chart-id]');
      const chartId = widget?.dataset.chartId;
      const cfg = State.chartRegistry.get(chartId);
      const pref = State.chartPrefs[chartId];
      if (!cfg || !pref) return;
      const sIdx = Number(legendBtn.dataset.chartSeries);
      if (pref.hidden.has(sIdx)) pref.hidden.delete(sIdx);
      else if (cfg.datasets.length - pref.hidden.size <= 1) { toast('Keep at least one series visible.'); return; }
      else pref.hidden.add(sIdx);
      redrawChart(chartId);
    }
  });

  main.addEventListener('pointerdown', e => {
    const hit = e.target.closest('.chart-hit-area');
    if (!hit || (e.pointerType === 'mouse' && e.button !== 0)) return;
    const widget = hit.closest('[data-chart-id]');
    const chartId = widget?.dataset.chartId;
    const cfg = State.chartRegistry.get(chartId);
    const m = chartMetrics(widget);
    if (!cfg || !m) return;
    const svgX = Math.max(CHART_L, Math.min(CHART_L + CHART_PW, (e.clientX - m.vbLeft) / Math.max(0.01, m.scale)));
    drag = {
      chartId, widget, hit,
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startSvgX: svgX,
      startIdx: nearestIdx(widget, cfg, e.clientX),
      moved: false
    };
    try { hit.setPointerCapture(e.pointerId); } catch (_) { }
  });

  main.addEventListener('pointermove', e => {
    if (drag) {
      const cfg = State.chartRegistry.get(drag.chartId);
      const m = chartMetrics(drag.widget);
      if (!cfg || !m) return;
      if (Math.abs(e.clientX - drag.startClientX) > 10 && cfg.vLabels.length >= 4) {
        drag.moved = true;
        const curSvgX = Math.max(CHART_L, Math.min(CHART_L + CHART_PW, (e.clientX - m.vbLeft) / Math.max(0.01, m.scale)));
        const brush = m.svg.querySelector('.chart-brush');
        if (brush) {
          brush.setAttribute('x', Math.min(drag.startSvgX, curSvgX).toFixed(1));
          brush.setAttribute('width', Math.abs(curSvgX - drag.startSvgX).toFixed(1));
          brush.removeAttribute('hidden');
        }
      }
      return;
    }
    const hit = e.target.closest('.chart-hit-area');
    if (!hit || e.pointerType === 'touch') return;
    const widget = hit.closest('[data-chart-id]');
    const chartId = widget?.dataset.chartId;
    const cfg = State.chartRegistry.get(chartId);
    if (!cfg || cfg.pinnedIdx != null) return;
    showAt(widget, chartId, nearestIdx(widget, cfg, e.clientX), false);
  });

  function finishDrag(e) {
    if (!drag) return;
    const d = drag; drag = null;
    try { d.hit.releasePointerCapture(e.pointerId); } catch (_) { }
    const brush = d.widget.querySelector('.chart-brush');
    if (brush) brush.setAttribute('hidden', '');
    const cfg = State.chartRegistry.get(d.chartId);
    if (!cfg) return;
    if (d.moved) {
      const endIdx = nearestIdx(d.widget, cfg, e.clientX);
      const lo = Math.min(d.startIdx, endIdx), hi = Math.max(d.startIdx, endIdx);
      if (hi - lo >= 1) {
        const base = cfg.zStart || 0;
        State.chartPrefs[d.chartId].zoom = [base + lo, base + hi];
        cfg.pinnedIdx = null;
        redrawChart(d.chartId);
        return;
      }
    }
    cfg.pinnedIdx = cfg.pinnedIdx === d.startIdx ? null : d.startIdx;
    if (cfg.pinnedIdx != null) showAt(d.widget, d.chartId, cfg.pinnedIdx, true);
    else if (e.pointerType === 'touch') hideOverlay(d.widget, d.chartId);
    else showAt(d.widget, d.chartId, d.startIdx, false);
  }
  main.addEventListener('pointerup', finishDrag);
  main.addEventListener('pointercancel', finishDrag);

  main.addEventListener('pointerover', e => {
    const legendBtn = e.target.closest('[data-chart-series]');
    if (legendBtn) {
      const widget = legendBtn.closest('[data-chart-id]');
      const sIdx = legendBtn.dataset.chartSeries;
      widget?.querySelectorAll('.chart-series').forEach(g => g.classList.toggle('is-dimmed', g.dataset.seriesIdx !== sIdx));
    }
    const point = e.target.closest('.chart-point, .chart-bar');
    if (point) {
      const widget = point.closest('[data-chart-id]');
      const chartId = widget?.dataset.chartId;
      const cfg = State.chartRegistry.get(chartId);
      if (cfg && cfg.pinnedIdx == null) showAt(widget, chartId, Number(point.dataset.idx), false);
    }
  });

  main.addEventListener('pointerout', e => {
    const legendBtn = e.target.closest('[data-chart-series]');
    if (legendBtn && !legendBtn.contains(e.relatedTarget)) {
      const widget = legendBtn.closest('[data-chart-id]');
      widget?.querySelectorAll('.chart-series').forEach(g => g.classList.remove('is-dimmed'));
    }
    const plot = e.target.closest('.charts');
    if (plot && !plot.contains(e.relatedTarget) && !drag) {
      const widget = plot.closest('[data-chart-id]');
      hideOverlay(widget, widget?.dataset.chartId);
    }
  });

  main.addEventListener('focusin', e => {
    const point = e.target.closest('.chart-point, .chart-bar');
    if (!point) return;
    const widget = point.closest('[data-chart-id]');
    const chartId = widget?.dataset.chartId;
    if (chartId) showAt(widget, chartId, Number(point.dataset.idx), false);
  });

  main.addEventListener('focusout', e => {
    const widget = e.target.closest('[data-chart-id]');
    if (widget && !widget.contains(e.relatedTarget)) hideOverlay(widget, widget.dataset.chartId);
  });

  main.addEventListener('keydown', e => {
    const widget = e.target.closest('[data-chart-id]');
    if (!widget || !e.target.closest('.charts')) return;
    const chartId = widget.dataset.chartId;
    const cfg = State.chartRegistry.get(chartId);
    if (!cfg || !cfg.vLabels?.length) return;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      const cur = cfg.activeIdx ?? (e.key === 'ArrowRight' ? -1 : cfg.vLabels.length);
      const next = Math.max(0, Math.min(cfg.vLabels.length - 1, cur + (e.key === 'ArrowRight' ? 1 : -1)));
      cfg.pinnedIdx = next;
      showAt(widget, chartId, next, true);
    } else if (e.key === 'Escape') {
      cfg.pinnedIdx = null;
      hideOverlay(widget, chartId);
    }
  });
}
function renderAnalytics() {
  const m = State.mortality || { summary: {}, records: [], tank_series: {}, timeline: [] }, s = m.summary;
  const isDemo = !State.production?.enabled || State.report?.simulated || State.farms?.find(f => f.id === State.farm)?.is_demo;
  const params = new URLSearchParams({ tank_id: State.filters.tank_id, days: State.filters.days, severity: State.filters.severity });
  const metric = State.filters.metric;
  let timeline = m.timeline || [];
  let timelineDates = m.timeline_dates || [];
  if (isDemo && (!timeline || timeline.length === 0)) {
    const daysCount = Number(State.filters.days) || 7;
    timeline = Array.from({length: daysCount}, (_, i) => {
      const d = new Date();
      d.setDate(d.getDate() - (daysCount - 1 - i));
      return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
    });
    timelineDates = Array.from({length: daysCount}, (_, i) => {
      const d = new Date();
      d.setDate(d.getDate() - (daysCount - 1 - i));
      return d.toISOString().slice(0, 10);
    });
  }
  let datasets = Object.values(m.tank_series).map(t => ({ name: t.tank_name, color: t.color, values: timelineDates.map(day => { const row = m.records.find(r => r.tank_id === t.tank_id && r.date === day); if (row && row.population != null) return metric === 'population' ? row.population : metric === 'mortality_count' ? row.mortality_count : row.mortality_rate_pct; if (isDemo) return metric === 'population' ? (t.current_population ?? 10) : 0; return row ? (metric === 'population' ? row.population : metric === 'mortality_count' ? row.mortality_count : row.mortality_rate_pct) : null; }) }));
  if (isDemo && datasets.length === 0) {
    const tanks = State.report?.tanks || [];
    const seriesTanks = tanks.length > 0 ? tanks : [{ name: 'Defense aquarium', tank_id: 'DEMO-TANK', current_count: 10 }];
    datasets = seriesTanks.map((t, idx) => ({
      name: t.name || 'Aquarium',
      color: ['#087f8c', '#188657', '#a86e0a', '#775bc3'][idx % 4],
      values: timeline.map(() => metric === 'population' ? (t.current_count || 10) : 0)
    }));
  }
  return heading('Analytics & Reports', 'Review recorded population and losses, feeding requirements, and dispersal records in one place.', (s.estimated_mortality_count ? action('Review estimated losses','review-losses','','secondary','mortality') : '')+download('Export farm report', '/api/reports/export/csv')) +
    `<section class="panel"><div class="panel-header"><div><h2>Population & mortality ${isDemo ? '<span class="pill neutral">Demonstration</span>' : ''}</h2><p>Daily loss rate includes estimated losses and confirmed deaths ÷ (opening fish + incoming fish that day) × 100</p></div>${download('Export filtered mortality', '/api/analytics/mortality/export/csv?' + params)}</div><div class="filters"><label>Tank<select id="filterTank">${tankOptions(State.filters.tank_id, true)}</select></label><label>Period<select id="filterDays">${[7, 14, 30, 90].map(n => `<option value="${n}" ${n === Number(State.filters.days) ? 'selected' : ''}>${n} days</option>`).join('')}</select></label><label>Record filter<select id="filterSeverity">${[['all', 'All records'], ['normal', 'Below 1%'], ['elevated', '1% to 3%'], ['critical', 'Above 3%'], ['unrecorded', 'Rate unavailable']].map(([v, l]) => `<option value="${v}" ${v === State.filters.severity ? 'selected' : ''}>${l}</option>`).join('')}</select></label><label>Chart<select id="filterMetric">${[['mortality_rate', 'Daily loss rate'], ['population', 'Saved population'], ['mortality_count', 'Losses including estimates']].map(([v, l]) => `<option value="${v}" ${v === metric ? 'selected' : ''}>${l}</option>`).join('')}</select></label></div>${chart(timeline, datasets, metric === 'population' ? 'Recorded tank population' : metric === 'mortality_count' ? 'Daily losses including estimates' : 'Daily mortality rates', metric === 'mortality_rate' ? '%' : '', { id: 'analytics-main', defaultMode: 'area' })}</section>` +
    `<div class="kpis">${kpi('Losses including estimates', fmt(s.total_mortalities), 'Within selected dates and filters', 'mortality', 'red')}${kpi('Weighted daily mortality', pct(s.avg_mortality_rate_pct), 'Recorded deaths ÷ recorded fish-days', 'analytics')}${kpi('Daily check coverage', `${s.recorded_days || 0} / ${s.expected_days || 0}`, 'Recorded tank-days / possible tank-days', 'tanks', 'amber')}${kpi('Highest recorded rate', pct(s.peak_rate_pct), s.peak_date === 'N/A' ? 'No recorded rate' : `${s.peak_tank} · ${s.peak_date}`, 'mortality')}</div>` +
    `<section class="panel"><div class="panel-header"><h2>Daily mortality records</h2></div>${table(['Date', 'Tank', 'Opening fish', 'Incoming fish', 'Estimated losses', 'Confirmed deaths', 'Daily loss rate', 'Observation status'], m.records.map(r => `<tr><td>${escapeHTML(r.date)}</td><td>${escapeHTML(r.tank_name)}</td><td>${fmt(r.opening_population)}</td><td>${fmt(r.additions)}</td><td>${r.mortality_count == null ? 'Unavailable' : fmt(r.estimated_mortality_count)}</td><td>${fmt(r.confirmed_mortality_count)}</td><td>${pct(r.mortality_rate_pct)}</td><td><span class="pill ${r.severity === 'critical' ? 'red' : r.severity === 'elevated' ? 'amber' : r.severity === 'unrecorded' ? 'neutral' : ''}">${escapeHTML(r.status_label)}</span></td></tr>`))}<p class="chart-caption">A saved inventory correction makes that day's denominator unavailable. Historical openings are never invented.</p></section>` +
    `<section class="panel"><div class="panel-header"><h2>Saved tank inventory & feed estimates</h2></div>${table(['Tank', 'Fish', 'Biomass estimate', 'Feed rate', 'Daily feed estimate'], (State.report?.tanks || []).map(t => `<tr><td>${escapeHTML(t.name)}</td><td>${fmt(t.current_count)}</td><td>${fmt(t.biomass_kg, 3)} kg</td><td>${fmt(t.feed_rate_pct * 100, 1)}%</td><td>${fmt(t.daily_feed_kg, 3)} kg</td></tr>`))}</section><section class="panel"><div class="panel-header"><h2>Dispersal report</h2></div>${dispersalTable(State.report?.dispersals || [])}</section>`;
}
function renderAccounts() { return heading('Farms & Accounts', 'Each farmer has a private farm. Admin can view and manage all farms.', action('Create farmer account', 'account-new', '', '', 'plus')) + `<section class="panel"><div class="panel-header"><h2>Farmer accounts</h2></div>${table(['Farmer', 'Username', 'Farm', 'Access', 'Manage'], State.accounts.filter(u => u.role === 'user').map(u => `<tr><td><strong>${escapeHTML(u.display_name)}</strong></td><td>${escapeHTML(u.username)}</td><td>${escapeHTML(u.farm_name)}</td><td><span class="pill ${u.active ? '' : 'neutral'}">${u.active ? 'Active' : 'Disabled'}</span>${u.must_change_password ? '<small>Password change required</small>' : ''}</td><td>${action('Open farm', 'farm', u.farm_id, 'secondary small')}${action('Manage access', 'account-edit', u.id, 'secondary small')}</td></tr>`), 'No farmer accounts yet.')}</section><section class="panel"><div class="panel-header"><h2>Recent Admin & farm activity</h2><p>Account passwords and camera credentials are not recorded here.</p></div>${table(['Recorded', 'Account', 'Farm', 'Action'], State.audit.map(a => `<tr><td>${escapeHTML(a.timestamp)}</td><td>${escapeHTML(a.username || 'Local setup')}</td><td>${escapeHTML(a.farm_name || '—')}</td><td>${escapeHTML(a.action)}<small>${escapeHTML(a.detail)}</small></td></tr>`), 'No audited activity yet.')}</section>`; }
function renderBenchmarks() {
  const batches = Array.isArray(State.benchmarks) ? State.benchmarks : State.benchmarks?.batches || [];
  return heading('Benchmarks', 'Admin-only counting evaluation. Individual engines use anonymous labels and fixed calibrated settings.', download('Export benchmarks', '/api/evaluation-benchmarks/export/csv')) +
    `<section class="panel"><div class="panel-header"><div><h2>Check counting against a known image</h2><p>Provide a manually verified count. Optional annotations allow box-matching metrics.</p></div>${action('Evaluate an image', 'benchmark-new', '', '', 'benchmarks')}</div></section><section class="panel"><div class="panel-header"><h2>Evaluation history</h2>${action('Refresh', 'refresh', '', 'secondary small')}</div>${batches.length ? batches.map(b => { const engines = b.models_list || Object.values(b.models || {}); return `<div class="section-header"><h3>${escapeHTML(b.source_name || 'Recorded image')}</h3><span class="muted">${escapeHTML(b.timestamp || b.batch_id)}</span></div>${table(['Engine', 'Actual fish', 'Counted fish', 'Count error', 'Precision', 'Recall', 'F1', 'Detection time'], engines.map(e => `<tr><td>${escapeHTML(e.model_name)}</td><td>${fmt(e.actual_count)}</td><td>${fmt(e.predicted_count)}</td><td>${fmt(e.mae, 2)}</td><td>${fmt(e.precision * 100, 1)}%</td><td>${fmt(e.recall * 100, 1)}%</td><td>${fmt((e.f1_score ?? e.f1) * 100, 1)}%</td><td>${fmt(e.inference_ms, 1)} ms</td></tr>`))}`; }).join('') : empty('No evaluations recorded', 'Evaluate an image with a known fish count to compare counting results.')}</section>`;
}
function fieldHelp(label,help) { return help ? `<button type="button" class="field-help" aria-label="Help for ${escapeHTML(label)}" data-tooltip="${escapeHTML(help)}">?</button>` : ''; }
function field(name, label, value = '', type = 'text', extra = '', help = '') {
  const input = `<input name="${name}" aria-label="${escapeHTML(label)}" type="${type}" value="${escapeHTML(value)}" ${extra}>`;
  if (type === 'password') {
    return `<label class="field"><span class="field-title">${escapeHTML(label)}${fieldHelp(label,help)}</span><span class="password-wrap">${input}<button type="button" class="password-toggle" data-password-toggle aria-label="Show password" aria-pressed="false" data-tooltip="Show password">${icon('eye')}</button></span></label>`;
  }
  return `<label class="field"><span class="field-title">${escapeHTML(label)}${fieldHelp(label,help)}</span>${input}</label>`;
}
function select(name, label, options, help = '') { return `<label class="field"><span class="field-title">${escapeHTML(label)}${fieldHelp(label,help)}</span><select name="${name}" aria-label="${escapeHTML(label)}" ${options.includes('<option value="">') ? '' : 'required'}>${options}</select></label>`; }
let submitForm = null;
function openForm(title, content, submit, label = 'Save record', required = false) { $('dialogForm').oninput=$('dialogForm').onchange=null; delete $('dialogForm').dataset.tankEdit; delete $('dialogForm').dataset.unsaved; $('dialogTitle').textContent = title; $('dialogBody').innerHTML = content; $('formError').textContent = ''; $('saveDialog').textContent = label; $('saveDialog').classList.remove('danger'); $('saveDialog').disabled = false; $('cancelDialog').hidden = required; $('closeDialog').hidden = required; $('formDialog').dataset.required = String(required); submitForm = submit; $('formDialog').showModal(); }
async function saveOperation(path, data, method = 'POST') { await api(path, { method, body: data }); toast('Record saved.'); await refresh(); }
async function tankForm(id) {
  const tank=(State.report?.tanks || []).find(t=>t.tank_id===id), farm=State.farm, generation=State.generation;
  const production=State.production.enabled, config=State.monitoring.tanks.find(t=>t.tank_id===id);
  State.media=production ? [] : await api('/api/media');
  if (farm!==State.farm || generation!==State.generation) return;
  const number=Math.max(0,...(State.report?.tanks || []).map(t=>Number(/^TANK-(\d+)$/.exec(t.tank_id)?.[1] || 0)))+1;
  const suffix=String(number).padStart(2,'0'), suggestedName='Tank '+suffix;
  const liveSource=config?.live_source || (sourceKind(tank)==='camera' ? tank?.camera_source : '') || '';
  const initial=production ? liveSource : tank?.camera_source || '';
  const initialKind=!initial ? 'none' : /^\d+$/.test(initial) ? 'usb' : /^rtsps?:\/\//.test(initial) ? 'rtsp' : 'saved';
  const options=[['none','No source'],['usb','USB camera'],['rtsp','Network camera'],...(!production ? [['upload','Upload video'],['saved','Saved video']] : [])].map(([key,label])=>`<option value="${key}" ${key===initialKind ? 'selected' : ''}>${label}</option>`).join('');
  const remembered=config?.video_source || (initialKind==='saved' ? initial : '');
  const sourceFields=`<section class="source-picker">${select('source_type','Source',options,'Choose a camera connected to the system PC, a network camera, or a test video. The same physical camera is used for automatic monitoring.')}
    <div data-source-controls="usb">${select('local_camera','Camera number',Array.from({length:21},(_,i)=>`<option value="${i}" ${String(i)===liveSource ? 'selected' : ''}>Camera ${i}</option>`).join(''),'Numbers identify cameras connected to the system PC. Check the preview to choose the right tank view.')}</div>
    <div data-source-controls="rtsp">${field('rtsp_address','Network camera address',/^rtsps?:\/\//.test(liveSource) ? liveSource : '','text','placeholder="rtsp://192.168.1.100:554/stream"','Enter the RTSP address supplied with your network camera. Changing the physical camera requires a new whole-tank validation.')}</div>
    ${!production ? `<div data-source-controls="upload"><label class="field"><span class="field-title">Video file${fieldHelp('Video file','Upload a test video. It does not replace the remembered physical camera or change saved stock.')}</span><input name="video_upload" aria-label="Video file" type="file" accept=".mp4,.avi,.mov,.mkv,.webm"><small data-upload-status>Choose a file, then save the tank to upload it.</small></label></div>
    <div data-source-controls="saved">${select('video_source','Saved video','<option value="">Choose an uploaded video</option>'+State.media.map(m=>`<option value="${escapeHTML(m.source)}" ${m.source===remembered ? 'selected' : ''}>${escapeHTML(m.name)}</option>`).join(''),'Only videos belonging to this farm are shown. Your physical camera remains available for automatic monitoring.')}</div>` : ''}</section>`;
  openForm(tank ? 'Edit tank' : 'Add a tank',`<div class="form-grid">${field('name','Tank name',tank?.name || suggestedName,'text','required maxlength="120"','A name is filled automatically. You can change it to identify the location or purpose of this tank.')}${field('tank_id','Tank code',tank?.tank_id || 'TANK-'+suffix,'text','readonly','Permanent code used to keep this tank’s records together. New codes are assigned when saved and are never reused from archived tanks.')}${field('max_capacity','Tank capacity (fish)',tank?.max_capacity ?? 1000,'number','required min="1" step="1"','The planned maximum number of fish. Camera-view occupancy compares visible fish with this number; it is not a water-quality measurement.')}${field('current_count',tank ? 'Saved population (correction only)' : 'Known initial population',tank?.current_count ?? 0,'number','required min="0" step="1"','Enter an independently verified count. Correcting an existing population requires a reason and a new camera validation; record sales or transfers as dispersals.')}${field('avg_weight_g','Configured average weight (g)',tank?.avg_weight_g ?? 2.5,'number','required min="0.001" step="0.001"','Weigh a representative sample and enter the average in grams. Camera images do not measure fish weight. Review this input as fish grow.')}${field('feed_percent','Daily feed (% of biomass)',(tank?.feed_rate_pct ?? .05)*100,'number','required min="0.1" max="15" step="0.1"','The percentage of estimated fish biomass to feed each day. For example, 5 means 5%. Use your farm’s feeding guidance.')}</div>`+sourceFields+
    (tank ? select('status','Tank status',['active','quarantine'].map(v=>`<option value="${v}" ${v===tank.status ? 'selected' : ''}>${v==='inactive' ? 'Archived' : v[0].toUpperCase()+v.slice(1)}</option>`).join(''),'Active and quarantine tanks can be monitored. Use Delete tank to remove a tank while preserving its history.')+field('adjustment_note','Reason for a population correction','','text','maxlength="500"','Explain a verified correction. Leave this blank when only changing camera or feeding settings.') : '')+(tank ? `<section class="camera-setup" data-camera-setup="${escapeHTML(id)}"><h3>Camera accuracy</h3><p data-camera-check-status role="status"></p>${action('Check camera accuracy','validate-census',id,'secondary','camera')}<small>Check once against known stock before automatic updates. Repeat after camera changes or a population correction.</small></section><div class="tank-delete-action">${action('Delete tank','tank-delete',id,'danger','trash')}</div>` : ''),async form=>{
      const data=Object.fromEntries(new FormData(form)); data.feed_rate_pct=Number(data.feed_percent)/100; delete data.feed_percent;
      if (tank && Number(data.current_count)===tank.current_count) delete data.current_count;
      delete data.tank_id; if(!tank && data.name===suggestedName)delete data.name;
      const kind=form.elements.source_type.value;
      let value=kind==='usb' ? form.elements.local_camera.value : kind==='rtsp' ? form.elements.rtsp_address.value.trim() : kind==='saved' ? form.elements.video_source.value : '';
      if(kind==='upload') { const file=form.elements.video_upload.files[0]; if(!file)throw new Error('Choose a video file first.'); const upload=new FormData(); upload.append('file',file); form.querySelector('[data-upload-status]').textContent='Uploading video…'; try { value=(await api('/api/tanks/upload-video',{method:'POST',body:upload})).filepath; } catch(error) { form.querySelector('[data-upload-status]').textContent='Upload failed. Choose a file and try again.'; throw error; } }
      const sourceChanged=kind!==initialKind || value!==initial;
      if(sourceChanged || !tank)data.source={type:['saved','upload'].includes(kind) ? 'video' : kind,value};
      for(const key of ['source_type','local_camera','rtsp_address','video_source','video_upload'])delete data[key];
      if (farm!==State.farm) return;
      const restart=!production && tank && isMonitoring(tankStream(id)) && (sourceChanged || Number(data.max_capacity)!==tank.max_capacity);
      if (restart || (!production && tank && data.status==='inactive')) await stopTankMonitoring(id);
      const saved=await api(tank ? '/api/tanks/'+encodeURIComponent(id) : '/api/tanks',{method:tank ? 'PUT' : 'POST',body:data});
      if (farm!==State.farm) return;
      toast(tank ? 'Tank settings saved.' : saved.name+' created ('+saved.tank_id+').'); await refresh();
      if (restart && data.status!=='inactive' && saved.camera_source) startTankMonitoring(id);
    },tank ? 'Save tank' : 'Create tank');
  const form=$('dialogForm');
  const update=()=>form.querySelectorAll('[data-source-controls]').forEach(group=>{ const active=group.dataset.sourceControls===form.elements.source_type.value; group.hidden=!active; group.querySelectorAll('input,select').forEach(input=>{input.disabled=!active;input.required=active;}); });
  form.elements.source_type.onchange=update; update();
  form.dataset.tankEdit=id || '';
  const initialValues=JSON.stringify([...new FormData(form)].map(([k,v])=>[k,v instanceof File ? v.name : v]));
  const check=()=>{ form.dataset.unsaved=String(initialValues!==JSON.stringify([...new FormData(form)].map(([k,v])=>[k,v instanceof File ? v.name : v]))); updateCameraSetup(); };
  form.oninput=check; form.onchange=check; check();
}
function updateCameraSetup() {
  const root=document.querySelector('[data-camera-setup]'); if(!root)return;
  const config=monitorConfig(root.dataset.cameraSetup),button=root.querySelector('[data-action=validate-census]');
  const pending=$('dialogForm').dataset.unsaved==='true';
  root.querySelector('[data-camera-check-status]').textContent=config?.status==='validating' ? config.message || 'Checking camera accuracy...' : config?.validated ? 'Camera accuracy checked. Ready for automatic updates.' : config?.live_source ? config.message && config.message!=='Production Mode is off.' ? config.message : 'Accuracy check needed before automatic updates.' : 'Choose and save a physical camera first.';
  button.disabled=pending || !config?.live_source || config.status==='validating';
  button.dataset.tooltip=pending ? 'Save your changes before checking camera accuracy.' : config?.validated ? 'Repeat if the camera position or whole-tank view has changed.' : 'Compare the whole-tank camera view with an independently verified fish count.';
}
async function deleteTankForm(id) {
  const latest=await api('/api/tanks/'+encodeURIComponent(id));
  openForm('Delete '+latest.name+'?',`<p>Remove <strong>${escapeHTML(latest.name)}</strong> from active monitoring?</p><p>${fmt(latest.current_count)} saved fish will be removed from active inventory. This is recorded separately from deaths and dispersals. Historical records are kept.</p>`,async()=>{
    try {await api('/api/tanks/'+encodeURIComponent(id)+'?'+new URLSearchParams({remove_stock:'true',expected_count:String(latest.current_count)}),{method:'DELETE'});}
    catch(error){if(error.status===409){await refresh();const current=await api('/api/tanks/'+encodeURIComponent(id));latest.current_count=current.current_count; $('dialogBody').querySelectorAll('p')[1].textContent=fmt(current.current_count)+' saved fish will be removed from active inventory. History is kept; this does not record deaths or dispersal.';}throw error;}
    const entry=tankStream(id); if(entry){finishMonitoring(entry,'stopped','Tank removed.');State.streams.delete(entry.key);}
    if(State.countTank===id)closeInspector(false);
    toast('Tank deleted. Historical records are kept.'); await refresh();
  },'Delete tank');
  $('saveDialog').classList.add('danger');
}
function productionForm() {
  const enabled=!State.production.enabled;
  openForm(enabled ? 'Turn Production Mode on' : 'Turn Production Mode off',`<p>${enabled ? 'The installation will use only live cameras. Validated tanks will monitor without an open browser and automatically update population, estimated mortality and feeding requirements.' : 'Background production monitoring will stop. Demonstration sources will become available again; inventory records will be retained.'}</p>`,async()=>{
    if (enabled) await Promise.all([...State.streams.values()].filter(isMonitoring).map(e=>stopTankMonitoring(e.tankId)));
    stopAllMonitoring(true);
    State.production=await api('/api/admin/production',{method:'PUT',body:{enabled}});
    toast(enabled ? 'Production Mode enabled.' : 'Production Mode disabled.');
    await refresh();
  },enabled ? 'Enable Production Mode' : 'Disable Production Mode');
}
async function censusForm(id) {
  const tank=State.report.tanks.find(t=>t.tank_id===id), config=State.monitoring.tanks.find(t=>t.tank_id===id);
  if (!config?.live_source) { toast('Choose a physical camera in Edit Tank first.',true); return; }
  openForm('Check camera accuracy',`<p>Independently verify that <strong>${escapeHTML(tank.name)}</strong> contains <strong>${fmt(tank.current_count)} fish</strong>. Correct saved population in tank settings first if needed.</p><p>Validation observes at least one minute of clear, fresh live frames. Keep the camera fixed and avoid moving fish during this check.</p><label class="field"><span><input type="checkbox" name="whole_view" required> The live view shows the entire tank population.</span></label>`,async()=>{
    if (!State.production.enabled) await stopTankMonitoring(id);
    await api('/api/tanks/'+encodeURIComponent(id)+'/validate-census',{method:'POST',body:{known_count:tank.current_count,whole_view:true}});
    toast('Camera accuracy check started. Open Edit Tank to see progress.'); await refresh();
  },'Start accuracy check');
}
async function reviewLosses() {
  const farm=State.farm, activeIds=new Set(monitorTanks().map(t=>t.tank_id)), events=(await api('/api/census-events?unresolved=true&limit=2000')).filter(e=>e.kind==='estimated_mortality' && activeIds.has(e.tank_id));
  if (farm!==State.farm) return;
  if (!events.length) { toast('No estimated camera losses remain to review.'); return; }
  openForm('Review estimated losses',`<p>Use this optional review only when you can confirm that an estimated loss represents deaths. Population has already been updated; confirmation does not deduct the same fish again.</p>`+select('census_event_id','Camera loss',events.map(e=>`<option value="${escapeHTML(e.id)}">${escapeHTML(e.tank_id)}: ${fmt(e.remaining)} fish - ${escapeHTML(e.timestamp)}</option>`).join(''))+field('count','Fish confirmed dead','','number','required min="1" step="1"')+field('note','Observation (optional)','','text','maxlength="500"'),async form=>{
    const data=Object.fromEntries(new FormData(form)), event=events.find(e=>e.id===data.census_event_id);
    if (!event || Number(data.count)>event.remaining) throw new Error('Confirm only fish included in the selected camera loss.');
    await saveOperation('/api/tanks/'+encodeURIComponent(event.tank_id)+'/mortality',{...data,operation_id:form.dataset.operation});
  },'Confirm classification');
  $('dialogForm').dataset.operation=crypto.randomUUID();
}

function stockForm(id, estimate = '') { const tank = State.report.tanks.find(t => t.tank_id === id); openForm('Stock fish', `${field('count', 'Newly added fish', estimate, 'number', 'required min="1" step="1"')}${field('note', 'Stocking note', '', 'text', 'maxlength="500"')}`, async form => saveOperation('/api/tanks/' + encodeURIComponent(id) + '/stock', { ...Object.fromEntries(new FormData(form)), operation_id: form.dataset.operation }), 'Confirm stocking'); $('dialogForm').dataset.operation = crypto.randomUUID(); }
function mortalityForm(id) { const tank = State.report.tanks.find(t => t.tank_id === id); openForm('Daily mortality check', `${field('count', 'New confirmed deaths', 0, 'number', `required min="0" max="${tank.current_count}" step="1"`)}${field('note', 'Observation or cause (optional)', '', 'text', 'maxlength="500"')}`, async form => saveOperation('/api/tanks/' + encodeURIComponent(id) + '/mortality', { ...Object.fromEntries(new FormData(form)), operation_id: form.dataset.operation }), 'Save today’s check'); $('dialogForm').dataset.operation = crypto.randomUUID(); }
function dispersalForm(selectedTank='') {
  if (!monitorTanks().length) { toast('Create and stock a tank first.',true); return; }
  const reference='DISP-'+new Date().toISOString().slice(0,10).replaceAll('-','')+'-'+crypto.randomUUID().slice(0,8).toUpperCase();
  openForm('Record dispersal',select('tank_id','Source tank',tankOptions(selectedTank))+`<div class="form-grid">${field('dispersal_id','Dispersal reference',reference,'text','required maxlength="120"','Filled automatically. Keep this reference for your records.')}${select('type','Activity','<option value="sale">Sale</option><option value="transfer">Transfer</option>')}${field('count','Fish to disperse','','number','required min="1" step="1"')}${field('recipient','Buyer or recipient','','text','required maxlength="120"')}</div><div class="form-grid" data-sale-fields>${field('unit_price_php','Unit sale price (PHP)',0,'number','required min="0" step="0.01"')}${select('price_unit','Price basis','<option value="per_fish">Per fish</option><option value="per_kg">Per kilogram</option>')}</div>`+field('batch_code','Batch reference (optional)','','text','maxlength="120"'),async form=>saveOperation('/api/dispersal/commit',Object.fromEntries(new FormData(form))),'Confirm dispersal');
  const form=$('dialogForm'),priceFields=form.querySelector('[data-sale-fields]');
  form.elements.type.onchange=()=>{ const sale=form.elements.type.value==='sale'; priceFields.hidden=!sale; priceFields.querySelectorAll('input,select').forEach(el=>el.disabled=!sale); };
}
function accountForm(id) {
  const user = State.accounts.find(u => u.id === id);
  if (user) openForm('Manage farmer access', `${select('active', 'Account access', `<option value="1" ${user.active ? 'selected' : ''}>Active</option><option value="0" ${!user.active ? 'selected' : ''}>Disabled</option>`)}${field('password', 'New temporary password (optional)', '', 'password', 'minlength="12" maxlength="256" autocomplete="new-password"', 'A reset signs the farmer out and requires them to change this password.')}`, async form => { const data = Object.fromEntries(new FormData(form)); data.active = data.active === '1'; await saveOperation('/api/admin/accounts/' + encodeURIComponent(id), data, 'PUT'); });
  else openForm('Create farmer account', field('display_name', 'Farmer name', '', 'text', 'required maxlength="120"') + field('farm_name', 'Farm name', '', 'text', 'required maxlength="120"') + field('username', 'Username', '', 'text', 'required minlength="3" maxlength="80" autocomplete="off"') + field('password', 'Initial password', '', 'password', 'required minlength="12" maxlength="256" autocomplete="new-password"', 'Give this password to the farmer. They must change it at first sign-in.'), async form => { await saveOperation('/api/admin/accounts', Object.fromEntries(new FormData(form))); State.farms = await api('/api/admin/farms'); updateFarmSelector(); }, 'Create private farm & account');
}
function passwordForm(required = false) { openForm('Set your password', field('current_password', 'Current password', '', 'password', 'required autocomplete="current-password"') + field('new_password', 'New password', '', 'password', 'required minlength="12" maxlength="256" autocomplete="new-password"', 'Use at least 12 characters.') + field('confirm_password', 'Confirm new password', '', 'password', 'required minlength="12" autocomplete="new-password"'), async form => { const data = Object.fromEntries(new FormData(form)); if (data.new_password !== data.confirm_password) throw new Error('New passwords do not match.'); await api('/api/auth/password', { method: 'POST', body: data }); location.href = '/login'; }, 'Change password & sign in', required); }
function benchmarkForm() { openForm('Evaluate counting', `<label class="field">Image with a verified count<input name="image_file" type="file" accept="image/*" required></label>${field('actual_count', 'Manually verified fish count', '', 'number', 'min="0" step="1"')}<label class="field">Optional box annotations<input name="annotation_file" type="file" accept=".txt"><small>Matching normalized box labels for this image. A known count or labels is required.</small></label>`, async form => { const data = new FormData(form); if (!form.elements.annotation_file.files.length && !form.elements.actual_count.value) throw new Error('Enter the verified count or provide annotations.'); if (!form.elements.annotation_file.files.length) data.delete('annotation_file'); if (!form.elements.actual_count.value) data.delete('actual_count'); await api('/api/evaluate-sample', { method: 'POST', body: data }); toast('Evaluation saved.'); await refresh(); }, 'Evaluate & save'); }
async function selectFarm(id) { stopSampleCounting(); stopAllMonitoring(true); closeInspector(false); $('formDialog').close(); State.generation++; State.farm = id; State.report = State.mortality = null; $('farmSelector').value = id; State.view = 'dashboard'; location.hash = 'dashboard'; await refresh(); }
async function handleAction(name, id) {
  switch (name) { case 'password-change': return passwordForm(); case 'timing-edit': return timingForm(); case 'demo-initialize': return demoInitialize(); case 'demo-upload': return demoUpload(); case 'demo-setup': return demoSetupForm(); case 'demo-before': return demoPhase('before'); case 'demo-after': return demoPhase('after'); case 'demo-reset': return demoReset(); case 'display-clean': return setDisplayPreferences(Object.fromEntries(Object.keys(displayDefaults).map(key=>[key,false]))); case 'display-reset': return setDisplayPreferences(displayDefaults); case 'tank-view': if(id==='grid')return closeInspector(); return openCounting(State.countTank); case 'review-losses': return reviewLosses(); case 'production-toggle': return productionForm(); case 'validate-census': return censusForm(id); case 'view': return navigate(id); case 'refresh': return refresh(); case 'farm': return selectFarm(id); case 'tank-new': return tankForm(); case 'tank-edit': return tankForm(id); case 'tank-delete': return deleteTankForm(id); case 'stock': return stockForm(id); case 'mortality': return mortalityForm(id); case 'monitor-toggle': return toggleTankMonitoring(id); case 'monitor-all': return toggleAllMonitoring(); case 'dispersal-new': return dispersalForm(id); case 'account-new': return accountForm(); case 'account-edit': return accountForm(id); case 'benchmark-new': return benchmarkForm(); case 'count': return openCounting(id); }
}
function stopSampleCounting() { State.sampleSequence++; State.sampleMode=false; State.samplePreview=null; }
function clearSamplePreview() { State.estimate=null; $('useCount').disabled=true; $('countValue').textContent=$('crossingValue').textContent='—'; $('crossingValue').parentElement.hidden=true; updateOccupancyGauge(null); $('countPreview').hidden=true; $('countOverlay').hidden=true; $('countPlaceholder').hidden=false; }
function inspectorOpen() { return State.view==='tanks' && State.tankView==='inspect' && !$('countDialog').hidden; }
function closeInspector(update=true) { const selected=State.countTank; stopSampleCounting(); State.tankView='grid'; $('countDialog').hidden=true; $('monitoringDock').append($('countDialog')); if(update && State.view==='tanks'){render();document.querySelector(`[data-open-tank="${CSS.escape(selected || '')}"]`)?.focus({preventScroll:true});} }
function mountInspector() {
  const host=$('tankInspectorHost'); $('countDialog').hidden=!host;
  if(!host)return;
  const tank=monitorTanks().find(t=>t.tank_id===State.countTank); if(!tank)return;
  host.append($('countDialog')); $('countTitle').textContent=tank.name;
  $('inspectorDisplayOptions').innerHTML=displayControls();
  $('inspectedTank').innerHTML=monitorTanks().map(t=>`<option value="${escapeHTML(t.tank_id)}" ${t.tank_id===State.countTank ? 'selected' : ''}>${escapeHTML(t.name)} · ${escapeHTML(t.tank_id)}</option>`).join('');
  $('inspectorActions').innerHTML=action('Edit Tank','tank-edit',tank.tank_id,'secondary','edit')+action('Record dispersal','dispersal-new',tank.tank_id,'secondary','dispersals');
  if(!State.sampleMode)clearSamplePreview();
}
function openCounting(id) {
  if(!id || !monitorTanks().some(t=>t.tank_id===id))return;
  stopSampleCounting(); State.countTank=id; State.estimate=null;
  State.tankView='inspect'; State.view='tanks'; location.hash='tanks';
  $('countPhoto').value=''; $('countVideo').value=''; render(); $('countTitle').tabIndex=-1; $('countTitle').focus({preventScroll:true});
}
function showCountingResult(data) {
  State.samplePreview=data; State.estimate=data.count; $('countValue').textContent=fmt(data.count);
  const tank=State.report.tanks.find(t=>t.tank_id===State.countTank);
  updateOccupancyGauge(data.count/Math.max(1,tank.max_capacity)*100);
  $('crossingValue').textContent='\u2014';
  $('crossingValue').parentElement.hidden=true;
  const frame=updateCameraPreview($('countPreview'),$('countOverlay'),{status:'running',key:'photo:'+State.sampleSequence,data:{...data,frame_idx:State.sampleSequence}});
  $('countPlaceholder').hidden=!!frame; $('countPlaceholder').textContent=frame ? '' : 'Preview unavailable. Reload the app and count the photo again.';
  $('useCount').disabled=!(data.count>0);
}
async function countPhoto(file) {
  if (!file) return;
  stopSampleCounting(); const sequence=State.sampleSequence, id=State.countTank, farm=State.farm;
  State.sampleMode=true; clearSamplePreview(); $('countStatus').textContent='Counting your photo…';
  await stopTankMonitoring(id);
  if (sequence!==State.sampleSequence || farm!==State.farm) return;
  const data=new FormData(); data.append('file',file); data.append('tank_id',id);
  try {
    const result=await api('/api/upload/image',{method:'POST',body:data});
    if (sequence!==State.sampleSequence || farm!==State.farm || !inspectorOpen()) return;
    showCountingResult(result); $('countStatus').textContent='Photo estimate. Review it before saving.';
  } catch (error) { if (sequence===State.sampleSequence) $('countStatus').textContent=error.message; }
  updateMonitoringViews();
}
async function countVideo(file) {
  if (!file) return;
  stopSampleCounting(); const sequence=State.sampleSequence, id=State.countTank, farm=State.farm;
  State.sampleMode=true; clearSamplePreview(); $('countStatus').textContent='Uploading this tank video…';
  await stopTankMonitoring(id);
  if (sequence!==State.sampleSequence || farm!==State.farm) return;
  const upload=new FormData(); upload.append('file',file);
  try {
    const result=await api('/api/tanks/upload-video',{method:'POST',body:upload});
    if (sequence!==State.sampleSequence || farm!==State.farm) return;
    await api('/api/tanks/'+encodeURIComponent(id),{method:'PUT',body:{camera_source:result.filepath}});
    if (sequence!==State.sampleSequence || farm!==State.farm) return;
    State.report.tanks.find(t => t.tank_id===id).camera_source=result.filepath;
    State.sampleMode=false; startTankMonitoring(id); await refresh(true);
  } catch (error) { if (sequence===State.sampleSequence) $('countStatus').textContent=error.message; }
  updateMonitoringViews();
}

$('navigation').addEventListener('click', event => { const button = event.target.closest('[data-view]'); if (button) navigate(button.dataset.view); });
function tankFromEvent(event) {
  if(event.target.closest('button,a,input,select,label,summary,details'))return null;
  return event.target.closest('[data-open-tank]');
}
$('main').addEventListener('click',event=>{ const button=event.target.closest('[data-action]'); if(button)Promise.resolve(handleAction(button.dataset.action,button.dataset.id)).catch(error=>toast(error.message,true)); else {const tank=tankFromEvent(event); if(tank)openCounting(tank.dataset.openTank);} });
$('main').addEventListener('keydown',event=>{ if(['Enter',' '].includes(event.key) && event.target.matches('[data-open-tank]')) {event.preventDefault();openCounting(event.target.dataset.openTank);} });
$('dialogBody').addEventListener('click',event=>{
  const toggle=event.target.closest('[data-password-toggle]');
  if(toggle){
    event.preventDefault();
    const input=toggle.closest('.password-wrap')?.querySelector('input');
    if(!input)return;
    const revealed=input.type==='password';
    input.type=revealed?'text':'password';
    toggle.innerHTML=icon(revealed?'eyeOff':'eye');
    const label=revealed?'Hide password':'Show password';
    toggle.setAttribute('aria-label',label);
    toggle.setAttribute('aria-pressed',String(revealed));
    toggle.dataset.tooltip=label;
    return;
  }
  const button=event.target.closest('[data-action]');
  if(button){event.preventDefault();Promise.resolve(handleAction(button.dataset.action,button.dataset.id)).catch(error=>toast(error.message,true));}
});
$('main').addEventListener('input',event=>{if(event.target.matches('[data-display-choice]'))setDisplayPreferences({[event.target.dataset.displayChoice]:event.target.checked});});
$('main').addEventListener('change', event => { const key = { filterTank: 'tank_id', filterDays: 'days', filterSeverity: 'severity', filterMetric: 'metric' }[event.target.id]; if (key) { State.filters[key] = event.target.value; if (key === 'metric') render(); else refresh(); } });
$('dialogForm').addEventListener('submit', async event => { event.preventDefault(); const button = $('saveDialog'); button.disabled = true; $('formError').textContent = ''; try { await submitForm(event.target); $('formDialog').close(); } catch (error) { $('formError').textContent = error.message; } finally { button.disabled = false; } });
$('formDialog').addEventListener('cancel', event => { if ($('formDialog').dataset.required === 'true') event.preventDefault(); });
$('closeDialog').onclick = $('cancelDialog').onclick = () => $('formDialog').close();
$('closeCount').onclick = () => closeInspector(); $('inspectedTank').onchange=event=>openCounting(event.target.value);
$('countPhoto').onchange = event => countPhoto(event.target.files[0]); $('countVideo').onchange = event => countVideo(event.target.files[0]); $('toggleCamera').onclick = () => { if (State.sampleMode) { stopSampleCounting(); startTankMonitoring(State.countTank); } else toggleTankMonitoring(State.countTank); updateMonitoringViews(); };
$('useCount').onclick = () => { if (!State.sampleMode && !freshMonitoring(tankStream(State.countTank))) { updateMonitoringViews(); toast('Wait for a current count before reviewing stocking.',true); return; } const id = State.countTank, estimate = State.estimate; closeInspector(); stockForm(id, estimate); };
$('farmSelector').onchange = event => selectFarm(event.target.value);
$('passwordButton').onclick = () => passwordForm();
$('logoutButton').onclick = async () => {
  const targetRole = State.user?.role === 'admin' ? 'admin' : 'user';
  try { stopSampleCounting(); stopAllMonitoring(true); await api('/api/auth/logout', { method: 'POST' }); location.href = targetRole === 'admin' ? '/login?role=admin' : '/login'; } catch (error) { toast(error.message, true); }
};
$('menuButton').onclick = () => setMobileMenuOpen(!document.body.classList.contains('menu-open'));
$('sidebarBackdrop').onclick = () => setMobileMenuOpen(false);
$('sidebarToggle')?.addEventListener('click', () => setSidebarCollapsed(!State.sidebarCollapsed));
window.addEventListener('resize', syncSidebarState);
$('monitoringStatus').onclick=() => navigate('tanks');
window.addEventListener('pagehide',() => stopAllMonitoring(true));
document.addEventListener('pointerdown',event=>{const menu=document.querySelector('.display-options');if(menu?.open && !menu.contains(event.target))menu.open=false;});
document.addEventListener('keydown',event=>{if(event.key==='Escape'){if(document.body.classList.contains('menu-open')){setMobileMenuOpen(false);$('menuButton')?.focus();return;}const menu=document.querySelector('.display-options');if(menu?.open){menu.open=false;menu.querySelector('summary').focus();}}});
start();
