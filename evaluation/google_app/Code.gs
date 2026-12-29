/**
 * HEP XAI narrative annotation, rubric judge-v3.
 * Bound to a private Google spreadsheet. Deploy the web app as its owner.
 * startStudy, resumeStudy and saveRating are the participant RPC endpoints.
 * All privileged/setup helpers end in '_' (not callable via google.script.run).
 */
const RUBRIC_VERSION = 'judge-v3';
const DIMENSIONS = ['linguistic_realization', 'physical_soundness', 'overall_satisfaction'];
const SCHEMA = {
  Config: ['key', 'value'],
  Orders: ['slot', 'initial_count', 'assigned_order_json', 'plan_hash'],
  Narratives: ['narrative_id', 'narrative_text'],
  Annotators: ['annotator_id', 'access_code', 'enabled', 'study_id', 'dataset_hash', 'assigned_order_json', 'created_at_utc'],
  Responses: ['study_id', 'dataset_hash', 'rubric_version', 'annotator_id', 'narrative_id', 'order_index', 'submitted_at_utc',
    ...DIMENSIONS.flatMap(d => [d + '_score', d + '_reason', d + '_evidence', d + '_omission'])]
};

// Synthetic UI test examples, not outputs of ParT or any experimental LLM.
const DEMO_ITEMS = [
  ['DEMO01', 'The classifier assigns this jet to the top-quark class. The strongest contribution comes from the jet mass, which is high relative to the QCD class and supports the top-quark prediction. The next contribution comes from the low N-subjettiness ratio tau32, also supporting the selected class. A low tau32 is consistent with a three-prong structure. Constituent multiplicity makes a weaker contribution towards QCD. Taken together, the mass and substructure are compatible with a massive, three-pronged jet. The surrogate accounts for much of the classifier\'s decision, although the reconstructed score does not match it exactly.'],
  ['DEMO02', 'The classifier assigns this jet to the QCD class. Constituent multiplicity has the strongest contribution towards QCD. The measured multiplicity is low relative to the top-quark class. Constituent multiplicity counts the number of hard prongs in the jet. The jet mass is the second driver and also supports QCD. A smaller contribution from tau32 favours the alternative class. The reconstructed score is relatively close to the classifier score.']
];

function onOpen() {
  SpreadsheetApp.getUi().createMenu('Narrative Study')
    .addItem('1. Initialise sheets', 'setupStudy_')
    .addSeparator()
    .addItem('Check dataset and progress', 'checkStudy_')
    .addToUi();
}

function doGet() {
  const template = HtmlService.createTemplateFromFile('Index');
  const sheetId = PropertiesService.getScriptProperties().getProperty('SPREADSHEET_ID') || 'not-initialised';
  template.storageKey = 'hep-xai-v3-' + digest_(sheetId).slice(0, 24);
  return template.evaluate()
    .setTitle('HEP XAI | Narrative evaluation')
    .addMetaTag('viewport', 'width=device-width, initial-scale=1');
}

function include_(name) {
  return HtmlService.createHtmlOutputFromFile(name).getContent();
}

// Owner-only menu actions. No destructive reset; use a new workbook for real data.
function setupStudy_() {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  if (!ss) throw new Error('Open the bound spreadsheet and use its Narrative Study menu.');
  PropertiesService.getScriptProperties().setProperty('SPREADSHEET_ID', ss.getId());
  Object.keys(SCHEMA).forEach(name => {
    const sh = ss.getSheetByName(name) || ss.insertSheet(name);
    if (!sh.getLastRow()) {
      sh.getRange(1, 1, 1, SCHEMA[name].length).setValues([SCHEMA[name]]);
      sh.setFrozenRows(1);
      sh.getRange(1, 1, 1, SCHEMA[name].length).setFontWeight('bold').setBackground('#e4edf3');
    }
    assertHeaders_(sh, name);
  });
  const c = ss.getSheetByName('Config');
  if (c.getLastRow() === 1) {
    c.getRange(2, 1, 5, 2).setValues([
      ['mode', 'demo'], ['study_id', 'demo-v1'],
      ['title', 'Evaluating XAI narratives in High-Energy Physics'], ['contact', ''], ['include_reserve', false]
    ]);
    c.setColumnWidth(1, 160); c.setColumnWidth(2, 440);
  }
  const n = ss.getSheetByName('Narratives');
  if (n.getLastRow() === 1 && readConfig_(ss).mode === 'demo') {
    n.getRange(2, 1, DEMO_ITEMS.length, 2).setNumberFormat('@').setValues(DEMO_ITEMS);
  }
  n.setColumnWidth(1, 130); n.setColumnWidth(2, 700);
  n.getRange('B:B').setWrap(true);
  ss.getSheetByName('Annotators').setColumnWidth(2, 310);
  SpreadsheetApp.getUi().alert('Sheets initialised. In demo mode, the two synthetic items are for testing only. Use a new spreadsheet for the real study.');
}

function checkStudy_() {
  const ss = spreadsheet_();
  const study = readStudy_(ss);
  const annotators = table_(ss, 'Annotators');
  const responses = table_(ss, 'Responses');
  const bad = annotators.some(a => a.study_id !== study.id || a.dataset_hash !== study.hash);
  const counts = annotators.map(a => {
    const done = new Set(responses.filter(r => r.annotator_id === a.annotator_id && r.study_id === study.id && r.dataset_hash === study.hash).map(r => r.narrative_id));
    return a.annotator_id + ': ' + done.size + '/' + study.active + (enabled_(a.enabled) ? '' : ' (disabled)');
  });
  SpreadsheetApp.getUi().alert('Mode: ' + study.mode + '\nStudy: ' + study.id + '\nNarratives: ' + study.active + '\nRubric: ' + RUBRIC_VERSION + '\n' + (bad ? 'WARNING: assignments do not match the current dataset!\n' : '') + '\n' + (counts.join('\n') || 'No participants yet.'));
}

// Participant endpoints: always authenticate on the server, never send roster/keys.
// A participant's browser supplies a random 128-bit secret. The same secret
// resumes the same assignment; an unknown one creates a new pseudonymous ID.
// This is open enrollment, not proof of a unique human identity.
function startStudy(rawToken) {
  const token = typeof rawToken === 'string' ? rawToken.toLowerCase() : '';
  if (!/^[a-f0-9]{32}$/.test(token)) throw new Error('Invalid browser session. Reload the page and try again.');
  return withLock_(() => {
    const ss = spreadsheet_();
    const existing = table_(ss, 'Annotators');
    if (existing.some(a => String(a.access_code) === token)) {
      return publicState_(context_(token));
    }
    const study = readStudy_(ss);
    if (existing.some(a => a.study_id !== study.id || a.dataset_hash !== study.hash)) {
      throw new Error('The dataset has changed since enrollment began. Contact the coordinator.');
    }
    // Optional owner-controlled closure of new enrollment. Existing sessions can resume.
    if (String(readConfig_(ss).enrollment_open || 'true').toLowerCase() === 'false') {
      throw new Error('Enrollment is closed. Contact the study coordinator if you need access.');
    }
    const ids = new Set(existing.map(a => String(a.annotator_id)));
    let next = 1;
    while (ids.has('A' + String(next).padStart(3, '0'))) next++;
    const aid = 'A' + String(next).padStart(3, '0');
    const row = [aid, token, true, study.id, study.hash,
      JSON.stringify(assignedOrder_(study, aid, token)), new Date().toISOString()];
    const sh = ss.getSheetByName('Annotators');
    const dest = sh.getLastRow() + 1;
    sh.getRange(dest, 1, 1, 2).setNumberFormat('@');
    sh.getRange(dest, 1, 1, row.length).setValues([row]);
    SpreadsheetApp.flush();
    return publicState_(context_(token));
  });
}

function resumeStudy(code) {
  return withLock_(() => {
    const ctx = context_(code);
    return publicState_(ctx);
  });
}

function saveRating(code, payload) {
  return withLock_(() => {
    const ctx = context_(code);
    if (!payload || typeof payload !== 'object' || typeof payload.narrativeId !== 'string') throw new Error('Invalid submission.');
    const id = payload.narrativeId;
    // Retry-safe. A previous successful write must never produce a duplicate.
    if (ctx.done.has(id)) return publicState_(ctx, 'already_saved');
    const next = ctx.order.find(x => !ctx.done.has(x));
    if (!next || next !== id) throw new Error('This item is no longer the next assigned narrative. Resume the study before submitting.');
    const item = ctx.study.byId.get(id);
    const rating = validateRating_(payload.ratings, item.text);
    const row = [ctx.study.id, ctx.study.hash, RUBRIC_VERSION, ctx.annotator.annotator_id, id,
      ctx.order.indexOf(id) + 1, new Date().toISOString()];
    DIMENSIONS.forEach(d => {
      const r = rating[d];
      row.push(r.score, safeCell_(r.reason), safeCell_(r.evidence), r.omission);
    });
    const sh = ctx.ss.getSheetByName('Responses');
    const destination = sh.getLastRow() + 1;
    // Treat free text as text; score columns stay numeric. No participant formulas.
    DIMENSIONS.forEach((d, i) => sh.getRange(destination, 9 + i * 4, 1, 2).setNumberFormat('@'));
    sh.getRange(destination, 1, 1, row.length).setValues([row]);
    SpreadsheetApp.flush();
    ctx.done.add(id);
    return publicState_(ctx, 'saved');
  });
}

function spreadsheet_() {
  const id = PropertiesService.getScriptProperties().getProperty('SPREADSHEET_ID');
  if (!id) throw new Error('The study has not been initialised. Contact the study coordinator.');
  return SpreadsheetApp.openById(id);
}

function withLock_(callback) {
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(15000)) throw new Error('The study is busy. Please try again; your current answers have not been cleared.');
  try { return callback(); } finally { lock.releaseLock(); }
}

function assertHeaders_(sh, name) {
  const expected = SCHEMA[name];
  const got = sh.getRange(1, 1, 1, expected.length).getDisplayValues()[0];
  if (expected.some((h, i) => h !== got[i])) throw new Error('Incorrect headers in ' + name + '. Keep the template headers unchanged.');
}

function table_(ss, name) {
  const sh = ss.getSheetByName(name);
  if (!sh) throw new Error('Missing sheet: ' + name + '. Initialise the study first.');
  assertHeaders_(sh, name);
  const n = sh.getLastRow() - 1;
  if (n <= 0) return [];
  const keys = SCHEMA[name];
  return sh.getRange(2, 1, n, keys.length).getValues()
    .filter(row => row.some(v => v !== ''))
    .map(row => Object.fromEntries(keys.map((k, i) => [k, row[i]])));
}

function readConfig_(ss) {
  const config = {};
  table_(ss, 'Config').forEach(r => {
    const key = String(r.key).trim();
    if (!key || Object.prototype.hasOwnProperty.call(config, key)) throw new Error('Invalid or duplicate Config key.');
    config[key] = String(r.value).trim();
  });
  return config;
}

function readStudy_(ss) {
  const cfg = readConfig_(ss);
  if (!['demo', 'study'].includes(cfg.mode)) throw new Error('Config mode must be demo or study.');
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(cfg.study_id || '')) throw new Error('Set a valid study_id in Config.');
  if (!cfg.title) throw new Error('Set a title in Config.');
  if (cfg.mode === 'study' && !cfg.contact) throw new Error('Set a study coordinator contact in Config before collecting research ratings.');
  const seen = new Set();
  const items = table_(ss, 'Narratives').map(r => {
    const id = String(r.narrative_id).trim();
    const text = String(r.narrative_text).trim();
    if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(id) || seen.has(id)) throw new Error('Narrative IDs must be unique, nonempty, and opaque.');
    if (!text || text.length > 45000) throw new Error('Invalid narrative text for ' + id + '.');
    if (cfg.mode === 'study' && (/^DEMO/i.test(id) || DEMO_ITEMS.some(x => x[1] === text))) throw new Error('Remove the synthetic demo items before opening the study.');
    // Catch common verification tags left over during export. The coordinator
    // must independently confirm verification and absence of identifying text.
    if (cfg.mode === 'study' && /\[\/?(?:DEC|Z|ZM|ZP|G|GP|GQ|B|N|O|[VIRQSD]\d{1,3})\]/i.test(text)) throw new Error('Verification tags remain in ' + id + '. Strip tags before importing.');
    seen.add(id);
    return {id, text};
  }).sort((a,b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
  if (!items.length) throw new Error('Add narratives before opening the study.');
  const texts = items.map(x => [x.id, x.text]);
  let active = items.length, orders = [], hash;
  if (cfg.mode === 'study') {
    const plan = table_(ss, 'Orders').sort((a,b) => Number(a.slot) - Number(b.slot));
    if (!plan.length) throw new Error('Import Orders.csv before opening the study.');
    const initial = Number(plan[0].initial_count);
    if (!Number.isInteger(initial) || initial < 1 || initial > items.length) throw new Error('Invalid initial count.');
    orders = plan.map((row, i) => {
      const order = JSON.parse(String(row.assigned_order_json));
      if (Number(row.slot) !== i + 1 || Number(row.initial_count) !== initial ||
          !Array.isArray(order) || order.length !== items.length ||
          new Set(order).size !== items.length || order.some(id => !seen.has(id))) {
        throw new Error('Invalid assignment in Orders.');
      }
      return order;
    });
    // Match evaluation.annotation_plan. Unlocking the reserve changes visibility only.
    const planHash = digest_(JSON.stringify([RUBRIC_VERSION, texts, initial, orders]));
    if (plan.some(row => row.plan_hash !== planHash)) throw new Error('Texts or orders differ from Python export.');
    hash = digest_(JSON.stringify([cfg.mode, cfg.study_id, planHash]));
    if (!enabled_(cfg.include_reserve)) active = initial;
  } else {
    hash = digest_(JSON.stringify([cfg.mode, cfg.study_id, RUBRIC_VERSION, texts]));
  }
  return {mode: cfg.mode, id: cfg.study_id, title: cfg.title, contact: cfg.contact || '', items,
    byId: new Map(items.map(x => [x.id,x])), hash, active, orders};
}

function digest_(text) {
  return Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, text, Utilities.Charset.UTF_8)
    .map(b => (b & 255).toString(16).padStart(2, '0')).join('');
}

function assignedOrder_(study, aid, token) {
  if (study.mode === 'study') {
    const slot = (Number(aid.slice(1)) - 1) % study.orders.length;
    return study.orders[slot];
  }
  // Only synthetic demonstrations use a browser-specific shuffle.
  return study.items.map(x => ({id: x.id, rank: digest_(JSON.stringify([token, study.hash, x.id]))}))
    .sort((a,b) => a.rank < b.rank ? -1 : a.rank > b.rank ? 1 : a.id.localeCompare(b.id)).map(x => x.id);
}

function enabled_(value) { return value === true || String(value).trim().toLowerCase() === 'true'; }

function context_(rawCode) {
  const code = typeof rawCode === 'string' ? rawCode.trim().toLowerCase().replace(/-/g, '') : '';
  if (!/^[a-f0-9]{32}$/.test(code)) throw new Error('Invalid browser session. Reload the page.');
  const ss = spreadsheet_();
  const matches = table_(ss, 'Annotators').filter(a => String(a.access_code) === code && enabled_(a.enabled));
  if (matches.length !== 1) throw new Error('Invalid or inactive browser session. Contact the coordinator.');
  const annotator = matches[0];
  const study = readStudy_(ss);
  if (annotator.study_id !== study.id || annotator.dataset_hash !== study.hash) throw new Error('The study dataset has changed. Contact the coordinator before proceeding.');
  const assigned = assignedOrder_(study, String(annotator.annotator_id), code);
  if (JSON.stringify(assigned) !== String(annotator.assigned_order_json)) throw new Error('Assignment changed. Contact the coordinator.');
  const order = assigned.slice(0, study.active);
  const done = new Set();
  table_(ss, 'Responses').filter(r => r.study_id === study.id && r.dataset_hash === study.hash && r.annotator_id === annotator.annotator_id)
    .forEach(r => {
      if (done.has(r.narrative_id) || r.rubric_version !== RUBRIC_VERSION ||
          !order.includes(r.narrative_id) || Number(r.order_index) !== order.indexOf(r.narrative_id) + 1) throw new Error('Inconsistent saved responses. Contact the coordinator.');
      done.add(r.narrative_id);
    });
  if (order.slice(0, done.size).some(id => !done.has(id))) throw new Error('Gap in saved responses.');
  return {ss, annotator, study, order, done};
}

function publicState_(ctx, result) {
  const id = ctx.order.find(x => !ctx.done.has(x));
  const item = id ? ctx.study.byId.get(id) : null;
  return {annotatorId: String(ctx.annotator.annotator_id), title: ctx.study.title, contact: ctx.study.contact,
    mode: ctx.study.mode, rubricVersion: RUBRIC_VERSION, completed: ctx.done.size, total: ctx.order.length,
    item: item ? {id: item.id, text: item.text, position: ctx.order.indexOf(id) + 1} : null,
    result: result || null};
}

function normalizeWhitespace_(s) { return s.replace(/\s+/g, ' ').trim(); }

function validateRating_(ratings, narrative) {
  if (!ratings || typeof ratings !== 'object') throw new Error('Missing dimension ratings.');
  const clean = {};
  DIMENSIONS.forEach(d => {
    const r = ratings[d];
    const label = d.replace(/_/g, ' ');
    if (!r || !Number.isInteger(r.score) || r.score < 0 || r.score > 3) throw new Error('Choose a score from 0 to 3 for ' + label + '.');
    if (typeof r.reason !== 'string' || typeof r.evidence !== 'string') throw new Error('Invalid text for ' + label + '.');
    const reason = r.reason.trim(), evidence = r.evidence.trim();
    const omission = r.omission === true;
    if (reason.length > 3000 || evidence.length > 4000) throw new Error('Text is too long for ' + label + ' (max 3000 characters for justification and 4000 for evidence).');
    if (r.score <= 1) {
      if (omission && evidence) throw new Error('For ' + label + ', choose either a quote or the omission option, not both.');
      if (evidence && !normalizeWhitespace_(narrative).includes(normalizeWhitespace_(evidence))) throw new Error('Evidence for ' + label + ' must be a verbatim passage of the narrative.');
    } else if (evidence || omission) {
      throw new Error('Evidence is reserved for scores 0 and 1.');
    }
    clean[d] = {score: r.score, reason, evidence, omission};
  });
  return clean;
}

function safeCell_(value) {
  // Preserve visible text while preventing spreadsheet-formula interpretation.
  return /^[\s]*[=+\-@]/.test(value) ? "'" + value : value;
}
