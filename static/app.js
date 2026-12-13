const textarea = document.getElementById('message');
const analyzeButton = document.getElementById('analyze');
const sampleSelect = document.getElementById('sample-case');
const errorMessage = document.getElementById('error-message');
let currentResult = null;
let selectedQuery = 0;

textarea.addEventListener('input', () => {
  document.getElementById('char-count').textContent = textarea.value.length + ' / 5,000';
});

sampleSelect.addEventListener('change', () => {
  if (sampleSelect.value !== '') {
    textarea.value = window.DEMO_CASES[Number(sampleSelect.value)].message;
    textarea.dispatchEvent(new Event('input'));
  }
});

function addTokenButton(token, index, selected) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'query-token' + (selected ? ' selected' : '');
  button.textContent = token;
  button.title = 'Select token ' + (index + 1) + ' as the attention query';
  button.addEventListener('click', () => {
    selectedQuery = index;
    drawAttention();
  });
  return button;
}

function drawAttention() {
  if (!currentResult) return;
  const tokens = currentResult.tokens;
  const headIndex = Number(document.getElementById('head-select').value || 0);
  selectedQuery = Math.max(0, Math.min(selectedQuery, tokens.length - 1));
  const selected = tokens[selectedQuery];
  const matrix = currentResult.attention_matrix[headIndex] || [];
  const row = matrix[selectedQuery] || [];
  document.getElementById('selected-query').textContent = selected ? selected.token : '—';
  const queryHost = document.getElementById('query-tokens');
  queryHost.replaceChildren();
  tokens.forEach((item, index) => queryHost.appendChild(addTokenButton(item.token, index, index === selectedQuery)));

  const keyHost = document.getElementById('attention-keys');
  keyHost.replaceChildren();
  const maxWeight = Math.max(...row, 0.000001);
  tokens.forEach((item, index) => {
    const span = document.createElement('span');
    span.className = 'attention-token';
    span.textContent = item.token;
    span.title = 'Attention weight: ' + (row[index] || 0).toFixed(4);
    const intensity = Math.round(24 + 183 * ((row[index] || 0) / maxWeight));
    span.style.backgroundColor = 'rgb(' + (246 - Math.round(intensity * .25)) + ',' + (248 - Math.round(intensity * .24)) + ',' + (255 - Math.round(intensity * .06)) + ')';
    keyHost.appendChild(span);
  });

  const inboundHost = document.getElementById('inbound-tokens');
  inboundHost.replaceChildren();
  const inbound = tokens.map(item => item.received_attention);
  const maxInbound = Math.max(...inbound, 0.000001);
  const ranked = tokens.map((item, index) => ({item, index})).sort((a, b) => b.item.received_attention - a.item.received_attention).slice(0, 12);
  ranked.forEach(({item}) => {
    const node = document.createElement('span');
    node.className = 'inbound-token';
    const label = document.createElement('span');
    label.textContent = item.token;
    const bar = document.createElement('i');
    bar.style.width = Math.max(4, 100 * item.received_attention / maxInbound) + '%';
    node.append(label, bar);
    inboundHost.appendChild(node);
  });
}

function renderDeletionRows(rows) {
  const host = document.getElementById('deletion-list');
  host.replaceChildren();
  const maxDelta = Math.max(...rows.map(item => Math.abs(item.delta_spam_probability)), 0.005);
  rows.forEach(item => {
    const row = document.createElement('div');
    row.className = 'deletion-row';
    const token = document.createElement('strong');
    token.textContent = item.token;
    token.title = 'Replace token at position ' + (item.index + 1);
    const track = document.createElement('span');
    track.className = 'delta-track';
    const fill = document.createElement('i');
    fill.style.width = (100 * Math.abs(item.delta_spam_probability) / maxDelta) + '%';
    track.appendChild(fill);
    const value = document.createElement('span');
    value.className = 'delta-value';
    value.textContent = (item.delta_spam_probability > 0 ? '+' : '') + item.delta_spam_probability.toFixed(3);
    value.title = 'Change in spam probability after replacing with an unknown token';
    row.append(token, track, value);
    host.appendChild(row);
  });
}

function renderResult(result) {
  currentResult = result;
  selectedQuery = 0;
  document.getElementById('empty-state').classList.add('hidden');
  document.getElementById('result-panel').classList.remove('hidden');
  document.getElementById('error-message').textContent = '';
  const pill = document.getElementById('risk-pill');
  pill.textContent = result.label;
  pill.className = 'risk-pill ' + (result.predicted_spam ? 'spam' : 'ham');
  document.getElementById('score-value').textContent = Math.round(result.spam_probability * 100) + '%';
  document.getElementById('result-title').textContent = result.predicted_spam ? 'Spam-like pattern' : 'Ham-like pattern';
  document.getElementById('score-caption').textContent = 'Spam probability ' + result.spam_probability.toFixed(3) + ' · threshold ' + result.threshold.toFixed(3) + ' · confidence ' + Math.round(result.confidence * 100) + '%';
  document.getElementById('review-flag').classList.toggle('hidden', !result.near_threshold);
  const headSelect = document.getElementById('head-select');
  headSelect.replaceChildren();
  for (let index = 0; index < result.attention_heads; index += 1) {
    const option = document.createElement('option');
    option.value = index;
    option.textContent = String(index + 1);
    headSelect.appendChild(option);
  }
  headSelect.onchange = drawAttention;
  drawAttention();
  renderDeletionRows(result.deletion_sensitivity);
  const truncation = document.getElementById('truncation-note');
  truncation.textContent = result.truncated_for_display ? 'The model uses up to 72 tokens. The attention view shows the first 48 token positions.' : '';
  truncation.classList.toggle('hidden', !result.truncated_for_display);
  const note = document.getElementById('analyst-note');
  note.replaceChildren();
  if (result.analyst_note) {
    const title = document.createElement('strong');
    title.textContent = 'Optional LLM analyst note · ' + result.analyst_note.model;
    const body = document.createElement('span');
    body.textContent = result.analyst_note.note;
    note.append(title, body);
    note.classList.remove('hidden');
  } else {
    note.classList.add('hidden');
  }
}

analyzeButton.addEventListener('click', async () => {
  errorMessage.textContent = '';
  const message = textarea.value.trim();
  if (!message) {
    errorMessage.textContent = 'Enter a message or choose a demonstration case.';
    return;
  }
  analyzeButton.disabled = true;
  analyzeButton.querySelector('span').textContent = 'Analyzing locally…';
  try {
    const response = await fetch('/api/analyze', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message, llm_note: document.getElementById('use-llm').checked})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Analysis failed.');
    renderResult(result);
  } catch (error) {
    errorMessage.textContent = error.message || 'Analysis failed.';
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.querySelector('span').textContent = 'Analyze message';
  }
});
