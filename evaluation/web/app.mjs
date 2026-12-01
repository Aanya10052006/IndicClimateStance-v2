const find = id => document.getElementById(id);
const input = find('statement');
const status = find('status');
const output = find('prediction');
const percent = value => new Intl.NumberFormat('en', {style: 'percent', maximumFractionDigits: 1}).format(value);
const names = {AGAINST: 'Against', FAVOR: 'Favor', NONE: 'No clear stance'};
function reset() {
  find('count').textContent = input.value.length.toLocaleString('en') + ' / 2,000';
  output.hidden = true;
  if (!find('submit').disabled) status.textContent = 'Enter a statement to see its predicted stance.';
}
input.addEventListener('input', reset);
for (const example of document.querySelectorAll('[data-example]')) {
  example.addEventListener('click', () => {
    input.value = example.dataset.example;
    input.focus();
    reset();
  });
}
try {
  const response = await fetch('/api/health');
  if (!response.ok) throw new Error('Model download failed');
  const health = await response.json();
  find('submit').disabled = false;
  reset();
  find('analyzer').addEventListener('submit', async event => {
    event.preventDefault();
    const text = input.value.trim();
    const submit = find('submit');
    submit.disabled = true;
    output.hidden = true;
    status.textContent = 'Analyzing…';
    let scores;
    try {
      if (!text) throw new Error('Enter a statement first.');
      const result = await fetch('/api/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text}),
      });
      if (!result.ok) throw new Error('Inference failed. Try again.');
      ({scores} = await result.json());
      if (input.value.trim() !== text) {
        status.textContent = 'Enter a statement to see its predicted stance.';
        return;
      }
    } catch (error) {
      status.textContent = error.message;
      return;
    } finally {
      submit.disabled = false;
    }
    if (!scores.length) {
      output.hidden = true;
      status.textContent = text ? 'Too little recognized text. Try a longer statement.' : 'Enter a statement first.';
      return;
    }
    const winner = scores.reduce((best, next) => next.score > best.score ? next : best);
    find('label').textContent = names[winner.label];
    status.textContent = health.model;
    const container = find('scores');
    container.replaceChildren();
    for (const {label, score} of scores) {
      const row = document.createElement('div');
      row.className = 'score';
      const name = document.createElement('span');
      name.textContent = label;
      const bar = document.createElement('progress');
      bar.max = 1;
      bar.value = score;
      bar.setAttribute('aria-label', names[label]);
      const value = document.createElement('span');
      value.textContent = percent(score);
      row.append(name, bar, value);
      container.append(row);
    }
    output.hidden = false;
  });
} catch {
  status.textContent = 'The model could not load. Refresh the page to retry.';
}
