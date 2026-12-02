import {detectExplicitStance} from './explicit-stance.mjs';

const find = id => document.getElementById(id);
const input = find('statement');
const status = find('status');
const output = find('prediction');
const submit = find('submit');
const percent = value => new Intl.NumberFormat('en', {
  style: 'percent', maximumFractionDigits: 1,
}).format(value);
const names = {AGAINST: 'Against', FAVOR: 'Favor', NONE: 'No clear stance'};
let predict;

function reset() {
  find('count').textContent = input.value.length.toLocaleString('en') + ' / 2,000';
  output.hidden = true;
  if (!submit.disabled) status.textContent = 'Enter a statement to see its predicted stance.';
}

input.addEventListener('input', reset);
for (const example of document.querySelectorAll('[data-example]')) {
  example.addEventListener('click', () => {
    input.value = example.dataset.example;
    input.focus();
    reset();
  });
}

find('analyzer').addEventListener('submit', async event => {
  event.preventDefault();
  if (submit.disabled) return;
  const text = input.value.trim();
  if (!text) {
    status.textContent = 'Enter a statement first.';
    return;
  }
  const explicit = detectExplicitStance(text);
  if (explicit) {
    find('label').textContent = explicit;
    find('percentage').textContent = 'Rule match · no model score';
    status.textContent = '';
    output.hidden = false;
    return;
  }
  submit.disabled = true;
  output.hidden = true;
  status.textContent = predict ? 'Analyzing…' : 'Loading the model for the first prediction…';
  try {
    if (!predict) {
      const {loadModel} = await import('./onnx/inference.mjs');
      predict = await loadModel(progress => {
        status.textContent = progress < 1 ? 'Downloading model · ' + percent(progress) : 'Starting model…';
      });
    }
    const scores = await predict(text);
    if (input.value.trim() !== text) {
      status.textContent = 'Enter a statement to see its predicted stance.';
      return;
    }
    const winner = scores.reduce((best, next) => next.score > best.score ? next : best);
    find('label').textContent = names[winner.label];
    find('percentage').textContent = 'DistilBERT model score ' + percent(winner.score);
    status.textContent = 'The current model can miss disagreement in Hindi and Bengali.';
    output.hidden = false;
  } catch (error) {
    console.error(error);
    status.textContent = 'The model could not run. Please try again.';
  } finally {
    submit.disabled = false;
  }
});
submit.disabled = false;
reset();
