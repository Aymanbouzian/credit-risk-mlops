export const $ = selector => document.querySelector(selector);
export const pct = (value, digits = 1) => (100 * value).toFixed(digits) + '%';
export const decimal = value => value.toFixed(3);
export const count = number => number.toLocaleString('en-US');

async function json(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(`${path} returned ${response.status}`);
  return response.json();
}

const files = {
  '/model/info': 'info.json',
  '/lab/report': 'report.json',
  '/lab/explore': 'explore.json'
};
let model;

export async function request(path, row) {
  if (document.documentElement.hasAttribute('data-static')) {
    // Pages serves only files. All scoring, including explanations, happens locally.
    if (Object.hasOwn(files, path)) return json(new URL(files[path], import.meta.url));
    if (path !== '/predict' && path !== '/explain') throw new Error('Unknown demo request');
    model ??= Promise.all([
      import('./forest.js'),
      json(new URL('forest.json', import.meta.url))
    ]).catch(error => {
      model = undefined;
      throw error;
    });
    const [{score}, forest] = await model;
    return score(forest, row, path === '/explain');
  }
  return json(path, row && {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(row)
  });
}

const paths = {
  right: 'M4 12h16m-7-7 7 7-7 7',
  left: 'M20 12H4m7 7-7-7 7-7',
  up: 'M5 19 19 5M6 5h13v13',
  reset: 'M3 11a9 9 0 1 1 2 7M3 4v7h7',
  card: 'M5 4h14q3 0 3 3v10q0 3-3 3H5q-3 0-3-3V7q0-3 3-3Zm-3 5h20M6 15h4',
  data: 'M3 6a9 4 0 1 0 18 0 9 4 0 1 0-18 0M3 6v12a9 4 0 0 0 18 0V6M3 12a9 4 0 0 0 18 0',
  chart: 'M3 2v19h19M8 16V9m5 7V5m5 11v-4',
  target: 'M20 12a8 8 0 1 1-8-8m3 8a3 3 0 1 1-3-3m0 3 7-7m-3 3V4l3-3v4h4l-3 3h-4',
  sliders: 'M2 7h4m4 0h12M2 17h12m4 0h4M6 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0m8 10a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
  pulse: 'M1 12h5l4-10 4 20 4-10h5',
  waves: 'M4 10q1 2 0 4m4-7q3 5 0 10m4-13q5 8 0 16m4-19q7 11 0 22'
};

export function icon(name, size = 20) {
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true">
    <path d="${paths[name]}"/></svg>`;
}

// Fine lines bend together like the guilloché pattern on a bank card.
function guilloche() {
  let lines = '';
  for (let i = 0; i < 37; i++) {
    lines += `<path d="M${84 + 3*i} 260 C${112 + 2*i} ${145 - 3*i}, ${300 + i} ${254 - 2*i}, ${284 + 4*i} 83 S${375 + 4*i} ${35 + i}, 460 ${5 + i*3}"/>`;
  }
  return `<svg class="engraving" viewBox="0 0 420 232" aria-hidden="true">${lines}</svg>`;
}

export function scoreCard() {
  return `<div class="bankcard">
    ${guilloche()}
    <div class="card-top"><span>CreditLab</span>${icon('waves', 28)}</div>
    <div class="result" aria-live="polite" aria-atomic="true">
      <div>Risk estimate</div>
      <strong id="score">…</strong>
      <span id="loan"></span>
    </div>
    <div class="circles" aria-hidden="true"></div>
  </div>`;
}

export function showScore(row, result) {
  $('#score').textContent = result ? pct(result.score) : '…';
  $('#loan').textContent = row ? `${count(row.amount)} DM  ·  ${row.months} months` : 'Check the loan details';
}

export function title(name, text) {
  return `<div class="title"><h1>${name}</h1><p>${text}</p></div>`;
}

export function section(name, label, options, value, onChange) {
  const element = $(name);
  element.className = 'segments';
  element.setAttribute('role', 'group');
  element.setAttribute('aria-label', label);
  element.innerHTML = Object.entries(options).map(([key, text]) =>
    `<button data-key="${key}">${text}</button>`).join('');
  function select(key) {
    for (const button of element.children) {
      button.setAttribute('aria-pressed', button.dataset.key === key);
    }
    onChange(key);
  }
  element.onclick = event => {
    if (event.target.matches('button')) select(event.target.dataset.key);
  };
  select(value);
}
