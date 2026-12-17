import { $, icon, request, pct, title, scoreCard, showScore } from './ui.js';

function field(name, spec, value) {
  const control = spec.choices
    ? `<select name="${name}">${Object.entries(spec.choices).map(([key, label]) =>
        `<option value="${key}" ${key === value ? 'selected' : ''}>${label}</option>`).join('')}</select>`
    : `<input name="${name}" type="number" min="${spec.min}" max="${spec.max}" step="1" required value="${value}">`;
  return `<label>${spec.label}${control}</label>`;
}

function explain(result, fields) {
  const largest = Math.max(...result.contributions.map(item => Math.abs(item.contribution)), .0001);
  const bars = result.contributions.map(({feature, contribution}) => {
    const width = 50 * Math.abs(contribution) / largest;
    const positive = contribution > 0;
    return `<div class="contribution">
      <span>${fields[feature].label}</span>
      <div class="scale" aria-hidden="true"><i class="${positive ? 'plus' : 'minus'}"
        style="width:${width}%"></i></div>
      <b>${positive ? '+' : ''}${(100 * contribution).toFixed(2)}</b>
    </div>`;
  });
  return `<h2>What changed the score?</h2>
    <p>Starting at the training reference of <b>${pct(result.baseline)}</b>, these inputs moved the estimate to
    <b>${pct(result.score)}</b>. Values are in percentage points.</p>
    <div class="bars">${bars.slice(0, 6).join('')}</div>
    <details id="more-factors">
      <summary>Remaining ${bars.length - 6} inputs</summary>
      <div class="bars">${bars.slice(6).join('')}</div>
    </details>
    <p class="note">Contributions use permutation Shapley estimates relative to one reference profile.
      They describe the model’s behavior and do not establish cause and effect.</p>`;
}

export async function simulator(page, draft, remember) {
  const {fields, example} = await request('/model/info');
  if (!page.isConnected) return;
  const row = {...example, ...draft};
  const basic = ['amount', 'months', 'checking', 'history'];
  const other = Object.keys(fields).filter(key => !basic.includes(key));
  const render = keys => keys.map(name => field(name, fields[name], row[name])).join('');
  page.innerHTML = `<div class="lab">
    ${title('Loan simulator', 'Edit a fictional example to see how its score changes. DM stands for Deutsche Mark.')}
    <div class="simulation">
      <form class="panel" novalidate>
        <div class="row"><h2>Loan details</h2>
          <button class="text-button" type="button" id="restore">${icon('reset', 16)} Restore example</button>
        </div>
        <div class="pair">${render(basic.slice(0, 2))}</div>${render(basic.slice(2))}
        <details id="advanced"><summary>Other model inputs (${other.length})</summary>${render(other)}</details>
        <p id="validation" role="alert"></p>
      </form>
      <aside class="estimate">
        ${scoreCard()}
        <p>The score estimates the historical “bad credit” label. The dataset gives no fixed time horizon for default.</p>
        <a class="inline" href="#calibration">How accurate are the scores? ${icon('right', 17)}</a>
      </aside>
    </div>
    <section class="panel" id="explanation"></section>
  </div>`;

  const form = $('form');
  const output = $('#explanation');
  let revision = 0;
  let timer;
  function update(delay) {
    clearTimeout(timer);
    const id = ++revision;
    const invalid = form.querySelector(':invalid');
    for (const control of form.elements) {
      control.setAttribute('aria-invalid', !control.validity.valid);
    }
    $('#validation').textContent = invalid
      ? `${fields[invalid.name].label} requires a whole number from ${invalid.min} to ${invalid.max}.` : '';
    if (invalid) {
      showScore(null);
      $('#score').textContent = '—';
      output.hidden = true;
      return;
    }
    const values = Object.fromEntries([...new FormData(form)].map(([key, value]) =>
      [key, fields[key].choices ? value : Number(value)]));
    remember(values);
    showScore(values);
    const expanded = $('#more-factors')?.open;
    output.hidden = false;
    output.setAttribute('aria-busy', 'true');
    timer = setTimeout(async () => {
      if (!page.isConnected) return;
      try {
        const result = await request('/explain', values);
        if (!page.isConnected || id !== revision) return;
        showScore(values, result);
        output.innerHTML = explain(result, fields);
        $('#more-factors').open = !!expanded;
      } catch {
        if (!page.isConnected || id !== revision) return;
        $('#score').textContent = '—';
        output.innerHTML = '<p role="alert">The score could not be calculated.</p><button class="text-button">Retry</button>';
        output.querySelector('button').onclick = () => update(0);
      }
      output.removeAttribute('aria-busy');
    }, delay);
  }
  form.oninput = () => update(200);
  form.onsubmit = event => event.preventDefault();
  $('#restore').onclick = () => {
    for (const [key, value] of Object.entries(example)) form.elements.namedItem(key).value = value;
    $('#advanced').open = false;
    update(0);
  };
  update(0);
}
