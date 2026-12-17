import { $, request, pct, decimal, title, section } from './ui.js';

function bar(label, fraction, value, note = '', reference) {
  const line = reference === undefined ? '' :
    `<i class="marker" style="left:${pct(reference)}"></i>`;
  return `<div class="rate">
    <span>${label}<small>${note}</small></span>
    <div aria-hidden="true"><i style="width:${pct(fraction)}"></i>${line}</div>
    <b>${value}</b></div>`;
}

export async function explore(page) {
  const data = await request('/lab/explore');
  if (!page.isConnected) return;
  const total = data.months.reduce((total, row) => total + row.n, 0);
  const bad = data.months.reduce((total, row) => total + row.bad, 0);
  const options = {months: 'Loan term', amount: 'Amount', checking: 'Checking account',
    employment: 'Employment', purpose: 'Purpose'};
  page.innerHTML = `<div class="lab">
    ${title('Data explorer', `${bad} of the ${total} training records carry a “bad credit” label. See how that rate varies by group.`)}
    <section class="panel">
      <div class="row"><h2>Historical label rate</h2><div id="group"></div></div>
      <div id="rates" aria-live="polite"></div>
      <p class="note">The dashed line marks the overall rate of ${pct(bad / total, 0)}.
        Small groups have more uncertain estimates.</p>
    </section>
    <details class="panel"><summary>About the data</summary>
      <p>Hans Hofmann’s UCI German Credit dataset contains 1,000 historical records.
        This chart uses only the training sample. The amount bands split at its median in Deutsche Mark (DM).
        The remaining 400 records were set aside for validation and testing.</p>
    </details>
  </div>`;
  section('#group', 'Group records by', options, 'months', key => {
    $('#rates').innerHTML = data[key].map(({label, n, bad: found}) =>
      bar(label, found / n, pct(found / n), `${found} of ${n} records`, bad / total)).join('');
  });
}

function table(headings, rows) {
  return `<div class="table" tabindex="0"><table>
    <thead><tr>${headings.map(h => `<th scope="col">${h}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(row => `<tr>${row.map((cell, i) =>
      i === 0 ? `<th scope="row">${cell}</th>` : `<td>${cell}</td>`).join('')}</tr>`).join('')}</tbody>
  </table></div>`;
}

function graph(data, calibration) {
  const x = v => 49 + v * 344;
  const y = v => 224 - v * 207;
  const labelX = calibration ? 'Predicted score' : 'Recall';
  const labelY = calibration ? 'Observed rate' : 'Precision';
  const axes = [0, .25, .5, .75, 1].map(v => `
    <path d="M49 ${y(v)}h344M${x(v)} 17v207"/>
    <text x="39" y="${y(v)+4}" text-anchor="end">${pct(v, 0)}</text>
    <text x="${x(v)}" y="245">${pct(v, 0)}</text>`).join('');
  const plot = calibration
    ? `<path class="guide" d="M49 224 393 17"/>` + data.map(p =>
        `<circle cx="${x(p.predicted)}" cy="${y(p.observed)}" r="${1.45 * Math.sqrt(p.n)}">
          <title>${pct(p.predicted)} predicted, ${pct(p.observed)} observed, ${p.n} records</title>
        </circle>`).join('')
    : `<polyline points="${data.map(p => `${x(p.recall)},${y(p.precision)}`).join(' ')}"/>`;
  return `<div class="graph"><h3>${labelY}</h3>
    <svg viewBox="0 0 416 258" role="img" aria-label="${labelY} by ${labelX.toLowerCase()}">
      ${axes}${plot}
    </svg>
    <b>${labelX}</b></div>`;
}

const metrics = {roc_auc: 'ROC AUC', average_precision: 'Average precision', brier: 'Brier score'};

function review(rows) {
  const options = Object.fromEntries(rows.map(r => [String(r.capacity), pct(r.capacity, 0)]));
  section('#capacity', 'Review capacity', options, String(rows[1].capacity), key => {
    const r = rows.find(item => item.capacity === +key);
    const random = r.reviewed * r.random_per_100 / 100;
    const total = Math.round(r.found / r.recall);
    $('#capture').innerHTML = `<p>Reviewing the <b>${r.reviewed} highest scores</b> finds <b>${r.found} of ${total}</b>
        adverse labels. A random draw would find ${random.toFixed(0)} on average.</p>
      ${bar('Model ranking', r.recall, pct(r.recall), `${r.found} labels found`)}
      ${bar('Random draw', r.random_recall, pct(r.random_recall), `${random.toFixed(0)} expected`)}
      <p class="note">Bars show the share of all adverse labels found. Per 100 reviewed, the model finds
        ${r.per_100.toFixed(1)} compared with ${r.random_per_100.toFixed(1)} expected at random.</p>`;
  });
}

function comparison(report) {
  section('#metric', 'Sort by cross-validation metric', metrics, 'brier', key => {
    const order = key === 'brier' ? 1 : -1;
    const sorted = [...report.candidates].sort((a, b) => order * (a.cv[key].mean - b.cv[key].mean));
    $('#candidates').innerHTML = table(['Model and calibration', 'CV mean', 'CV std. dev.', 'Validation'],
      sorted.map(r => [r.name === report.selected ? `<b>${r.name} (selected)</b>` : r.name,
        decimal(r.cv[key].mean), decimal(r.cv[key].sd), decimal(r.validation[key])]));
  });
}

export async function performance(page) {
  const report = await request('/lab/report');
  if (!page.isConnected) return;
  const {test, selected, train, validation, reserved} = report;
  const {curves, intervals, metrics: results} = test;
  page.innerHTML = `<div class="lab">
    ${title('Model performance', `${selected} calibration. Trained on ${train} records, with ${validation} for validation and ${reserved} for testing.`)}
    <div class="numbers">${Object.entries(metrics).map(([key, label]) =>
      `<div class="panel"><h3>${label}</h3><strong>${decimal(results[key])}</strong>
        <p>95% interval &nbsp; ${intervals[key].map(decimal).join(' – ')}</p></div>`).join('')}</div>
    <p class="note">Test results with 2,000 stratified bootstrap samples. Higher ROC AUC and average precision are better.
      Lower Brier scores are better.</p>
    <section id="review" class="panel">
      <div class="row"><h2>Review capacity</h2><div id="capacity"></div></div>
      <div id="capture" aria-live="polite"></div>
    </section>
    <div id="calibration" class="pair">
      <section class="panel">
        <h2>Calibration</h2>
        <p>Above the diagonal, the model underestimated the observed rate. Larger dots represent more records.</p>
        ${graph(curves.calibration, true)}
        <details><summary>View score bands</summary>
          ${table(['Predicted', 'Observed', 'Records'], curves.calibration.map(r =>
            [pct(r.predicted), pct(r.observed), r.n]))}
        </details>
      </section>
      <section class="panel">
        <h2>Precision and recall</h2>
        <p>Lowering the cutoff can find more adverse labels, at the cost of more false alarms.</p>
        ${graph(curves.pr, false)}
        <details><summary>At a 0.50 score threshold</summary>
          <p>Precision ${pct(results.precision)} · Recall ${pct(results.recall)} · F1 ${decimal(results.f1)}</p>
          <p>Scores of 0.50 or higher count as positive here. The review exercise uses ranking instead.</p>
        </details>
      </section>
    </div>
    <section class="panel">
      <div class="row"><h2>Model comparison</h2><div id="metric"></div></div>
      <p>The lowest mean Brier score across five training folds determined the selection.
        Validation results are descriptive because earlier experiments used those records.</p>
      <div id="candidates"></div>
    </section>
    <details class="panel"><summary>Test errors by subgroup at a 0.50 threshold</summary>
      <p>These historical categories come from the source dataset. Small samples limit comparisons.
        Group differences alone cannot establish fairness.</p>
      ${table(['Group', 'Records', 'False positive rate', 'False negative rate', 'Mean score', 'Observed'],
        test.audit.map(r => [r.attribute === 'age' ? 'Age ' + r.group.replace('<', '&lt;') : r.group,
          r.n, pct(r.fpr), pct(r.fnr), pct(r.predicted), pct(r.observed)]))}
    </details>
    <p class="note">Model version ${report.version}</p>
  </div>`;
  review(test.review);
  comparison(report);
}

export async function monitoring(page) {
  const {drift} = await request('/lab/report');
  if (!page.isConnected) return;
  const reference = drift[0].mean_score;
  page.innerHTML = `<div class="lab">
    ${title('Drift monitor', 'Two simulated changes to the training sample show how sensitive the model is to loan terms.')}
    <section class="panel">
      <h2>Mean risk estimate</h2>
      <p>One scenario adds 12 months to every loan, capped at 72. The other removes the term from 20% of records.</p>
      ${drift.map(r => {
        const diff = (r.mean_score - reference) * 100;
        const note = r === drift[0] ? 'Original sample' : `${diff > 0 ? '+' : ''}${diff.toFixed(2)} percentage points`;
        return bar(r.scenario, r.mean_score, pct(r.mean_score), note, reference);
      }).join('')}
      <p class="note">The dashed line marks the original mean. Changes to the scores cannot tell us whether accuracy changed without new outcome labels.</p>
    </section>
    <section class="panel">
      <h2>Loan terms by scenario</h2>
      ${table(['Scenario', 'Mean term', 'Missing terms', 'KS statistic'], drift.map(r =>
        [r.scenario, r.mean_months.toFixed(2) + ' months', pct(r.missing_rate, 0), decimal(r.ks_months)]))}
      <p class="note">The Kolmogorov–Smirnov statistic measures the largest gap between the original and simulated cumulative distributions of known terms. Missing terms are counted separately.</p>
    </section>
  </div>`;
}
