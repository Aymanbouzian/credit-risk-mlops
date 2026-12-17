import { $, icon, request, scoreCard, showScore } from './ui.js';
import { simulator } from './simulator.js';
import { explore, performance, monitoring } from './report.js';

const tools = [
  ['simulator', 'card', 'Loan simulator', 'Change a fictional loan and see which details push the score up or down.'],
  ['explore', 'data', 'Data explorer', 'Compare historical outcomes by loan term, account balance or purpose.'],
  ['performance', 'chart', 'Model performance', 'Compare 15 models and see how the selected one did on unseen records.'],
  ['review', 'target', 'Review capacity', 'Choose how many records to review and compare the ranking with a random draw.'],
  ['calibration', 'sliders', 'Score calibration', 'Check how closely the model’s estimates match the observed rates.'],
  ['monitoring', 'pulse', 'Drift monitor', 'See what happens when loan terms get longer or disappear from the data.']
];

function tiles(side) {
  const cells = side === 'left'
    ? ['..os..', '...o..', '.o..ooo', '..m...o', '...o.o.']
    : ['...oo..', '...oo..', 'osoo.o.', 'o...m..', '.oo..o.'];
  return `<div class="tiles ${side}" aria-hidden="true">` + cells.map((row, y) =>
    [...row].map((cell, x) => cell === '.' ? '' :
      `<i class="${cell}" style="grid-area:${y+1}/${x+1}"></i>`).join('')
  ).join('') + '</div>';
}

let term = 24;
let draft;
function overview(page) {
  page.innerHTML = `
    <section class="hero">
      <h1><strong>Same loan.</strong> New term.<br>Different <strong>risk?</strong></h1>
      <p>See how the model scores a fictional loan when you<br class="wide"> change the repayment period.</p>
      <div class="actions">
        <a class="button black" id="open-example" href="#simulator">Open simulator ${icon('right', 18)}</a>
        <a class="button" href="#performance">View performance</a>
      </div>
      <div class="carousel" role="group" aria-label="Compare loan terms">
        <button aria-label="Previous term" title="Previous term">${icon('left')}</button>
        ${scoreCard()}
        <button aria-label="Next term" title="Next term">${icon('right')}</button>
      </div>
      <div class="terms" role="group" aria-label="Loan term">
        ${[12, 24, 48].map(t => `<button data-term="${t}" aria-label="${t} months">${t} mo</button>`).join('')}
      </div>
      <div class="score-error" role="status"></div>
      ${tiles('left') + tiles('right')}
    </section>
    <section class="tools">
      <h2>Explore the model</h2>
      <p>Try a fictional loan or inspect the results on historical data.</p>
      <div class="grid">
        ${tools.map(([href, mark, name, text]) => `<a class="tool" href="#${href}">
          <span class="tool-icon">${icon(mark)}</span>
          ${icon('up', 17)}
          <h3>${name}</h3><p>${text}</p></a>`).join('')}
      </div>
      <details class="about"><summary>What does the risk estimate mean?</summary>
        <p>The score estimates the probability of a “bad credit” label in the historical German Credit dataset.
        The dataset gives no fixed time horizon for default. The currency, DM, stands for Deutsche Mark.
        These examples are fictional and are unsuitable for real lending decisions.</p>
      </details>
    </section>`;

  const choices = [...page.querySelectorAll('[data-term]')];
  const info = request('/model/info');
  let revision = 0;
  async function select(months) {
    const id = ++revision;
    term = months;
    for (const button of choices) button.setAttribute('aria-pressed', +button.dataset.term === term);
    $('.score-error').textContent = '';
    $('#score').textContent = '…';
    try {
      const {example} = await info;
      if (!page.isConnected || revision !== id) return;
      const row = {...example, months};
      showScore(row);
      const result = await request('/predict', row);
      if (page.isConnected && revision === id) showScore(row, result);
    } catch {
      if (page.isConnected && revision === id) {
        $('#score').textContent = '—';
        $('.score-error').textContent = 'Score unavailable. Check the model service and reload.';
      }
    }
  }
  choices.forEach(button => button.onclick = () => {
    draft = {months: +button.dataset.term};
    select(draft.months);
  });
  page.querySelectorAll('.carousel button').forEach((button, i) => {
    button.onclick = () => {
      const current = choices.findIndex(el => +el.dataset.term === term);
      choices[(current + (i ? 1 : -1) + choices.length) % choices.length].click();
    };
  });
  $('#open-example').onclick = () => { draft = {months: term}; };
  select(term);
}

const menu = $('.menu');
function toggleMenu(open) {
  menu.setAttribute('aria-expanded', open);
  $('nav').classList.toggle('open', open);
}
menu.onclick = () => toggleMenu(menu.getAttribute('aria-expanded') === 'false');
document.addEventListener('click', e => {
  if (!menu.contains(e.target)) toggleMenu(false);
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && $('nav').classList.contains('open')) {
    toggleMenu(false);
    menu.focus();
  }
});
$('.skip').onclick = e => {
  e.preventDefault();
  $('main').focus();
};

const pages = {
  overview, simulator: page => simulator(page, draft, row => { draft = row; }),
  explore, performance, monitoring
};
async function render() {
  const hash = location.hash.slice(1);
  const anchor = ['review', 'calibration'].includes(hash) ? hash : '';
  const route = anchor ? 'performance' : Object.hasOwn(pages, hash) ? hash : 'overview';
  document.body.className = route === 'overview' ? 'home' : 'inside';
  for (const link of document.querySelectorAll('nav a')) {
    if (link.hash === '#' + route) {
      link.setAttribute('aria-current', 'page');
      document.title = 'CreditLab · ' + (route === 'overview' ? 'Credit risk simulator' : link.textContent);
    } else link.removeAttribute('aria-current');
  }
  const page = document.createElement('div');
  $('main').replaceChildren(page);
  $('main').focus({preventScroll: true});
  window.scrollTo(0, 0);
  page.innerHTML = '<p class="loading" role="status">Loading…</p>';
  try {
    await pages[route](page);
    if (page.isConnected && anchor) $('#' + anchor).scrollIntoView();
  } catch (error) {
    console.error(error);
    page.innerHTML = `<div class="loading" role="alert"><p>Unable to load this view. Check the local service.</p>
      <button class="button">Try again</button></div>`;
    page.querySelector('button').onclick = render;
  }
}
window.addEventListener('hashchange', render);
render();
