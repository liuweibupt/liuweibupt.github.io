(() => {
  const content = document.querySelector('.gpu-article .page__content');
  if (!content) return;
  const zh = document.documentElement.lang.startsWith('zh');

  // All panels remain in the HTML when scripting is disabled or when printing.
  content.querySelectorAll('[data-switch]').forEach(group => {
    const controls = group.querySelector('.pr-buttons');
    const buttons = [...controls.querySelectorAll('button')];
    function show(button) {
      buttons.forEach(b => {
        const on = b === button;
        b.setAttribute('aria-pressed', String(on));
        document.getElementById(b.getAttribute('aria-controls')).hidden = !on;
      });
    }
    controls.hidden = false;
    buttons.forEach(b => b.addEventListener('click', () => show(b)));
    show(buttons.find(b => b.getAttribute('aria-pressed') === 'true'));
  });

  // Read the rendered rows so the chart, table and CSV have one data source.
  const figure = content.querySelector('.pr-compare');
  const pickers = [...figure.querySelectorAll('select')];
  const cards = [...pickers[0].options].map(() => ({}));
  content.querySelectorAll('.pr-sheet tbody').forEach(body => {
    [...body.rows].forEach((row, i) => row.querySelectorAll('[data-field]').forEach(cell => {
      cards[i][cell.dataset.field] = cell.textContent;
    }));
  });
  function compare() {
    figure.querySelectorAll('[data-key]').forEach(pair => {
      const values = pickers.map(select => Number(cards[select.value][pair.dataset.key]));
      const ratio = values[1] / values[0];
      pair.querySelector('strong').textContent = Number.isFinite(ratio) ? ratio.toFixed(2) + '×' : '—';
      const max = Math.max(...values.filter(Number.isFinite));
      pair.querySelectorAll('.pr-value').forEach((row, i) => {
        const value = values[i];
        row.querySelector('b').textContent = Number.isFinite(value) ? value.toLocaleString('en-US') : '—';
        row.querySelector('i').style.width = (Number.isFinite(value) ? value / max * 100 : 0) + '%';
        row.setAttribute('aria-label', pickers[i].selectedOptions[0].text + ' ' + row.querySelector('b').textContent);
      });
    });
  }
  if (cards.length) {
    pickers.forEach(s => s.addEventListener('change', compare));
    compare();
    figure.hidden = false;
  }

  // Preserve columns for side-by-side comparison, including the model on phones.
  const resize = new ResizeObserver(entries => entries.forEach(({target}) => {
    const scroll = target.scrollWidth > target.clientWidth + 2;
    target.parentElement.classList.toggle('pr-wide', scroll);
    target.tabIndex = scroll ? 0 : -1;
  }));
  content.querySelectorAll('table').forEach(table => {
    const frame = document.createElement('div');
    frame.className = 'pr-frame';
    const box = document.createElement('div');
    box.className = 'pr-scroll';
    box.setAttribute('role', 'region');
    box.setAttribute('aria-label', table.getAttribute('aria-label') || table.rows[0].innerText);
    const hint = document.createElement('small');
    hint.textContent = zh ? '左右滑动查看全部列 ↔' : 'Scroll horizontally for all columns ↔';
    table.before(frame);
    frame.append(hint, box);
    box.append(table);
    resize.observe(box);
  });

  function reveal() {
    const node = document.getElementById(location.hash.slice(1));
    if (!node || !content.contains(node)) return;
    let parent = node.closest('details');
    while (parent) {
      parent.open = true;
      parent = parent.parentElement.closest('details');
    }
    if (node.matches('.pr-sheet')) document.querySelector('[aria-controls="' + node.id + '"]').click();
    requestAnimationFrame(() => node.scrollIntoView());
  }
  window.addEventListener('hashchange', reveal);
  if (location.hash) reveal();

  const contents = document.querySelector('.article-contents');
  const up = document.createElement('button');
  up.className = 'pr-up';
  up.textContent = zh ? '↑ 目录' : '↑ Contents';
  up.hidden = true;
  up.addEventListener('click', () => {
    contents.open = true;
    contents.scrollIntoView();
    contents.querySelector('summary').focus({preventScroll:true});
  });
  document.body.append(up);
  const position = () => { up.hidden = scrollY < 800; };
  window.addEventListener('scroll', position, {passive:true});
  position();
})();

// DrGPU Table 1 illustration. Count requests that reach each level in expectation.
(() => {
  const knobs = document.querySelector('.pr-knobs');
  if (!knobs) return;
  const inputs = [...knobs.querySelectorAll('input')];
  function recalculate() {
    const [l1, l2] = inputs.map(control => {
      control.parentNode.querySelector('output').value = control.value + '%';
      return control.valueAsNumber;
    });
    const counts = [100, l1, l1 * l2 / 100];
    document.querySelectorAll('.pr-traffic > div').forEach((el,i) => {
      el.querySelector('strong').textContent = counts[i];
      el.querySelector('em').textContent = counts[i] * [28,200,400][i] / 100;
    });
  }
  knobs.hidden = false;
  inputs.forEach(control => control.addEventListener('input', recalculate));
  recalculate();
})();
