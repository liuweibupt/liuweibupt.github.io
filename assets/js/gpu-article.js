(() => {
  // Keep one contents list, inline on phones and alongside the text on wider screens.
  const contents = document.querySelector('.article-contents');
  const sidebar = document.querySelector('.gpu-article > .sidebar');
  if (contents && sidebar) {
    const position = document.createComment('Article contents');
    contents.before(position);
    const desktop = window.matchMedia('(min-width: 925px)');
    function placeContents() {
      if (desktop.matches) sidebar.append(contents);
      else position.after(contents);
      contents.open = desktop.matches;
    }
    placeContents();
    desktop.addEventListener('change', placeContents);

    const links = [...contents.querySelectorAll('a')];
    const sections = links.map(link => document.getElementById(link.hash.slice(1)));
    let current;
    function markSection() {
      const index = sections.findIndex(heading => heading && heading.getBoundingClientRect().top > 100);
      const active = index === -1 ? links[links.length - 1] : links[index - 1];
      if (current === active) return;
      if (current) current.removeAttribute('aria-current');
      if (active) active.setAttribute('aria-current', 'location');
      current = active;
    }
    window.addEventListener('scroll', markSection, { passive: true });
    markSection();
  }

  // On small screens, reflow long comparison tables one record at a time.
  // Without JS the original scrollable tables and their headers are still available.
  document.querySelectorAll('.fence-table table, table.fence-lineage').forEach(table => {
    const headers = table.querySelectorAll('th');
    if (headers.length < 3) return;
    table.querySelectorAll('td').forEach(cell => {
      const label = document.createElement('span');
      label.className = 'column-label';
      label.setAttribute('aria-hidden', 'true');
      label.textContent = headers[cell.cellIndex].textContent;
      cell.prepend(label);
    });
    table.classList.add('stacked');
  });
})();
