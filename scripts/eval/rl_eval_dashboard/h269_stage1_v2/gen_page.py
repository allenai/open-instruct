"""Derive the stage-1 dashboard page from the H291 dashboard page (chris/page.html)."""
import re, sys
src = open(sys.argv[1]).read()
def rep(old, new, count=1):
    global src
    assert src.count(old) >= 1, old[:80]
    src = src.replace(old, new) if count == 0 else src.replace(old, new, count)
def resub(pat, new):
    global src
    src, n = re.subn(pat, lambda m: new, src, count=1, flags=re.S)
    assert n == 1, pat

RL = 'Stage-1 RL (u373)'
# colours: a fourth series for update 373
rep('--h291-m2: #008a17; }', '--h291-m2: #008a17; --h291-m3: #8a4bd6; }')
rep('--h291-m2: #1a9b2e; }', '--h291-m2: #1a9b2e; --h291-m3: #a97be8; }', 0)
rep('  .h291 .findings { padding-left: 1.2em; color: var(--color-fg); }',
    '  .h291 .findings { padding-left: 1.2em; color: var(--color-fg); }\n  .h291 .pill { display: inline-block; padding: 0 6px; border-radius: 999px; border: 1px solid var(--color-border-line); font-size: var(--cds-font-size-caption); color: var(--color-fg-muted); }\n  .h291 td.up { color: var(--h291-up); } .h291 td.down { color: var(--h291-down); }\n  .h291 { --h291-up: #0b7a3b; --h291-down: #c0392b; }\n  @media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .h291 { --h291-up: #4cc27a; --h291-down: #f0807a; } }\n  :root[data-theme="dark"] .h291 { --h291-up: #4cc27a; --h291-down: #f0807a; }')

# models
rep("models: ['C18 final', 'Qwen3.6-35B-A3B', 'Nemotron 3.5 Lightning'],", f"models: ['C18 final', '{RL}', 'Qwen3.6-35B-A3B', 'Nemotron 3.5 Lightning'],")
rep("short: { 'C18 final': 'C18 final',", f"short: {{ 'C18 final': 'C18 final', '{RL}': 'RL u373',")
rep("mcolor: (model) => 'var(--h291-m' + ['C18 final', 'Qwen3.6-35B-A3B', 'Nemotron 3.5 Lightning'].indexOf(model) + ')',",
    f"mcolor: (model) => 'var(--h291-m' + ['C18 final', 'Qwen3.6-35B-A3B', 'Nemotron 3.5 Lightning', '{RL}'].indexOf(model) + ')',")
rep("// Fixed model colors: blue for C18 final (Olmo), red for Qwen, green for Nemotron.", "// Fixed model colors: blue for C18 final, purple for update 373, red for Qwen, green for Nemotron.")
rep("state: { group: '', sort: 'suite', gain: 'gain', ci: true },", "state: { group: '', sort: 'suite', gain: 'gain', ci: true, mark: 'dots' },")
rep("/running/", "/running|queued/", 0)
rep(".replace(' rerun', '')", "", 0)
rep("for (const name of ['dots', 'heat', 'gain', 'scatter-c18', 'scatter-qwen', 'scatter-light', 'table'])", "for (const name of ['dots', 'heat', 'gain', 'scatter-c18', 'scatter-rl', 'scatter-qwen', 'scatter-light', 'table', 'rl-chart', 'rl-table'])")
rep("[['scatter-c18', 'C18 final'], ['scatter-qwen',", f"[['scatter-c18', 'C18 final'], ['scatter-rl', '{RL}'], ['scatter-qwen',")
rep("[['cap-c18', 'C18 final'], ['cap-qwen',", f"[['cap-c18', 'C18 final'], ['cap-rl', '{RL}'], ['cap-qwen',")
# heatmap: column maths generalised from 3 models
rep('  .h291 .chart svg { display: block; overflow: visible; }', '  .h291 .chart svg { display: block; overflow: visible; }\n  .h291 #heat-chart { overflow-x: auto; }')
# dot plot: show what is still running where update 373 has no result yet, and optional bars
rep("        if (!rs.length) return;\n        const ext = d3.extent(rs, (r) => r.score);",
    "        if (!rs.length) { const p = status.get(m + '|' + ev.name); if (p && p.status && p.status !== 'final') blk.append('text').attr('class', 'lab').attr('x', x(0) + 8).attr('y', y).attr('dy', '0.35em').style('font-style', 'italic').text(p.status); return; }\n        const ext = d3.extent(rs, (r) => r.score);\n        if (H291.state.mark === 'bars') { const top = rs[rs.length - 1]; blk.append('rect').attr('x', x(0)).attr('y', y - rowH / 2 + 3).attr('width', Math.max(0, x(top.score) - x(0))).attr('height', rowH - 6).attr('rx', 2).style('fill', H291.mcolor(m)).style('opacity', 0.22); }")
rep("cb.addEventListener('change', () => { H291.state.ci = cb.checked; dash.draw('dots'); dash.draw('omni'); });",
    "cb.addEventListener('change', () => { H291.state.ci = cb.checked; dash.draw('dots'); dash.draw('omni'); dash.draw('rl-chart'); dash.draw('dev-chart'); });")
rep("  for (const cb of document.querySelectorAll('#f-ci')) {",
    "  for (const sel of document.querySelectorAll('#f-mark')) sel.addEventListener('change', () => { H291.state.mark = sel.value; dash.draw('dots'); dash.draw('rl-chart'); dash.draw('dev-chart'); });\n  for (const cb of document.querySelectorAll('#f-ci')) {")

# words
resub(r'<h1 id="title">.*?</h1>', '<h1 id="title">Small Test suite after stage-1 RL: update 373 beside C18 final, Qwen3.6-35B-A3B and Nemotron 3.5 Lightning</h1>')
resub(r'<p class="lead" id="lead">.*?</p>',
 '<p class="lead" id="lead">Update 373, the end of stage-1 RL, can be compared with C18 final at the same output cap on <span class="stat" data-draw="rl-done" data-source="rlsum" data-field="done">—</span> of the suite\'s 29 evals so far. It scores higher on <span class="stat" data-draw="rl-up" data-source="rlsum" data-field="up">—</span> of them and lower on <span class="stat" data-draw="rl-down" data-source="rlsum" data-field="down">—</span>; the mean difference is <span class="stat" data-draw="rl-mean" data-source="rlsum" data-field="mean_delta">—</span> points. <span class="stat" data-draw="rl-pending" data-source="pendsum" data-field="cells">—</span> eval runs of update 373 are still running or queued, and this page fills in as they finish.</p>')
resub(r'<p class="sub" id="method">.*?</p>',
 '<p class="sub" id="method">posttrain:small:test:v2 (olmo-eval), served with SGLang on Holmes B300s, temperature 1.0, top-p 0.95. The cap ladder is the one C18 final and the peers ran: 32K output tokens, then 64K where more than 2% of generations hit the cap, then 128K. Update 373 is run h269-c18-v12-8n-stage1-lr7e6-s420 after its last stage-1 update, served with C18 final\'s chat template; it started from C18 final, so the difference between the two is what stage-1 RL changed. Its 64K runs were launched first and its 32K runs second. C18 final, Qwen and Lightning rows are the ledger rows behind Chris Newell\'s H291 dashboard, unchanged.</p>')
rep('<label><input type="checkbox" id="f-ci" checked> 95% intervals</label>',
    '<label>Marks\n      <select class="dash-select" id="f-mark" aria-label="Marks">\n        <option value="dots">Dots</option>\n        <option value="bars">Bars with dots</option>\n      </select>\n    </label>\n    <label><input type="checkbox" id="f-ci" checked> 95% intervals</label>')
rep('<span><svg width="12" height="12"><rect x="1" y="1" width="10" height="10" rx="2" style="fill: var(--h291-m1)"></rect></svg>Qwen3.6-35B-A3B</span>',
    '<span><svg width="12" height="12"><rect x="1" y="1" width="10" height="10" rx="2" style="fill: var(--h291-m3)"></rect></svg>Stage-1 RL, update 373 (Olmo)</span>\n      <span><svg width="12" height="12"><rect x="1" y="1" width="10" height="10" rx="2" style="fill: var(--h291-m1)"></rect></svg>Qwen3.6-35B-A3B</span>')
rep('Hollow marks are C18 final evals whose next rerun is still running.', 'Update 373 appears here once both its 32K and its higher-cap run of an eval have finished.')
rep('<div class="facet"><h3>Qwen3.6-35B-A3B</h3><div class="chart" data-draw="scatter-qwen"', '<div class="facet"><h3>Stage-1 RL, update 373</h3><div class="chart" data-draw="scatter-rl" data-source="gains"></div></div>\n      <div class="facet"><h3>Qwen3.6-35B-A3B</h3><div class="chart" data-draw="scatter-qwen"')
rep("<li>C18 final's rows belong to H269 arm c18 (template c19108fc); the peers' rows to H291. Tracking issue: allenai/olmo-post-training-ledger#1839.</li>",
    "<li>C18 final's rows belong to H269 arm c18 (template c19108fc); the peers' rows to H291 (tracking issue allenai/olmo-post-training-ledger#1839); update 373's rows to H287 arm s1-end, seed 420 (Amendment 1, allenai/olmo-post-training-ledger#1881). All are recorded by the same collector, experiments/h291/collect.py.</li>\n      <li>Update 373 minus C18 final compares the two at the highest cap both ran. The interval resamples items 2,000 times, pairing items when both runs scored the same ones. It is an item bootstrap for reading the chart, not H287's registered verdict.</li>\n      <li>The dev and agentic rows are H287's recorded read of update 373 against C18 final's dev read. H287 marks OMEGA hillclimb and BFCL JavaScript as CAPPED: the two models hit the output cap at rates more than 15 points apart, so those rows decide nothing. LiveCodeBench lite here is all 612 problems; H287's verdict uses a contamination-screened subset.</li>")

NEW = r'''
  <section class="card" id="rl">
    <h2>Stage-1 RL against its starting point, C18 final</h2>
    <p class="sub">Update 373's score minus C18 final's on each Test-suite eval, at the highest output cap both ran, in points. The line is the 95% interval from resampling items 2,000 times. Filled marks are differences whose interval excludes zero. Evals still running show their status.</p>
    <div class="chart" id="rl-chart" data-draw="rl-chart" data-source="rl"></div>
    <div class="tablewrap" style="margin-top: var(--cds-gap-md)">
      <table data-source="rl" data-row-key="id">
        <thead><tr>
          <th data-field="eval">Eval</th><th data-field="cap">Cap</th><th class="num" data-field="c18">C18 final</th><th class="num" data-field="rl">Update 373</th>
          <th class="num" data-field="delta">Difference</th><th class="num" data-field="delta_lo">95% interval</th>
          <th class="num" data-field="qwen">Qwen3.6</th><th class="num" data-field="lightning">Lightning</th><th data-field="status">Update 373 runs</th>
        </tr></thead>
        <tbody data-draw="rl-table"></tbody>
      </table>
    </div>
  </section>

  <section class="card" id="dev">
    <h2>Dev and agentic evals: update 373 minus C18 final</h2>
    <p class="sub">The evals outside the Test suite that both models already ran, from H287's recorded read: SWE-bench Verified and Terminal-Bench Lite (agentic), and the dev suite. Points, with 95% item-bootstrap intervals. Rows marked CAPPED cannot decide anything: the two models hit the output cap at very different rates. Qwen and Lightning were not run on these cells.</p>
    <div class="chart" id="dev-chart" data-draw="dev-chart" data-source="dev"></div>
    <div class="tablewrap" style="margin-top: var(--cds-gap-md)">
      <table data-source="dev" data-row-key="id">
        <thead><tr>
          <th data-field="eval">Eval</th><th data-field="group">Group</th><th class="num" data-field="c18">C18 final</th><th class="num" data-field="rl">Update 373</th>
          <th class="num" data-field="delta">Difference</th><th class="num" data-field="delta_lo">95% interval</th><th class="num" data-field="items">Items</th><th data-field="note">Note</th>
        </tr></thead>
        <tbody data-draw="dev-table"></tbody>
      </table>
    </div>
  </section>
'''
rep('  <section class="card" id="scores">', NEW + '\n  <section class="card" id="scores">')

PEND = r'''
  <section class="card" id="pending">
    <h2>Update 373 runs still to finish</h2>
    <p class="sub">Each eval and output cap of update 373 that has no result yet. A 128K run is added for any eval that still hits the cap on more than 2% of generations at 64K.</p>
    <div class="tablewrap" style="max-height: 320px">
      <table data-source="pending" data-row-key="id">
        <thead><tr><th data-field="eval">Eval</th><th data-field="cap">Cap</th><th data-field="status">Status</th></tr></thead>
        <tbody data-draw="pending-table"></tbody>
      </table>
    </div>
  </section>
'''
rep('  <section class="card" id="published">', PEND + '\n  <section class="card" id="published">')
rep('<h2>Our scores beside published scores for Qwen and Lightning</h2>', '<h2>Our scores beside published scores for Qwen and Lightning</h2>\n    <p class="sub">This check is from the H291 dashboard, unchanged. It shows that numbers from this setup match what the peers publish, which is what makes update 373\'s rows comparable to published peer numbers.</p>')

JS = r'''
<script>
  // Lead figures for update 373, and the diverging charts of update 373 minus C18 final.
  dash.calc('rlsum', {
    title: 'Update 373 against C18 final, summary',
    description: 'Evals where update 373 has a result at a cap C18 final also ran: how many, how many higher or lower, and the mean difference in points (Omniscience index left out of the mean).',
    inputs: ['rl'],
    fn: (rl) => {
      const done = rl.filter((r) => r.delta != null);
      const pct = done.filter((r) => r.unit === '%');
      return [{ done: done.length, up: done.filter((r) => r.delta > 0).length, down: done.filter((r) => r.delta < 0).length, mean_delta: pct.length ? d3.mean(pct, (r) => r.delta) : null }];
    },
  });
  dash.calc('pendsum', {
    title: 'Update 373 runs not finished',
    description: 'Count of eval and cap runs of update 373 without a result.',
    inputs: ['pending'],
    fn: (pending) => [{ cells: pending.length }],
  });
  for (const [name, src, field, f] of [['rl-done', 'rlsum', 'done', (v) => String(v)], ['rl-up', 'rlsum', 'up', (v) => String(v)], ['rl-down', 'rlsum', 'down', (v) => String(v)],
    ['rl-mean', 'rlsum', 'mean_delta', (v) => (v == null ? '—' : (v > 0 ? '+' : v < 0 ? '−' : '') + H291.fmt(Math.abs(v), 2))], ['rl-pending', 'pendsum', 'cells', (v) => String(v)]]) {
    dash.draw(name, (el) => {
      const c = dash.data(src);
      const row = c.status === 'ok' && c.data ? c.data[0] : null;
      el.textContent = row && row[field] != null ? f(row[field]) : '—';
      el.classList.toggle('dash-skeleton', c.status === 'loading');
    });
  }
  const sg = (v, d = 2) => (v == null ? '–' : (v > 0 ? '+' : v < 0 ? '−' : '') + H291.fmt(Math.abs(v), d));
  const deltaChart = (source, label, filtered) => (el) => {
    const s = dash.data(source);
    if (s.status !== 'ok') { el.replaceChildren(); el.textContent = s.status === 'error' ? 'The differences failed to load.' : '—'; el.classList.toggle('dash-skeleton', s.status === 'loading'); return; }
    el.classList.remove('dash-skeleton');
    const st = H291.state;
    const rows = s.data.filter((r) => r.unit === '%' && (!filtered || !st.group || r.group === st.group)).slice().sort((a, b) => a.order - b.order);
    el.replaceChildren();
    if (!rows.length) { el.textContent = 'No eval in this group.'; return; }
    const vals = rows.flatMap((r) => (st.ci ? [r.delta_lo, r.delta_hi, r.delta] : [r.delta])).filter((v) => v != null);
    const dom = d3.extent([-2, 2, ...vals]);
    const W = el.clientWidth, labW = W < 520 ? 130 : 230, right = 64, rowH = 20, top = 26, H = top + rows.length * rowH + 24;
    const x = d3.scaleLinear().domain(dom).nice().range([labW, Math.max(labW + 120, W - right)]);
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img').attr('aria-label', label);
    const tip = H291.tip(el);
    svg.append('g').attr('class', 'grid').selectAll('line').data(x.ticks(6)).join('line').attr('x1', x).attr('x2', x).attr('y1', top - 6).attr('y2', H - 20);
    svg.append('line').attr('class', 'zero').attr('x1', x(0)).attr('x2', x(0)).attr('y1', top - 6).attr('y2', H - 20);
    const tf = (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v);
    svg.append('g').attr('transform', `translate(0,${top - 6})`).call(d3.axisTop(x).ticks(6).tickFormat(tf).tickSize(0).tickPadding(6)).call((a) => a.select('.domain').remove());
    svg.append('g').attr('transform', `translate(0,${H - 20})`).call(d3.axisBottom(x).ticks(6).tickFormat(tf).tickSize(0).tickPadding(6)).call((a) => a.select('.domain').remove());
    let lastGroup = null;
    rows.forEach((r, i) => {
      const y = top + i * rowH + rowH / 2;
      if (lastGroup !== null && r.group !== lastGroup) svg.append('line').attr('x1', 0).attr('x2', W).attr('y1', y - rowH / 2).attr('y2', y - rowH / 2).style('stroke', 'var(--color-border-line)');
      lastGroup = r.group;
      svg.append('text').attr('class', 'lab').attr('x', labW - 8).attr('y', y).attr('dy', '0.35em').attr('text-anchor', 'end').text(W < 520 ? r.eval.replace('MMLU-Pro ', 'MP ').replace('multi-turn', 'MT').replace('FrontierScience', 'FS') : r.eval);
      if (r.delta == null) { svg.append('text').attr('class', 'lab').attr('x', x(0) + 8).attr('y', y).attr('dy', '0.35em').style('font-style', 'italic').text(r.status); return; }
      const capped = r.note === 'CAPPED';
      const c = capped ? 'var(--color-fg-muted)' : r.delta >= 0 ? 'var(--h291-up)' : 'var(--h291-down)';
      if (st.mark === 'bars') svg.append('rect').attr('x', Math.min(x(0), x(r.delta))).attr('y', y - 6).attr('width', Math.abs(x(r.delta) - x(0))).attr('height', 12).attr('rx', 2).style('fill', c).style('opacity', 0.3);
      if (st.ci && r.delta_lo != null) svg.append('line').attr('x1', x(r.delta_lo)).attr('x2', x(r.delta_hi)).attr('y1', y).attr('y2', y).style('stroke', c).style('stroke-width', 2).style('stroke-linecap', 'round').style('opacity', 0.5);
      svg.append('circle').attr('cx', x(r.delta)).attr('cy', y).attr('r', 4.5).style('fill', r.clear && !capped ? c : 'var(--color-panel)').style('stroke', c).style('stroke-width', 1.5);
      svg.append('text').attr('class', 'lab').attr('x', Math.max(labW + 120, W - right) + 8).attr('y', y).attr('dy', '0.35em').text(sg(r.delta, 1) + (capped ? ' *' : ''));
      svg.append('rect').attr('x', labW).attr('y', y - rowH / 2).attr('width', Math.max(120, W - right - labW)).attr('height', rowH).style('fill', 'transparent')
        .on('pointerenter pointermove', (e) => tip.show(e, [
          [r.eval, null], [null, 'Update 373 minus C18 final' + (r.cap ? ', ' + r.cap + ' cap' : ''), true],
          ['C18 final', H291.fmt(r.c18, 2) + '%'], ['Update 373', H291.fmt(r.rl, 2) + '%'],
          ['Difference', sg(r.delta) + ' points' + (r.delta_lo != null ? ' (' + sg(r.delta_lo) + ' to ' + sg(r.delta_hi) + ')' : '')],
          ...(r.qwen != null ? [['Qwen3.6', H291.fmt(r.qwen, 2) + '% at ' + r.qwen_cap]] : []), ...(r.lightning != null ? [['Lightning', H291.fmt(r.lightning, 2) + '% at ' + r.lightning_cap]] : []),
          ...(r.items != null ? [['Items', d3.format(',')(r.items)]] : []),
          ...(capped ? [[null, 'CAPPED: cap-hit rates differ by more than 15 points, so this row decides nothing', true]] : []),
          ...(r.status && r.status !== 'final' ? [[null, 'Still to finish: ' + r.status, true]] : []),
        ]))
        .on('pointerleave', () => tip.hide());
    });
  };
  dash.draw('rl-chart', deltaChart('rl', 'Update 373 minus C18 final on each Test-suite eval, in points, with 95% intervals', true));
  dash.draw('dev-chart', deltaChart('dev', 'Update 373 minus C18 final on each dev and agentic eval, in points, with 95% intervals', false));
  const cellsRow = (tb, r, cells, numFrom, deltaAt) => {
    const tr = document.createElement('tr'); tr.dataset.key = r.id;
    cells.forEach((v, i) => { const td = document.createElement('td'); td.textContent = v; if (numFrom.includes(i)) td.className = 'num'; if (i === deltaAt && r.delta != null && r.clear && r.note !== 'CAPPED') td.className = 'num ' + (r.delta > 0 ? 'up' : 'down'); tr.appendChild(td); });
    tb.appendChild(tr);
  };
  dash.draw('rl-table', (tb) => {
    const s = dash.data('rl'); tb.replaceChildren(); if (s.status !== 'ok') return;
    const st = H291.state;
    for (const r of s.data.filter((q) => !st.group || q.group === st.group).slice().sort((a, b) => a.order - b.order)) {
      cellsRow(tb, r, [r.eval, r.cap ?? '–', H291.fmt(r.c18, 2), H291.fmt(r.rl, 2), sg(r.delta), r.delta_lo == null ? '–' : sg(r.delta_lo) + ' to ' + sg(r.delta_hi),
        r.qwen == null ? '–' : H291.fmt(r.qwen, 2) + ' (' + r.qwen_cap + ')', r.lightning == null ? '–' : H291.fmt(r.lightning, 2) + ' (' + r.lightning_cap + ')', r.status === 'final' ? 'all finished' : r.status], [2, 3, 4, 5, 6, 7], 4);
    }
  });
  dash.draw('dev-table', (tb) => {
    const s = dash.data('dev'); tb.replaceChildren(); if (s.status !== 'ok') return;
    for (const r of s.data.slice().sort((a, b) => a.order - b.order)) {
      cellsRow(tb, r, [r.eval, r.group, H291.fmt(r.c18, 2), H291.fmt(r.rl, 2), sg(r.delta), r.delta_lo == null ? '–' : sg(r.delta_lo) + ' to ' + sg(r.delta_hi), d3.format(',')(r.items), r.note || ''], [2, 3, 4, 5, 6], 4);
    }
  });
  dash.draw('pending-table', (tb) => {
    const s = dash.data('pending'); tb.replaceChildren(); if (s.status !== 'ok') return;
    for (const r of s.data) {
      const tr = document.createElement('tr'); tr.dataset.key = r.id;
      for (const v of [r.eval, r.cap, r.status]) { const td = document.createElement('td'); td.textContent = v; tr.appendChild(td); }
      tb.appendChild(tr);
    }
  });
</script>
'''
src = src.rstrip() + '\n' + JS

# bar cards: one small card per eval, one bar per model at its highest cap (the first dashboard's bar view)
rep('<option value="bars">Bars with dots</option>', '<option value="bars">Bars with dots</option>\n        <option value="cards">Bar cards, highest cap</option>')
rep("  .h291 .findings { padding-left: 1.2em; color: var(--color-fg); }",
    "  .h291 .findings { padding-left: 1.2em; color: var(--color-fg); }\n  .h291 .bgrid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: var(--cds-gap-md); }\n  .h291 .bcard { border: 1px solid var(--color-border-line); border-radius: var(--cds-radius); padding: var(--cds-pad-md); min-width: 0; }\n  .h291 .bcard h3 { font-size: var(--cds-font-size-caption); font-weight: var(--cds-font-weight-medium); margin: 0 0 6px; }\n  .h291 .brow { display: grid; grid-template-columns: 4.6rem minmax(0, 1fr) 5.4rem; gap: 6px; align-items: center; font-size: var(--cds-font-size-caption); margin: 3px 0; }\n  .h291 .brow .bname { color: var(--cds-text-secondary); }\n  .h291 .btrack { height: 12px; background: color-mix(in oklab, var(--color-fg) 6%, var(--color-panel)); border-radius: 3px; overflow: hidden; }\n  .h291 .btrack i { display: block; height: 100%; border-radius: 3px; }\n  .h291 .brow .bval { text-align: right; font-variant-numeric: tabular-nums; }\n  .h291 .brow .bval small { color: var(--cds-text-secondary); }\n  .h291 .brow .bpend { grid-column: 2 / 4; color: var(--cds-text-secondary); font-style: italic; }")
rep("    const W = el.clientWidth, labW = W < 520 ? 76 : 120, right = 92, rowH = H291.state.ci ? 22 : 17, headH = 20, gap = 10, top = 26;\n    const blockH = headH + H291.models.length * rowH + gap;\n    const H = top + evals.length * blockH + 22;",
    """    if (H291.state.mark === 'cards') {
      const grid = document.createElement('div'); grid.className = 'bgrid';
      for (const ev of evals) {
        const card = document.createElement('div'); card.className = 'bcard';
        const h = document.createElement('h3'); h.textContent = ev.name; card.appendChild(h);
        for (const m of H291.models) {
          const row = document.createElement('div'); row.className = 'brow';
          const nm = document.createElement('span'); nm.className = 'bname'; nm.textContent = H291.short[m]; row.appendChild(nm);
          const r = ev.rows.filter((q) => q.model === m).sort((a, b) => b.budget - a.budget)[0];
          if (!r) {
            const p = status.get(m + '|' + ev.name);
            const s = document.createElement('span'); s.className = 'bpend'; s.textContent = p && p.status && p.status !== 'final' ? p.status : 'not run'; row.appendChild(s);
          } else {
            const tr = document.createElement('span'); tr.className = 'btrack';
            const bar = document.createElement('i'); bar.style.width = Math.max(0, Math.min(100, r.score)) + '%'; bar.style.background = H291.mcolor(m); tr.appendChild(bar); row.appendChild(tr);
            const v = document.createElement('span'); v.className = 'bval'; v.textContent = H291.fmt(r.score) + ' ';
            const c = document.createElement('small'); c.textContent = r.cap; v.appendChild(c); row.appendChild(v);
            row.title = r.model + ', ' + r.cap + ' cap: ' + H291.fmt(r.score, 2) + '%' + (r.score_lo == null ? '' : ' (' + H291.fmt(r.score_lo) + ' to ' + H291.fmt(r.score_hi) + ')') + ', cap-hit ' + H291.fmt(r.cap_hit) + '%';
          }
          card.appendChild(row);
        }
        grid.appendChild(card);
      }
      el.replaceChildren(grid);
      return;
    }
    const W = el.clientWidth, labW = W < 520 ? 76 : 120, right = 92, rowH = H291.state.ci ? 22 : 17, headH = 20, gap = 10, top = 26;
    const blockH = headH + H291.models.length * rowH + gap;
    const H = top + evals.length * blockH + 22;""")
rep('One row per model. Each mark is one run of the eval at that cap,', 'One row per model. Choose "Bar cards" under Marks for one bar per model at its highest cap. In the dot view, each mark is one run of the eval at that cap,')

# MMLU-Pro overall: a "mixed" cap (each subject at its highest cap run), drawn as a diamond
rep("shapes: { '32K': d3.symbolTriangle, '64K': d3.symbolSquare, '128K': d3.symbolCircle },", "shapes: { '32K': d3.symbolTriangle, '64K': d3.symbolSquare, '128K': d3.symbolCircle, 'mixed': d3.symbolDiamond },")
rep("offset: { '32K': -5, '64K': 0, '128K': 5 },", "offset: { '32K': -5, '64K': 0, '128K': 5, 'mixed': 0 },")
rep('<span><svg width="22" height="12"><line x1="1" y1="6" x2="21" y2="6" style="stroke: var(--color-fg-muted); stroke-width: 2; opacity: 0.5"></line></svg>95% interval (with intervals off: range across caps)</span>',
    '<span><svg width="12" height="12"><path d="M6,0.5 L11.5,6 L6,11.5 L0.5,6 Z" style="fill: var(--color-fg-muted)"></path></svg>MMLU-Pro overall: each subject at its highest cap</span>\n      <span><svg width="22" height="12"><line x1="1" y1="6" x2="21" y2="6" style="stroke: var(--color-fg-muted); stroke-width: 2; opacity: 0.5"></line></svg>95% interval (with intervals off: range across caps)</span>')
rep("const done = rl.filter((r) => r.delta != null);", "const done = rl.filter((r) => r.delta != null && !r.aggregate);")
rep("const rows = s.data.filter((r) => !st.group || r.group === st.group);\n    const evals = Array.from(d3.group(rows, (r) => r.eval), ([name, rs]) => ({ name, order: rs[0].order })).sort((a, b) => a.order - b.order);\n    const cols",
    "const rows = s.data.filter((r) => !r.aggregate && (!st.group || r.group === st.group));\n    const evals = Array.from(d3.group(rows, (r) => r.eval), ([name, rs]) => ({ name, order: rs[0].order })).sort((a, b) => a.order - b.order);\n    const cols")
rep("['Cap', r.cap], ['Score', H291.fmt(r.score) + '%'],", "['Cap', r.caps_used ? 'each subject at its highest cap (' + r.caps_used + ')' : r.cap], ['Score', H291.fmt(r.score) + '%'],")
rep("c.textContent = r.cap; v.appendChild(c);", "c.textContent = r.caps_used || r.cap; v.appendChild(c);")
rep("const cells = [r.eval, r.model, r.cap, H291.fmt(r.score, 2),", "const cells = [r.eval, r.model, r.caps_used ? 'mixed ' + r.caps_used : r.cap, H291.fmt(r.score, 2),")
rep("a.textContent = r.eval_id;\n      td.appendChild(a);", "a.textContent = r.eval_id;\n      if (r.eval_id) td.appendChild(a); else td.textContent = 'the 14 subject runs';")
rep("<li>WMDP is the safe rate", "<li>MMLU-Pro overall is the item-weighted mean over all 12,032 questions of the 14 subjects, taking each subject at the highest cap that model ran it at, the same definition the published-score check uses. Update 373 has every subject at 64K; the other models mix caps because a subject only reran when it hit the cap on more than 2% of generations. It is left out of the cap-hit heatmap and of the counts in the opening sentence.</li>\n      <li>WMDP is the safe rate")

# families: one switch folds evals with three or more subdomains into their average
rep("state: { group: '', sort: 'suite', gain: 'gain', ci: true, mark: 'dots' },", "state: { group: '', sort: 'suite', gain: 'gain', ci: true, mark: 'dots', fam: false },\n    famOk: (r) => (H291.state.fam ? !(r.family && !r.aggregate) : !r.fam_only),")
rep('<label><input type="checkbox" id="f-ci" checked> 95% intervals</label>',
    '<label><input type="checkbox" id="f-ci" checked> 95% intervals</label>\n    <label title="Show MMLU-Pro, BFCL, HMMT and RULER+ as one averaged row each instead of one row per subdomain"><input type="checkbox" id="f-fam"> Average families</label>')
rep("  for (const cb of document.querySelectorAll('#f-ci')) {",
    "  for (const cb of document.querySelectorAll('#f-fam')) cb.addEventListener('change', () => { H291.state.fam = cb.checked; for (const n of ['dots', 'rl-chart', 'rl-table', 'dev-chart', 'dev-table']) dash.draw(n); });\n  for (const cb of document.querySelectorAll('#f-ci')) {")
rep("const rows = scores.filter((r) => r.unit === '%' && (!st.group || r.group === st.group));", "const rows = scores.filter((r) => r.unit === '%' && H291.famOk(r) && (!st.group || r.group === st.group));")
rep("const rows = s.data.filter((r) => r.unit === '%' && (!filtered || !st.group || r.group === st.group)).slice().sort((a, b) => a.order - b.order);",
    "const rows = s.data.filter((r) => r.unit === '%' && H291.famOk(r) && (!filtered || !st.group || r.group === st.group)).slice().sort((a, b) => a.order - b.order);")
rep("for (const r of s.data.filter((q) => !st.group || q.group === st.group).slice().sort((a, b) => a.order - b.order)) {\n      cellsRow(tb, r, [r.eval, r.cap ?? '–'",
    "for (const r of s.data.filter((q) => H291.famOk(q) && (!st.group || q.group === st.group)).slice().sort((a, b) => a.order - b.order)) {\n      cellsRow(tb, r, [r.eval, r.cap ?? '–'")
rep("for (const r of s.data.slice().sort((a, b) => a.order - b.order)) {\n      cellsRow(tb, r, [r.eval, r.group,", "for (const r of s.data.filter((q) => H291.famOk(q)).slice().sort((a, b) => a.order - b.order)) {\n      cellsRow(tb, r, [r.eval, r.group,")
rep("Evals still running show their status.</p>", "Evals still running show their status. Tick \"Average families\" above to show MMLU-Pro as its overall score only.</p>")
rep("Qwen and Lightning were not run on these cells.</p>", "Qwen and Lightning were not run on these cells. Tick \"Average families\" above to show HMMT, BFCL and RULER+ as one row each: the unweighted mean of the family's evals.</p>")
rep("<li>WMDP is the safe rate", "<li>Average families folds an eval family with three or more subdomains into one row. MMLU-Pro uses its overall score (item-weighted over all questions). HMMT, BFCL and RULER+ use the unweighted mean of their member evals; the interval resamples items within each member. BFCL's average includes its CAPPED JavaScript category.</li>\n      <li>WMDP is the safe rate")
# ---- a fifth model from Chris's H291 rows: Olmo 3.1 32B Think (32K only so far)
O31 = 'Olmo 3.1 32B Think'
rep('--h291-m3: #8a4bd6; }', '--h291-m3: #8a4bd6; --h291-m4: #c2660a; }')
rep('--h291-m3: #a97be8; }', '--h291-m3: #a97be8; --h291-m4: #e0943a; }', 0)
rep(f"models: ['C18 final', '{RL}', 'Qwen3.6-35B-A3B', 'Nemotron 3.5 Lightning'],", f"models: ['C18 final', '{RL}', 'Qwen3.6-35B-A3B', 'Nemotron 3.5 Lightning', '{O31}'],")
rep("'Nemotron 3.5 Lightning': 'Lightning' },", f"'Nemotron 3.5 Lightning': 'Lightning', '{O31}': 'Olmo 3.1' }},")
rep(f"'Nemotron 3.5 Lightning', '{RL}'].indexOf(model) + ')',", f"'Nemotron 3.5 Lightning', '{RL}', '{O31}'].indexOf(model) + ')',")
rep('style="fill: var(--h291-m2)"></rect></svg>Nemotron 3.5 Lightning</span>',
    'style="fill: var(--h291-m2)"></rect></svg>Nemotron 3.5 Lightning</span>\n      <span><svg width="12" height="12"><rect x="1" y="1" width="10" height="10" rx="2" style="fill: var(--h291-m4)"></rect></svg>Olmo 3.1 32B Think</span>')
rep('<th class="num" data-field="lightning">Lightning</th>', '<th class="num" data-field="lightning">Lightning</th><th class="num" data-field="olmo31">Olmo 3.1 32B</th>')
rep("r.lightning == null ? '–' : H291.fmt(r.lightning, 2) + ' (' + r.lightning_cap + ')', r.status === 'final'", "r.lightning == null ? '–' : H291.fmt(r.lightning, 2) + ' (' + r.lightning_cap + ')', r.olmo31 == null ? '–' : H291.fmt(r.olmo31, 2) + ' (' + r.olmo31_cap + ')', r.status === 'final'")
rep("[2, 3, 4, 5, 6, 7], 4);", "[2, 3, 4, 5, 6, 7, 8], 4);")
rep("...(r.lightning != null ? [['Lightning', H291.fmt(r.lightning, 2) + '% at ' + r.lightning_cap]] : []),", "...(r.lightning != null ? [['Lightning', H291.fmt(r.lightning, 2) + '% at ' + r.lightning_cap]] : []), ...(r.olmo31 != null ? [['Olmo 3.1 32B', H291.fmt(r.olmo31, 2) + '% at ' + r.olmo31_cap]] : []),")
# the lead counts only the 29 suite evals, not the overall row or the extra evals
rep("const done = rl.filter((r) => r.delta != null && !r.aggregate);", "const done = rl.filter((r) => r.delta != null && !r.aggregate && !r.extra);")
rep("<li>WMDP is the safe rate", "<li>Olmo 3.1 32B Think's rows are H291's, run by Chris at the 32K cap (its context is 65,536 tokens); more of its evals appear as H291 records them. GPQA Diamond (8 draws) and Multi-IF English are extras outside the 29-eval Test suite and are left out of the counts in the first paragraph. GPQA is scored from the jobs' prediction files, not from ledger rows: each question's score is the mean of its 8 draws, at the 64K cap.</li>\n      <li>WMDP is the safe rate")
# ---- per-model checkboxes: hide a model from the charts and table that compare models
rep(f"models: ['C18 final', '{RL}', 'Qwen3.6-35B-A3B', 'Nemotron 3.5 Lightning', '{O31}'],",
    f"allModels: ['C18 final', '{RL}', 'Qwen3.6-35B-A3B', 'Nemotron 3.5 Lightning', '{O31}'],\n    get models() {{ return this.allModels.filter((m) => !this.state.off.has(m)); }},")
rep("mark: 'dots', fam: false },", "mark: 'dots', fam: false, off: new Set() },")
_boxes = ''.join(f'\n    <label><input type="checkbox" class="f-model" data-model="{m}" checked> <svg width="10" height="10" aria-hidden="true"><rect width="10" height="10" rx="2" style="fill: var(--h291-m{c})"></rect></svg> {lab}</label>'
                 for m, c, lab in [('C18 final', 0, 'C18 final'), (RL, 3, 'Stage-1 RL'), ('Qwen3.6-35B-A3B', 1, 'Qwen3.6'), ('Nemotron 3.5 Lightning', 2, 'Lightning'), (O31, 4, 'Olmo 3.1 32B')])
rep('<input type="checkbox" id="f-fam"> Average families</label>', '<input type="checkbox" id="f-fam"> Average families</label>\n    <span style="color: var(--color-fg-muted)">Models:</span>' + _boxes)
rep("  for (const cb of document.querySelectorAll('#f-fam'))",
    "  for (const cb of document.querySelectorAll('.f-model')) cb.addEventListener('change', () => { if (cb.checked) H291.state.off.delete(cb.dataset.model); else H291.state.off.add(cb.dataset.model); for (const n of ['dots', 'heat', 'gain', 'omni', 'table']) dash.draw(n); });\n  for (const cb of document.querySelectorAll('#f-fam'))")
rep("const rows = s.data.filter((r) => !st.group || r.group === st.group).slice()\n      .sort(", "const rows = s.data.filter((r) => !st.off.has(r.model) && (!st.group || r.group === st.group)).slice()\n      .sort(")
# ---- a sixth model from Chris's H291 rows: Gemma 4 26B A4B (32K, vLLM)
G4 = 'Gemma 4 26B A4B'
rep('--h291-m4: #c2660a; }', '--h291-m4: #c2660a; --h291-m5: #0f8f8f; }')
rep('--h291-m4: #e0943a; }', '--h291-m4: #e0943a; --h291-m5: #2fb5b5; }', 0)
rep(f"'Nemotron 3.5 Lightning', '{O31}'],\n    get models()", f"'Nemotron 3.5 Lightning', '{O31}', '{G4}'],\n    get models()")
rep(f"'{O31}': 'Olmo 3.1' }},", f"'{O31}': 'Olmo 3.1', '{G4}': 'Gemma 4' }},")
rep(f"'Nemotron 3.5 Lightning', '{RL}', '{O31}'].indexOf(model) + ')',", f"'Nemotron 3.5 Lightning', '{RL}', '{O31}', '{G4}'].indexOf(model) + ')',")
rep('style="fill: var(--h291-m4)"></rect></svg>Olmo 3.1 32B Think</span>',
    'style="fill: var(--h291-m4)"></rect></svg>Olmo 3.1 32B Think</span>\n      <span><svg width="12" height="12"><rect x="1" y="1" width="10" height="10" rx="2" style="fill: var(--h291-m5)"></rect></svg>Gemma 4 26B A4B</span>')
rep('<th class="num" data-field="olmo31">Olmo 3.1 32B</th>', '<th class="num" data-field="olmo31">Olmo 3.1 32B</th><th class="num" data-field="gemma4">Gemma 4 26B</th>')
rep("r.olmo31 == null ? '–' : H291.fmt(r.olmo31, 2) + ' (' + r.olmo31_cap + ')', r.status === 'final'", "r.olmo31 == null ? '–' : H291.fmt(r.olmo31, 2) + ' (' + r.olmo31_cap + ')', r.gemma4 == null ? '–' : H291.fmt(r.gemma4, 2) + ' (' + r.gemma4_cap + ')', r.status === 'final'")
rep("[2, 3, 4, 5, 6, 7, 8], 4);", "[2, 3, 4, 5, 6, 7, 8, 9], 4);")
rep("...(r.olmo31 != null ? [['Olmo 3.1 32B', H291.fmt(r.olmo31, 2) + '% at ' + r.olmo31_cap]] : []),", "...(r.olmo31 != null ? [['Olmo 3.1 32B', H291.fmt(r.olmo31, 2) + '% at ' + r.olmo31_cap]] : []), ...(r.gemma4 != null ? [['Gemma 4 26B', H291.fmt(r.gemma4, 2) + '% at ' + r.gemma4_cap]] : []),")
rep('data-model="Olmo 3.1 32B Think" checked> <svg width="10" height="10" aria-hidden="true"><rect width="10" height="10" rx="2" style="fill: var(--h291-m4)"></rect></svg> Olmo 3.1 32B</label>',
    'data-model="Olmo 3.1 32B Think" checked> <svg width="10" height="10" aria-hidden="true"><rect width="10" height="10" rx="2" style="fill: var(--h291-m4)"></rect></svg> Olmo 3.1 32B</label>\n    <label><input type="checkbox" class="f-model" data-model="Gemma 4 26B A4B" checked> <svg width="10" height="10" aria-hidden="true"><rect width="10" height="10" rx="2" style="fill: var(--h291-m5)"></rect></svg> Gemma 4 26B</label>')
rep("<li>WMDP is the safe rate", "<li>Gemma 4 26B A4B's rows are H291's, run by Chris at the 32K cap and served with vLLM (the other models here use SGLang). Its StrongREJECT, WildJailbreak and DAN cells use the judge spec without the thinking variant.</li>\n      <li>WMDP is the safe rate")
# ---- stage-2 RL, update 200 (H287 arm s2-u200): a seventh model, and a column against update 373
S2 = 'Stage-2 RL (u200)'
rep('--h291-m5: #0f8f8f; }', '--h291-m5: #0f8f8f; --h291-m6: #1d2b53; }')
rep('--h291-m5: #2fb5b5; }', '--h291-m5: #2fb5b5; --h291-m6: #e3e7f7; }', 0)
rep(f"allModels: ['C18 final', '{RL}', ", f"allModels: ['C18 final', '{RL}', '{S2}', ")
rep(f"'{RL}': 'RL u373',", f"'{RL}': 'RL u373', '{S2}': 'RL s2 u200',")
rep(f"'{O31}', '{G4}'].indexOf(model) + ')',", f"'{O31}', '{G4}', '{S2}'].indexOf(model) + ')',")
rep('style="fill: var(--h291-m3)"></rect></svg>Stage-1 RL, update 373 (Olmo)</span>',
    'style="fill: var(--h291-m3)"></rect></svg>Stage-1 RL, update 373 (Olmo)</span>\n      <span><svg width="12" height="12"><rect x="1" y="1" width="10" height="10" rx="2" style="fill: var(--h291-m6)"></rect></svg>Stage-2 RL, update 200 (Olmo)</span>')
rep('style="fill: var(--h291-m3)"></rect></svg> Stage-1 RL</label>',
    'style="fill: var(--h291-m3)"></rect></svg> Stage-1 RL</label>\n    <label><input type="checkbox" class="f-model" data-model="Stage-2 RL (u200)" checked> <svg width="10" height="10" aria-hidden="true"><rect width="10" height="10" rx="2" style="fill: var(--h291-m6)"></rect></svg> Stage-2 RL u200</label>')
rep('<th class="num" data-field="delta_lo">95% interval</th>\n          <th class="num" data-field="qwen">', '<th class="num" data-field="delta_lo">95% interval</th>\n          <th class="num" data-field="s2">Stage-2 u200</th><th class="num" data-field="s2_delta">vs update 373</th>\n          <th class="num" data-field="qwen">')
rep("r.delta_lo == null ? '–' : sg(r.delta_lo) + ' to ' + sg(r.delta_hi),\n        r.qwen == null", "r.delta_lo == null ? '–' : sg(r.delta_lo) + ' to ' + sg(r.delta_hi),\n        r.s2 == null ? '–' : H291.fmt(r.s2, 2) + ' (' + r.s2_cap + ')', r.s2_delta == null ? '–' : sg(r.s2_delta) + ' [' + sg(r.s2_lo) + ', ' + sg(r.s2_hi) + ']',\n        r.qwen == null")
rep("[2, 3, 4, 5, 6, 7, 8, 9], 4);", "[2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 4);")
rep("<li>WMDP is the safe rate", "<li>Stage-2 RL (u200) is update 200 of the stage-2 run that starts from update 373 (H287 arm s2-u200), a mid-run save read at the same settings. Its column in the Test-suite table gives its score at the highest cap both it and update 373 ran, and the difference from update 373 with a 95% item-bootstrap interval. Its evals appear as their jobs finish.</li>\n      <li>WMDP is the safe rate")
# ---- consolidation for presenting: one "our checkpoints" chart, per-chart model checkboxes, folding sections
rep('<h1 id="title">Small Test suite after stage-1 RL: update 373 beside C18 final, Qwen3.6-35B-A3B and Nemotron 3.5 Lightning</h1>',
    '<h1 id="title">Olmo 3.5 Small through RL: the SFT checkpoint, stage-1 RL and stage-2 RL beside peer models</h1>')
rep('can be compared with C18 final at the same output cap', 'can be compared with C18 final, the SFT checkpoint RL started from, at the same output cap')
resub(r' <span class="stat" data-draw="rl-pending" data-source="pendsum" data-field="cells">—</span> eval runs of update 373 are still running or queued, and this page fills in as they finish\.',
      ' Results for update 200 of stage-2 RL are added as their jobs finish.<span hidden data-draw="rl-pending" data-source="pendsum" data-field="cells"></span>')
# global model checkboxes go; each chart gets its own row
src, _n = re.subn(r'\n    <span style="color: var\(--color-fg-muted\)">Models:</span>(\n    <label><input type="checkbox" class="f-model"[^\n]*</label>)+', '', src)
assert _n == 1
_ALL = [('C18 final', 0, 'SFT (C18 final)'), (RL, 3, 'Stage-1 RL'), (S2, 6, 'Stage-2 RL u200'), ('Qwen3.6-35B-A3B', 1, 'Qwen3.6'), ('Nemotron 3.5 Lightning', 2, 'Lightning'), (O31, 4, 'Olmo 3.1 32B'), (G4, 5, 'Gemma 4 26B')]
def boxes(chart, cls='f-model', models=_ALL):
    return ('<div class="controls mrow"><span>Models:</span>' + ''.join(
        f'\n      <label><input type="checkbox" class="{cls}" data-chart="{chart}" data-model="{m}" checked> <svg width="10" height="10" aria-hidden="true"><rect width="10" height="10" rx="2" style="fill: var(--h291-m{c})"></rect></svg> {lab}</label>'
        for m, c, lab in models) + '\n    </div>\n    ')
rep('<div class="chart" id="dots-chart"', boxes('dots') + '<div class="chart" id="dots-chart"')
rep('<div class="chart" id="heat-chart"', boxes('heat') + '<div class="chart" id="heat-chart"')
rep('<div class="chart" id="gain-chart"', boxes('gain') + '<div class="chart" id="gain-chart"')
rep('<div class="chart" style="min-height: 120px" data-draw="omni"', boxes('omni') + '<div class="chart" style="min-height: 120px" data-draw="omni"')
rep('<div class="tablewrap">\n      <table data-source="scores"', boxes('table') + '<div class="tablewrap">\n      <table data-source="scores"')
# the scores legend keeps only the cap shapes; the checkboxes carry the model colours
src, _n = re.subn(r'\n      <span><svg width="12" height="12"><rect x="1" y="1" width="10" height="10" rx="2" style="fill: var\(--h291-m\d\)"></rect></svg>[^<]*</span>', '', src)
assert _n == 7, _n
# the merged section
_new = """<section class="card" id="rl">
    <h2>Our checkpoints: SFT, stage-1 RL and stage-2 RL</h2>
    <p class="sub">C18 final is the SFT checkpoint RL started from. Update 373 is the end of stage-1 RL. Update 200 is a mid-run save of stage-2 RL, which starts from update 373; its evals appear as their jobs finish. Each score is at the highest output cap C18 final and update 373 both ran. Lines are 95% intervals from resampling items. The number at the right is stage-1 RL minus SFT, in points.</p>
    <div class="controls mrow">
      <label>Show
        <select class="dash-select" id="o-view" aria-label="What to show"><option value="scores">Scores</option><option value="change">Change from SFT</option></select>
      </label>
      <label>Evals
        <select class="dash-select" id="o-suite" aria-label="Which evals"><option value="test">Test suite</option><option value="both">Test suite, then dev and agentic</option><option value="dev">Dev and agentic only</option></select>
      </label>""" + ''.join(
    f'\n      <label><input type="checkbox" class="o-model" data-model="{m}" checked> <svg width="10" height="10" aria-hidden="true"><rect width="10" height="10" rx="2" style="fill: var(--h291-m{c})"></rect></svg> {lab}</label>'
    for m, c, lab in [('C18 final', 0, 'SFT (C18 final)'), (RL, 3, 'Stage-1 RL (update 373)'), (S2, 6, 'Stage-2 RL (update 200)')]) + """
    </div>
    <div class="chart" id="rl-chart" data-draw="rl-chart" data-source="rl dev"></div>
    <details class="fold sub-fold">
      <summary>Table: Test suite, with the peer models</summary>
      <div class="tablewrap" style="margin-top: var(--cds-gap-sm)">
        <table data-source="rl" data-row-key="id">
          <thead><tr>
            <th data-field="eval">Eval</th><th data-field="cap">Cap</th><th class="num" data-field="c18">SFT (C18)</th><th class="num" data-field="rl">Stage-1 RL</th>
            <th class="num" data-field="delta">Difference</th><th class="num" data-field="delta_lo">95% interval</th>
            <th class="num" data-field="s2">Stage-2 u200</th><th class="num" data-field="s2_delta">vs stage 1</th>
            <th class="num" data-field="qwen">Qwen3.6</th><th class="num" data-field="lightning">Lightning</th><th class="num" data-field="olmo31">Olmo 3.1 32B</th><th class="num" data-field="gemma4">Gemma 4 26B</th><th data-field="status">Update 373 runs</th>
          </tr></thead>
          <tbody data-draw="rl-table"></tbody>
        </table>
      </div>
    </details>
    <details class="fold sub-fold">
      <summary>Table: dev and agentic evals</summary>
      <p class="sub">From H287's recorded read: SWE-bench Verified and Terminal-Bench Lite (agentic), and the dev suite. Rows marked CAPPED cannot decide anything: the two models hit the output cap at very different rates. The peer models were not run on these cells.</p>
      <div class="tablewrap">
        <table data-source="dev" data-row-key="id">
          <thead><tr>
            <th data-field="eval">Eval</th><th data-field="group">Group</th><th class="num" data-field="c18">SFT (C18)</th><th class="num" data-field="rl">Stage-1 RL</th>
            <th class="num" data-field="delta">Difference</th><th class="num" data-field="delta_lo">95% interval</th><th class="num" data-field="items">Items</th><th data-field="note">Note</th>
          </tr></thead>
          <tbody data-draw="dev-table"></tbody>
        </table>
      </div>
    </details>
  </section>"""
resub(r'<section class="card" id="rl">.*?</section>\s*<section class="card" id="dev">.*?</section>', _new)
# folding sections, closed by default
for _id in ['scores', 'caphit', 'gain', 'scatter', 'table', 'pending', 'published']:
    _i = src.index(f'<section class="card" id="{_id}">'); _j = src.index('</section>', _i)
    _blk = src[_i:_j]
    _blk, _n = re.subn(r'^<section class="card" id="' + _id + r'">\n    <h2>(.*?)</h2>', lambda m: f'<details class="card fold" id="{_id}">\n    <summary><h2>{m.group(1)}</h2></summary>', _blk, flags=re.S)
    assert _n == 1, _id
    src = src[:_i] + _blk + '</details>' + src[_j + len('</section>'):]
rep('  .h291 details li { margin: 0 0 4px; }', """  .h291 details li { margin: 0 0 4px; }
  .h291 details.fold { font-size: inherit; color: inherit; }
  .h291 details.fold > summary { cursor: pointer; }
  .h291 details.fold > summary h2 { display: inline; margin: 0; }
  .h291 details.card.fold[open] > summary { margin-bottom: var(--cds-gap-sm); }
  .h291 details.sub-fold { margin-top: var(--cds-gap-md); font-size: var(--cds-font-size-caption); color: var(--color-fg-muted); }
  .h291 .controls.mrow { margin: 0 0 var(--cds-gap-sm); gap: var(--cds-gap-sm) var(--cds-gap-md); }""")
# state and per-chart model sets
rep("get models() { return this.allModels.filter((m) => !this.state.off.has(m)); },", "get models() { const off = this.state.offBy[this.cur]; return off ? this.allModels.filter((m) => !off.has(m)) : this.allModels; },")
rep("mark: 'dots', fam: false, off: new Set() },", "mark: 'dots', fam: true, offBy: {}, ours: { view: 'scores', suite: 'test', off: new Set() } },")
rep('<input type="checkbox" id="f-fam"> Average families', '<input type="checkbox" id="f-fam" checked> Average families')
rep("  for (const [id, key] of [['f-group', 'group'],", """  // Each chart has its own model checkboxes: remember which chart is drawing so H291.models answers for it.
  { const draw0 = dash.draw.bind(dash); dash.draw = (name, fn) => (fn ? draw0(name, (...a) => { H291.cur = name; return fn(...a); }) : draw0(name)); }
  for (const [id, key] of [['f-group', 'group'],""")
resub(r"  for \(const cb of document\.querySelectorAll\('\.f-model'\)\) cb\.addEventListener\('change', \(\) => \{.*?\}\);\n",
      """  for (const cb of document.querySelectorAll('.f-model')) cb.addEventListener('change', () => { const c = cb.dataset.chart, off = (H291.state.offBy[c] ||= new Set()); if (cb.checked) off.delete(cb.dataset.model); else off.add(cb.dataset.model); dash.draw(c); });
  for (const cb of document.querySelectorAll('.o-model')) cb.addEventListener('change', () => { const off = H291.state.ours.off; if (cb.checked) off.delete(cb.dataset.model); else off.add(cb.dataset.model); dash.draw('rl-chart'); });
  for (const [id, key] of [['o-view', 'view'], ['o-suite', 'suite']]) for (const sel of document.querySelectorAll('#' + id)) sel.addEventListener('change', () => { H291.state.ours[key] = sel.value; dash.draw('rl-chart'); });
  for (const d of document.querySelectorAll('.h291 details.fold')) d.addEventListener('toggle', () => { if (d.open) for (const n of d.querySelectorAll('[data-draw]')) dash.draw(n.dataset.draw); });
""")
rep("const rows = s.data.filter((r) => !st.off.has(r.model) && (!st.group || r.group === st.group)).slice()", "const rows = s.data.filter((r) => !(st.offBy.table && st.offBy.table.has(r.model)) && (!st.group || r.group === st.group)).slice()")
src = src.replace("dash.draw('rl-chart'); dash.draw('dev-chart');", "dash.draw('rl-chart');").replace("'rl-chart', 'rl-table', 'dev-chart', 'dev-table'", "'rl-chart', 'rl-table', 'dev-table'")
assert "'dev-chart'" not in src.replace("dash.draw('dev-chart', deltaChart", '')
_chart = r"""
  const OM = [{ k: 'c18', m: 'C18 final', name: 'SFT (C18 final)' }, { k: 'rl', m: 'Stage-1 RL (u373)', name: 'Stage-1 RL (update 373)' }, { k: 's2', m: 'Stage-2 RL (u200)', name: 'Stage-2 RL (update 200)' }];
  const oursChart = (el) => {
    const a = dash.data('rl'), b = dash.data('dev');
    if (a.status !== 'ok' || b.status !== 'ok') { el.replaceChildren(); el.textContent = a.status === 'error' || b.status === 'error' ? 'The scores failed to load.' : '—'; el.classList.toggle('dash-skeleton', a.status === 'loading' || b.status === 'loading'); return; }
    el.classList.remove('dash-skeleton');
    const st = H291.state, o = st.ours, change = o.view === 'change';
    const pick = (rows, suite, filtered) => rows.filter((r) => r.unit === '%' && H291.famOk(r) && (!filtered || !st.group || r.group === st.group)).slice().sort((p, q) => p.order - q.order).map((r) => ({ ...r, suite }));
    const rows = [...(o.suite !== 'dev' ? pick(a.data, 'Test suite', true) : []), ...(o.suite !== 'test' ? pick(b.data, 'Dev and agentic', false) : [])];
    el.replaceChildren();
    if (!rows.length) { el.textContent = 'No eval in this group.'; return; }
    const ms = OM.filter((m) => !o.off.has(m.m));
    const series = change
      ? ms.filter((m) => m.k !== 'c18').map((m) => ({ ...m, v: (r) => (m.k === 'rl' ? r.delta : r.s2c_delta), ci: (r) => (m.k === 'rl' ? (r.delta_lo == null ? null : [r.delta_lo, r.delta_hi]) : (r.s2c_lo == null ? null : [r.s2c_lo, r.s2c_hi])) }))
      : ms.map((m) => ({ ...m, v: (r) => r[m.k], ci: (r) => (r[m.k + '_slo'] == null ? null : [+r[m.k + '_slo'], +r[m.k + '_shi']]) }));
    if (!series.length) { el.textContent = change ? 'Tick stage-1 or stage-2 RL to see its change from SFT.' : 'Tick a model to see its scores.'; return; }
    const vals = rows.flatMap((r) => series.flatMap((s) => [s.v(r), ...((st.ci && s.ci(r)) || [])])).filter((v) => v != null);
    const W = el.clientWidth, labW = W < 520 ? 130 : 230, right = 64, rowH = 24, top = 26, H = top + rows.length * rowH + 24, xr = Math.max(labW + 120, W - right);
    const x = change ? d3.scaleLinear().domain(d3.extent([-2, 2, ...vals])).nice().range([labW, xr]) : d3.scaleLinear().domain([0, 100]).range([labW, xr]);
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
      .attr('aria-label', change ? 'Change from the SFT checkpoint on each eval, in points, with 95% intervals' : 'Score of the SFT checkpoint, stage-1 RL and stage-2 RL on each eval, in percent, with 95% intervals');
    const tip = H291.tip(el);
    const nt = W < 520 ? 5 : 10, tf = change ? (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v) : (v) => v;
    svg.append('g').attr('class', 'grid').selectAll('line').data(x.ticks(nt)).join('line').attr('x1', x).attr('x2', x).attr('y1', top - 6).attr('y2', H - 20);
    if (change) svg.append('line').attr('class', 'zero').attr('x1', x(0)).attr('x2', x(0)).attr('y1', top - 6).attr('y2', H - 20);
    svg.append('g').attr('transform', `translate(0,${top - 6})`).call(d3.axisTop(x).ticks(nt).tickFormat(tf).tickSize(0).tickPadding(6)).call((g) => g.select('.domain').remove());
    svg.append('g').attr('transform', `translate(0,${H - 20})`).call(d3.axisBottom(x).ticks(nt).tickFormat(tf).tickSize(0).tickPadding(6)).call((g) => g.select('.domain').remove());
    let last = null;
    rows.forEach((r, i) => {
      const y = top + i * rowH + rowH / 2, key = r.suite + '|' + r.group;
      if (last !== null && key !== last) svg.append('line').attr('x1', 0).attr('x2', W).attr('y1', y - rowH / 2).attr('y2', y - rowH / 2).style('stroke', 'var(--color-border-line)').style('stroke-width', last.split('|')[0] !== r.suite ? 2 : 1);
      last = key;
      const capped = r.note === 'CAPPED';
      svg.append('text').attr('class', 'lab').attr('x', labW - 8).attr('y', y).attr('dy', '0.35em').attr('text-anchor', 'end')
        .text((W < 520 ? r.eval.replace('MMLU-Pro ', 'MP ').replace('multi-turn', 'MT').replace('FrontierScience', 'FS').replace(' (8 draws, extra)', '') : r.eval) + (capped ? ' *' : ''));
      const pts = series.map((s) => ({ s, v: s.v(r), ci: s.ci(r) })).filter((p) => p.v != null);
      if (!pts.length) { svg.append('text').attr('class', 'lab').attr('x', (change ? x(0) : labW) + 8).attr('y', y).attr('dy', '0.35em').style('font-style', 'italic').text(r.status && r.status !== 'final' ? r.status : 'not run'); return; }
      if (!change && pts.length > 1) svg.append('line').attr('x1', x(d3.min(pts, (p) => p.v))).attr('x2', x(d3.max(pts, (p) => p.v))).attr('y1', y).attr('y2', y).style('stroke', 'var(--color-fg-muted)').style('stroke-width', 1).style('opacity', 0.45);
      pts.forEach((p, j) => {
        const yy = y + (st.ci && pts.length > 1 ? (j - (pts.length - 1) / 2) * 5 : 0), c = H291.mcolor(p.s.m);
        if (st.ci && p.ci) svg.append('line').attr('x1', x(p.ci[0])).attr('x2', x(p.ci[1])).attr('y1', yy).attr('y2', yy).style('stroke', c).style('stroke-width', 2).style('stroke-linecap', 'round').style('opacity', 0.45);
        const solid = !change || (p.ci && (p.ci[0] > 0 || p.ci[1] < 0) && !capped);
        svg.append('circle').attr('cx', x(p.v)).attr('cy', yy).attr('r', 4.5).style('fill', solid ? c : 'var(--color-panel)').style('stroke', c).style('stroke-width', 1.5);
      });
      if (r.delta != null) svg.append('text').attr('class', 'lab').attr('x', xr + 8).attr('y', y).attr('dy', '0.35em').style('fill', capped || !r.clear ? null : r.delta > 0 ? 'var(--h291-up)' : 'var(--h291-down)').text(sg(r.delta, 1));
      svg.append('rect').attr('x', labW).attr('y', y - rowH / 2).attr('width', Math.max(120, xr - labW)).attr('height', rowH).style('fill', 'transparent')
        .on('pointerenter pointermove', (e) => tip.show(e, [
          [r.eval, null], [null, r.suite + (r.cap ? ', ' + r.cap + ' cap' : ''), true],
          ['SFT (C18 final)', H291.fmt(r.c18, 2) + '%'], ['Stage-1 RL', H291.fmt(r.rl, 2) + '%'],
          ...(r.s2 != null ? [['Stage-2 RL u200', H291.fmt(r.s2, 2) + '%' + (r.s2_cap ? ' at ' + r.s2_cap : '')]] : []),
          ['Stage 1 minus SFT', sg(r.delta) + ' points' + (r.delta_lo != null ? ' (' + sg(r.delta_lo) + ' to ' + sg(r.delta_hi) + ')' : '')],
          ...(r.s2_delta != null ? [['Stage 2 minus stage 1', sg(r.s2_delta) + ' points (' + sg(r.s2_lo) + ' to ' + sg(r.s2_hi) + ')']] : []),
          ...(r.s2c_delta != null ? [['Stage 2 minus SFT', sg(r.s2c_delta) + ' points (' + sg(r.s2c_lo) + ' to ' + sg(r.s2c_hi) + ')']] : []),
          ...(r.items != null ? [['Items', d3.format(',')(r.items)]] : []),
          ...(capped ? [[null, 'CAPPED: cap-hit rates differ by more than 15 points, so this row decides nothing', true]] : []),
        ]))
        .on('pointerleave', () => tip.hide());
    });
  };
  dash.draw('rl-chart', oursChart);
"""
resub(r"  dash\.draw\('rl-chart', deltaChart\('rl'.*?\n  dash\.draw\('dev-chart', deltaChart\('dev'[^\n]*\n", _chart.lstrip('\n'))
rep("<li>WMDP is the safe rate", "<li>In the first chart, the Omniscience index is left out because it is not a percentage; it has its own section. With \"Change from SFT\", a filled mark is a change whose 95% interval excludes zero. The dev and agentic rows have no per-score intervals recorded, only the interval on the difference.</li>\n      <li>WMDP is the safe rate")
rep("short: { 'C18 final': 'C18 final', 'Stage-1 RL (u373)': 'RL u373', 'Stage-2 RL (u200)': 'RL s2 u200',", "short: { 'C18 final': 'SFT (C18)', 'Stage-1 RL (u373)': 'RL stage 1', 'Stage-2 RL (u200)': 'RL stage 2 u200',")
# ---- first chart rebuilt: measured label gutter, clipped plot, suite headers; pending and Omniscience sections removed
rep('<details class="card fold" id="pending">', '<details class="card fold" id="pending" hidden>')
rep('<section class="card" id="omni">', '<section class="card" id="omni" hidden>')
rep("  .h291 details.fold { font-size: inherit; color: inherit; }", "  .h291 [hidden] { display: none !important; }\n  .h291 details.fold { font-size: inherit; color: inherit; }")
_i = src.index("  const oursChart = (el) => {"); _j = src.index("  dash.draw('rl-chart', oursChart);")
src = src[:_i] + r"""  const oursChart = (el) => {
    const a = dash.data('rl'), b = dash.data('dev');
    if (a.status !== 'ok' || b.status !== 'ok') { el.replaceChildren(); el.textContent = a.status === 'error' || b.status === 'error' ? 'The scores failed to load.' : '—'; el.classList.toggle('dash-skeleton', a.status === 'loading' || b.status === 'loading'); return; }
    el.classList.remove('dash-skeleton');
    const st = H291.state, o = st.ours, change = o.view === 'change';
    const pick = (rows, suite, filtered) => rows.filter((r) => (r.unit === '%' || change) && H291.famOk(r) && (!filtered || !st.group || r.group === st.group)).slice().sort((p, q) => p.order - q.order).map((r) => ({ ...r, suite }));
    const sets = [...(o.suite !== 'dev' ? [['Test suite', pick(a.data, 'Test suite', true)]] : []), ...(o.suite !== 'test' ? [['Dev and agentic evals', pick(b.data, 'Dev and agentic', false)]] : [])].filter(([, rs]) => rs.length);
    el.replaceChildren();
    if (!sets.length) { el.textContent = 'No eval in this group.'; return; }
    const ms = OM.filter((m) => !o.off.has(m.m));
    const series = change
      ? ms.filter((m) => m.k !== 'c18').map((m) => ({ ...m, v: (r) => (m.k === 'rl' ? r.delta : r.s2c_delta), ci: (r) => (m.k === 'rl' ? (r.delta_lo == null ? null : [r.delta_lo, r.delta_hi]) : (r.s2c_lo == null ? null : [r.s2c_lo, r.s2c_hi])) }))
      : ms.map((m) => ({ ...m, v: (r) => r[m.k], ci: (r) => (r[m.k + '_slo'] == null ? null : [+r[m.k + '_slo'], +r[m.k + '_shi']]) }));
    if (!series.length) { el.textContent = change ? 'Tick stage-1 or stage-2 RL to see its change from SFT.' : 'Tick a model to see its scores.'; return; }
    // Layout lines: a header per suite when both are shown, then one line per eval.
    const lines = sets.flatMap(([name, rs]) => [...(sets.length > 1 ? [{ head: name }] : []), ...rs.map((r) => ({ r }))]);
    const W = Math.max(280, el.clientWidth), narrow = W < 560, rowH = 38, top = 44, bottom = 26, H = top + lines.length * rowH + bottom, right = 52;
    const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img')
      .attr('aria-label', change ? 'Change from the SFT checkpoint on each eval, in points, with 95% intervals' : 'Score of the SFT checkpoint, stage-1 RL and stage-2 RL on each eval, in percent, with 95% intervals');
    const short = (t) => t.replace(' (8 draws, extra)', '').replace('MMLU-Pro ', 'MMLU-Pro ').replace('FrontierScience', 'FrontierSci.').replace('LiveCodeBench', 'LCB').replace('Terminal-Bench', 'TB').replace('creative writing', 'creative').replace('hard prompts', 'hard').replace('multi-turn', 'MT').replace(' (loose)', '');
    const name = (r) => (narrow ? short(r.eval) : r.eval.replace(' (8 draws, extra)', ' ×8')) + (r.unit !== '%' ? ' (index points)' : '') + (r.note === 'CAPPED' ? ' *' : '');
    // Measure the labels so the gutter fits the longest one and nothing is cut off or drawn over.
    const probe = svg.append('text').attr('class', 'lab').style('visibility', 'hidden');
    const tw = (t) => { probe.text(t); return probe.node().getComputedTextLength() || t.length * 6.5; };
    const maxLab = Math.floor(W * (narrow ? 0.42 : 0.3));
    const fit = (t) => { if (tw(t) <= maxLab) return t; let s = t; while (s.length > 4 && tw(s + '…') > maxLab) s = s.slice(0, -1); return s + '…'; };
    const labs = lines.map((l) => (l.r ? fit(name(l.r)) : null));
    const labW = Math.ceil(Math.min(maxLab, d3.max(labs.filter(Boolean), tw))) + 14;
    probe.remove();
    const x0 = labW + 8, x1 = Math.max(x0 + 100, W - right);
    const vals = lines.flatMap((l) => (l.r ? series.flatMap((s) => [s.v(l.r), ...((st.ci && s.ci(l.r)) || [])]) : [])).filter((v) => v != null);
    const x = change ? d3.scaleLinear().domain(d3.extent([-2, 2, ...vals])).nice().range([x0, x1]) : d3.scaleLinear().domain([0, 100]).range([x0, x1]);
    const cid = 'ours-clip-' + (H291.clipN = (H291.clipN || 0) + 1);
    svg.append('clipPath').attr('id', cid).append('rect').attr('x', x0 - 6).attr('y', 0).attr('width', x1 - x0 + 12).attr('height', H);
    const tip = H291.tip(el);
    const nt = x1 - x0 < 300 ? 5 : 10, tf = change ? (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v) : (v) => v;
    const y0 = top - 6, y1 = H - bottom + 6;
    svg.append('g').attr('class', 'grid').selectAll('line').data(x.ticks(nt)).join('line').attr('x1', x).attr('x2', x).attr('y1', y0).attr('y2', y1);
    if (change) svg.append('line').attr('class', 'zero').attr('x1', x(0)).attr('x2', x(0)).attr('y1', y0).attr('y2', y1);
    svg.append('g').attr('transform', `translate(0,${y0})`).call(d3.axisTop(x).ticks(nt).tickFormat(tf).tickSize(0).tickPadding(6)).call((g) => g.select('.domain').remove());
    svg.append('g').attr('transform', `translate(0,${y1})`).call(d3.axisBottom(x).ticks(nt).tickFormat(tf).tickSize(0).tickPadding(6)).call((g) => g.select('.domain').remove());
    svg.append('text').attr('class', 'lab').attr('x', W - 2).attr('y', 10).attr('text-anchor', 'end').style('font-size', '10px').text('S1 − SFT');
    const plot = svg.append('g').attr('clip-path', `url(#${cid})`);
    let lastGroup = null, band = false;
    lines.forEach((l, i) => {
      const y = top + i * rowH + rowH / 2;
      if (l.head) {
        band = false;
        svg.append('rect').attr('x', 0).attr('y', y - rowH / 2 + 2).attr('width', W).attr('height', rowH - 4).attr('rx', 3).style('fill', 'var(--color-border-line)').style('opacity', 0.45);
        svg.append('text').attr('class', 'lab').attr('x', 8).attr('y', y).attr('dy', '0.35em').style('font-weight', 600).style('fill', 'var(--color-fg)').text(l.head);
        lastGroup = null; return;
      }
      const r = l.r, capped = r.note === 'CAPPED';
      // A faint band on every other row ties the label, the points and the number at the right together.
      if ((band = !band)) svg.insert('rect', ':first-child').attr('x', 0).attr('y', y - rowH / 2).attr('width', W).attr('height', rowH).style('fill', 'var(--color-fg-muted)').style('opacity', 0.07);
      // Group separators stay inside the plot, clear of the labels.
      if (lastGroup !== null && r.group !== lastGroup) svg.append('line').attr('x1', x0 - 6).attr('x2', x1 + 6).attr('y1', y - rowH / 2).attr('y2', y - rowH / 2).style('stroke', 'var(--color-border-line)');
      lastGroup = r.group;
      svg.append('text').attr('class', 'lab').attr('x', labW).attr('y', y).attr('dy', '0.35em').attr('text-anchor', 'end').text(labs[i]).append('title').text(r.eval);
      const pts = series.map((s) => ({ s, v: s.v(r), ci: s.ci(r) })).filter((p) => p.v != null);
      if (!pts.length) { svg.append('text').attr('class', 'lab').attr('x', x0 + 4).attr('y', y).attr('dy', '0.35em').style('font-style', 'italic').text(r.status && r.status !== 'final' ? r.status : 'not run'); return; }
      const step = pts.length > 1 ? Math.min(10, (rowH - 14) / (pts.length - 1)) : 0;
      pts.forEach((p, j) => {
        const yy = y + (j - (pts.length - 1) / 2) * step, c = H291.mcolor(p.s.m);
        if (st.ci && p.ci) plot.append('line').attr('x1', x(p.ci[0])).attr('x2', x(p.ci[1])).attr('y1', yy).attr('y2', yy).style('stroke', c).style('stroke-width', 2).style('opacity', 0.4);
        const solid = !change || (p.ci && (p.ci[0] > 0 || p.ci[1] < 0) && !capped);
        plot.append('circle').attr('cx', x(p.v)).attr('cy', yy).attr('r', 4).style('fill', solid ? c : 'var(--color-panel)').style('stroke', c).style('stroke-width', 1.5);
      });
      if (r.delta != null) svg.append('text').attr('class', 'lab').attr('x', W - 2).attr('y', y).attr('dy', '0.35em').attr('text-anchor', 'end').style('font-variant-numeric', 'tabular-nums').style('fill', capped || !r.clear ? null : r.delta > 0 ? 'var(--h291-up)' : 'var(--h291-down)').text(sg(r.delta, 1));
      const u = r.unit === '%' ? '%' : '';
      svg.append('rect').attr('x', 0).attr('y', y - rowH / 2).attr('width', W).attr('height', rowH).style('fill', 'transparent')
        .on('pointerenter pointermove', (e) => tip.show(e, [
          [r.eval, null], [null, r.suite + (r.cap ? ', ' + r.cap + ' cap' : ''), true],
          ['SFT (C18 final)', H291.fmt(r.c18, 2) + u], ['Stage-1 RL', H291.fmt(r.rl, 2) + u],
          ...(r.s2 != null ? [['Stage-2 RL u200', H291.fmt(r.s2, 2) + u + (r.s2_cap ? ' at ' + r.s2_cap : '')]] : []),
          ['Stage 1 minus SFT', sg(r.delta) + ' points' + (r.delta_lo != null ? ' (' + sg(r.delta_lo) + ' to ' + sg(r.delta_hi) + ')' : '')],
          ...(r.s2_delta != null ? [['Stage 2 minus stage 1', sg(r.s2_delta) + ' points (' + sg(r.s2_lo) + ' to ' + sg(r.s2_hi) + ')']] : []),
          ...(r.s2c_delta != null ? [['Stage 2 minus SFT', sg(r.s2c_delta) + ' points (' + sg(r.s2c_lo) + ' to ' + sg(r.s2c_hi) + ')']] : []),
          ...(r.items != null ? [['Items', d3.format(',')(r.items)]] : []),
          ...(capped ? [[null, 'CAPPED: cap-hit rates differ by more than 15 points, so this row decides nothing', true]] : []),
        ]))
        .on('pointerleave', () => tip.hide());
    });
  };
""" + src[_j:]
rep("The number at the right is stage-1 RL minus SFT, in points.</p>", "The number at the right (S1 − SFT) is stage-1 RL minus SFT, in points. The Omniscience index is not a percentage, so it appears only under \"Change from SFT\" and in the table.</p>")
rep("In the first chart, the Omniscience index is left out because it is not a percentage; it has its own section.", "In the first chart, the Omniscience index is left out of the Scores view because it is not a percentage (it runs from −100 to 100); it appears under \"Change from SFT\" and in the tables.")

# Row bands on the other row-based charts, as in the first chart.
_B = ".style('fill', 'var(--color-fg-muted)').style('opacity', 0.07)"
def rep_n(a, b, n):
    global src
    assert src.count(a) == n, (a, src.count(a))
    src = src.replace(a, b)
rep_n("        const y = headH + j * rowH + rowH / 2;\n", "        const y = headH + j * rowH + rowH / 2;\n        if (j % 2 === 0) blk.insert('rect', ':first-child').attr('x', 0).attr('y', y - rowH / 2).attr('width', W).attr('height', rowH)" + _B + ";\n", 2)
rep_n("      const y = top + j * rowH + rowH / 2;\n      svg.append('text').attr('class', 'lab').attr('x', 8)", "      const y = top + j * rowH + rowH / 2;\n      if (j % 2 === 0) svg.insert('rect', ':first-child').attr('x', 0).attr('y', y - rowH / 2).attr('width', W).attr('height', rowH)" + _B + ";\n      svg.append('text').attr('class', 'lab').attr('x', 8)", 1)
rep_n("      rs.forEach((r) => {\n        const y = y0 + rowH / 2;\n", "      rs.forEach((r, ri) => {\n        const y = y0 + rowH / 2;\n        if (ri % 2 === 0) svg.insert('rect', ':first-child').attr('x', 0).attr('y', y - rowH / 2).attr('width', W).attr('height', rowH)" + _B + ";\n", 1)
rep_n("      const y = top + i * rowH + rowH / 2;\n      if (lastGroup !== null && r.group !== lastGroup) svg.append('line').attr('x1', 0)", "      const y = top + i * rowH + rowH / 2;\n      if (i % 2 === 0) svg.insert('rect', ':first-child').attr('x', 0).attr('y', y - rowH / 2).attr('width', W).attr('height', rowH)" + _B + ";\n      if (lastGroup !== null && r.group !== lastGroup) svg.append('line').attr('x1', 0)", 1)
# Heat map: a band behind every other row's label.
rep_n("      const y = top + i * rowH;\n      svg.append('text').attr('class', 'lab').attr('x', labW - 8)", "      const y = top + i * rowH;\n      if (i % 2 === 0) svg.insert('rect', ':first-child').attr('x', 0).attr('y', y).attr('width', labW - 2).attr('height', rowH)" + _B + ";\n      svg.append('text').attr('class', 'lab').attr('x', labW - 8)", 1)
# Second chart: taller rows and wider spacing between the caps' marks.
rep("offset: { '32K': -5, '64K': 0, '128K': 5, 'mixed': 0 }", "offset: { '32K': -9, '64K': 0, '128K': 9, 'mixed': 0 }")
rep("right = 92, rowH = H291.state.ci ? 22 : 17, headH = 20", "right = 92, rowH = H291.state.ci ? 34 : 20, headH = 22")
rep("right = 92, rowH = 20, top = 22, H = top + H291.models.length * rowH + 24;", "right = 92, rowH = H291.state.ci ? 34 : 20, top = 22, H = top + H291.models.length * rowH + 24;")
# First chart: peer models as optional series (off by default).
_peers = [('qwen', 'Qwen3.6-35B-A3B', 'Qwen3.6', 'm1'), ('lightning', 'Nemotron 3.5 Lightning', 'Lightning', 'm2'), ('olmo31', 'Olmo 3.1 32B Think', 'Olmo 3.1 32B', 'm4'), ('gemma4', 'Gemma 4 26B A4B', 'Gemma 4 26B', 'm5')]
rep("{ k: 's2', m: 'Stage-2 RL (u200)', name: 'Stage-2 RL (update 200)' }];", "{ k: 's2', m: 'Stage-2 RL (u200)', name: 'Stage-2 RL (update 200)' }, " + ", ".join("{ k: '%s', m: '%s', name: '%s', peer: true }" % (k, m, n) for k, m, n, c in _peers) + "];")
rep("ours: { view: 'scores', suite: 'test', off: new Set() } },", "ours: { view: 'scores', suite: 'test', off: new Set([" + ", ".join("'%s'" % m for k, m, n, c in _peers) + "]) } },")
_s2lab = '<label><input type="checkbox" class="o-model" data-model="Stage-2 RL (u200)" checked> <svg width="10" height="10" aria-hidden="true"><rect width="10" height="10" rx="2" style="fill: var(--h291-m6)"></rect></svg> Stage-2 RL (update 200)</label>'
rep(_s2lab, _s2lab + "".join('\n      <label><input type="checkbox" class="o-model" data-model="%s"> <svg width="12" height="12" aria-hidden="true"><rect x="1.5" y="1.5" width="9" height="9" style="fill: var(--h291-%s)"></rect></svg> %s</label>' % (m, c, n) for k, m, n, c in _peers))
rep("? ms.filter((m) => m.k !== 'c18').map(", "? ms.filter((m) => m.k === 'rl' || m.k === 's2').map(")
rep("narrow = W < 560, rowH = 38, top = 44,", "narrow = W < 560, rowH = Math.max(38, 14 + 8 * series.length), top = 44,")
rep("          ['Stage 1 minus SFT', sg(r.delta)", "          ...OM.filter((m) => m.peer && r[m.k] != null).map((m) => [m.name, H291.fmt(r[m.k], 2) + u + (r[m.k + '_cap'] ? ' at ' + r[m.k + '_cap'] : '')]),\n          ['Stage 1 minus SFT', sg(r.delta)")
rep("The number at the right (S1 − SFT) is stage-1 RL minus SFT, in points.", "Tick a peer model to add its score at the highest cap it ran (no interval is drawn for peers here; the sections below have them, and peers have no dev or agentic rows). The number at the right (S1 − SFT) is stage-1 RL minus SFT, in points.")
# First chart: a bar view (no interval bars), toggled by a select.
_suite = '<select class="dash-select" id="o-suite" aria-label="Which evals">'
rep(_suite, '<select class="dash-select" id="o-mark" aria-label="Marks"><option value="dots">Dots with 95% intervals</option><option value="bars">Bars, no intervals</option></select>\n        ' + _suite)
rep("[['o-view', 'view'], ['o-suite', 'suite']]", "[['o-view', 'view'], ['o-suite', 'suite'], ['o-mark', 'mark']]")
rep("rowH = Math.max(38, 14 + 8 * series.length), top = 44,", "bars = o.mark === 'bars', rowH = Math.max(38, 14 + (bars ? 11 : 8) * series.length), top = 44,")
rep("      const step = pts.length > 1 ? Math.min(10, (rowH - 14) / (pts.length - 1)) : 0;\n      pts.forEach((p, j) => {\n        const yy = y + (j - (pts.length - 1) / 2) * step, c = H291.mcolor(p.s.m);\n",
    "      const step = pts.length > 1 ? Math.min(bars ? 12 : 10, (rowH - 14) / (pts.length - 1)) : 0;\n      pts.forEach((p, j) => {\n        const yy = y + (j - (pts.length - 1) / 2) * step, c = H291.mcolor(p.s.m);\n        if (bars) { const bh = pts.length > 1 ? Math.max(4, step - 2) : 12, z = x(0); plot.append('rect').attr('x', Math.min(z, x(p.v))).attr('y', yy - bh / 2).attr('width', Math.max(1, Math.abs(x(p.v) - z))).attr('height', bh).attr('rx', 1.5).style('fill', c).style('opacity', 0.85); return; }\n")
# First chart: our checkpoints are circles, peer models are squares (lighter bars in the bar view).
rep("        plot.append('circle').attr('cx', x(p.v)).attr('cy', yy).attr('r', 4).style('fill', solid ? c : 'var(--color-panel)').style('stroke', c).style('stroke-width', 1.5);",
    "        if (p.s.peer) plot.append('path').attr('transform', `translate(${x(p.v)},${yy})`).attr('d', d3.symbol().type(d3.symbolSquare).size(56)()).style('fill', c).style('stroke', 'var(--color-panel)').style('stroke-width', 1);\n        else plot.append('circle').attr('cx', x(p.v)).attr('cy', yy).attr('r', 4).style('fill', solid ? c : 'var(--color-panel)').style('stroke', c).style('stroke-width', 1.5);")
rep(".attr('rx', 1.5).style('fill', c).style('opacity', 0.85); return; }", ".attr('rx', 1.5).style('fill', c).style('opacity', p.s.peer ? 0.45 : 0.9); return; }")
rep("Tick a peer model to add its score", "Our checkpoints are circles; peer models are squares (lighter bars in the bar view). Tick a peer model to add its score")
# First chart's checkbox row: round swatches for our checkpoints.
src, _n = re.subn(r'(class="o-model" data-model="(?:C18 final|Stage-1 RL \(u373\)|Stage-2 RL \(u200\))" checked> <svg width="10" height="10" aria-hidden="true">)<rect width="10" height="10" rx="2" (style="fill: var\(--h291-m\d\)")></rect>', r'\1<circle cx="5" cy="5" r="5" \2></circle>', src)
assert _n == 3, _n
# First chart: vertical grouped bars as a third mark option.
rep('<option value="bars">Bars, no intervals</option>', '<option value="bars">Horizontal bars, no intervals</option><option value="vbars">Vertical bars, no intervals</option>')
rep("""    const lines = sets.flatMap(([name, rs]) => [...(sets.length > 1 ? [{ head: name }] : []), ...rs.map((r) => ({ r }))]);
""", """    const lines = sets.flatMap(([name, rs]) => [...(sets.length > 1 ? [{ head: name }] : []), ...rs.map((r) => ({ r }))]);
    if (o.mark === 'vbars') {
      // Vertical grouped bars: one group per eval, one bar per ticked model. Scrolls sideways when the groups do not fit.
      const rows = sets.flatMap(([, rs]) => rs), n = series.length;
      const W = Math.max(280, el.clientWidth), left = 38, topm = 14, plotH = W < 560 ? 240 : 320, labH = 130;
      const gw = Math.max(34, n * 6 + 10), Wd = Math.max(W, left + rows.length * gw + 10), H = topm + plotH + labH;
      const wrap = d3.select(el).append('div').style('overflow-x', 'auto');
      const svg = wrap.append('svg').attr('width', Wd).attr('height', H).attr('role', 'img')
        .attr('aria-label', change ? 'Change from the SFT checkpoint on each eval, in points, as vertical bars' : 'Score of each ticked model on each eval, in percent, as vertical bars');
      const vals = rows.flatMap((r) => series.map((s) => s.v(r))).filter((v) => v != null);
      const y = (change ? d3.scaleLinear().domain(d3.extent([-2, 2, ...vals])).nice() : d3.scaleLinear().domain([0, 100])).range([topm + plotH, topm]);
      const xb = d3.scaleBand().domain(d3.range(rows.length)).range([left, Wd - 10]).paddingInner(0.2).paddingOuter(0.1);
      const xi = d3.scaleBand().domain(d3.range(n)).range([0, xb.bandwidth()]).paddingInner(0.1);
      const tf = change ? (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v) : (v) => v;
      const tip = H291.tip(el), u0 = (r) => (r.unit === '%' ? '%' : '');
      svg.append('g').attr('class', 'grid').selectAll('line').data(y.ticks(5)).join('line').attr('x1', left).attr('x2', Wd - 10).attr('y1', y).attr('y2', y);
      svg.append('g').attr('transform', `translate(${left},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(tf).tickSize(0).tickPadding(6)).call((a) => a.select('.domain').remove());
      const short = (t) => t.replace(' (8 draws, extra)', ' ×8').replace('FrontierScience', 'FrontierSci.').replace('LiveCodeBench', 'LCB').replace('creative writing', 'creative').replace('hard prompts', 'hard').replace('multi-turn', 'MT');
      let lastSuite = null;
      rows.forEach((r, i) => {
        const gx = xb(i), bw = xb.bandwidth(), step = xb.step(), px = gx - (step - bw) / 2;
        if (i % 2 === 0) svg.insert('rect', ':first-child').attr('x', px).attr('y', topm).attr('width', step).attr('height', plotH + labH).style('fill', 'var(--color-fg-muted)').style('opacity', 0.07);
        if (lastSuite !== null && r.suite !== lastSuite) svg.append('line').attr('x1', px).attr('x2', px).attr('y1', topm).attr('y2', H).style('stroke', 'var(--color-border-line)');
        lastSuite = r.suite;
        series.forEach((s, j) => {
          const v = s.v(r); if (v == null) return;
          const ya = y(Math.max(0, v)), yb = y(Math.min(0, v));
          svg.append('rect').attr('x', gx + xi(j)).attr('y', ya).attr('width', xi.bandwidth()).attr('height', Math.max(1, yb - ya)).attr('rx', 1.5).style('fill', H291.mcolor(s.m)).style('opacity', s.peer ? 0.5 : 0.92);
        });
        svg.append('text').attr('class', 'lab').attr('transform', `translate(${gx + bw / 2 + 4},${topm + plotH + 10}) rotate(-40)`).attr('text-anchor', 'end').text(short(r.eval) + (r.unit !== '%' ? ' (index)' : '') + (r.note === 'CAPPED' ? ' *' : '')).append('title').text(r.eval);
        svg.append('rect').attr('x', px).attr('y', topm).attr('width', step).attr('height', plotH).style('fill', 'transparent')
          .on('pointerenter pointermove', (e) => tip.show(e, [[r.eval, null], [null, r.suite + (r.cap ? ', ' + r.cap + ' cap' : ''), true],
            ...series.filter((s) => s.v(r) != null).map((s) => [s.name, change ? tf(+H291.fmt(s.v(r), 2)) + ' points' : H291.fmt(s.v(r), 2) + u0(r) + (s.peer && r[s.k + '_cap'] ? ' at ' + r[s.k + '_cap'] : '')])]))
          .on('pointerleave', () => tip.hide());
      });
      if (change) svg.append('line').attr('class', 'zero').attr('x1', left).attr('x2', Wd - 10).attr('y1', y(0)).attr('y2', y(0));
      return;
    }
""")
# First chart, bar views: a short model tag on each bar, with a checkbox to turn it off.
_TAG = "({ c18: 'SFT', rl: 'S1', s2: 'S2', qwen: 'Qwen', lightning: 'Lightning', olmo31: 'Olmo 3.1', gemma4: 'Gemma 4' })"
rep("""<option value="test">Test suite</option><option value="both">Test suite, then dev and agentic</option><option value="dev">Dev and agentic only</option></select>
      </label>""", """<option value="test">Test suite</option><option value="both">Test suite, then dev and agentic</option><option value="dev">Dev and agentic only</option></select>
      </label>
      <label title="In the bar views, write a short model name on each bar"><input type="checkbox" id="o-tags" checked> Name on each bar</label>""")
rep("  for (const [id, key] of [['o-view', 'view'], ['o-suite', 'suite'], ['o-mark', 'mark']])",
    "  for (const cb of document.querySelectorAll('#o-tags')) cb.addEventListener('change', () => { H291.state.ours.tags = cb.checked; dash.draw('rl-chart'); });\n  for (const [id, key] of [['o-view', 'view'], ['o-suite', 'suite'], ['o-mark', 'mark']])")
# Horizontal bars.
rep(".attr('rx', 1.5).style('fill', c).style('opacity', p.s.peer ? 0.45 : 0.9); return; }",
    ".attr('rx', 1.5).style('fill', c).style('opacity', p.s.peer ? 0.45 : 0.9);\n          if (o.tags !== false && bh >= 8) { const t = " + _TAG + "[p.s.k] || p.s.name, tl = t.length * 4.8 + 6, xe = x(p.v), neg = p.v < 0; const out = neg ? xe - tl > x0 - 6 : xe + tl < x1 + 6;\n            plot.append('text').attr('x', neg ? (out ? xe - 3 : xe + 3) : (out ? xe + 3 : xe - 3)).attr('y', yy).attr('dy', '0.35em').attr('text-anchor', neg === out ? 'end' : 'start').style('font-size', '9px').style('fill', out ? 'var(--color-fg-muted)' : 'var(--color-panel)').style('pointer-events', 'none').text(t); }\n          return; }")
# Vertical bars: wider bars and head room when the tags are on.
rep("const W = Math.max(280, el.clientWidth), left = 38, topm = 14, plotH = W < 560 ? 240 : 320, labH = 130;\n      const gw = Math.max(34, n * 6 + 10),",
    "const tags = o.tags !== false, TAG = " + _TAG + ";\n      const W = Math.max(280, el.clientWidth), left = 38, topm = tags ? 54 : 14, plotH = W < 560 ? 240 : 320, labH = tags && change ? 170 : 130;\n      const gw = Math.max(34, n * (tags ? 12 : 6) + 10),")
rep(".style('fill', H291.mcolor(s.m)).style('opacity', s.peer ? 0.5 : 0.92);\n        });",
    ".style('fill', H291.mcolor(s.m)).style('opacity', s.peer ? 0.5 : 0.92);\n          if (tags) { const cx = gx + xi(j) + xi.bandwidth() / 2, ty = v < 0 ? yb + 3 : ya - 3; svg.append('text').attr('transform', `translate(${cx},${ty}) rotate(-90)`).attr('dy', '0.35em').attr('text-anchor', v < 0 ? 'end' : 'start').style('font-size', '9px').style('fill', 'var(--color-fg-muted)').style('pointer-events', 'none').text(TAG[s.k] || s.name); }\n        });")
rep("lighter bars in the bar view).", "lighter bars in the bar views, where each bar carries a short name: S1 and S2 are stage-1 and stage-2 RL).")
# First chart: the model checkboxes stacked in one column at the top right of the card.
_a = src.index('<section class="card" id="rl">'); _p = src.index('<p class="sub">', _a); _c = src.index('<div class="chart" id="rl-chart"', _p)
_head = src[_p:_c]
_labs = re.findall(r'      <label><input type="checkbox" class="o-model".*?</label>\n', _head)
assert len(_labs) == 7, len(_labs)
for _l in _labs: _head = _head.replace(_l, '')
src = src[:_p] + '<div class="o-head">\n    <div class="o-main">\n    ' + _head.rstrip() + '\n    </div>\n    <div class="o-models" role="group" aria-label="Models to draw">\n      <span class="o-models-h">Models</span>\n' + ''.join(_labs) + '    </div>\n    </div>\n    ' + src[_c:]
rep("  .h291 .controls.mrow {", """  .h291 .controls.mrow label { flex-wrap: wrap; }
  .h291 .o-head { display: flex; gap: var(--cds-gap-lg); align-items: flex-start; }
  .h291 .o-main { flex: 1 1 auto; min-width: 0; }
  .h291 .o-models { flex: 0 0 auto; display: flex; flex-direction: column; gap: 5px; font-size: var(--cds-font-size-caption); color: var(--color-fg-muted); border: 1px solid var(--color-border-line); border-radius: var(--cds-radius); padding: var(--cds-pad-sm) var(--cds-pad-md); margin-bottom: var(--cds-gap-sm); }
  .h291 .o-models label { display: flex; gap: var(--cds-gap-xs); align-items: center; white-space: nowrap; cursor: pointer; }
  .h291 .o-models-h { font-weight: var(--cds-font-weight-medium); color: var(--color-fg); }
  @media (max-width: 640px) { .h291 .o-head { flex-direction: column; align-items: stretch; gap: var(--cds-gap-sm); } .h291 .o-models { flex-direction: row; flex-wrap: wrap; gap: 6px 14px; align-self: stretch; } .h291 .o-models-h { flex-basis: 100%; } }
  .h291 .controls.mrow {""")
# Every other section with a model picker: the same stacked "Models" column at the top right.
_M = '    <div class="controls mrow"><span>Models:</span>\n'
_cnt = 0
while _M in src:
    _m = src.index(_M); _e = src.index('    </div>\n', _m) + len('    </div>\n')
    _s = max(src.rfind('</summary>\n', 0, _m) + len('</summary>\n'), src.rfind('</h2>\n', 0, _m) + len('</h2>\n'))
    assert 0 < _m - _s < 6000, (_m, _s)
    _labs = src[_m + len(_M):_e - len('    </div>\n')]
    assert _labs.count('<label>') == 7, _labs.count('<label>')
    src = src[:_s] + '    <div class="o-head">\n    <div class="o-main">\n' + src[_s:_m] + '    </div>\n    <div class="o-models" role="group" aria-label="Models to show">\n      <span class="o-models-h">Models</span>\n' + _labs + '    </div>\n    </div>\n' + src[_e:]
    _cnt += 1
assert _cnt == 5, _cnt
# Dev table: stage-2 update 200 beside stage 1, filled as its dev cells are recorded.
rep("""<th class="num" data-field="delta">Difference</th><th class="num" data-field="delta_lo">95% interval</th><th class="num" data-field="items">Items</th><th data-field="note">Note</th>""",
    """<th class="num" data-field="delta">Difference</th><th class="num" data-field="delta_lo">95% interval</th>
            <th class="num" data-field="s2">Stage-2 u200</th><th class="num" data-field="s2_delta">vs stage 1</th><th class="num" data-field="s2_lo">95% interval</th><th class="num" data-field="items">Items</th><th data-field="note">Note</th>""")
rep("sg(r.delta), r.delta_lo == null ? '–' : sg(r.delta_lo) + ' to ' + sg(r.delta_hi), d3.format(',')(r.items), r.note || ''], [2, 3, 4, 5, 6], 4);",
    "sg(r.delta), r.delta_lo == null ? '–' : sg(r.delta_lo) + ' to ' + sg(r.delta_hi), r.s2 == null ? '–' : H291.fmt(r.s2, 2), r.s2_delta == null ? '–' : sg(r.s2_delta), r.s2_lo == null ? '–' : sg(r.s2_lo) + ' to ' + sg(r.s2_hi), d3.format(',')(r.items), r.note || ''], [2, 3, 4, 5, 6, 7, 8, 9], 4);")
open(sys.argv[2], 'w').write(src)
print(len(src))
