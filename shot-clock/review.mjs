import { pairTimes, parseTimes } from './pair.mjs';
const $ = id => document.getElementById(id);
const form = $('form'), tolerance = $('tolerance');
const fields = [$('detection'), $('reference')];
const fixture = fields.map(field => field.defaultValue.trim());
let appliedText = fixture;
let active = fixture.map(parseTimes);
const currentText = () => fields.map(field => field.value.trim());
const hasDraft = () => currentText().some((value, i) => value !== appliedText[i]);

function showSummary(audit) {
  const draft = hasDraft();
  $('draft-note').hidden = !draft;
  const summary = (draft ? 'Last applied times (edits pending): ' : '') +
    audit.pairs.length+' paired · '+audit.missed.length+' missed · '+audit.extra.length+' extra';
  if ($('summary').textContent !== summary) $('summary').textContent = summary;
}
let displayedAudit;

function mark(tag, attrs, value) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, val] of Object.entries(attrs)) node.setAttribute(key, val);
  if (value !== undefined) node.textContent = value;
  return node;
}

function draw(predictions, references, audit) {
  const tape = $('tape'), stop = Math.max(1000, ...predictions, ...references);
  const span = Math.ceil(stop / 4000) * 4000;
  const x = t => 42 + t / span * 716;
  const child = [], amber = '#ffbc6d', teal = '#8bddcb', linen = '#f9eedc';
  for (const y of [56, 142]) child.push(mark('line',{x1:42,x2:758,y1:y,y2:y,stroke:'#665143','stroke-width':2}));
  for (let t = 0; t <= span; t += span / 4) {
    child.push(mark('line',{x1:x(t),x2:x(t),y1:38,y2:157,stroke:'#665143','stroke-dasharray':'2 6'}));
    child.push(mark('text',{x:x(t),y:188,'text-anchor':'middle',fill:'#d5bf9f','font-size':19,'font-family':'monospace'},new Intl.NumberFormat('en-US',{maximumFractionDigits:1}).format(t/1000)+'s'));
  }
  for (const {p, r} of audit.pairs) child.push(mark('line',{x1:x(references[r]),x2:x(predictions[p]),y1:56,y2:142,stroke:linen,opacity:'.75','stroke-width':2.5}));
  const matchP = new Set(audit.pairs.map(v => v.p)), matchR = new Set(audit.pairs.map(v => v.r));
  references.forEach((t,i) => child.push(mark('circle',{cx:x(t),cy:56,r:7,fill:matchR.has(i)?amber:'#211814',stroke:amber,'stroke-width':2.5})));
  predictions.forEach((t,i) => child.push(mark('rect',{x:x(t)-5.5,y:136.5,width:11,height:11,transform:'rotate(45 '+x(t)+' 142)',fill:matchP.has(i)?teal:'#211814',stroke:teal,'stroke-width':2.5})));
  tape.replaceChildren(...child);
}

function update() {
  const [p, r] = active;
  const win = Number(tolerance.value);
  $('window-label').value = win + ' ms';
  const a = pairTimes(p, r, win);
  displayedAudit = a;
  showSummary(a);
  draw(p,r,a);
  const sheet = [...a.pairs.map(({p:i,r:j,offset})=>['Paired',r[j],p[i],(offset>0?'+':'')+offset+' ms']),
    ...a.missed.map(j=>['Missed',r[j],null,'—']), ...a.extra.map(i=>['Extra',null,p[i],'—'])]
    .sort((a,b) => (a[1] ?? a[2]) - (b[1] ?? b[2]));
  const rows = sheet.map(([status,ref,det,offset]) => {
    const row = document.createElement('tr');
    row.className = status.toLowerCase();
    for (const label of [status,ref===null?'—':ref+' ms',det===null?'—':det+' ms',offset]) {
      const cell = document.createElement('td'); cell.textContent = label; row.append(cell);
    }
    return row;
  });
  if (!rows.length) {
    const row = document.createElement('tr');
    const cell = document.createElement('td'); cell.colSpan = 4; cell.textContent = 'No events in either lane.'; row.append(cell); rows.push(row);
  }
  $('records').replaceChildren(...rows);
}
for (const field of fields) field.addEventListener('input', () => {
  if (field.getAttribute('aria-invalid') === 'true') {
    field.removeAttribute('aria-invalid');
    $('error').textContent = '';
  }
  showSummary(displayedAudit);
});
tolerance.addEventListener('input', update);
form.addEventListener('submit', event => {
  event.preventDefault();
  let parsed = [];
  fields.forEach(field => field.removeAttribute('aria-invalid'));
  for (const field of fields) {
    try { parsed.push(parseTimes(field.value)); }
    catch (err) { field.setAttribute('aria-invalid', 'true'); $('error').textContent = err.message; field.focus(); return; }
  }
  active = parsed;
  appliedText = currentText();
  $('error').textContent = '';
  $('provenance').textContent = appliedText.every((value,i) => value === fixture[i]) ? 'Synthetic fixture · no footage' : 'User-entered timestamps · not verified';
  update();
});
form.addEventListener('reset', () => queueMicrotask(() => {
  appliedText = fixture;
  active = fixture.map(parseTimes);
  $('error').textContent = '';
  fields.forEach(field => field.removeAttribute('aria-invalid'));
  $('provenance').textContent = 'Synthetic fixture · no footage';
  update();
}));
update();
