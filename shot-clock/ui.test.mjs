import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import assert from 'node:assert/strict';

class Element {
  attributes = new Map();
  listeners = new Map();
  nodes = [];
  value = '';
  textContent = '';
  setAttribute(name,value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  removeAttribute(name) { this.attributes.delete(name); }
  replaceChildren(...nodes) { this.nodes = nodes; }
  append(node) { this.nodes.push(node); }
  addEventListener(event,cb) { this.listeners.set(event,cb); }
  dispatch(event) { this.listeners.get(event)?.({preventDefault(){}}); }
  focus() { this.focused = true; }
}

test('wired module renders and updates tape, accepts valid times, rejects invalid times, and restores fixture',async () => {
  const html = await readFile(new URL('./index.html',import.meta.url),'utf8');
  const elements = Object.fromEntries(Array.from(html.matchAll(/\bid="([^"]+)"/g),([,id])=>[id,new Element()]));
  for (const [,id,value] of html.matchAll(/<textarea[^>]*id="([^"]+)"[^>]*>([^<]*)<\/textarea>/g)) {
    elements[id].defaultValue = elements[id].value = value;
  }
  elements.tolerance.value = html.match(/id="tolerance"[^>]*value="(\d+)"/)[1];
  elements['draft-note'].hidden = /id="draft-note" hidden/.test(html);
  globalThis.document = {
    getElementById:id=>elements[id],
    createElement:()=>new Element(),
    createElementNS:()=>new Element()
  };
  try {
    await import('./review.mjs');
    assert.equal(elements.summary.textContent, '4 paired · 1 missed · 2 extra');
    assert.equal(elements['draft-note'].hidden, true);
    assert.equal(elements.records.nodes.length,7);
    assert(elements.tape.nodes.length > 16);
    elements.tolerance.value='0';
    elements.tolerance.dispatch('input');
    assert.equal(elements.summary.textContent, '0 paired · 5 missed · 6 extra');
    const lastRows = elements.records.nodes;
    elements.reference.value='bad';
    elements.reference.dispatch('input');
    assert.equal(elements['draft-note'].hidden,false);
    assert.equal(elements.summary.textContent,'Last applied times (edits pending): 0 paired · 5 missed · 6 extra');
    assert.strictEqual(elements.records.nodes,lastRows);
    elements.form.dispatch('submit');
    assert.match(elements.error.textContent,/nonnegative milliseconds/);
    assert(elements.reference.focused);
    assert.equal(elements.reference.attributes.get('aria-invalid'),'true');
    elements.tolerance.value='200';
    elements.tolerance.dispatch('input');
    assert.equal(elements.summary.textContent,'Last applied times (edits pending): 4 paired · 1 missed · 2 extra');
    assert.match(elements.error.textContent,/nonnegative milliseconds/);
    assert.equal(elements.reference.value,'bad');
    elements.reference.value='10';
    elements.reference.dispatch('input');
    assert.equal(elements.error.textContent,'');
    assert.equal(elements.reference.getAttribute('aria-invalid'),null);
    elements.detection.value='10 11';
    elements.form.dispatch('submit');
    assert.equal(elements.error.textContent,'');
    assert.equal(elements.provenance.textContent,'User-entered timestamps · not verified');
    assert.equal(elements.summary.textContent, '1 paired · 0 missed · 1 extra');
    elements.detection.value='';
    elements.reference.value='';
    elements.form.dispatch('submit');
    assert.equal(elements.summary.textContent,'0 paired · 0 missed · 0 extra');
    assert.equal(elements['draft-note'].hidden,true);
    elements.reference.value='99';
    elements.reference.dispatch('input');
    assert.equal(elements['draft-note'].hidden,false);
    elements.reference.value='';
    elements.reference.dispatch('input');
    assert.equal(elements['draft-note'].hidden,true);
    elements.detection.value='44';
    elements.detection.dispatch('input');
    elements.tolerance.value='200';
    elements.form.dispatch('reset');
    for (const key of ['reference','detection']) elements[key].value=elements[key].defaultValue;
    await Promise.resolve();
    assert.equal(elements.summary.textContent, '4 paired · 1 missed · 2 extra');
    assert.equal(elements.provenance.textContent,'Synthetic fixture · no footage');
    assert.equal(elements['draft-note'].hidden,true);
  } finally {
    delete globalThis.document;
  }
});
