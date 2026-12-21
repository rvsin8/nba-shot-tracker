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
  removeAttribute(name) { this.attributes.delete(name); }
  replaceChildren(...nodes) { this.nodes = nodes; }
  append(node) { this.nodes.push(node); }
  addEventListener(event,cb) { this.listeners.set(event,cb); }
  dispatch(event) { this.listeners.get(event)({preventDefault(){}}); }
  focus() { this.focused = true; }
}

test('wired module renders and updates tape, accepts valid times, rejects invalid times, and restores fixture',async () => {
  const html = await readFile(new URL('./index.html',import.meta.url),'utf8');
  const elements = Object.fromEntries(Array.from(html.matchAll(/\bid="([^"]+)"/g),([,id])=>[id,new Element()]));
  for (const [,id,value] of html.matchAll(/<textarea[^>]*id="([^"]+)"[^>]*>([^<]*)<\/textarea>/g)) {
    elements[id].defaultValue = elements[id].value = value;
  }
  elements.tolerance.value = html.match(/id="tolerance"[^>]*value="(\d+)"/)[1];
  globalThis.document = {
    getElementById:id=>elements[id],
    createElement:()=>new Element(),
    createElementNS:()=>new Element()
  };
  try {
    await import('./review.mjs');
    assert.equal(elements.summary.textContent, '4 paired · 1 missed · 2 extra');
    assert.equal(elements.records.nodes.length,7);
    assert(elements.tape.nodes.length > 16);
    elements.tolerance.value='0';
    elements.tolerance.dispatch('input');
    assert.equal(elements.summary.textContent, '0 paired · 5 missed · 6 extra');
    elements.reference.value='bad';
    elements.form.dispatch('submit');
    assert.match(elements.error.textContent,/nonnegative milliseconds/);
    assert(elements.reference.focused);
    assert.equal(elements.reference.attributes.get('aria-invalid'),'true');
    assert.equal(elements.summary.textContent, '0 paired · 5 missed · 6 extra');
    elements.reference.value='10';
    elements.detection.value='10 11';
    elements.form.dispatch('submit');
    assert.equal(elements.error.textContent,'');
    assert.equal(elements.provenance.textContent,'User-entered timestamps · not verified');
    assert.equal(elements.summary.textContent, '1 paired · 0 missed · 1 extra');
    elements.tolerance.value='200';
    elements.form.dispatch('reset');
    await Promise.resolve();
    assert.equal(elements.summary.textContent, '4 paired · 1 missed · 2 extra');
    assert.equal(elements.provenance.textContent,'Synthetic fixture · no footage');
  } finally {
    delete globalThis.document;
  }
});
