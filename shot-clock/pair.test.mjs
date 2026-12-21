import assert from 'node:assert/strict';
import { test } from 'node:test';
import { pairTimes, parseTimes } from './pair.mjs';

test('timestamps allow ties and empty lanes but reject negative, decimals and invalid tokens', () => {
  assert.deepEqual(parseTimes('0, 100 \n 15,15'),[0,15,15,100]);
  assert.deepEqual(parseTimes('   '),[]);
  for (const bad of ['-1','5.1','2e4','0x25','1 end','3,','1,4000000','1 '.repeat(151)]) {
    assert.throws(()=>parseTimes(bad));
  }
});

test('audits inclusive window, signed offsets and duplicate event counts', () => {
  assert.deepEqual(pairTimes([0,80,80],[70,80,95],15),{
    pairs:[{p:1,r:0,offset:10},{p:2,r:1,offset:0}],extra:[0],missed:[2],absoluteError:10
  });
  assert.equal(pairTimes([40],[50],10).pairs[0].offset,-10);
  assert.deepEqual(pairTimes([],[],10),{pairs:[],extra:[],missed:[],absoluteError:0});
});

test('chooses two pairs where nearest-first would spend the only feasible early detection', () => {
  const d = pairTimes([25,40],[0,27],25);
  assert.deepEqual(d.pairs.map(i=>[i.p,i.r]),[[0,0],[1,1]]);
});

function brute(a,b,w,k=0,used=0) {
  if (k === a.length) return [0,0];
  let best = brute(a,b,w,k+1,used);
  for (let j=0;j<b.length;j++) if (!(used & (1<<j)) && Math.abs(a[k]-b[j])<=w) {
    const [n,e] = brute(a,b,w,k+1,used | 1<<j);
    const cand = [n+1,e+Math.abs(a[k]-b[j])];
    if (cand[0] > best[0] || (cand[0] === best[0] && cand[1] < best[1])) best=cand;
  }
  return best;
}
test('matches unrestricted brute force on 15,680 small timestamp cases', () => {
  const arrays=[[]];
  for(let n=1;n<=3;n++) {
    for(const a of arrays.slice().filter(v=>v.length===n-1)) {
      for(let v=a.at(-1)??0;v<5;v++) arrays.push([...a,v]);
    }
  }
  assert.equal(arrays.length,56);
  let count=0;
  for (const a of arrays) for(const b of arrays) for(let w=0;w<=4;w++) {
    const result=pairTimes(a,b,w);
    assert.deepEqual([result.pairs.length,result.absoluteError],brute(a,b,w));
    count++;
  }
  assert.equal(count,15_680);
});
