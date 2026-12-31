const test=require('node:test');
const assert=require('node:assert/strict');
const {align,moments,calculate}=require('../public/relative-math.js');
const close=(a,b,tol=1e-10)=>assert.ok(Math.abs(a-b)<tol,`${a} != ${b}`);
const date=i=>new Date(Date.UTC(2025,0,i+1)).toISOString().slice(0,10);
function histories(n=85){
  let a=100,b=100;
  const left=[],right=[];
  for(let i=0;i<n;i++){
    const r=(i%7-3)/100;
    if(i){a*=1+2*r+.001;b*=1+r;}
    left.push([date(i),a]);right.push([date(i),b]);
  }
  return {left,right};
}
test('matched dates only, sorted and positive finite prices',()=>{
  assert.deepEqual(align([[date(3),10],[date(1),20],[date(2),NaN],[date(4),0]],[[date(1),10],[date(2),2],[date(3),5],[date(4),1]]).map(r=>[r.date,r.ratio]),[[date(1),2],[date(3),2]]);
});
test('rolling correlation and directional beta on simple returns',()=>{
  const {left,right}=histories();const r=calculate(left,right,21,20);
  assert.equal(r.rows.length,21);assert.equal(r.overall.count,21);
  close(r.overall.correlation,1);close(r.overall.beta,2);
  for(const n of [10,20,60]) {close(r.latest.rolling[n].correlation,1);close(r.latest.rolling[n].beta,2);}
  close(calculate(right,left).latest.beta60,.5);
});
test('sample standard deviation bands, z-score and warmup',()=>{
  const left=[[date(0),1],[date(1),2],[date(2),3],[date(3),4]],right=left.map(([d])=>[d,1]);
  const r=calculate(left,right,21,3);
  assert.equal(r.rows[1].mean,undefined);close(r.latest.mean,3);close(r.latest.sd,1);close(r.latest.upper2,5);close(r.latest.lower2,1);close(r.latest.z,1);
  assert.ok(Number.isNaN(r.latest.corr10));assert.ok(Number.isNaN(r.overall.beta));
});
test('flat legs and empty samples do not produce infinite metrics',()=>{
  const same=[[date(0),1],[date(1),1],[date(2),1]];
  const r=calculate(same,same,21,2);assert.ok(Number.isNaN(r.latest.z));assert.ok(Number.isNaN(r.overall.correlation));assert.ok(Number.isNaN(r.overall.beta));
  assert.equal(calculate([],same).matched,0);assert.ok(Number.isNaN(moments([]).correlation));
});

test('short history reports the number and dates of actual returns',()=>{
  const {left,right}=histories(21);
  const r=calculate(left,right,252,20);
  assert.equal(r.overall.count,20);
  assert.equal(r.returnStart,left[0][0]);
  assert.equal(r.returnEnd,left[20][0]);
});
test('gaps on one or both legs interrupt rolling statistics and bands',()=>{
  const {left,right}=histories(80);
  const calendar=left.map(row=>row[0]);
  for(const leg of [right,right.filter((_,i)=>i!==70)]){
    const r=calculate(left.filter((_,i)=>i!==70),leg,21,10,calendar);
    assert.equal(r.gaps,1);
    assert.equal(r.overall.count,19);
    assert.equal(r.rows.find(row=>row.date===calendar[71]).leftReturn,undefined);
    assert.ok(Number.isNaN(r.latest.corr10));
    assert.equal(r.latest.mean,undefined);
    assert.equal(r.rows[0].date,calendar[59]);
  }
});
test('a weekend or holiday does not interrupt consecutive exchange sessions',()=>{
  const sessions=['2026-12-24','2026-12-28','2026-12-29'];
  const rows=sessions.map((d,i)=>[d,100+i]);
  const r=calculate(rows,rows,21,2,sessions);
  assert.equal(r.gaps,0);
  assert.equal(r.overall.count,2);
});
test('share-class aliases preserve other tickers',()=>{
  const {normalizeSymbol}=require('../public/relative-math.js');
  for(const name of ['BRK.B','brk-b',' brk.b ']) assert.equal(normalizeSymbol(name),'BRK-B');
  assert.equal(normalizeSymbol('VOD.L'),'VOD.L');
});

test('rolling axes fit visible lines and keep correlation inside its bounds',()=>{
  const {rollingAxis}=require('../public/relative-math.js');
  for(const [metric,values] of [['corr',[.81,.95]],['corr',[1]],['corr',[-1]],['beta',[1.6,1.8]],['beta',[-.3,-.3]]]){
    const {top,bottom,ticks}=rollingAxis(values,metric);
    assert.ok(top>=Math.max(...values)&&bottom<=Math.min(...values));
    assert.ok(top-bottom<.25);
    assert.equal(new Set(ticks.map(t=>t.toFixed(2))).size,5);
    if(metric==='corr') assert.ok(top<=1&&bottom>=-1);
  }
});
