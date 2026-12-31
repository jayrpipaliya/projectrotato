(function (root) {
  'use strict';
  const windows = [10, 20, 60];
  const mean = values => values.reduce((sum, v) => sum + v, 0) / values.length;
  function align(left, right) {
    const clean = rows => new Map((rows || []).filter(row => Array.isArray(row) && typeof row[0] === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(row[0]) && Number.isFinite(row[1]) && row[1] > 0).map(row => [row[0], row[1]]));
    const a = clean(left), b = clean(right);
    return [...a.keys()].filter(date => b.has(date)).sort().map(date => ({date, left:a.get(date), right:b.get(date), ratio:a.get(date)/b.get(date)}));
  }
  function moments(returns) {
    if (returns.length < 2) return {correlation:NaN, beta:NaN, count:returns.length};
    const mx = mean(returns.map(r => r.leftReturn)), my = mean(returns.map(r => r.rightReturn));
    let xx=0, yy=0, xy=0;
    for (const r of returns) {
      const x=r.leftReturn-mx, y=r.rightReturn-my;
      xx+=x*x; yy+=y*y; xy+=x*y;
    }
    const validX=xx>1e-24, validY=yy>1e-24;
    return {correlation:validX&&validY?Math.max(-1,Math.min(1,xy/Math.sqrt(xx*yy))):NaN, beta:validY?xy/yy:NaN, count:returns.length};
  }
  function calculate(left, right, range=252, bandWindow=20) {
    const rows=align(left,right);
    const returns=[];
    rows.forEach((row,i)=>{
      if(i) {
        row.leftReturn=row.left/rows[i-1].left-1;
        row.rightReturn=row.right/rows[i-1].right-1;
        returns.push(row);
      }
      row.rolling={};
      for(const n of windows) {
        row.rolling[n]=returns.length>=n?moments(returns.slice(-n)):{correlation:NaN,beta:NaN,count:returns.length};
        row['corr'+n]=row.rolling[n].correlation;
        row['beta'+n]=row.rolling[n].beta;
      }
      if(i+1>=bandWindow) {
        const ratios=rows.slice(i+1-bandWindow,i+1).map(r=>r.ratio);
        const avg=mean(ratios), sd=Math.sqrt(ratios.reduce((sum,v)=>sum+(v-avg)**2,0)/(bandWindow-1));
        Object.assign(row,{mean:avg,sd,upper1:avg+sd,lower1:avg-sd,upper2:avg+2*sd,lower2:avg-2*sd,z:sd>1e-14?(row.ratio-avg)/sd:NaN});
      }
    });
    const visible=rows.slice(-range), sample=returns.slice(-range), overall=moments(sample);
    return {rows:visible,latest:rows.at(-1),overall,matched:rows.length,first:visible[0]?.date,last:visible.at(-1)?.date};
  }
  const api={align,moments,calculate,windows};
  if(typeof module!=='undefined'&&module.exports) module.exports=api;
  else root.relativeMath=api;
})(globalThis);
