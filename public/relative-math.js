(function (root) {
  'use strict';
  const windows = [10, 20, 60];
  const mean = values => values.reduce((sum, v) => sum + v, 0) / values.length;
  function align(left, right) {
    const clean = rows => new Map((rows || []).filter(row => Array.isArray(row) && typeof row[0] === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(row[0]) && Number.isFinite(Date.parse(row[0])) && new Date(row[0]).toISOString().slice(0,10)===row[0] && Number.isFinite(row[1]) && row[1] > 0).map(row => [row[0], row[1]]));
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
  function calculate(left, right, range=252, bandWindow=20, sessions=[]) {
    // The API supplies the exchange calendar. Offline we can only detect dates
    // observed on at least one leg, not a session absent from both histories.
    const calendar = sessions.length ? sessions : [...new Set([...left,...right].map(row=>row?.[0]))].sort();
    const index = new Map(calendar.map((date,i)=>[date,i]));
    const rows = align(left,right).filter(row=>index.has(row.date));
    let run = 0;
    rows.forEach((row,i)=>{
      const prev = rows[i-1];
      row.session = index.get(row.date);
      row.skipped = prev ? row.session-prev.session-1 : 0;
      if (prev && !row.skipped) {
        row.leftReturn = row.left/prev.left-1;
        row.rightReturn = row.right/prev.right-1;
        run++;
      } else {
        run = 0;
      }
      row.rolling = {};
      for (const n of windows) {
        row.rolling[n] = run>=n ? moments(rows.slice(i+1-n,i+1)) : {correlation:NaN,beta:NaN,count:run};
        row['corr'+n] = row.rolling[n].correlation;
        row['beta'+n] = row.rolling[n].beta;
      }
      if (run+1 >= bandWindow) {
        const ratios = rows.slice(i+1-bandWindow,i+1).map(r=>r.ratio);
        const avg = mean(ratios), sd = Math.sqrt(ratios.reduce((sum,v)=>sum+(v-avg)**2,0)/(bandWindow-1));
        Object.assign(row,{mean:avg,sd,upper1:avg+sd,lower1:avg-sd,upper2:avg+2*sd,lower2:avg-2*sd,
          z:sd>Number.EPSILON*Math.abs(avg)*bandWindow ? (row.ratio-avg)/sd : NaN});
      }
    });
    const latest = rows.at(-1);
    const visible = rows.filter(row=>row.session>latest.session-range);
    const sample = visible.filter(row=>Number.isFinite(row.leftReturn)&&Number.isFinite(row.rightReturn));
    const overall = moments(sample);
    const gaps = visible.reduce((total,row)=>total+row.skipped,0);
    return {rows:visible,latest,overall,matched:rows.length,first:visible[0]?.date,last:latest?.date,
      gaps, returnStart:sample.length?calendar[sample[0].session-1]:null,returnEnd:sample.at(-1)?.date};
  }
  function normalizeSymbol(value) {
    return value.trim().toUpperCase().replace(/^(BRK|BF)\.([AB])$/, '$1-$2');
  }
  function rollingAxis(values, metric) {
    const low=Math.min(...values), high=Math.max(...values);
    // Keep five distinct two-decimal tick labels even at the correlation limits.
    const padding=Math.max((high-low)*0.06,(0.045-(high-low))/(metric==="corr"?1:2));
    const bottom=metric==='corr'?Math.max(-1,low-padding):low-padding;
    const top=metric==='corr'?Math.min(1,high+padding):high+padding;
    return {bottom,top,ticks:Array.from({length:5},(_,i)=>top-i*(top-bottom)/4)};
  }
  const api={rollingAxis,normalizeSymbol,align,moments,calculate,windows};
  if(typeof module!=='undefined'&&module.exports) module.exports=api;
  else root.relativeMath=api;
})(globalThis);
