"use strict";
const data = window.deskSnapshot;
const byId = id => document.getElementById(id);
const money = n => Number.isFinite(n) ? '$' + n.toFixed(2) : '—';
const pct = n => Number.isFinite(n) ? n.toFixed(2) + '%' : '—';
const signed = (n, unit = '%') => Number.isFinite(n) ? (n >= 0 ? '+' : '−') + Math.abs(n).toFixed(2) + unit : '—';
const tone = n => n >= 0 ? 'up' : 'down';
const safe = v => String(v ?? '—').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const names = {
  AAPL:'Apple', AMD:'Advanced Micro Devices', AMZN:'Amazon', ARM:'Arm Holdings',
  AVGO:'Broadcom', BA:'Boeing', BAC:'Bank of America', CAT:'Caterpillar',
  COIN:'Coinbase', CRM:'Salesforce', CVX:'Chevron', DIA:'Dow Jones Industrial Average ETF',
  DIS:'Walt Disney', FXI:'China Large-Cap ETF', GDX:'Gold Miners ETF', GLD:'Gold Shares',
  GOOGL:'Alphabet (Google)', GS:'Goldman Sachs', HOOD:'Robinhood Markets', HYG:'High Yield Corporate Bond ETF',
  IBIT:'Bitcoin Trust', INTC:'Intel', IWM:'Russell 2000 ETF', JPM:'JPMorgan Chase',
  LLY:'Eli Lilly', MARA:'MARA Holdings', META:'Meta Platforms', MSFT:'Microsoft',
  MSTR:'Strategy (MicroStrategy)', MU:'Micron Technology', NFLX:'Netflix', NVDA:'NVIDIA',
  ORCL:'Oracle', PLTR:'Palantir Technologies', QCOM:'Qualcomm', QQQ:'Nasdaq 100 ETF',
  RSP:'S&P 500 Equal Weight ETF', SLV:'Silver Trust', SMH:'Semiconductor ETF',
  SNOW:'Snowflake', SPY:'S&P 500 ETF', TLT:'20+ Year Treasury Bond ETF', TSLA:'Tesla',
  TSM:'Taiwan Semiconductor (TSMC)', USO:'United States Oil Fund', XBI:'Biotechnology ETF',
  XLB:'Materials ETF', XLC:'Communication Services ETF', XLE:'Energy ETF', XLF:'Financials ETF',
  XLI:'Industrials ETF', XLK:'Technology ETF', XLP:'Consumer Staples ETF', XLU:'Utilities ETF',
  XLV:'Health Care ETF', XLY:'Consumer Discretionary ETF', XOM:'Exxon Mobil'
};
const explorerSymbols = new Set([...Object.keys(data.prices), ...Object.keys(names)]);
const tickerLabel = t => names[t] ? t+' · '+names[t] : t;
const titles = {overview:'Market Overview',opportunities:'Opportunities',charts:'Single Ticker',gamma:'Gamma Exposure',volatility:'Volatility Pricing',bias:'Bias Matrix',sector:'Index & Sector Flow',mag7:'Magnificent 7 Flow',ratios:'Synthetic Ratio Rotations',relative:'Relative Trading',leaders:'Market Cap Leaders',developer:'About the Creator'};
const oppsSelection = {horizon:'All', regime:'All', sort:'discount', ticker:'All'};
const selectedExpiryByTicker = new Map();
const expandedOppTickers = new Set();
let remoteOpportunities = null;
const state = {symbol:'SPY', range:63, priceMode:'Candles', ema:true, vol:30, gammaMode:'Net GEX', gammaRange:'Relevant', gammaTable:'Relevant only', gammaDate:''};
const W=800,H=301,L=10,R=730,T=19,B=272;
const priceRows = () => (route()==='charts' ? remoteTicker.get(state.symbol+'/'+explorerSelection.horizon)?.ohlc :
  route()==='volatility' ? optionSnapshots.get(state.symbol)?.price_history : null) || data.prices[state.symbol];
const gammaRows = () => data.gamma[state.symbol] || [];
const currentGamma = new Map();
const latest = () => gammaRows().at(-1);
const activeGamma = () => state.gammaDate==='live' ? currentGamma.get(state.symbol)||latest() : gammaRows().find(row => row.date === state.gammaDate) || latest();
const daily = rows => (rows.at(-1)[4] / rows.at(-2)[4] - 1) * 100;
const dates = new Intl.DateTimeFormat('en-US',{month:'short',day:'numeric',timeZone:'UTC'});
const datesWithYear = new Intl.DateTimeFormat('en-US',{month:'short',day:'numeric',year:'2-digit',timeZone:'UTC'});
const short = date => dates.format(new Date(date));
const shortYear = date => datesWithYear.format(new Date(date));
const route = () => Object.hasOwn(titles, location.hash.slice(1)) ? location.hash.slice(1) : 'overview';

function artwork() {
  let paths = '';
  for (let row = 0; row < 27; row++) {
    let line = '';
    for (let x = 0; x <= 840; x += 12) {
      const height = 38 * Math.sin(x / 112 + row * .082) + 16 * Math.cos(x / 57 - row * .094);
      const taper = 1 + .45 * Math.sin(x / 173);
      const y = 69 + row * 5.5 + height * taper + .12 * x;
      line += (x ? 'L' : 'M') + x + ',' + y.toFixed(1);
    }
    paths += '<path d="' + line + '" stroke="url(#wire)" opacity="' + (.23 + row * .024) + '"/>';
  }
  return '<svg class="hero-art" aria-hidden="true" viewBox="0 0 800 290" preserveAspectRatio="xMidYMid slice"><defs><linearGradient id="wire"><stop stop-color="var(--wire-start)" stop-opacity="0"/><stop offset=".52" stop-color="var(--wire-mid)"/><stop offset="1" stop-color="var(--wire-end)"/></linearGradient></defs><g fill="none">' + paths + '</g></svg>';
}
function hero(label, title, subtitle, date, detail = false, dateLabel = 'SESSION DATE') {
  const meta=date?'<div class="hero-meta"><strong>'+safe(date)+'</strong><span>'+safe(dateLabel)+'</span></div>':'';
  return '<div class="' + (detail ? 'detail-head ' : '') + 'in"><section class="hero"><div class="hero-light" aria-hidden="true"></div>' + artwork() + '<div><p class="eyebrow">' + label + '</p><h1>' + title + '</h1><p>' + subtitle + '</p></div>'+meta+'</section></div>';
}
function control(key, choices, labels = choices) {
  return choices.map((v,i) => '<button data-key="' + key + '" data-value="' + v + '" aria-pressed="' + (state[key] === v) + '">' + labels[i] + '</button>').join('');
}
function stat(label,value,cls='') {
  return '<div class="stat"><span>' + label + '</span><strong class="' + cls + (/^[+−$\d]/.test(value) ? ' numeric' : '') + '">' + value + '</strong></div>';
}
function card(kicker,title,body,controls='', classes='') {
  return '<section class="card ' + classes + '"><header class="card-head"><div><p class="eyebrow">' + kicker + '</p><h2>' + title + '</h2></div><div class="controls">' + controls + '</div></header>' + body + '</section>';
}
function spark(rows, ch) {
  const values = rows.map(r => r[4]), min = Math.min(...values), max = Math.max(...values);
  const points = values.map((v,i) => [i*72/(values.length-1||1),24-(v-min)/(max-min||1)*21].join(',')).join(' ');
  return '<svg aria-hidden="true" viewBox="0 0 72 26"><polyline points="' + points + '" fill="none" stroke="' + (ch>=0?'var(--green)':'var(--red)') + '" stroke-width="1.25" opacity=".85"/></svg>';
}
const coreAssets = [
  ['SPY','S&P 500','Large-cap core benchmark'],
  ['QQQ','Nasdaq 100','Tech growth benchmark'],
  ['IWM','Russell 2000','Small-cap value benchmark'],
  ['GLD','Gold Trust','Safe haven and debasement hedge'],
  ['TLT','20Y Treasury','Duration and real yields'],
  ['IBIT','Bitcoin Trust','High-beta liquidity'],
  ['USO','Crude Oil','Energy and inflation input costs']
];
const megaCaps = [
  ['NVDA','Nvidia','Accelerated computing and AI hardware'],
  ['AAPL','Apple','Consumer ecosystem and devices'],
  ['MSFT','Microsoft','Enterprise cloud and AI'],
  ['AMZN','Amazon','E-commerce and AWS cloud'],
  ['GOOGL','Alphabet','Search, YouTube and Gemini'],
  ['META','Meta Platforms','Social media and AI'],
  ['TSLA','Tesla','Autonomy and electric mobility']
];
const breadthPairs = [
  ['SPY/RSP','Market Breadth','Cap-weighted vs. equal-weight'],
  ['QQQ/RSP','Tech Breadth','Tech beta vs. broad market'],
  ['IWM/QQQ','Small vs. Tech','Small-cap vs. mega-cap tech']
];
function overviewSection(title, subtitle, markup, type) {
  return '<section class="overview-section in"><header class="overview-heading"><h2>'+title+'</h2><span>'+subtitle+'</span></header><div class="'+type+'">'+markup+'</div></section>';
}
function freshnessLabel(meta, fallbackDate, compact = false) {
  const status={current:'Current',intraday:'Live',saved:'Saved',stale:'Stale',estimated:'Estimate',unavailable:'Unavailable'}[meta?.status]||'Saved';
  const timestamp=meta?.as_of||meta?.fetched_at||fallbackDate;
  const datePart=timestamp?(compact?short(timestamp.slice(0,10)):timestamp.slice(0,10)):'';
  return status+(datePart?' · '+datePart:'');
}
function overviewQuote([ticker,name,description], group) {
  const m = data.overview.assets[ticker];
  if (!m) return '<article class="card"><h3>'+ticker+'</h3><p>Snapshot unavailable</p></article>';
  const metric = (label,value) => '<span><span>'+label+'</span><b class="overview-num '+tone(value)+'">'+signed(value)+'</b></span>';
  const footer = (group!=='macro'?metric('ATH DD',m.drawdown):'')+metric('5D',m.week)+(group!=='index'?metric('20D',m.month):'');
  const id='quote-'+ticker;
  const fallbackDate=data.prices[ticker].at(-1)?.[0];
  return '<article class="overview-flip"><div class="overview-flip-inner">'
    +'<button class="card overview-quote overview-front" data-flip="open" aria-controls="'+id+'" aria-expanded="false" aria-label="'+ticker+' '+money(m.close)+', '+signed(m.day)+' today. Show details">'
    +'<span class="overview-quote-head"><b>'+ticker+'</b><span class="overview-num '+tone(m.day)+'">'+signed(m.day)+'</span></span>'
    +'<span class="overview-name" title="'+safe(name+' · '+freshnessLabel(m.freshness,fallbackDate)+' ('+(m.freshness?.source||'bundled_snapshot')+')')+'">'+name+' · '+safe(freshnessLabel(m.freshness,fallbackDate,true))+'</span><span class="overview-price"><strong class="overview-num">'+money(m.close)+'</strong><span class="overview-spark" title="5-day trend"><span>5D</span>'+spark(remoteSparks[ticker]?.map(close=>[null,null,null,null,close])||data.prices[ticker].slice(-6),m.week)+'</span></span></button>'
    +'<div class="card overview-quote overview-back" id="'+id+'" inert><div class="overview-quote-head"><b>'+ticker+'</b><button class="flip-close" data-flip="close" aria-label="Close '+ticker+' details">↶</button></div>'
    +'<div class="overview-metrics">'+footer+'</div>'
    +(group==='mega'?'<div class="overview-signal">'+safe(m.status)+'</div>':'<div class="overview-description">'+description+'</div>')
    +'<button class="flip-chart" data-chart-symbol="'+ticker+'">Price chart ↗</button></div></div></article>';
}
function breadthCard([pair,title,subtitle], m = data.overview.ratios[pair], precision = 2) {
  if (!m) return card(pair,title,'<p>Ratio snapshot unavailable</p>');
  const position = Math.max(0,Math.min(100,(m.z+2)/4*100));
  const bandNote = m.z>2?' · Above upper band':m.z< -2?' · Below lower band':'';
  const meter = Number.isFinite(m.z) ? '<div class="breadth-scale"><div class="breadth-track"><span style="--position:'+position+'%"></span></div><div><span>−2σ</span><span>0σ</span><span>+2σ</span></div></div>' : '';
  return card(pair,title,'<p>'+subtitle+' · '+safe(freshnessLabel(m.freshness))+'</p><div class="breadth-value"><strong class="overview-num">'+m.close.toFixed(precision)+'</strong><span class="overview-num amber">'+signed(m.z,'σ')+bandNote+'</span></div>'
    +meter+'<div class="breadth-status"><strong>'+safe(m.state)+'</strong><span class="overview-num '+tone(m.week)+'">5D '+signed(m.week)+'</span></div><p>'+safe(m.action)+'</p>');
}
function marketOverview() {
  const notice=marketNarrativeNotice?'<p class="vol-source-note">'+safe(marketNarrativeNotice)+'</p>':'';
  return notice+overviewSection('Core Equities & Macro Benchmarks','Session closes and momentum',coreAssets.map((entry,i)=>overviewQuote(entry,i<3?'index':'macro')).join(''),'overview-quotes')
    +overviewSection('The Magnificent 7','Momentum and technical signals',megaCaps.map(entry=>overviewQuote(entry,'mega')).join(''),'overview-quotes')
    +overviewSection('Quantitative Regime & Breadth Ratios','50-day z-score and relative momentum',breadthPairs.map(pair=>breadthCard(pair)).join(''),'overview-breadth');
}
function plotFrame(label, grid, marks, xLabels, hover = false, stretch = false, height = H) {
  const bottom = height - (H - B);
  return '<div class="chart"><svg class="draw" ' + (hover ? 'tabindex="0" ' : '') + 'role="img" aria-label="' + label + '" viewBox="0 0 '+W+' '+height+'"' + (stretch ? ' preserveAspectRatio="none"' : '') + '>' + grid + marks + xLabels + (hover ? '<line id="cross" class="hover-line" y1="'+T+'" y2="'+bottom+'" visibility="hidden"/><circle id="cross-dot" r="4" fill="var(--amber)" visibility="hidden"/>' : '') + '</svg><div class="tooltip" hidden></div></div>';
}
function scale(values, bottom = B) {
  const lo=Math.min(...values), hi=Math.max(...values), pad=(hi-lo)*.08||1;
  const min=lo-pad,max=hi+pad;
  return {y:v=>bottom-(v-min)/(max-min)*(bottom-T), ticks:Array.from({length:5},(_,i)=>max-i*(max-min)/4)};
}
function grid(y,ticks,format,showLines=true) {
  return ticks.map(v=>(showLines?'<line x1="'+L+'" x2="'+R+'" y1="'+y(v)+'" y2="'+y(v)+'" stroke="var(--grid-line)" stroke-dasharray="2 4"/>':'')+'<text x="'+(R+8)+'" y="'+(y(v)+4)+'">'+format(v)+'</text>').join('');
}
function axis(rows,x,format) {
  const indices=[0,Math.floor((rows.length-1)/3),Math.floor((rows.length-1)*2/3),rows.length-1];
  return indices.map((i,j)=>'<text x="'+x(i)+'" y="292" text-anchor="'+(j===0?'start':j===3?'end':'middle')+'">'+format(rows[i])+'</text>').join('');
}
function line(values,x,y) {
  return values.map((v,i)=>(i?'L':'M')+x(i).toFixed(2)+','+y(v).toFixed(2)).join('');
}
function smoothLine(values,x,y) {
  if(values.length<3) return line(values,x,y);
  const pts=values.map((v,i)=>({x:x(i),y:y(v)}));
  const slopes=pts.slice(1).map((p,i)=>{
    const dx=p.x-pts[i].x;
    return dx?(p.y-pts[i].y)/dx:0;
  });
  const tangents=pts.map((_,i)=>{
    if(i===0) return slopes[0];
    if(i===pts.length-1) return slopes[i-1];
    const a=slopes[i-1], b=slopes[i];
    return a*b<=0?0:2*a*b/(a+b);
  });
  return pts.slice(1).reduce((d,b,i)=>{
    const a=pts[i], h=(b.x-a.x)/3;
    return d+'C'+(a.x+h).toFixed(2)+','+(a.y+tangents[i]*h).toFixed(2)+' '
      +(b.x-h).toFixed(2)+','+(b.y-tangents[i+1]*h).toFixed(2)+' '
      +b.x.toFixed(2)+','+b.y.toFixed(2);
  },'M'+pts[0].x.toFixed(2)+','+pts[0].y.toFixed(2));
}
let hoverSeries;
function priceChart() {
  const all=priceRows(), r=all.slice(-state.range), last=r.at(-1);
  const ema=all.reduce((out,row,i)=>{out.push(i ? out[i-1]+2/21*(row[4]-out[i-1]) : row[4]);return out;},[]).slice(-r.length);
  const closes=r.map(row=>row[4]), values=state.priceMode==='Candles' ? r.flatMap(row=>[row[2],row[3]]) : closes;
  const {y,ticks}=scale(state.ema ? values.concat(ema) : values);
  const step=(R-L)/r.length, x=i=>L+step*(i+.5), bw=Math.max(1,step*.61);
  const maxVolume=Math.max(...r.map(row=>row[5]),1);
  let marks=r.map((row,i)=>'<rect x="'+(x(i)-bw/2)+'" y="'+(B-row[5]/maxVolume*31)+'" width="'+bw+'" height="'+(row[5]/maxVolume*31)+'" fill="'+(row[4]>=row[1]?'var(--green)':'var(--red)')+'" opacity=".21"/>').join('');
  if(state.priceMode==='Candles'){
    marks+=r.map((row,i)=>{
      const [,o,h,l,c]=row, color=c>=o?'var(--green)':'var(--red)';
      return '<line x1="'+x(i)+'" x2="'+x(i)+'" y1="'+y(h)+'" y2="'+y(l)+'" stroke="'+color+'"/><rect x="'+(x(i)-bw/2)+'" y="'+y(Math.max(o,c))+'" width="'+bw+'" height="'+Math.max(1,Math.abs(y(o)-y(c)))+'" rx=".5" fill="'+color+'"/>';
    }).join('');
  } else {
    const curve=line(closes,x,y);
    marks+='<defs><linearGradient id="area" x1="0%" y1="0%" x2="0%" y2="100%" gradientUnits="objectBoundingBox"><stop stop-color="var(--amber)" stop-opacity=".24"/><stop offset="1" stop-color="var(--amber)" stop-opacity="0"/></linearGradient></defs><path d="'+curve+'L'+x(r.length-1)+','+B+'L'+x(0)+','+B+'Z" fill="url(#area)"/><path d="'+curve+'" fill="none" stroke="var(--amber)" stroke-width="2"/>';
  }
  if(state.ema) marks+='<path d="'+line(ema,x,y)+'" fill="none" stroke="var(--amber)" opacity=".8" stroke-width="1.35"/>';
  hoverSeries={size:r.length,x,y:i=>y(r[i][4]),text:i=>{const [date,o,h,l,c,v]=r[i];return date+' · '+money(c)+'<br>O '+money(o)+'　H '+money(h)+'　L '+money(l)+'<br>Volume '+v.toLocaleString('en-US');}};
  return card('Daily OHLC',''+state.symbol+' price action',
    plotFrame(state.symbol+' price history. Use left and right arrow keys to inspect sessions.',grid(y,ticks,money),marks,axis(r,x,row=>short(row[0])),true)
    +'<div class="chart-note"><span>'+money(last[4])+' close · '+r.length+' sessions</span><span>'+(state.ema?'● EMA 20 · ':'')+'Volume</span></div>',
    control('range',[21,63,126,252],['1M','3M','6M','1Y'])+control('priceMode',['Candles','Line'])+control('ema',[true],['EMA 20']),'in');
}
function returns(rows) {
  return rows.slice(1).map((row,i)=>row[4]/rows[i][4]-1);
}
function hv(r) {
  if(r.length<2) return NaN;
  const avg=r.reduce((a,b)=>a+b,0)/r.length;
  return Math.sqrt(r.reduce((sum,v)=>sum+(v-avg)**2,0)/(r.length-1)*252)*100;
}
function cleanHv(r) {
  const median=values=>{const sorted=[...values].sort((a,b)=>a-b), mid=Math.floor(sorted.length/2);return sorted.length%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2;};
  const center=median(r), sigma=1.4826*median(r.map(v=>Math.abs(v-center))) || hv(r)/(Math.sqrt(252)*100);
  return hv(r.map(v=>Math.min(center+3*sigma,Math.max(center-3*sigma,v))));
}
function volChart(snapshot) {
  const rows=priceRows(), changes=returns(rows), n=state.vol;
  const history=rows.slice(n).map((row,i)=>[row[0],hv(changes.slice(i,i+n))]).slice(-126);
  const g=latest(), iv=snapshot?.chains[0]?.ATM_IV??g?.current_iv;
  const matching=Number.isFinite(iv)&&Boolean(snapshot||g?.date===history.at(-1)[0]);
  const values=history.map(row=>row[1]),{y,ticks}=scale(matching ? values.concat(iv) : values);
  const x=i=>L+(R-L)*i/(history.length-1);
  let marks='<path d="'+line(values,x,y)+'" fill="none" stroke="var(--text)" stroke-width="2"/>';
  if(matching) marks+='<line x1="'+L+'" x2="'+R+'" y1="'+y(iv)+'" y2="'+y(iv)+'" stroke="var(--iv)" stroke-dasharray="5 5"/>';
  hoverSeries={size:history.length,x,y:i=>y(values[i]),text:i=>history[i][0]+' · '+n+'D HV '+pct(values[i])};
  return card('Annualized volatility',state.symbol+' realized volatility',
    plotFrame('Realized volatility history. Use left and right arrow keys to inspect sessions.',grid(y,ticks,pct),marks,axis(history,x,row=>short(row[0])),true)
    +'<div class="chart-note"><span class="vol-primary">● '+n+'D realized volatility</span><span>'+(matching ? (snapshot?'┄ Fetched options IV reference':'┄ Same-session IV reference') : '126 sessions')+'</span></div>',
    control('vol',[10,20,30,60,252],['10D','20D','30D','60D','1Y']),'in');
}
const gammaDistance = (strike, spot) => spot > 0 && Number.isFinite(strike) ? (strike / spot - 1) * 100 : NaN;
const gammaMoney = (amount, unit) => Number.isFinite(amount) ? (amount < 0 ? '−' : '+') + '$' + Math.abs(amount).toFixed(unit === 'B' ? 2 : 1) + unit : '—';
const contracts = value => Number.isFinite(value) ? value.toLocaleString('en-US') : '—';
const gammaLevels = g => [
  ['Spot',g.spot_price,'var(--text)'],
  ['Call wall',g.call_wall,'var(--green)'],
  ['Put wall',g.put_wall,'var(--red)'],
  ['Zero gamma',reportedZeroGamma(g),'var(--amber)']
];
function gammaSource(g) {
  if(g.source) return g.source;
  return Object.hasOwn(g,'timestamp')&&!Object.hasOwn(g,'current_iv')&&!Object.hasOwn(g,'iv_percentile')
    ? 'simulated_ohlcv' : 'legacy_unverified';
}
function reportedZeroGamma(g) {
  const level=g.zero_gamma_level, status=g.zero_gamma_status;
  if(!Number.isFinite(level)||level<=0||(status&&status!=='crossing_found')) return null;
  if(!status&&level===g.spot_price&&gammaSource(g)!=='simulated_ohlcv') return null;
  return level;
}
function gammaSourceLabel(g) {
  const source=gammaSource(g);
  if(source==='simulated_ohlcv') return 'Simulated from price history';
  if(source==='yfinance_options_chain') return g.volume_fallback_contracts>0
    ? 'Yahoo Finance options chain · includes volume proxy' : 'Yahoo Finance options chain';
  return 'Legacy snapshot · source unverified';
}
function gammaContractLabel(g) {
  const source=gammaSource(g);
  return source==='yfinance_options_chain'?'Open interest':source==='simulated_ohlcv'?'Simulated contracts':'Saved contracts';
}
function savedStrikes(g) {
  return Object.entries(g?.strikes || {}).map(([key, row]) => ({...row, strike:Number(key)}))
    .filter(row => Number.isFinite(row.strike)).sort((a,b)=>a.strike-b.strike);
}
function gammaFilters(g) {
  const symbols = [...new Set([...explorerSymbols,...Object.keys(data.gamma),state.symbol])].sort();
  const tickerOptions = symbols.map(t=>'<option '+(t===state.symbol?'selected ':'')+'value="'+safe(t)+'">'+safe(tickerLabel(t))+'</option>').join('');
  const latestOption=currentGamma.has(state.symbol)?'<option value="live" '+(state.gammaDate==='live'?'selected':'')+'>Latest calculation</option>':'';
  const sessions = latestOption+[...gammaRows()].reverse().map(row=>'<option '+(row.date===state.gammaDate||(!state.gammaDate&&row.date===g?.date)?'selected ':'')+'value="'+safe(row.date)+'">'+safe(row.date)+' · '+safe(gammaSourceLabel(row))+'</option>').join('');
  return '<div class="vol-toolbar controls gamma-filters"><label>Underlying <select id="gamma-symbol">'+tickerOptions+'</select></label><label>Session <select id="session" '+(sessions?'':'disabled')+'>'+(sessions||'<option>Unavailable</option>')+'</select></label><button id="gamma-recalculate">Recalculate GEX</button><span role="status" class="muted"></span></div>';
}
function gammaSummary(g) {
  const history = gammaRows();
  const previous = history.filter(row=>row.date<g.date).at(-1);
  const prev = previous&&gammaSource(g)==='yfinance_options_chain'&&gammaSource(previous)===gammaSource(g)?previous:null;
  const keys = ['spot_price','call_wall','put_wall','zero_gamma_level'];
  const levels = gammaLevels(g).map(([label,value,color],i)=>{
    const distance = i&&Number.isFinite(value) ? signed(gammaDistance(value,g.spot_price)) : '';
    const priorValue=prev&&(i===3?reportedZeroGamma(prev):prev[keys[i]]);
    const missingReason=i===3&&!Number.isFinite(value)
      ? g.zero_gamma_status==='no_crossing'?'No crossing in modeled range'
        : g.zero_gamma_status==='insufficient_data'?'Insufficient two-sided options data':'Unavailable'
      : '';
    return '<div class="gamma-kpi"><small>'+label+'</small><strong>'+money(value)+'</strong>'
      +(distance?'<span class="gamma-distance" style="color:'+color+'">'+distance+' vs. spot</span>':'')
      +(missingReason?'<small>'+missingReason+'</small>':'')
      +(Number.isFinite(priorValue)?'<small>Prev. '+money(priorValue)+'</small>':'')+'</div>';
  });
  const net = g.total_net_gex_billions;
  levels.push('<div class="gamma-kpi"><small>Estimated net GEX</small><strong class="'+tone(net)+'">'+gammaMoney(net,'B')+'</strong><small>'+safe(g.regime_short)+'</small>'
    +(prev?'<small>Session change '+gammaMoney(net-prev.total_net_gex_billions,'B')+'</small>':'')+'</div>');
  return '<section class="gamma-kpis in" aria-label="Key gamma levels">'+levels.join('')+'</section>';
}
const optionSnapshots = new Map();
const volSelection = {rawSkew:false,itmWings:false,range:'Auto',filter:'High OI benchmarks', expiry:'', front:'', back:''};
let volMessage = '';
const formatFactor = n => Number.isFinite(n) ? n.toFixed(2)+'×' : '—';
function formatMove(move,spot) {
  if(!Number.isFinite(move)||move<0) return '—';
  const label='±'+money(move);
  if(!Number.isFinite(spot)||spot<=0) return label;
  const cents=Math.round(spot*100), change=Math.round(move*100);
  return label+' · '+money(Math.max(0,cents-change)/100)+' – '+money((cents+change)/100);
}
const termTenor = row => row.Benchmark_Tenor || row.Structure || '—';
const expiryPattern = /^\d{4}-\d{2}-\d{2}$/;
const termOrder = (a,b) => a.DTE-b.DTE || a.Expiration.localeCompare(b.Expiration);
function optionSnapshot(payload) {
  const ticker=typeof payload?.ticker==='string'?payload.ticker.toUpperCase():'';
  if(!Object.hasOwn(data.prices,ticker)||!Array.isArray(payload.term_chains)) throw new Error('Choose a Volatility Pricing response for a ticker in this preview.');
  const chains=payload.term_chains.filter(r=>r&&typeof r.Expiration==='string'&&expiryPattern.test(r.Expiration)&&Number.isFinite(r.DTE)&&r.DTE>=0&&Number.isFinite(r.ATM_IV)&&r.ATM_IV>0).sort(termOrder);
  if(!chains.length) throw new Error('That response has no valid expiration chains.');
  let snapshot=optionSnapshots.get(ticker);
  if(!snapshot||snapshot.chains!==chains) snapshot={...payload,chains,smiles:new Map()};
  if(payload.smile?.expiration&&chains.some(row=>row.Expiration===payload.smile.expiration)) snapshot.smiles.set(payload.smile.expiration,payload.smile);
  optionSnapshots.set(ticker,snapshot);
  resetVolSelections();
  state.symbol=ticker;
  volSelection.expiry=snapshot.smiles.keys().next().value||chains[0].Expiration;
  volMessage='Loaded options response for '+ticker+'.';
}
function addSmileSnapshot(payload) {
  const ticker=typeof payload?.ticker==='string'?payload.ticker.toUpperCase():'';
  const snapshot=optionSnapshots.get(ticker), smile=payload?.smile;
  if(!snapshot||!smile||!snapshot.chains.some(r=>r.Expiration===smile.expiration)) throw new Error('Load the matching ticker’s term response before importing this smile.');
  resetVolSelections();
  snapshot.smiles.set(smile.expiration,smile);
  state.symbol=ticker;
  volSelection.expiry=smile.expiration;
  volMessage='Loaded '+ticker+' smile for '+smile.expiration+'.';
}
function resetVolSelections() {
  Object.assign(volSelection,{rawSkew:false,itmWings:false,range:'Auto',expiry:'',front:'',back:''});
  volMessage='';
}
function optionFetchTime(timestamp) {
  if(!timestamp||!Number.isFinite(Date.parse(timestamp))) return 'unavailable';
  return new Intl.DateTimeFormat('en-US',{timeZone:'America/New_York',year:'numeric',month:'short',day:'numeric',hour:'numeric',minute:'2-digit',second:'2-digit',timeZoneName:'short'}).format(new Date(timestamp));
}
function volControls() {
  const symbols=[...new Set([...explorerSymbols,...Object.keys(data.prices),state.symbol])].sort();
  return '<div class="vol-toolbar controls"><label>Underlying <select id="vol-symbol">'
    +symbols.map(t=>'<option value="'+safe(t)+'" '+(state.symbol===t?'selected':'')+'>'+safe(tickerLabel(t))+'</option>').join('')
    +'</select></label><button id="vol-refresh">Refresh options</button>'
    +'<span class="muted" role="status">'+safe(volMessage||(optionSnapshots.has(state.symbol)?'Options loaded':'Saved data preview'))+'</span></div>';
}
function volBaseline(snapshot) {
  const rows=priceRows(), r=returns(rows), saved=latest();
  const clean=snapshot?snapshot.clean_hv:r.length>=30?cleanHv(r.slice(-30)):null;
  const annual=snapshot?snapshot.hv_1y:r.length>=252?hv(r.slice(-252)):null;
  const implied=snapshot?snapshot.chains[0]?.ATM_IV:saved?.current_iv;
  const ivStats=snapshot?.iv_stats?.iv_tenor_days===30?snapshot.iv_stats:{};
  const comparison=snapshot?.iv_hv_comparison||{};
  return {clean,annual,implied,ivStats,spread:comparison.spread_pp,ratio:comparison.ratio,
    iv30:comparison.iv_30d,historyDate:comparison.history_date};
}
function ivRegime(n) {
  const regimes={
    cherry:['IV above most realized-vol observations','high'],
    amber:['IV above the realized-vol median','above'],
    mint:['IV below most realized-vol observations','low'],
    sky:['IV below the realized-vol median','below'],
    slate:['IV near the realized-vol median','neutral']
  };
  const style=!Number.isFinite(n)?'':n>=80?'cherry':n>=60?'amber':n<=20?'mint':n<=40?'sky':'slate';
  const [label,tone]=regimes[style]||['IV comparison unavailable','neutral'];
  return {label,tone};
}
function frontIvDetails(front) {
  if(!front) return '<small>Front expiry unavailable</small>';
  const days=front.Remaining_Days??front.DTE;
  const minutes=Math.ceil(days*1440);
  const time=!Number.isFinite(days)?'':days<=0?'Expired':minutes<60?minutes+'m left':
    minutes<1440?Math.floor(minutes/60)+'h '+minutes%60+'m left':Math.floor(minutes/1440)+'d '+Math.floor(minutes%1440/60)+'h left';
  const call=front.Call_IV, put=front.Put_IV;
  const gap=Number.isFinite(call)&&Number.isFinite(put)?Math.abs(call-put):null;
  const warning=gap!==null&&Math.round(gap*100)>=500?'<small class="amber">Wide IV gap: '+gap.toFixed(2)+' pp</small>':'';
  return '<small>Expiry '+safe(front.Expiration)+(time?' &middot; '+time:'')+'</small>'
    +'<small>Call '+pct(call)+' &middot; Put '+pct(put)+'</small>'+warning;
}
function volKpis(snapshot, baseline) {
  const {clean,implied,ivStats,spread,ratio,iv30,historyDate}=baseline;
  const percentile=ivStats.iv_vs_rv_percentile??ivStats.iv_percentile;
  const regime=ivRegime(percentile);
  const low=ivStats.rv_lookback_low??ivStats.iv_52w_low, high=ivStats.rv_lookback_high??ivStats.iv_52w_high;
  const range=Number.isFinite(low)&&Number.isFinite(high)?'Historical RV range '+pct(low)+' – '+pct(high):'';
  const sample=Number.isFinite(ivStats.rv_sample_count)?' · '+ivStats.rv_sample_count+' observations':' · up to 252 observations';
  const term=snapshot?.term_regime;
  const termTone=term?.style==='mint'?'low':term?.style==='cherry'?'high':'neutral';
  const tile=(label,value,detail,tone='neutral')=>'<div class="gamma-kpi vol-kpi" data-regime="'+tone+'"><small>'+label+'</small><div class="vol-kpi-value">'+value+'</div><div class="vol-kpi-details">'+detail+'</div></div>';
  const tiles=[
    tile('Spot price','<strong>'+money(snapshot?.spot_price??priceRows().at(-1)[4])+'</strong>','<small>'+state.symbol+' · '+(snapshot?'Options response':'Saved close')+'</small>'),
    tile('30D IV vs. 21-session RV','<strong class="vol-regime-text">'+(Number.isFinite(percentile)?pct(percentile):'Unavailable')+'</strong><small>Percentile vs. historical RV</small>',
      '<span class="vol-regime-pill">'+safe(regime.label)+'</span><small>30D IV '+pct(iv30)+' &middot; 21-session RV '+pct(ivStats.latest_rv_21d)+'</small>'
      +'<small>RV history'+sample+'</small>'+(range?'<small>'+range+'</small>':''),regime.tone),
    tile(snapshot?'Front ATM IV':'Saved implied volatility','<strong>'+pct(implied)+'</strong>',snapshot?frontIvDetails(snapshot.chains[0]):'<small>'+safe(latest()?.date||'No IV snapshot')+'</small>'),
    tile('30D IV − 30-session clean HV','<strong>'+signed(spread,' pp')+'</strong><small>30 calendar days IV '+pct(iv30)+'</small>',
      '<small>Trailing clean HV '+pct(clean)+(historyDate?' through '+safe(historyDate):'')+'</small><small>30D IV / clean HV '+formatFactor(ratio)+'</small>'),
    tile('Term structure regime','<strong class="vol-regime-text vol-term-value">'+safe(term?.name||'—')+'</strong>',
      '<small>'+safe(term?.description||'Requires expiry-level IV')+'</small>',termTone)
  ];
  return '<section class="vol-kpis in" aria-label="Volatility metrics">'+tiles.join('')+'</section>';
}
function volUnavailable(text) {
  return '<div class="vol-empty">'+text+'</div>';
}
function volCurve(series, references, label, options={}) {
  const points=series.flatMap(item=>item.points);
  if(!points.length) return volUnavailable('No valid points in this options response.');
  const {spot,move,atm,markers=[],term=false,strikeRange}=options;
  const W=800,H=options.skew?240:301,L=10,R=730,T=19,B=H-29;
  const finiteRefs=references.filter(r=>Number.isFinite(r.value)&&r.value>0);
  const otmFitted=series.filter(item=>!item.scatter&&!item.faint).flatMap(item=>item.points);
  const itmFitted=options.itmWings?series.filter(item=>!item.scatter&&item.faint).flatMap(item=>item.points):[];
  const fitted=otmFitted.length?otmFitted:series.filter(item=>!item.scatter).flatMap(item=>item.points);
  const core=fitted.length?fitted:points;
  const anchors=[...core.map(p=>p.x),...markers.map(p=>p.x),...(options.tenors||[])];
  if(Number.isFinite(spot)&&spot>0) anchors.push(spot);
  const [low,high]=strikeRange||[Math.min(...anchors),Math.max(...anchors)];
  const pad=strikeRange?(options.skew?((high-low)*.012||1):0):((high-low)*.045||1);
  const sx=v=>L+(R-L)*(v-low+pad)/(high-low+2*pad);
  const inRange=point=>point.x>=low&&point.x<=high;
  const visible=points.filter(inRange);
  const visibleMarkers=markers.filter(inRange);
  const coreVals=[...core.filter(inRange).map(p=>p.y),...finiteRefs.map(r=>r.value),...visibleMarkers.map(p=>p.y)].filter(Number.isFinite);
  const coreMax=coreVals.length?Math.max(...coreVals):30;
  const itmVals=itmFitted.filter(inRange).map(p=>p.y).filter(v=>Number.isFinite(v)&&v<=Math.max(coreMax*2.0,coreMax+25));
  const scatterCap=options.skew&&!options.rawSkew?Math.max(coreMax*1.45,coreMax+12):Infinity;
  const plotScatter=visible.filter(p=>Number.isFinite(p.y)&&p.y<=scatterCap).map(p=>p.y);
  const vals=[...(plotScatter.length?plotScatter:coreVals),...coreVals,...itmVals];
  const safeVals=vals.length?vals:[0,30];
  const rawLo=Math.min(...safeVals), rawHi=Math.max(...safeVals), span=Math.max(rawHi-rawLo,4);
  const yStep=[0.5,1,2,2.5,5,10,15,20,25,50].find(s=>span/s<=5)||Math.ceil(span/4);
  const bottom=Math.max(0,Math.floor(Math.max(0,rawLo-span*.08)/yStep)*yStep);
  const top=Math.ceil((rawHi+span*.12)/yStep)*yStep;
  const y=v=>B-(v-bottom)*(B-T)/Math.max(1e-6,top-bottom);
  const ticks=[];
  for(let v=top;v>=bottom-1e-6;v-=yStep) ticks.push(Number(v.toFixed(4)));
  const id=options.plotId||(term?'term-plot':'smile-plot');
  const xy=p=>sx(p.x).toFixed(2)+','+y(p.y).toFixed(2);
  const text=(x,y,label,anchor='start',color='var(--muted)',compact=false)=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" style="fill:'+color+(compact?';font-size:7px':'')+'">'+safe(label)+'</text>';
  let under='';
  if(Number.isFinite(spot)&&Number.isFinite(move)&&move>0){
    const left=Math.max(L,sx(spot-move)), right=Math.min(R,sx(spot+move));
    if(right>left) under+='<rect x="'+left+'" y="'+T+'" width="'+(right-left)+'" height="'+(B-T)+'" fill="var(--iv)" opacity=".09"><title>One-standard-deviation expected move</title></rect>';
  }
  if(Number.isFinite(atm)){
    for(const item of series.filter(s=>!s.scatter&&!s.faint)){
      item.points.slice(1).forEach((right,i)=>{
        const left=item.points[i], segments=[left,right];
        if((left.y-atm)*(right.y-atm)<0) segments.splice(1,0,{x:left.x+(right.x-left.x)*(atm-left.y)/(right.y-left.y),y:atm});
        segments.slice(1).forEach((b,j)=>{
          const a=segments[j];
          under+='<path d="M'+xy(a)+'L'+xy(b)+'V'+y(atm)+'H'+sx(a.x)+'Z" fill="'+item.color+'" opacity=".12"/>';
        });
      });
    }
  }
  let ink=finiteRefs.map(r=>'<path d="M'+L+','+y(r.value)+'H'+R+'" stroke="'+r.color+'" stroke-dasharray="'+r.dash+'" opacity=".8"/>').join('');
  if(Number.isFinite(spot)&&spot>0) ink+='<path d="M'+sx(spot)+','+T+'V'+B+'" stroke="var(--muted)" stroke-dasharray="4 4"/>';
  const dot=(p,item)=>{
    const color=p.color||item.color;
    const detail=p.detail||p.label+' · '+pct(p.y);
    return '<circle class="vol-point'+(item.faint?' muted-wing':'')+'" cx="'+sx(p.x)+'" cy="'+y(p.y)+'" r="'+(p.radius||item.radius||3)+'" fill="'+color+'"'
      +(p.outline?' stroke="var(--text)" stroke-width=".85"':'')+(item.scatter?' opacity=".34"':' tabindex="0" aria-label="'+safe(detail)+'"')
      +' data-vol-tip="'+safe(detail)+'"></circle>';
  };
  const dots=series.filter(s=>s.scatter).flatMap(item=>item.points.filter(inRange).map(p=>dot(p,item))).join('');
  if(!options.skew) ink+=dots;
  ink+=series.filter(s=>!s.scatter&&s.points.length).map(item=>{
    let path='M'+xy(item.points[0]);
    item.points.slice(1).forEach(p=>{path+=(p.gapBefore?'M':'L')+xy(p);});
    return '<path d="'+path+'" fill="none" stroke="'+item.color+'" stroke-width="'+(item.faint?1.2:2.3)+'" opacity="'+(item.faint ? .32:1)+'"/>'
      +(term||options.skew&&!item.faint?item.points.filter(p=>!p.guide&&inRange(p)).map(p=>dot(p,item)).join(''):'');
  }).join('');
  if(options.skew) ink+=dots;
  const atmMarker=visibleMarkers.find(p=>p.label.startsWith('ATM'));
  const putWingMarker=visibleMarkers.find(p=>p.label.startsWith('25ΔP'));
  const placedMarkers=visibleMarkers.map(p=>{
    const isPutWing=options.skew&&p.label.startsWith('25ΔP');
    const isCallWing=options.skew&&p.label.startsWith('25ΔC');
    const isAtm=options.skew&&p.label.startsWith('ATM');
    let anchor='middle', lx=sx(p.x), ly=y(p.y)-11, marker=p;
    if(isPutWing){
      anchor='start'; lx=sx(p.x)+6; ly=y(p.y)-10; marker={...p,radius:3.5};
    } else if(isCallWing){
      anchor='middle'; lx=sx(p.x); ly=y(p.y)+15; marker={...p,radius:3.5};
    } else if(isAtm){
      const py=y(p.y);
      const putHigher=putWingMarker&&putWingMarker.y>p.y+1;
      anchor='middle'; lx=sx(p.x);
      ly=py>B-24?py-14:(putHigher?(options.itmWings?py+23:py+16):py+15);
    } else if(p.direction){
      anchor=p.direction<0?'end':'start'; lx=sx(p.x)+p.direction*12; ly=y(p.y)+4;
    }
    ly=Math.max(T+10,Math.min(B-6,ly));
    const w=Math.max(18,marker.label.length*5.2);
    const x0=anchor==='end'?lx-w:anchor==='start'?lx:lx-w/2;
    const x1=x0+w;
    return {p,marker,anchor,lx,ly,x0,x1};
  }).sort((a,b)=>a.ly-b.ly);
  for(let i=1;i<placedMarkers.length;i++){
    const prev=placedMarkers[i-1], cur=placedMarkers[i];
    const hOverlap=cur.x0<prev.x1+4&&prev.x0<cur.x1+4;
    if(hOverlap&&cur.ly-prev.ly<11){
      if(prev.ly+11<=B-6) cur.ly=prev.ly+11;
      else prev.ly=Math.max(T+10,cur.ly-11);
    }
  }
  ink+=placedMarkers.map(({marker,anchor,lx,ly})=>dot(marker,marker)+text(lx,ly,marker.label,anchor,marker.color,options.skew)).join('');
  const gridLines=grid(y,ticks,v=>v.toFixed(1)+'%',true);
  const refs=finiteRefs.map((r,i)=>text(R-4,y(r.value)+(i%2?12:-5),r.label+' '+pct(r.value),'end',r.color)).join('');
  const spotText=Number.isFinite(spot)&&spot>0?text(sx(spot),T-5,'Spot '+money(spot),'middle'):'';
  const dteStep=[1,2,5,10,15,30,60,90,120,180].find(n=>n>=Math.max(1,(high-low)/6))||180;
  const firstDte=Math.ceil(low/dteStep)*dteStep;
  const dteTicks=options.tenors||Array.from({length:Math.max(0,Math.floor((high-firstDte)/dteStep)+1)},(_,i)=>firstDte+i*dteStep);
  const tickStep=options.skew?[.1,.25,.5,1,2,5,10,20,25,50,100,200,500,1000].find(n=>n>=(high-low)/8)||Math.ceil((high-low)/8):high-low<20?1:10;
  const firstTick=Math.ceil(low/tickStep)*tickStep;
  const strikeTicks=Array.from({length:Math.max(0,Math.floor((high-firstTick)/tickStep)+1)},(_,i)=>firstTick+i*tickStep);
  const xLabels=term
    ?(dteTicks.length?dteTicks:[core[0].dte]).map(day=>text(sx(day),B+17,day+'D','middle')).join('')
        :(strikeRange?strikeTicks:
      Array.from({length:5},(_,i)=>low+(high-low)*i/4)).map(v=>text(sx(v),B+17,'$'+Number(v.toFixed(2)),'middle')).join('');
  const legend=[...series.filter(s=>s.points.length&&!s.hideKey&&(!options.skew||!s.faint)),...finiteRefs];
  if(options.skew) legend.push({label:'25Δ wings',color:'var(--muted)'});
  if(options.skew&&options.itmWings) legend.push({label:'Faded ITM wings',color:'var(--muted)'});
  if(Number.isFinite(move)&&move>0) legend.push({label:'Estimated 1σ move',color:'var(--iv)'});
  return '<div class="chart vol-study"><svg class="draw" role="group" aria-label="'+label+'" viewBox="0 0 '+W+' '+H+'">'
    +'<defs><clipPath id="'+id+'"><rect x="'+L+'" y="'+T+'" width="'+(R-L)+'" height="'+(B-T)+'"/></clipPath></defs>'
    +gridLines+'<g clip-path="url(#'+id+')">'+under+ink+'</g>'+refs+spotText+xLabels+'</svg><div class="tooltip vol-study-tip" hidden></div></div>'
    +chartKey(legend);
}
function bindVolStudyTips() {
  document.querySelectorAll('.vol-study').forEach(chart=>{
    const tip=chart.querySelector('.vol-study-tip');
    const show=(point,event)=>{
      const bounds=chart.getBoundingClientRect(), rect=point.getBoundingClientRect();
      tip.textContent=point.dataset.volTip;
      tip.hidden=false;
      const left=event?.clientX??rect.right, top=event?.clientY??rect.top;
      tip.style.left=Math.max(0,Math.min(left-bounds.left+8,bounds.width-tip.offsetWidth))+'px';
      tip.style.top=Math.max(0,Math.min(top-bounds.top+8,bounds.height-tip.offsetHeight))+'px';
    };
    const hide=()=>{tip.hidden=true;};
    chart.querySelectorAll('[data-vol-tip]').forEach(point=>{
      point.addEventListener('pointerenter',event=>show(point,event));
      point.addEventListener('pointerleave',hide);
      point.addEventListener('focus',()=>show(point));
      point.addEventListener('blur',hide);
    });
  });
}

function visibleChains(snapshot) {
  const benchmarks=snapshot.chains.filter(row=>row.Is_Benchmark);
  return volSelection.filter==='High OI benchmarks'&&benchmarks.length?benchmarks:snapshot.chains;
}
function expirySelect(chains,id,label,value) {
  return '<label>'+label+' <select id="'+id+'">'+chains.map(row=>'<option value="'+row.Expiration+'" '+(row.Expiration===value?'selected':'')+'>'+row.Expiration+' · '+row.DTE+'D</option>').join('')+'</select></label>';
}
function termStructure(snapshot,baseline) {
  if(!snapshot) return card('Term structure','ATM IV by expiration',volUnavailable('Connect the options API to plot expiration IV.'));
  const rows=visibleChains(snapshot);
  const points=rows.map(r=>({x:r.DTE,y:r.ATM_IV,label:short(r.Expiration),dte:r.DTE,radius:r.Is_Benchmark?5:3.5,outline:true,
    color:r.Spans_Earnings?'var(--amber)':r.Structure==='Contango'?'var(--green)':r.Structure==='Backwardation'?'var(--red)':'var(--iv)',
    detail:[r.Expiration+' · '+r.DTE+' DTE',termTenor(r)+(r.Spans_Earnings?' · Spans earnings':''),
      'ATM IV '+pct(r.ATM_IV)+' at '+money(r.ATM_Strike),termComparison(r)+' · '+signed(r.term_slope,' pp'),
      'vs. 30D clean HV '+signed(r.Spread_HV_Clean,' pp'),'vs. 1Y normal HV '+signed(r.Spread_HV_1Y,' pp'),
      '1σ move '+formatMove(r.Expected_Move,snapshot.spot_price),'Expiry OI (all strikes) '+contracts(r.Total_OI),
      money(r.ATM_Strike)+' call bid / ask '+money(r.Call_Bid)+' / '+money(r.Call_Ask)].join('\n')
  }));
  const refs=[{label:'30D clean HV',value:baseline.clean,color:'var(--iv)',dash:'6 4'},{label:'1Y normal HV',value:baseline.annual,color:'var(--muted)',dash:'2 4'}].filter(ref=>Number.isFinite(ref.value));
  return card('Expiration maturity · DTE','ATM IV by expiration',
    volCurve([{label:'ATM implied volatility',color:'var(--text)',points}],refs,'ATM implied volatility by expiration',{term:true})
    +'<p class="vol-chart-hint">ATM uses the nearest usable strike within 2% of spot. '+(snapshot.chains.some(r=>r.Clock_Basis==='Estimated US equity close')?'Calendar unavailable. Close times are estimated and same-day expiries are hidden after 1 p.m. Eastern. ':'')+'The 1σ range estimates the move around spot through expiry using ATM IV and time remaining. Spacing reflects days to expiry. The benchmark view picks the highest-OI expiry in each tenor bucket. Ember marks an earnings event.</p>');
}
// Smooth each wing with monotone tangents, filtering isolated quote spikes and anchoring OTM curves at ATM.
function smoothWing(rows,wing,anchor=null,rangeSpan=null) {
  const validAnchor=anchor&&Number.isFinite(anchor.x)&&Number.isFinite(anchor.y);
  // Reject isolated single-strike outliers (>8 pp and >30% above both neighbors) before smoothing.
  const seeded=validAnchor&&!rows.some(p=>Math.abs(p.x-anchor.x)<1e-4)
    ?[...rows,{...anchor,guide:true}].sort((a,b)=>a.x-b.x):rows;
  const clean=seeded.filter((p,i,arr)=>{
    if(p.guide||i===0||i===arr.length-1) return true;
    const prev=arr[i-1], next=arr[i+1];
    const span=next.x-prev.x;
    if(!(span>0)) return true;
    const expected=prev.y+(next.y-prev.y)*(p.x-prev.x)/span;
    return Math.abs(p.y-expected)<=Math.max(8,expected*.28);
  });
  const base=clean.length>=2?clean:seeded;
  if(base.length<2||base.at(-1).x<=base[0].x) return base;
  const knots=new Map();
  const fullSpan=Math.abs(base.at(-1).x-base[0].x);
  const step=Math.max(1e-6,Math.min(fullSpan/10,Number.isFinite(rangeSpan)&&rangeSpan>0?rangeSpan/12:fullSpan/10));
  const bins=new Map();
  for(const point of base){
    const bucket=Math.floor((point.x-base[0].x)/step);
    if(!bins.has(bucket)) bins.set(bucket,[]);
    bins.get(bucket).push(point);
  }
  for(const group of bins.values()){
    const ordered=group.slice().sort((a,b)=>a.y-b.y);
    const mid=Math.floor(ordered.length/2);
    const iv=(ordered[mid].y+ordered[ordered.length-1-mid].y)/2;
    const strike=group.reduce((sum,p)=>sum+p.x,0)/group.length;
    knots.set(strike,{x:strike,y:iv});
  }
  for(const p of [base[0],base.at(-1)]) knots.set(p.x,p);
  if(validAnchor) knots.set(anchor.x,anchor);
  if(Number.isFinite(wing?.iv)&&wing.strike>=base[0].x&&wing.strike<=base.at(-1).x)
    knots.set(wing.strike,{x:wing.strike,y:wing.iv});
  const nodes=[...knots.values()];
  if(nodes.length<2) return rows;
  nodes.sort((a,b)=>a.x-b.x);
  const slopes=nodes.slice(1).map((p,i)=>(p.y-nodes[i].y)/(p.x-nodes[i].x));
  const tangent=nodes.map((p,i)=>{
    if(i===0) return slopes[0];
    if(i===nodes.length-1) return slopes[i-1];
    const a=slopes[i-1],b=slopes[i];
    return a*b<=0?0:2*a*b/(a+b);
  });
  const points=[];
  nodes.slice(1).forEach((b,i)=>{
    const a=nodes[i],dx=b.x-a.x;
    for(let j=0;j<10;j++){
      const t=j/10,u=1-t;
      const y=a.y*u*u*(1+2*t)+b.y*t*t*(1+2*u)+dx*t*u*(u*tangent[i]-t*tangent[i+1]);
      points.push({x:a.x+dx*t,y,guide:true});
    }
  });
  points.push({...nodes.at(-1),guide:true});
  return points;
}
function cropWing(line,[low,high]){
  const visible=[];
  for(const [i,point] of line.entries()){
    const prev=line[i-1];
    if(prev){
      for(const x of [low,high]){
        if(prev.x<x&&x<point.x){
          const weight=(x-prev.x)/(point.x-prev.x);
          visible.push({x,y:prev.y+weight*(point.y-prev.y),guide:true});
        }
      }
    }
    if(point.x>=low&&point.x<=high) visible.push(point);
  }
  return visible;
}
function termComparison(row){
  return row?.term_to ? row.term_to+' minus '+row.Expiration : row?.term_slope_text||'Comparison unavailable';
}
function smileCard(snapshot) {
  const title='Volatility Skew';
  if(!snapshot) return card('Strike pricing',title,volUnavailable('Connect the options API to inspect smile and skew.'));
  const expiry=snapshot.chains.some(row=>row.Expiration===volSelection.expiry)?volSelection.expiry:snapshot.selected_expiration||snapshot.chains[0].Expiration;
  const smile=snapshot.smiles.get(expiry);
  const selector=expirySelect(snapshot.chains,'vol-expiry','Expiration',expiry);
  if(!smile) return card('Strike pricing',title,volUnavailable('No smile is loaded for '+safe(expiry)+'.'),selector);
  const spot=snapshot.spot_price;
  const m=smile.metrics||{}, structural=smile.structural_markers||{}, centerMark=structural.atm;
  const atm=centerMark?.iv??m.atm_iv;
  const sources=[centerMark?.put_iv,centerMark?.call_iv].map(Number.isFinite);
  const basis=sources[0]&&sources[1]?'Call and put average':sources[0]?'Put only':sources[1]?'Call only':'';
  const wings=[structural.put_25d,structural.call_25d].filter(p=>Number.isFinite(p?.strike)&&Number.isFinite(p.iv));
  const distance=Math.max(0,...wings.map(p=>Math.abs(p.strike/spot-1)));
  const movePct=Number.isFinite(smile.exp_move)&&Number.isFinite(spot)&&spot>0?smile.exp_move/spot:0;
  const autoWidth=Math.min(.20,Math.max(.015,2.6*movePct,2.2*distance));
  const width=volSelection.range==='Auto'?autoWidth:volSelection.range==='All' ? .20:Number(volSelection.range)/100;
  const strikes=['puts','calls'].flatMap(key=>(smile.strike_iv?.[key]||[]).map(row=>row[0])).filter(Number.isFinite);
  const strikeRange=volSelection.range==='All'&&strikes.length
    ?[Math.min(spot,...strikes),Math.max(spot,...strikes)]:[spot*(1-width),spot*(1+width)];
  const curves=[];
  const showItm=volSelection.itmWings||volSelection.rawSkew;
  for(const [side,sign,color,raw] of [['put',-1,'var(--red)',smile.otm_puts_market],['call',1,'var(--green)',smile.otm_calls_market]]){
    const rows=smile.strike_iv?.[side+'s']||raw?.strikes?.map((x,i)=>[x,raw.iv[i]])||[];
    for(const faint of showItm?[false,true]:[false]){
      const label=(faint?'ITM ':'OTM ')+side+'s';
      const fullWing=rows.filter(([x,y])=>Number.isFinite(x)&&Number.isFinite(y)&&((x-spot)*sign<0)===faint)
        .map(([x,y,provider])=>{
          const moneyness=Number.isFinite(spot)&&spot>0?' ('+signed((x/spot-1)*100)+')':'';
          return {x,y,label:label+' · '+money(x),detail:label+' · '+money(x)+moneyness+' · Mid IV '+pct(y)+(Number.isFinite(provider)?' · Provider IV '+pct(provider):''),radius:faint?1.6:3};
        });
      if(!fullWing.length) continue;
      fullWing.sort((a,b)=>a.x-b.x);
      const points=fullWing.filter(p=>p.x>=strikeRange[0]&&p.x<=strikeRange[1]);
      if(volSelection.rawSkew&&!points.length) continue;
      if(new Set(fullWing.map(p=>p.x)).size<2&&!(!faint&&Number.isFinite(spot)&&Number.isFinite(atm))){
        if(points.length) curves.push({label,color,points,scatter:true,faint});
        continue;
      }
      if(volSelection.rawSkew) curves.push({label,color,points,faint});
      else {
        // ITM wings bridge cleanly across the adjacent ATM strike so each contract side stays continuous.
        let wingInput=fullWing;
        if(faint){
          const otmAdjacent=rows.filter(([x,y])=>Number.isFinite(x)&&Number.isFinite(y)&&((x-spot)*sign>=0))
            .map(([x,y])=>({x,y,guide:true}))
            .sort((a,b)=>a.x-b.x);
          const bridge=sign<0?otmAdjacent.at(-1):otmAdjacent[0];
          if(bridge) wingInput=(sign<0?[bridge,...fullWing]:[...fullWing,bridge]).sort((a,b)=>a.x-b.x);
        }
        const anchor=!faint&&Number.isFinite(spot)&&Number.isFinite(atm)?{x:spot,y:atm}:null;
        const line=cropWing(smoothWing(wingInput,faint?null:structural[side+'_25d'],anchor,strikeRange[1]-strikeRange[0]),strikeRange);
        if(!line.length) continue;
        curves.push({label,color,points:line,faint});
        if(points.length) curves.push({label:'Strike IV',color,points,scatter:true,hideKey:true,faint});
      }
    }
  }
  curves.sort((a,b)=>Number(b.faint)-Number(a.faint));
  const markers=[
    ['ATM',centerMark,'var(--amber)',centerMark?.iv],
    ['25ΔP',structural.put_25d,'var(--red)',structural.put_25d?.iv],
    ['25ΔC',structural.call_25d,'var(--green)',structural.call_25d?.iv]
  ].filter(([,p])=>Number.isFinite(p?.strike)&&Number.isFinite(p.iv))
    .map(([tag,p,color,iv])=>({label:tag+(Number.isFinite(iv)?' '+pct(iv):''),x:p.strike,y:p.iv,color,radius:4.5,outline:true,detail:tag+' · '+money(p.strike)+'\nIV '+pct(p.iv)}));
  if(volSelection.rawSkew) for(const [side,iv,color,direction] of [['Put',centerMark?.put_iv,'var(--red)',-1],['Call',centerMark?.call_iv,'var(--green)',1]]){
    if(!Number.isFinite(iv)||!Number.isFinite(centerMark?.strike)) continue;
    markers.push({x:centerMark.strike,y:iv,color,radius:4,outline:true,direction,
      label:side+' '+pct(iv),detail:money(centerMark.strike)+' '+side+' · IV '+pct(iv)});
  }
  const selectedTerm=snapshot.chains.find(row=>row.Expiration===expiry);
  const atmSub=Number.isFinite(centerMark?.strike)
    ?'Strike '+money(centerMark.strike)+' · Put '+pct(centerMark.put_iv)+' · Call '+pct(centerMark.call_iv)
    :(basis||'ATM benchmark');
  const moveValid=Number.isFinite(smile.exp_move)&&Number.isFinite(spot);
  const moveVal=moveValid?'±'+money(smile.exp_move):'—';
  const moveSub=moveValid
    ?money(Math.max(0,spot-smile.exp_move))+' – '+money(spot+smile.exp_move)+(Number.isFinite(selectedTerm?.term_slope)?' · Next '+signed(selectedTerm.term_slope,' pp'):'')
    :'Spot ± estimated move';
  const slopeNote=Number.isFinite(m.skew_slope)?' · Slope '+signed(m.skew_slope,'')+'/1%':'';
  const kpiCards=[
    ['ATM IV',pct(m.atm_iv),atmSub],
    ['25Δ skew',signed(m.skew_25d,' pp'),m.skew_25d_sub||'25Δ put − call'],
    ['25Δ fly',signed(m.fly_25d,' pp'),'Wing average vs. ATM'],
    ['10Δ wing &amp; slope',signed(m.skew_10d,' pp'),'10Δ put vs. ATM'+slopeNote],
    ['1σ move &amp; term',moveVal,moveSub]
  ];
  const metrics='<div class="smile-metrics">'+kpiCards.map(([k,v,sub])=>
    '<div class="gamma-kpi"><small>'+k+'</small><strong>'+v+'</strong><small>'+safe(sub||'')+'</small></div>').join('')+'</div>';
  const ranges='<div class="skew-range" role="group" aria-label="Strike range" title="Auto frames ~2.6σ / 2.2× 25Δ around Spot; All shows up to ±20%">'+['Auto','2','5','10','20','All'].map(v=>
    '<button type="button" data-skew-range="'+v+'" aria-pressed="'+(v===volSelection.range)+'">'+(v==='Auto'||v==='All'?v:'±'+v+'%')+'</button>').join('')+'</div>';
  const mode='<button type="button" id="skew-raw" aria-pressed="'+volSelection.rawSkew+'">Raw strikes</button>'
    +'<button type="button" id="skew-itm" aria-pressed="'+showItm+'"'+(volSelection.rawSkew?' disabled title="ITM wings are shown in Raw strikes mode"':'')+'>ITM wings</button>';
  const plot=volCurve(curves,[{label:'ATM',value:atm,color:'var(--amber)',dash:'5 4'}],'Implied volatility by strike',
    {atm,spot,markers,strikeRange,skew:true,itmWings:showItm});
  const hint='<p class="vol-chart-hint">Chain fetched: '+safe(optionFetchTime(smile.fetched_at))+' · Bid/ask midpoint IV · Yahoo quotes may be delayed ≥15m · Hover dots for strike &amp; moneyness</p>'
    +'<details class="vol-methodology"><summary>How skew, wings, and 1σ move are calculated</summary><p>'
    +(volSelection.rawSkew?'Raw mode connects observed midpoint quotes directly; faded lines show ITM options.':'Smoothed mode estimates each OTM wing separately around Spot (toggle ITM wings to overlay ITM quotes). ')
    +'A single strike appears as a dot. Provider IV is shown in tooltips when available. The 1σ range uses spot × ATM IV × √(days left / 365.25), with fractional days and a $0 floor; it assumes zero drift and gives no guaranteed coverage. Shading highlights IV above (red) or below (green) ATM.</p></details>';
  return card(safe(expiry)+' · '+safe(smile.dte)+' DTE',title,metrics+plot+hint,selector+ranges+mode,'skew-panel');
}
function termMatrix(snapshot) {
  if(!snapshot) return card('Expiry comparison','Multi-Expiry Contract Matrix',volUnavailable('Load an options response to compare expirations, bid/ask, expected moves, and catalysts.'));
  const headers=['Expiry','Tenor','DTE','ATM strike','ATM IV','Next − row','vs. clean HV','vs. 1Y HV','Call bid / ask','OI','1σ move &amp; range','Catalyst','Inspect'];
  const rows=visibleChains(snapshot).map(r=>{
    const values=[safe(r.Expiration),safe(termTenor(r)),r.DTE,money(r.ATM_Strike),pct(r.ATM_IV),signed(r.term_slope,' pp')+'<br><small>'+safe(termComparison(r))+'</small>',signed(r.Spread_HV_Clean,' pp'),signed(r.Spread_HV_1Y,' pp'),money(r.Call_Bid)+' / '+money(r.Call_Ask),contracts(r.Total_OI),formatMove(r.Expected_Move,snapshot.spot_price),r.Spans_Earnings?'Earnings':'—','<button data-vol-inspect="'+r.Expiration+'" aria-label="Inspect smile for '+r.Expiration+'">Smile</button>'];
    return '<tr>'+values.map((v,i)=>i===0?'<th scope="row">'+v+'</th>':'<td>'+v+'</td>').join('')+'</tr>';
  }).join('');
  const filters=['High OI benchmarks','All expirations'].map(v=>'<button data-vol-filter="'+v+'" aria-pressed="'+(volSelection.filter===v)+'">'+v+'</button>').join('');
  return card('Expiry comparison','Multi-Expiry Contract Matrix','<div class="gamma-table-wrap" tabindex="0" role="region" aria-label="Expiration comparison"><table class="gamma-table vol-matrix"><thead><tr>'+headers.map(h=>'<th scope="col">'+h+'</th>').join('')+'</tr></thead><tbody>'+rows+'</tbody></table></div>',filters);
}
function selectedForwardPair(snapshot) {
  if(!snapshot||snapshot.chains.length<2) return {};
  const rows=snapshot.chains;
  const prime=(snapshot.rv_opportunities||[]).filter(p=>p.is_prime&&p.marks?.mid_status==='ok'&&p.marks.quote_status==='ok'&&rows.some(r=>r.Expiration===p.front_exp)&&rows.some(r=>r.Expiration===p.back_exp));
  const front=rows.slice(0,-1).find(r=>r.Expiration===volSelection.front)||rows.find(r=>r.Expiration===prime[0]?.front_exp)||rows[0];
  const later=rows.filter(r=>r.DTE>front.DTE);
  const back=later.find(r=>r.Expiration===volSelection.back)||later.find(r=>r.Expiration===prime[0]?.back_exp)||later[0];
  const validFront=rows.filter(r=>r.DTE<rows.at(-1).DTE);
  return {front,back,validFront,later,prime};
}
async function loadForwardPair() {
  const symbol=state.symbol, snapshot=optionSnapshots.get(symbol);
  if(snapshot?.stale) return;
  if(snapshot?.nextBoundary<=Date.now()){
    queueMicrotask(checkOptionBoundary);
    return;
  }
  const {front,back}=selectedForwardPair(snapshot);
  if(!front||!back||!snapshot.forward_snapshot) return;
  const key=front.Expiration+'/'+back.Expiration;
  if(snapshot.forwardPairs.has(key)) return;
  snapshot.forwardPairs.set(key,{loading:true});
  try {
    const pair=await readBackend('options/'+symbol+'/forward',{
      body:{snapshot:snapshot.forward_snapshot,front:front.Expiration,back:back.Expiration}
    });
    snapshot.forwardPairs.set(key,pair);
  } catch(error) {
    snapshot.forwardPairs.set(key,{error:error.message});
  }
  if(route()==='volatility'&&state.symbol===symbol&&optionSnapshots.get(symbol)===snapshot){
    const selected=selectedForwardPair(snapshot);
    if(selected.front?.Expiration+'/'+selected.back?.Expiration===key) render();
  }
}
function forwardDesk(snapshot, baseline) {
  const title='Forward Volatility &amp; Relative Value';
  const {front,back,validFront,later,prime}=selectedForwardPair(snapshot);
  if(!back) return card('Expiry comparison',title,volUnavailable('Two distinct days-to-expiration values are required.'));
  const pair=snapshot.forwardPairs?.get(front.Expiration+'/'+back.Expiration);
  const {mid_iv:mid,quote_iv:quote,net_debit:debit,net_theta:theta}=pair||{};
  const metrics=[['Quoted net debit',money(debit)],['Bid/ask forward IV estimate',pct(quote)],['Call midpoint forward IV',pct(mid)],['vs. clean HV',Number.isFinite(quote)&&Number.isFinite(baseline.clean)?signed(quote-baseline.clean,' pp'):'—'],['vs. 1Y normal HV',Number.isFinite(quote)&&Number.isFinite(baseline.annual)?signed(quote-baseline.annual,' pp'):'—'],['Daily theta per share',Number.isFinite(theta)?theta.toFixed(4):'—']];
  const statusText={
    nonpositive_variance:'Nonpositive forward variance',
    missing_quotes:'Missing or crossed call quotes',
    missing_iv:'A required IV mark is unavailable',
    invalid_tenor:'Requires distinct expiry dates'
  };
  const notices=pair&&!pair.loading&&!pair.error?[[pair.mid_status,'Mid'],[pair.quote_status,'Bid/ask']]
    .filter(([status])=>status!=='ok').map(([status,label])=>label+' · '+(statusText[status]||'Estimate unavailable'))
    :[pair?.error||(snapshot.stale?'Refresh options to compare this pair.':snapshot.forward_snapshot?'Loading forward IV estimates…':'Forward IV estimates are unavailable.')];
  notices.push('Midpoint uses each call’s average bid and ask. Bid/ask uses the front bid and back ask. Both use the same IV model.');
  if(front.ATM_Strike!==back.ATM_Strike) notices.push('Different strikes affect the IV comparison. This pair is excluded from Prime.');
  const picks=prime.slice(0,5).map(p=>'<button data-vol-pair="'+p.front_exp+'/'+p.back_exp+'">'+p.front_exp+' → '+p.back_exp+'</button>').join('');
  if((front.Remaining_Days??front.DTE)<=1/24) notices.push('Daily theta and Prime ranking are unavailable in the final hour.');
  const legs=stat('Sell '+front.Expiration,money(front.Call_Bid)+' bid · '+money(front.ATM_Strike)+' strike')+stat('Buy '+back.Expiration,money(back.Call_Ask)+' ask · '+money(back.ATM_Strike)+' strike');
  return card('Expiry comparison',title,(picks?'<div class="controls vol-pairs">'+picks+'</div>':'')+legs+'<div class="vol-metrics">'+metrics.map(([k,v])=>'<span>'+k+' <strong>'+v+'</strong></span>').join('')+'</div>'
    +(notices.length?'<p class="vol-source-note">'+notices.map(safe).join(' · ')+'</p>':''),
    expirySelect(validFront,'vol-front','Short leg',front.Expiration)+expirySelect(later,'vol-back','Long leg',back.Expiration));
}
function paperScenario(snapshot) {
  if(!snapshot) return card('Volatility research','Paper scenario',volUnavailable('Load an expiry chain to model a hypothetical option value.'));
  const expiry=snapshot.chains.some(row=>row.Expiration===volSelection.expiry)?volSelection.expiry:snapshot.selected_expiration||snapshot.chains[0].Expiration;
  const form='<form id="paper-option-form" class="controls research-controls">'
    +expirySelect(snapshot.chains,'paper-expiry','Expiry',expiry)
    +'<label>Option <select id="paper-side"><option value="call">ATM call</option><option value="put">ATM put</option></select></label>'
    +'<label>Spot change % <input id="paper-spot" type="number" min="-50" max="50" step="0.5" value="0" required></label>'
    +'<label>IV change pp <input id="paper-iv" type="number" min="-50" max="50" step="0.5" value="0" required></label>'
    +'<label>Days elapsed <input id="paper-days" type="number" min="0" max="731" step="any" value="0" required></label>'
    +'<label><input id="paper-at-expiry" type="checkbox"> At expiry</label>'
    +'<button type="submit">Model value</button></form><p id="paper-option-result" role="status">Per share · European model · 4.5% annual rate · fixed dividend yield. At expiry, only spot and strike determine the payoff.</p>';
  return card('Volatility research','Paper scenario',form);
}
function bindPaperScenario() {
  const form=byId('paper-option-form');
  byId('paper-at-expiry')?.addEventListener('change',event=>{
    byId('paper-days').disabled=event.target.checked;
    byId('paper-iv').disabled=event.target.checked;
  });
  form?.addEventListener('submit',async event=>{
    event.preventDefault();
    const result=byId('paper-option-result'), symbol=state.symbol, snapshot=optionSnapshots.get(symbol);
    const chain=snapshot?.chains.find(row=>row.Expiration===byId('paper-expiry').value);
    const side=byId('paper-side').value, isCall=side==='call';
    const strike=isCall?chain?.ATM_Strike:chain?.Put_ATM_Strike;
    const iv=isCall?chain?.Call_IV:chain?.Put_IV;
    if(!Number.isFinite(strike)||!Number.isFinite(iv)||!((chain?.Remaining_Days??chain?.DTE)>0)){
      result.textContent='The selected contract has no usable strike or IV.';
      return;
    }
    const dte=chain.Close_Epoch?(chain.Close_Epoch*1000-Date.now())/86400000:chain.Remaining_Days??chain.DTE;
    if(dte<=0){
      result.textContent='This contract has expired. Select a later expiration.';
      checkOptionBoundary();
      return;
    }
    const atExpiry=byId('paper-at-expiry').checked;
    const elapsed=atExpiry?dte:Number(byId('paper-days').value);
    const ivChange=atExpiry?0:Number(byId('paper-iv').value);
    if(elapsed>dte||elapsed<dte&&iv+ivChange<=0){
      result.textContent='Use positive IV before expiry and elapsed days up to '+dte.toFixed(4)+', or select At expiry.';
      return;
    }
    const button=form.querySelector('button');
    button.disabled=true;
    result.textContent='Modeling scenario…';
    try{
      const modeled=await readBackend('options/'+symbol+'/scenario',{body:{side,spot:snapshot.spot_price,strike,iv,dte,
        spot_change:Number(byId('paper-spot').value),iv_change:ivChange,elapsed}});
      result.textContent='At '+money(strike)+' strike, modeled value changes from '+money(modeled.initial_value)+' to '+money(modeled.scenario_value)
        +' per share with spot '+money(modeled.spot)+(modeled.remaining_days===0?' at expiry.':', IV '+pct(modeled.iv)+' and '+modeled.remaining_days.toFixed(3)+' days remaining.');
    }catch(error){result.textContent=error.message;}
    finally{button.disabled=false;}
  });
}
function maturityMarks(snapshot) {
  if(!snapshot) return '';
  const marks=snapshot.constant_maturity_iv||{};
  const declines=snapshot.variance_declines||[];
  const warning=declines.length?'<p class="vol-source-note">Total implied variance falls across '+declines.map(d=>safe(d.lower_expiry)+' → '+safe(d.upper_expiry)).join(', ')+'. Check quotes and ATM strikes. Flagged values are excluded from the 30D spread.</p>':'';
  const tenors=[30,60,90,120,180,360], points=[];
  const details=tenors.map((days,index)=>{
    const mark=marks[days];
    const available=Number.isFinite(mark?.iv)&&mark.iv>0;
    const blocked=declines.some(d=>d.lower_days<days&&days<d.upper_days);
    const source=!available?(blocked?'Declining total variance':'Unavailable'):mark.lower_expiry===mark.upper_expiry
      ?'Exact expiry · '+mark.lower_expiry
      :'Interpolated · '+mark.lower_expiry+' to '+mark.upper_expiry;
    if(available){
      const prev=points.at(-1);
      const crosses=prev&&declines.some(d=>d.lower_days<days&&d.upper_days>prev.x);
      points.push({x:days,y:mark.iv,dte:days,gapBefore:crosses||prev?.x!==tenors[index-1],radius:5,outline:true,color:mark.variance_warning?'var(--amber)':'var(--iv)',
        detail:days+' days · ATM IV '+pct(mark.iv)+'\n'+source});
    }
    return '<div><strong>'+days+'D · '+(available?pct(mark.iv):'—')+'</strong><small>'+safe(source)+(mark?.variance_warning?' · Check variance':'')+'</small></div>';
  }).join('');
  const series=[{label:'ATM implied volatility',color:'var(--iv)',points}];
  const plot=volCurve(series,[],'Constant-maturity ATM IV by days to expiry',
    {term:true,plotId:'maturity-plot',tenors});
  return card('Matched maturities','Constant-maturity ATM IV',plot+warning+'<div class="iv-tenors">'+details+'</div>');
}
function volatilityPage(date) {
  const snapshot=eligibleSnapshot(optionSnapshots.get(state.symbol)), baseline=volBaseline(snapshot);
  queueMicrotask(checkOptionBoundary);
  const historyDate=snapshot?.price_history_as_of||priceRows().at(-1)[0];
  const header=hero(state.symbol+' / Options','Volatility Pricing','Compare implied volatility across strikes and expirations.',historyDate,true,'PRICE HISTORY THROUGH');
  const fallback=snapshot
    ?'<p class="vol-source-note">'+(snapshot.stale?'Stale snapshot · ':'')+'Options fetched: <strong>'+safe(optionFetchTime(snapshot.freshness?.fetched_at))+'</strong> · Yahoo Finance estimates · Historical prices through '+safe(historyDate)+'. Quotes may reflect earlier trades or the last available session.</p>'
    :'<p class="vol-source-note">Expiration analytics load from the original dashboard API. Saved IV and realized volatility remain available while it is offline.</p>';
  return header+volControls()+fallback+volKpis(snapshot,baseline)+'<div class="vol-panels">'
    +termStructure(snapshot,baseline)+maturityMarks(snapshot)+smileCard(snapshot)+termMatrix(snapshot)+forwardDesk(snapshot,baseline)+paperScenario(snapshot)
    +'<div class="grid vol-realized">'+volChart(snapshot)+'<div class="stack in">'+volStats(true,snapshot)+'</div></div></div>';
}
function bindVolatility() {
  byId('skew-raw')?.addEventListener('click',()=>{
    volSelection.rawSkew=!volSelection.rawSkew;
    render();
    byId('skew-raw')?.focus({preventScroll:true});
  });
  byId('skew-itm')?.addEventListener('click',()=>{
    volSelection.itmWings=!volSelection.itmWings;
    render();
    byId('skew-itm')?.focus({preventScroll:true});
  });
  document.querySelectorAll('[data-skew-range]').forEach(button=>button.addEventListener('click',()=>{
    volSelection.range=button.dataset.skewRange;
    render();
    document.querySelector('[data-skew-range="'+volSelection.range+'"]')?.focus({preventScroll:true});
  }));
  bindPaperScenario();
  const watchSelect=(id,fn)=>byId(id)?.addEventListener('change',event=>{fn(event.target.value);render();byId(id)?.focus({preventScroll:true});});
  byId('vol-symbol')?.addEventListener('change',e=>{choose(e.target.value);byId('vol-symbol')?.focus({preventScroll:true});});
  watchSelect('vol-expiry',value=>{volSelection.expiry=value;});
  watchSelect('vol-front',value=>{volSelection.front=value;volSelection.back='';});
  watchSelect('vol-back',value=>{volSelection.back=value;});
  byId('vol-refresh')?.addEventListener('click',e=>{
    const button=e.currentTarget, key=dataKey();
    button.disabled=true;
    button.textContent='Refreshing options…';
    Promise.resolve(pendingPageLoads.get(key)).then(()=>{
      if(dataKey()===key) return loadPageData(true);
    }).finally(()=>{
      if(button.isConnected){button.disabled=false;button.textContent='Refresh options';}
    });
  });
}

const opportunitySortLabels={discount:'Lowest IV / HV ratio',inversion:'Most negative term spread',percentile:'Lowest IV vs. RV percentile',
  liquidity:'Highest expiry open interest',score:'Highest screen score'};
function opportunityExplanation(o, rank) {
  const components=Object.entries(o.score_components||{}).map(([label,value])=>'<span>'+safe(label)+' <strong>'+signed(value,' pts')+'</strong></span>').join('');
  const age=timestamp=>{
    if(!timestamp) return 'unavailable';
    const minutes=Math.floor((Date.now()-Date.parse(timestamp))/60000);
    if(!Number.isFinite(minutes)||minutes<0) return 'unavailable';
    return minutes<60?minutes+'m ago':minutes<1440?Math.floor(minutes/60)+'h ago':Math.floor(minutes/1440)+'d ago';
  };
  const quotes=['call','put'].map(side=>{
    const quote=o.atm_quotes?.[side];
    if(!quote) return '<p>ATM '+side+' quote details unavailable for this scan.</p>';
    return '<p>ATM '+side+' '+money(quote.strike)+' · spread '+pct(quote.spread_pct)+' · contract OI '+contracts(quote.open_interest)+' · quote age '+age(quote.quote_at)
      +' · last trade '+age(quote.last_trade_at)+'</p>';
  }).join('');
  const catalyst=o.next_earnings
    ? (o.spans_earnings?'Includes earnings on ':'Earnings after this expiry on ')+o.next_earnings
    : o.spans_earnings?'Includes earnings. Exact date unavailable.':'No earnings date in this scan.';
  return '<div class="research-detail"><p><strong>Displayed rank '+rank+'</strong> · '+safe(opportunitySortLabels[oppsSelection.sort])
    +' · screen score '+(Number.isFinite(o.edge_score)?o.edge_score.toFixed(1):'—')+'</p>'
    +(o.options_fetched_at?'<p>Options fetched: '+safe(optionFetchTime(o.options_fetched_at))+' · Historical prices through '+safe(o.price_history_as_of)+'</p>':'')
    +'<p>The score combines the ratio, IV discount, term spread, realized-volatility percentile and expiry open interest. Only the score sort uses their sum. A missing percentile contributes zero points.</p>'
    +(components?'<div class="vol-metrics">'+components+'</div>':'<p>Score contributions are unavailable in this saved scan.</p>')
    +'<p>Front '+safe(o.front_expiration||'—')+' · ATM '+money(o.front_atm_strike)+' · Back '+safe(o.expiration)+' · ATM '+money(o.atm_strike)+'</p>'
    +quotes+'<p>'+safe(catalyst)+'</p></div>';
}
function opportunityMatches(row, regime){
  const percentile=row.contract_iv_vs_rv_percentile;
  const low=Number.isFinite(percentile)&&percentile>=0&&percentile<=50;
  if(regime==='discount') return row.ratio_clean<1;
  if(regime==='inversion') return row.term_spread<0;
  if(regime==='low_vol') return low;
  if(regime==='double') return row.ratio_clean<1&&low;
  return true;
}

function displayScan(){
  const saved=remoteOpportunities||data.opportunities;
  if(!saved?.opportunities?.length) return saved;
  const now=Date.now()/1000;
  // An old front contract invalidates spreads even when the far contract is active.
  const rows=saved.opportunities.filter(row=>
    (!row.close_epoch||row.close_epoch>now)&&(!row.front_close_epoch||row.front_close_epoch>now));
  if(rows.length===saved.opportunities.length) return saved;
  const eligible=new Set(rows.map(row=>row.ticker+'/'+row.expiration));
  const cards={};
  for(const [name,card] of Object.entries(saved.actionable_cards||{})){
    if(!card||!eligible.has(card.ticker+'/'+(card.expiration||card.back_exp))) continue;
    cards[name]=card;
  }
  return {...saved,opportunities:rows,expiredRows:saved.opportunities.length-rows.length,actionable_cards:cards};
}

function ratioLabel(ratio){
  if(!Number.isFinite(ratio)) return '—';
  return ratio.toFixed(2)==='1.00'&&ratio!==1?(ratio<1?'&lt;1.00':'&gt;1.00'):ratio.toFixed(2);
}

function opportunitiesPage() {
  const payload = displayScan();
  const description='Compare each expiry’s ATM implied volatility with recent realized volatility and the front expiry.';
  if (!payload || !Array.isArray(payload.opportunities)) {
    const isFailed = backendRequests.get('opportunities')?.status === 'failed';
    if (isFailed) {
      return hero('Relative Volatility', 'Opportunities Desk.', description, 'Error', true)
        + '<div class="flow-panels in">'
        + card('System Notice', 'Opportunities Unavailable', '<div class="empty" style="text-align:center;padding:24px;">Failed to load opportunities from the quantitative engine.<br><br><button id="opps-retry" type="button" class="action-btn" style="padding:6px 16px;font-size:13px;cursor:pointer;">Retry Connection</button></div>')
        + '</div>';
    }
    return hero('Relative Volatility', 'Opportunities Desk.', description, 'Saved scan', true)
      + '<div class="flow-panels in">' + card('Scanning', 'Opportunities Loading', '<div class="empty">Loading opportunities from quantitative engine…</div>') + '</div>';
  }

  const opps = payload.rules_version===2?payload.opportunities:[];
  const warnings=[];
  if(payload.scanned_count<payload.universe_count) warnings.push('Partial coverage. Rankings include only tickers with usable data.');
  if(payload.rules_version!==2) warnings.push('Waiting for a scan with updated ranking rules.');
  if(payload.legacy_marks) warnings.push('Historical scan · Reclassified using saved marks. The original quote timestamps and midpoint IVs cannot be verified.');
  if(payload.expiredRows) warnings.push(payload.expiredRows+' comparisons removed after expiry. Refresh the scan for new front contracts.');
  if(backendRequests.get('opportunities')?.status==='failed') warnings.push('Refresh failed. Showing the last saved scan.');
  if(payload.rules_version===2&&opps.length===0&&!payload.expiredRows) warnings.push('Scan completed with no eligible expirations.');
  const scanTime=payload.completed_timestamp||payload.scan_timestamp;
  if(!scanTime||Date.now()/1000-scanTime>86400) warnings.push('This scan is over 24 hours old or has no verified timestamp. Refresh before relying on the rankings.');
  const scanFreshness={...payload.freshness,status:!scanTime||Date.now()/1000-scanTime>86400?'stale':payload.freshness?.status||'saved'};
  const coverage=Number.isFinite(payload.scanned_count)&&Number.isFinite(payload.universe_count)?' · Scanned '+payload.scanned_count+' / '+payload.universe_count+' tickers':'';
  const published=payload.publication?.storage==='vercel_blob'?' · Shared publication':'';
  const missing=Array.isArray(payload.missing_tickers)&&payload.missing_tickers.length?' · Unavailable: '+payload.missing_tickers.join(', '):'';
  const cyclesByTicker=new Map();
  opps.forEach(row=>{
    if(!cyclesByTicker.has(row.ticker)) cyclesByTicker.set(row.ticker,new Set());
    cyclesByTicker.get(row.ticker).add(row.expiration);
  });
  const frontPercentile = o => o.front_iv_vs_rv_percentile ?? o.front_iv_percentile ?? o.iv_percentile;
  const contractPercentile = o => o.contract_iv_vs_rv_percentile;
  if(oppsSelection.ticker!=='All'&&!cyclesByTicker.has(oppsSelection.ticker)) oppsSelection.ticker='All';
  const filtered = opps.filter(o => {
    if (oppsSelection.horizon !== 'All' && o.horizon_code !== oppsSelection.horizon) return false;
    if (oppsSelection.ticker !== 'All' && o.ticker !== oppsSelection.ticker) return false;
    return opportunityMatches(o,oppsSelection.regime);
  });

  if (oppsSelection.sort === 'discount') {
    filtered.sort((a,b) => a.ratio_clean - b.ratio_clean || a.vrp_clean - b.vrp_clean);
  } else if (oppsSelection.sort === 'inversion') {
    filtered.sort((a,b) => (a.term_spread != null ? a.term_spread : 0) - (b.term_spread != null ? b.term_spread : 0) || a.ratio_clean - b.ratio_clean);
  } else if (oppsSelection.sort === 'percentile') {
    filtered.sort((a,b) => {
      const aIvp = contractPercentile(a) ?? Infinity;
      const bIvp = contractPercentile(b) ?? Infinity;
      return aIvp - bIvp || a.ratio_clean - b.ratio_clean;
    });
  } else if (oppsSelection.sort === 'liquidity') {
    filtered.sort((a,b) => b.total_oi - a.total_oi);
  } else if (oppsSelection.sort === 'score') {
    filtered.sort((a,b) => (b.edge_score??-Infinity)-(a.edge_score??-Infinity)||a.ratio_clean-b.ratio_clean);
  }

  const cards = payload.rules_version===2 ? payload.actionable_cards||{} : {};
  const cal = cards.prime_calendar;
  const leap = cards.prime_leap;
  const conf = cards.prime_confluence;
  const macro = cards.macro_term_state?.total_tickers ? cards.macro_term_state : null;
  const crush = cards.peak_iv_crush;

  const tile = (label,val,detail,tone='neutral',attrs='')=>{
    const link=attrs?' '+attrs+' tabindex="0" role="button"':'';
    const jump=attrs?'<span class="opp-card-jump" style="font-size:10px;color:var(--muted);display:block;margin-top:5px;">Locate expiry &darr;</span>':'';
    return '<div class="gamma-kpi vol-kpi'+(attrs?' opp-kpi-clickable':'')+'" data-regime="'+tone+'"'+link+'>'
      +'<small>'+label+'</small><div class="vol-kpi-value">'+val+'</div><div class="vol-kpi-details">'+detail+'</div>'+jump+'</div>';
  };

  const kpis = [
    tile('Calendar screen',
      cal ? '<strong>'+cal.ticker+' '+cal.expiration+'</strong>' : '—',
      cal ? '<span class="vol-regime-pill" style="color:var(--green)">'+signed(cal.term_spread,' pp')+' Back − front</span><small>Back '+cal.atm_iv+'% IV · Front '+cal.front_iv+'%</small>' : 'None',
      'low',
      cal ? 'data-opp-target="contract" data-ticker="'+cal.ticker+'" data-exp="'+cal.expiration+'"' : ''),
    tile('1Y+ discount',
      leap ? '<strong>'+leap.ticker+' '+leap.expiration+'</strong>' : '—',
      leap ? '<span class="vol-regime-pill" style="color:var(--green)">'+ratioLabel(leap.ratio_clean)+'× Clean HV ('+signed(leap.vrp_clean,' pp')+')</span><small>Expiry ATM IV '+leap.atm_iv+'% vs Realized '+leap.clean_hv+'%</small>' : 'None',
      'low',
      leap ? 'data-opp-target="contract" data-ticker="'+leap.ticker+'" data-exp="'+leap.expiration+'"' : ''),
    tile('Half Past Nine Confluence',
      conf ? '<strong>'+conf.ticker+' '+conf.expiration+'</strong>' : '—',
      conf ? '<span class="vol-regime-pill" style="color:var(--iv)">Bias '+biasPoints(conf.bias_score)+' · '+ratioLabel(conf.ratio_clean)+'× HV</span><small>'+conf.bias_label+' Trend · '+signed(conf.term_spread,' pp')+' Back − front</small>' : 'None',
      'low',
      conf ? 'data-opp-target="contract" data-ticker="'+conf.ticker+'" data-exp="'+conf.expiration+'"' : ''),
    tile('Term structure by ticker',
      macro ? '<strong>'+macro.state_label+'</strong>' : '—',
      macro ? '<span class="vol-regime-pill" style="color:'+(macro.tone==='cherry'?'var(--red)':'var(--amber)')+'">'+macro.inversion_pct+'% of tickers with front IV above average back IV ('+macro.inverted_count+'/'+macro.total_tickers+')</span><small>Avg front − back '+signed(macro.avg_front_skew,' pp')+' over back tenors</small>' : 'None',
      macro ? macro.tone : 'neutral',
      ''),
    tile('Highest front IV',
      crush && crush.ticker ? '<strong>'+crush.ticker+' Front Cycle ('+crush.front_dte+'d)</strong>' : '—',
      crush && crush.ticker ? '<span class="vol-regime-pill" style="color:var(--amber)">'+pct(crush.front_iv)+' front IV</span><small>IV vs. RV percentile '+pct(frontPercentile(crush))+' · Term spread '+signed(crush.term_spread,' pp')+'</small>' : 'None',
      'high',
      crush && crush.ticker ? 'data-opp-target="contract" data-ticker="'+crush.ticker+'" data-exp="'+(crush.back_exp||'')+'"' : '')
  ];

  const kpiSection = '<section class="vol-kpis in" aria-label="Opportunities metrics">'+kpis.join('')+'</section>';

  const tickers = ['All', ...Array.from(new Set(opps.map(o => o.ticker))).sort()];

  const regimes = [
    ['All', 'All Opportunities'],
    ['discount', 'Relative Discounts (IV < HV)'],
    ['inversion', 'Inverted (Back IV < Front IV)'],
    ['low_vol', 'Expiry percentile ≤ 50'],
    ['double', 'Half Past Nine Prime']
  ];

  const regimeButtons = '<div class="gamma-ranges controls" aria-label="Strategy regime filter">'
    + regimes.map(([code, label]) => '<button type="button" class="opp-regime-btn '+(oppsSelection.regime===code?'active':'')+'" data-regime="'+code+'" style="padding:4px 10px;font-size:12px;cursor:pointer;">'+label+'</button>').join('')
    + '</div>';

  const horizons = [
    ['All', 'All Horizons'],
    ['3M', '60–125 days'],
    ['6M', '126–235 days'],
    ['LONG', '236–364 days'],
    ['LEAP', '365+ days']
  ];

  const horizonButtons = '<div class="gamma-ranges controls" aria-label="Horizon filter">'
    + horizons.map(([code, label]) => '<button type="button" class="opp-horizon-btn '+(oppsSelection.horizon===code?'active':'')+'" data-horizon="'+code+'" style="padding:4px 10px;font-size:12px;cursor:pointer;">'+label+'</button>').join('')
    + '</div>';

  const sortSelect = '<label>Sort by <select id="opp-sort">'
    + '<option value="discount" '+(oppsSelection.sort==='discount'?'selected':'')+'>Deepest Vol Discount (Lowest IV/HV)</option>'
    + '<option value="inversion" '+(oppsSelection.sort==='inversion'?'selected':'')+'>Deepest Term Inversion (Lowest Back - Front IV)</option>'
    + '<option value="percentile" '+(oppsSelection.sort==='percentile'?'selected':'')+'>Lowest IV vs. RV Percentile</option>'
    + '<option value="liquidity" '+(oppsSelection.sort==='liquidity'?'selected':'')+'>Highest expiry open interest</option>'
    + '<option value="score" '+(oppsSelection.sort==='score'?'selected':'')+'>Highest Screen Score</option>'
    + '</select></label>';

  const tickerSelect = '<label>Underlying <select id="opp-ticker">'
    + tickers.map(t => '<option value="'+t+'" '+(oppsSelection.ticker===t?'selected':'')+'>'+(t==='All'?'All Underlyings':t)+'</option>').join('')
    + '</select></label>';

  const groupedByTicker = new Map();
  filtered.forEach(o => {
    if (!groupedByTicker.has(o.ticker)) groupedByTicker.set(o.ticker, []);
    groupedByTicker.get(o.ticker).push(o);
  });

  const toolbar = '<div class="vol-toolbar controls" style="margin-bottom:12px;display:flex;flex-direction:column;align-items:flex-start;gap:10px;">'
    + '<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">'
    + '<span style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:0.5px;">Strategy Regime:</span>'
    + regimeButtons
    + '</div>'
    + '<div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;">'
    + '<span style="font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:0.5px;">Horizon:</span>'
    + horizonButtons
    + tickerSelect
    + sortSelect
    + '<button id="opps-refresh">Refresh Scan</button>'
    + '<span class="muted" style="margin-left:auto;font-size:12px;">'+safe(freshnessLabel(scanFreshness,payload.scan_date)+published+coverage+missing)+' · Showing '+groupedByTicker.size+' tickers ('+filtered.length+' contracts)</span>'
    + '</div>'
    + '</div>';

  const renderOpportunityRow = (o, rankIndex, { contracts = [o], isSubRow = false, isSelectedExp = false, isExpanded = false } = {}) => {
    const vrpColor = o.vrp_clean < 0 ? 'var(--green)' : 'var(--red)';
    const ratioColor = o.ratio_clean <= 0.88 ? 'var(--green)' : o.ratio_clean < 1.0 ? 'var(--iv)' : o.ratio_clean <= 1.05 ? 'var(--amber)' : 'var(--muted)';
    const discPct = (1 - o.ratio_clean) * 100;
    const magnitude = Math.abs(discPct)<.01?'&lt;0.01':Math.abs(discPct).toFixed(2);
    const badgeText = discPct===0?'At par':magnitude+(discPct>0?'% Discount':'% Premium');
    const badgeBg = discPct===0?'transparent':discPct > 0 ? 'rgb(var(--positive-rgb) / 0.14)' : 'rgb(var(--negative-rgb) / 0.14)';
    const badgeCol = discPct===0?'var(--muted)':discPct > 0 ? 'var(--green)' : 'var(--red)';

    const tenorBadgeBg = o.horizon_code==='LEAP' ? 'rgba(192, 132, 252, 0.15)' : o.horizon_code==='6M' ? 'color-mix(in srgb,var(--iv) 15%,transparent)' : 'color-mix(in srgb,var(--amber) 15%,transparent)';
    const tenorBadgeCol = o.horizon_code==='LEAP' ? '#c084fc' : o.horizon_code==='6M' ? 'var(--iv)' : 'var(--amber)';

    const termSpreadVal = o.term_spread != null ? o.term_spread : (o.front_iv != null ? Math.round((o.atm_iv - o.front_iv)*10)/10 : null);
    const isInverted = Number.isFinite(termSpreadVal) && termSpreadVal < 0;
    const termBadgeText = termSpreadVal != null ? (termSpreadVal===0?'Flat':isInverted ? signed(termSpreadVal, ' pp') + ' (Inverted)' : signed(termSpreadVal, ' pp') + ' (Upward)') : '—';
    const termBadgeBg = isInverted ? 'rgb(var(--positive-rgb) / 0.14)' : 'color-mix(in srgb,var(--muted) 12%,transparent)';
    const termBadgeCol = isInverted ? 'var(--green)' : 'var(--muted)';

    const percentileDetail = {
      low_vol:'Expiry IV at or below the 50th realized-vol percentile',
      double_edge:'IV below recent realized volatility and expiry IV at or below the 50th RV percentile'
    }[o.opportunity_type];
    const typeBadge = o.opportunity_type==='low_vol'?'Expiry percentile ≤ 50':
      o.opportunity_type==='double_edge'?'Half Past Nine Prime':
      o.type_badge || (o.ratio_clean < 1.0 ? 'Relative Discount' : 'Fair Value');
    const typeBadgeBg = o.opportunity_type === 'double_edge' ? 'rgb(var(--positive-rgb) / 0.18)' :
                         o.opportunity_type === 'relative_discount' ? 'color-mix(in srgb,var(--iv) 15%,transparent)' :
                         o.opportunity_type === 'low_vol' ? 'rgba(192, 132, 252, 0.15)' : 'color-mix(in srgb,var(--amber) 15%,transparent)';
    const typeBadgeCol = o.opportunity_type === 'double_edge' ? 'var(--green)' :
                          o.opportunity_type === 'relative_discount' ? 'var(--iv)' :
                          o.opportunity_type === 'low_vol' ? '#c084fc' : 'var(--amber)';

    const tickerCell = isSubRow
      ? '↳ '+safe(o.expiration)
      : safe(o.ticker)+(contracts.length>1
          ? '<br><button type="button" class="opp-expand-btn" data-opp-expand="'+safe(o.ticker)+'" aria-expanded="'+isExpanded+'" title="Show or hide other matching expiries for '+safe(o.ticker)+'">'+contracts.length+' expiries '+(isExpanded?'▴':'▾')+'</button>'
          : '');

    let expCell = o.expiration+' <small style="color:var(--muted)">('+o.dte+'d)</small>';
    if (!isSubRow && contracts.length > 1) {
      const byExpiry = [...contracts].sort((a,b) => a.expiration.localeCompare(b.expiration));
      expCell = '<select class="opp-exp-select" data-ticker="'+safe(o.ticker)+'" aria-label="Select expiration for '+safe(o.ticker)+'">'
        + byExpiry.map(c => '<option value="'+safe(c.expiration)+'" '+(c.expiration===o.expiration?'selected':'')+'>'+safe(c.expiration)+' ('+c.dte+'d)</option>').join('')
        + '</select>';
    }

    const rowId = isSubRow ? 'opp-row-'+o.ticker+'-'+o.expiration : 'opp-row-'+o.ticker;
    const rowClass = isSubRow ? ' class="opp-exp-matrix-row'+(isSelectedExp?' is-selected-exp':'')+'"' : '';

    return '<tr id="'+safe(rowId)+'"'+rowClass+' data-ticker="'+safe(o.ticker)+'" data-exp="'+safe(o.expiration)+'">'
      + '<td style="font-weight:700;color:var(--text);text-align:left;">'+tickerCell+'</td>'
      + '<td style="text-align:right;">'+money(o.spot_price)+'</td>'
      + '<td style="text-align:center;"><span style="background:'+tenorBadgeBg+';color:'+tenorBadgeCol+';font-size:10px;padding:2px 6px;border-radius:4px;font-weight:600;">'+o.horizon+'</span></td>'
      + '<td style="text-align:center;font-weight:600;">'+expCell+'</td>'
      + '<td style="text-align:right;font-weight:700;color:var(--text);font-size:13px;">'+pct(o.atm_iv)+'</td>'
      + '<td style="text-align:center;">'+(o.front_iv != null ? pct(o.front_iv) : '—')+(o.front_dte != null ? ' <small style="color:var(--muted)">('+o.front_dte+'d)</small>' : '')+'<br><span style="background:'+termBadgeBg+';color:'+termBadgeCol+';font-size:10px;padding:1px 5px;border-radius:3px;font-weight:600;">'+termBadgeText+'</span></td>'
      + '<td style="text-align:right;">'+pct(o.clean_hv)+'<br><small style="color:var(--muted)">1Y: '+pct(o.hv_1y)+'</small></td>'
      + '<td style="text-align:right;font-weight:700;color:'+vrpColor+';">'+signed(o.vrp_clean,' pp')+'</td>'
      + '<td style="text-align:center;"><strong style="color:'+ratioColor+';">'+ratioLabel(o.ratio_clean)+'×</strong><br><span style="background:'+badgeBg+';color:'+badgeCol+';font-size:10px;padding:1px 5px;border-radius:3px;font-weight:600;">'+badgeText+'</span></td>'
      + '<td style="text-align:center;"><strong class="vol-regime-text">'+pct(contractPercentile(o))+'</strong><br><small style="color:var(--muted)">Front '+pct(frontPercentile(o))+'</small></td>'
      + '<td style="text-align:left;font-size:11px;max-width:190px;white-space:normal;color:var(--text);"><span style="background:'+typeBadgeBg+';color:'+typeBadgeCol+';font-size:10px;padding:1px 5px;border-radius:3px;font-weight:600;display:inline-block;margin-bottom:3px;">'+safe(typeBadge)+'</span><br><span style="color:var(--green);font-weight:600;">'+safe(percentileDetail||o.recommended_strategy)+'</span></td>'
      + '<td style="text-align:right;font-family:var(--mono);">'+contractsFormat(o.total_oi)+'</td>'
      + '<td><button type="button" data-opp-explain="'+rankIndex+'" aria-expanded="false" aria-label="Why '+safe(o.ticker)+' ranked">Explain</button></td>'
      + '</tr>';
  };
  const contractsFormat = contracts;

  let rankCounter = 0;
  const order=new Map(filtered.map((row,index)=>[row,index]));
  const visible=list=>list.find(c=>c.expiration===selectedExpiryByTicker.get(list[0].ticker))||list[0];
  const rows = Array.from(groupedByTicker.entries())
    .sort(([,a],[,b])=>order.get(visible(a))-order.get(visible(b))).map(([ticker, list]) => {
    rankCounter += 1;
    const active = visible(list);

    const isExpanded = list.length > 1 && expandedOppTickers.has(ticker);
    let html = renderOpportunityRow(active, rankCounter, { contracts: list, isExpanded });
    if (isExpanded) {
      const subContracts = [...list].sort((a,b) => a.expiration.localeCompare(b.expiration));
      html += subContracts.filter(c=>c!==active).map(c => renderOpportunityRow(c, rankCounter, {
        contracts: list,
        isSubRow: true,
        isSelectedExp: c.expiration === active.expiration
      })).join('');
    }
    return html;
  }).join('');

  const tableHeaders = [
    '<th scope="col" style="text-align:left;">Ticker</th>',
    '<th scope="col" style="text-align:right;">Spot</th>',
    '<th scope="col" style="text-align:center;">Horizon</th>',
    '<th scope="col" style="text-align:center;">Expiry (DTE)</th>',
    '<th scope="col" style="text-align:right;">Expiry ATM IV</th>',
    '<th scope="col" style="text-align:center;">Front IV &amp; back − front</th>',
    '<th scope="col" style="text-align:right;">30-session clean HV</th>',
    '<th scope="col" style="text-align:right;">IV − HV (pp)</th>',
    '<th scope="col" style="text-align:center;">IV / HV</th>',
    '<th scope="col" style="text-align:center;">IV vs. RV percentile</th>',
    '<th scope="col" style="text-align:left;">Screen result</th>',
    '<th scope="col" style="text-align:right;">Expiry OI</th>',
    '<th scope="col">Details</th>'
  ].join('');

  const tableCard = card(
    'Relative Volatility',
    'Expiration comparisons',
    toolbar
    + '<div class="gamma-table-wrap" tabindex="0" role="region" aria-label="Opportunities table" style="max-height:550px;">'
    + '<table class="gamma-table vol-matrix opp-matrix">'
    + '<thead><tr>' + tableHeaders + '</tr></thead>'
    + '<tbody>' + (rows || '<tr><td colspan="13" class="empty" style="text-align:center;padding:24px;">No opportunities matching selected filters.</td></tr>') + '</tbody>'
    + '</table></div>'
    + '<div class="vol-chart-hint" style="margin-top:12px;line-height:1.5;">'
    + '<b>How to read the comparisons</b><br>'
    + 'An IV/HV ratio below 1 means the expiry’s IV is below the 30-session clean realized-vol estimate. A negative term spread means back-expiry IV is below front-expiry IV.<br>'
    + 'Prime requires an IV/HV ratio below 1 and an expiry IV vs. RV percentile ≤50. The calendar screen requires a discounted 60–235 day expiry with back IV at least 4 points below front IV. The two ATM strikes can differ.<br>'
    + 'A calendar comparison may use different ATM strikes. The 1Y+ card requires IV below clean HV and 365 days or more. Confluence requires a bias score ≥20 and IV/HV ≤0.98.<br>'
    + 'OI totals cover the expiry. Check the ATM quotes in Explain. Snapshot DTE and prices are as of the scan and quotes may be delayed.<br>'
    + 'A curve counts as inverted in the summary when front IV exceeds the average IV of the eligible later expiries for that ticker. The table compares each expiry separately.<br>'
    + 'The IV vs. RV percentile is the share of up to 252 observations of 21-session realized volatility that were below the displayed IV.'
    + '</div>',
    '',
    'wide in'
  );

  const header = hero('Relative Volatility', 'Opportunities Desk.', description, payload.scan_date || 'Saved scan', true, payload.completed_timestamp?'SCAN COMPLETED':'SCAN DATE');
  return header
    + (warnings.length?'<p class="vol-source-note" role="status">'+safe(warnings.join(' '))+'</p>':'')
    + '<div class="flow-panels in">'
    + kpiSection
    + tableCard
    + '</div>';
}

let opportunitiesTimer;
function bindOpportunities() {
  clearTimeout(opportunitiesTimer);
  const saved=displayScan();
  const now=Date.now();
  const next=Math.min(...(saved?.opportunities||[]).flatMap(r=>[r.front_close_epoch,r.close_epoch])
    .filter(t=>Number.isFinite(t)&&t*1000>now).map(t=>t*1000));
  if(Number.isFinite(next)) opportunitiesTimer=setTimeout(()=>{
    if(route()==='opportunities') render();
  },Math.min(2147483000,next-now+1));
  document.querySelector('.vol-matrix')?.addEventListener('click',event=>{
    const button=event.target.closest('[data-opp-explain]');
    if(!button) return;
    const row=button.closest('tr'), payload=displayScan();
    const alreadyOpen=button.getAttribute('aria-expanded')==='true';
    const table=row.closest('table');
    table.querySelector('.research-detail-row')?.remove();
    table.querySelector('[data-opp-explain][aria-expanded="true"]')?.setAttribute('aria-expanded','false');
    if(alreadyOpen) return;
    const match=payload.opportunities.find(o=>o.ticker===row.dataset.ticker&&o.expiration===row.dataset.exp);
    if(!match) return;
    const details=row.parentNode.insertRow(row.sectionRowIndex+1);
    details.className='research-detail-row';
    const cell=details.insertCell();
    cell.colSpan=row.cells.length;
    cell.innerHTML=opportunityExplanation(match,Number(button.dataset.oppExplain));
    button.setAttribute('aria-expanded','true');
  });
  document.querySelectorAll('.opp-kpi-clickable').forEach(kpi => {
    kpi.addEventListener('click', () => {
      const targetType = kpi.dataset.oppTarget;
      if (!targetType) return;

      if (targetType === 'regime') {
        oppsSelection.regime = kpi.dataset.regime || 'All';
        oppsSelection.ticker = 'All';
        oppsSelection.horizon = 'All';
        render();
        const wrap = document.querySelector('.gamma-table-wrap');
        if (wrap) {
          wrap.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
        return;
      }

      if (targetType === 'contract') {
        const ticker = kpi.dataset.ticker;
        const exp = kpi.dataset.exp;
        if (!ticker) return;

        // Ensure current filters don't hide the targeted row
        const payload = displayScan();
        const target = payload?.opportunities?.find(o => o.ticker === ticker && (!exp || o.expiration === exp));
        if (target) {
          if (oppsSelection.ticker !== 'All' && oppsSelection.ticker !== ticker) {
            oppsSelection.ticker = 'All';
          }
          if (oppsSelection.horizon !== 'All' && oppsSelection.horizon !== target.horizon_code) {
            oppsSelection.horizon = 'All';
          }
          if (!opportunityMatches(target,oppsSelection.regime)) oppsSelection.regime='All';
        } else {
          oppsSelection.ticker = 'All';
          oppsSelection.horizon = 'All';
          oppsSelection.regime = 'All';
        }

        if (exp) selectedExpiryByTicker.set(ticker, exp);
        render();

        // Scroll directly to the target row and flash highlight
        setTimeout(() => {
          let row = null;
          if (exp) {
            row = byId('opp-row-' + ticker + '-' + exp) || byId('opp-row-' + ticker);
          }
          if (!row) {
            row = byId('opp-row-' + ticker) || document.querySelector('tr[data-ticker="' + ticker + '"]');
          }
          if (row) {
            document.querySelectorAll('.opp-row-highlight').forEach(el => el.classList.remove('opp-row-highlight'));
            row.classList.add('opp-row-highlight');
            const wrap = row.closest('.gamma-table-wrap');
            if (wrap) {
              const rowTop = row.offsetTop;
              wrap.scrollTo({ top: Math.max(0, rowTop - 60), behavior: 'smooth' });
            }
            row.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
          }
        }, 50);
      }
    });

    kpi.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        kpi.click();
      }
    });
  });

  document.querySelectorAll('.opp-regime-btn').forEach(btn => {
    btn.addEventListener('click', e => {
      oppsSelection.regime = btn.dataset.regime;
      render();
    });
  });
  document.querySelectorAll('.opp-horizon-btn').forEach(btn => {
    btn.addEventListener('click', e => {
      oppsSelection.horizon = btn.dataset.horizon;
      render();
    });
  });
  byId('opp-sort')?.addEventListener('change', e => {
    oppsSelection.sort = e.target.value;
    selectedExpiryByTicker.clear();
    render();
  });
  byId('opp-ticker')?.addEventListener('change', e => {
    oppsSelection.ticker = e.target.value;
    render();
  });
  document.querySelectorAll('.opp-exp-select').forEach(sel => {
    sel.addEventListener('change', e => {
      const ticker = sel.dataset.ticker;
      if (!ticker) return;
      selectedExpiryByTicker.set(ticker, e.target.value);
      render();
      document.querySelector('.opp-exp-select[data-ticker="' + ticker + '"]')?.focus({preventScroll:true});
    });
  });
  document.querySelectorAll('[data-opp-expand]').forEach(btn => {
    btn.addEventListener('click', () => {
      const ticker = btn.dataset.oppExpand;
      if (!ticker) return;
      if (expandedOppTickers.has(ticker)) expandedOppTickers.delete(ticker);
      else expandedOppTickers.add(ticker);
      render();
      document.querySelector('[data-opp-expand="' + ticker + '"]')?.focus({preventScroll:true});
    });
  });
  byId('opps-refresh')?.addEventListener('click', e => {
    const btn=e.currentTarget;
    btn.disabled=true;
    btn.textContent='Scanning…';
    const key=dataKey();
    Promise.resolve(pendingPageLoads.get(key)).then(()=>{
      if(dataKey()===key) return loadPageData(true);
    }).finally(() => {
      if (btn.isConnected) {
        btn.disabled=false;
        btn.textContent='Refresh Scan';
      }
    });
  });
  byId('opps-retry')?.addEventListener('click', () => {
    backendRequests.delete('opportunities');
    loadPageData(true);
  });
}

function gammaChart(g, strikes) {
  const spot=g.spot_price, mode=state.gammaMode;
  const rangePct={'±3% ATM':.03,'±8% Active':.08,'±15% Macro':.15};
  const offset=state.gammaRange==='Relevant' ? Math.max(spot*.055,...gammaLevels(g).filter(([,v])=>Number.isFinite(v)&&v>0).map(([,v])=>Math.abs(v-spot)*1.35)) : spot*rangePct[state.gammaRange];
  const all=state.gammaRange==='All saved strikes';
  const span=all?[strikes[0].strike-1,strikes.at(-1).strike+1]:[Math.floor(spot-offset),Math.ceil(spot+offset)];
  const rows=strikes.filter(row=>row.strike>=span[0]&&row.strike<=span[1]);
  const countLabel=gammaContractLabel(g);
  const toggles=control('gammaMode',['Net GEX','Call / Put','Open interest'],['Net GEX','Call / Put',countLabel]);
  const ranges='<div class="gamma-ranges controls" aria-label="Strike range" title="All shows the full available range up to ±20%">'+control('gammaRange',['Relevant',...Object.keys(rangePct),'All saved strikes'])+'</div>';
  if(!rows.length) return card('Strike profile','Gamma Exposure',ranges+'<div class="empty">No saved strikes in this range.</div>',toggles,'gamma-plot in');
  const xValue=v=>L+(R-L)*(v-span[0])/(span[1]-span[0]);
  const x=i=>xValue(rows[i].strike);
  const oi=mode==='Open interest';
  const values=rows.map(row=>mode==='Net GEX'?[row.net_gex]:oi?[row.call_oi,row.put_oi]:[row.call_gex,-row.put_gex]);
  const gH=235, gB=gH-29;
  const {y,ticks}=scale([0,...values.flat().filter(Number.isFinite)],gB);
  const width=Math.max(.45,Math.min(14,(R-L)/rows.length*.48));
  let marks='<line x1="'+L+'" x2="'+R+'" y1="'+y(0)+'" y2="'+y(0)+'" stroke="#637083"/>';
  marks+=values.map((series,i)=>series.map((v,j)=>{
    if(!Number.isFinite(v)) return '';
    const color=(oi?j===0:v>=0)?'var(--green)':'var(--red)';
    return '<rect class="gamma-bar" style="--zero:'+y(0)+'px" x="'+(x(i)-width/2+(oi?(j-.5)*width:0))+'" y="'+Math.min(y(v),y(0))+'" width="'+width+'" height="'+Math.abs(y(v)-y(0))+'" rx=".5" fill="'+color+'"/>';
  }).join('')).join('');
  marks+=gammaLevels(g).filter(([,v])=>Number.isFinite(v)&&v>=span[0]&&v<=span[1]).map(([label,v,color])=>'<line data-gamma-marker="'+label+'" x1="'+xValue(v)+'" x2="'+xValue(v)+'" y1="'+T+'" y2="'+gB+'" stroke="'+color+'" stroke-opacity=".85" stroke-dasharray="3 4"><title>'+label+' '+money(v)+'</title></line>').join('');
  hoverSeries={size:rows.length,x,y:i=>y(values[i][0]||0),strike:i=>rows[i].strike,text:i=>{
    const row=rows[i];
    const count=(oi,proxy)=>contracts(oi)+' '+countLabel.toLowerCase()+(proxy>0?' · '+contracts(proxy)+' traded as GEX proxy':'');
    return 'Strike '+money(row.strike)+' · '+signed(gammaDistance(row.strike,spot))+' vs. spot'
      +'<br>Estimated net GEX '+gammaMoney(row.net_gex,'M')+'<br>Calls '+gammaMoney(row.call_gex,'M')+' · '+count(row.call_oi,row.call_volume_proxy)
      +'<br>Puts '+gammaMoney(-row.put_gex,'M')+' · '+count(row.put_oi,row.put_volume_proxy);
  }};
  const firstTick=Math.ceil(span[0]/5)*5;
  const tickCount=Math.max(0,Math.floor((span[1]-firstTick)/5)+1);
  const labelStep=Math.max(1,Math.ceil(tickCount/20));
  const labels=Array.from({length:tickCount},(_,i)=>{
    const strike=firstTick+i*5, at=xValue(strike);
    const tick='<line x1="'+at+'" x2="'+at+'" y1="'+gB+'" y2="'+(gB+4)+'" stroke="var(--muted)"/>';
    return tick+(i%labelStep===0?'<text x="'+at+'" y="'+(gH-9)+'" text-anchor="middle">$'+strike+'</text>':'');
  }).join('');
  const legend=gammaLevels(g).filter(([,value])=>Number.isFinite(value)).map(([label,,color])=>'<span><i style="background:'+color+'"></i>'+label+'</span>').join('');
  return card('Strike profile','Gamma Exposure',ranges
    +plotFrame('Gamma exposure by strike. Use the arrow keys to inspect strikes.',grid(y,ticks,v=>oi?Math.round(v/1000)+'K':v.toFixed(0)+'M',false),marks,labels,true,false,gH)
    +'<div class="chart-note"><span>'+rows.length+' strikes · '+(oi?countLabel:'Estimated GEX in USD millions')+'</span><div class="gamma-legend">'+legend+'</div></div>',toggles,'gamma-plot in');
}
function gammaBreakdown(g, strikes) {
  const closest=target=>Number.isFinite(target)&&target>0 ? strikes.reduce((a,b)=>Math.abs(a.strike-target)<=Math.abs(b.strike-target)?a:b).strike : null;
  const tags = new Map();
  const tag = (row,label) => { if(!tags.has(row)) tags.set(row,label); };
  for(const [label,target] of [[ 'Call wall',g.call_wall],['Put wall',g.put_wall],['Zero flip',closest(reportedZeroGamma(g))],['ATM spot',closest(g.spot_price)]]) {
    if(Number.isFinite(target)&&target>0) tag(target,label);
  }
  const byRank = [
    ['Absolute gamma peak',row=>row.call_gex+row.put_gex,1],
    ['Top call GEX',row=>row.call_gex,5],['Top put GEX',row=>row.put_gex,5],
    ['Net GEX imbalance',row=>Math.abs(row.net_gex),5],['Major open interest',row=>row.call_oi+row.put_oi,5]
  ];
  for(const [label,rank,count] of byRank) {
    [...strikes].filter(row=>rank(row)>0).sort((a,b)=>rank(b)-rank(a)).slice(0,count).forEach(row=>tag(row.strike,label));
  }
  const step=g.spot_price>100?5:g.spot_price>50?2.5:1;
  for(const row of strikes) {
    if(Math.abs(gammaDistance(row.strike,g.spot_price))>3.5) continue;
    if(row.call_oi+row.put_oi>=12000) tag(row.strike,'Major open interest');
    else if(row.strike%step===0) tag(row.strike,'Milestone strike');
  }
  if(strikes.some(row=>typeof row.is_relevant==='boolean')){
    tags.clear();
    strikes.filter(row=>row.is_relevant).forEach(row=>tags.set(row.strike,row.structural_role));
  }
  const relevant=strikes.filter(row=>tags.has(row.strike));
  const displayed=state.gammaTable==='Relevant only'&&relevant.length?relevant:strikes;
  const peakGex=key=>displayed.reduce((peak,row)=>Math.max(peak,Number.isFinite(row[key])?Math.abs(row[key]):0),0);
  const callPeak=peakGex('call_gex'), putPeak=peakGex('put_gex');
  const gexCell=(value,peak,side)=>{
    const intensity=Number.isFinite(value)&&peak>0?Math.abs(value)/peak:0;
    const color=side==='call'?'--positive-rgb':'--negative-rgb';
    const background='rgb(var('+color+') / '+(intensity*.36).toFixed(3)+')';
    return '<td style="background-color:'+background+'">'+gammaMoney(value,'M')+'</td>';
  };
  const rows=displayed.map(row=>'<tr data-gamma-strike="'+row.strike+'"><td>'+contracts(row.call_oi)+'</td>'+gexCell(row.call_gex,callPeak,'call')+'<th scope="row">'+money(row.strike)+'</th><td>'+signed(gammaDistance(row.strike,g.spot_price))+'</td><td class="'+tone(row.net_gex)+'">'+gammaMoney(row.net_gex,'M')+'</td><td>'+safe(tags.get(row.strike))+'</td>'+gexCell(Number.isFinite(row.put_gex)?-row.put_gex:NaN,putPeak,'put')+'<td>'+contracts(row.put_oi)+'</td></tr>').join('');
  const countLabel=gammaContractLabel(g);
  const labels=['Call '+countLabel.toLowerCase(),'Call GEX','Strike','vs. spot','Est. net GEX','Structural role','Put GEX','Put '+countLabel.toLowerCase()];
  const header='<thead><tr><th colspan="2" scope="colgroup">Calls</th><th colspan="4" scope="colgroup">Strike &amp; estimated exposure</th><th colspan="2" scope="colgroup">Puts</th></tr><tr>'+labels.map(label=>'<th scope="col">'+label+'</th>').join('')+'</tr></thead>';
  const toggles=control('gammaTable',['Relevant only','All saved strikes'],['Relevant only ('+relevant.length+')','All saved strikes ('+strikes.length+')']);
  return card('Strike breakdown','Estimated Gamma &amp; '+countLabel,'<div class="gamma-table-wrap" tabindex="0" role="region" aria-label="Scrollable strike breakdown"><table class="gamma-table"><colgroup span="2"></colgroup><colgroup span="4"></colgroup><colgroup span="2"></colgroup>'+header+'<tbody>'+rows+'</tbody></table></div>',toggles,'wide in');
}
function gammaPage(date) {
  const g=activeGamma(), strikes=savedStrikes(g);
  const header=hero(state.symbol+' / Estimated exposure','Gamma Exposure Map','Explore estimated gamma exposure, key levels, and strike-level contract data.',g?.date||date,true);
  const filters=gammaFilters(g);
  if(!g||!strikes.length){
    const failed=backendRequests.get(dataKey())?.status==='failed';
    const message=failed?'No usable options chain for '+state.symbol+'. Try Recalculate GEX or select another underlying.':'Loading gamma exposure for '+state.symbol+'…';
    return header+filters+'<div class="card empty">'+safe(message)+'</div>';
  }
  const notes=[gammaSourceLabel(g)];
  if(gammaSource(g)==='simulated_ohlcv') notes.push('Strike counts, gamma, and levels are generated for illustration.');
  if(gammaSource(g)==='yfinance_options_chain'){
    notes.push('The model adds call gamma and subtracts put gamma.');
    if(g.expirations_scanned?.length) notes.push(g.expirations_scanned.length+' expirations');
    if(g.volume_fallback_contracts>0) notes.push(contracts(g.volume_fallback_contracts)+' traded contracts used as a GEX proxy where open interest was unavailable.');
    if(g.estimated_iv_series>0) notes.push('Model IV used for '+contracts(g.estimated_iv_series)+' option series.');
  }
  return header+filters+'<p class="vol-source-note">'+notes.map(safe).join(' · ')+'</p>'+gammaSummary(g)+'<div class="gamma-workspace">'+gammaChart(g,strikes)+gammaBreakdown(g,strikes)+'</div>';
}
function gammaStats(g) {
  return card('Estimated exposure','Gamma levels',g ? '<div class="big '+tone(g.total_net_gex_billions)+'">'+signed(g.total_net_gex_billions,'B')+'</div><p>'+safe(g.regime_short)+' · estimated net gamma exposure</p>'
    +stat('Call wall',money(g.call_wall),'up')+stat('Zero gamma',money(reportedZeroGamma(g)),'amber')+stat('Put wall',money(g.put_wall),'down')+stat('Snapshot',safe(g.date))+stat('Source',safe(gammaSourceLabel(g))) : '<p>No saved gamma snapshot for '+state.symbol+'.</p>');
}
function volStats(expanded,snapshot) {
  const rows=priceRows(), r=returns(rows), h30=snapshot?.hvs?.HV_30??hv(r.slice(-30));
  const iv=snapshot?.iv_hv_comparison?.iv_30d;
  const comparable=Number.isFinite(iv)&&Number.isFinite(h30);
  const park=snapshot?.hvs?.Parkinson_30??Math.sqrt(rows.slice(-30).reduce((s,row)=>s+Math.log(row[2]/row[3])**2,0)/30*252/(4*Math.log(2)))*100;
  const ivStats=snapshot?.iv_stats?.iv_tenor_days===30?snapshot.iv_stats:{};
  const position=ivStats.iv_vs_rv_range_position;
  const label=Number.isFinite(iv)?'30D ATM IV \u00b7 '+optionFetchTime(snapshot.freshness?.fetched_at):'30D ATM IV unavailable';
  return card('Volatility','Implied vs. realized','<div class="big amber">'+pct(iv)+'</div><p>'+safe(label)+'</p>'+stat('30D realized',pct(h30))+stat('IV − 30D HV',comparable?signed(iv-h30,' pp'):'—','amber')+(expanded?stat('Position in historical RV range',Number.isFinite(position)?position.toFixed(0)+' / 100':'—')+stat('30D IV vs. historical RV percentile',pct(ivStats?.iv_vs_rv_percentile??ivStats?.iv_percentile))+stat('30D clean HV',pct(snapshot?.clean_hv??cleanHv(r.slice(-30))))+stat('30D Parkinson HV',pct(park))+'<details><summary>Volatility methodology</summary><p>The percentile shows how often 21-session realized volatility was below the current 30-calendar-day implied volatility over up to 252 observations. The front expiry is separate. A call and put IV gap of at least 5 percentage points is flagged. Realized volatility uses the sample standard deviation of close-to-close returns, annualized over 252 sessions. Clean HV clips returns at three robust standard deviations around the median. Parkinson HV uses daily high–low ranges.</p></details>':'<a class="jump" href="#volatility">Open volatility lab →</a>'));
}
function priceStats() {
  const rows=priceRows(), a=rows.at(-1), ch=daily(rows), spot=a[4];
  const m=remoteTicker.get(state.symbol+'/'+explorerSelection.horizon)?.metrics;
  const gRec=latest(), vol=gRec?.current_iv||cleanHv(returns(rows).slice(-30));
  const dMove=m?.expected_move_1d != null ? m.expected_move_1d : spot*(vol/100)/Math.sqrt(252);
  const dPct=m?.expected_move_1d_pct != null ? m.expected_move_1d_pct : vol/Math.sqrt(252);
  const wMove=m?.expected_move_1w != null ? m.expected_move_1w : spot*(vol/100)*Math.sqrt(5/252);
  const wPct=m?.expected_move_1w_pct != null ? m.expected_move_1w_pct : vol*Math.sqrt(5/252);
  const dExp = m?.straddle_1d_scaled
    ? ' · Scaled (' + (m.straddle_1d_raw_dte || m.straddle_1d_dte) + 'D)'
    : (m?.straddle_1d_exp ? ' · ' + short(m.straddle_1d_exp) + ' (' + m.straddle_1d_dte + 'D)' : '');
  const dStradd=m?.straddle_1d_cost ? ' · $'+m.straddle_1d_cost.toFixed(2)+' straddle' : '';
  const wExp = m?.straddle_1w_exp ? ' · ' + short(m.straddle_1w_exp) + ' (' + m.straddle_1w_dte + 'D)' : '';
  const wStradd=m?.straddle_1w_cost ? ' · $'+m.straddle_1w_cost.toFixed(2)+' straddle' : '';
  return card('Session',''+state.symbol+' daily range','<div class="big">'+money(a[4])+'</div><p class="'+tone(ch)+'">'+signed(ch)+' close to close</p>'
    +stat('Open',money(a[1]))+stat('High',money(a[2]))+stat('Low',money(a[3]))+stat('Volume',a[5].toLocaleString('en-US'))
    +stat('Expected 1D move (straddle)','±'+money(dMove)+' (±'+dPct.toFixed(1)+'%)'+dExp+dStradd)
    +stat('Expected EOW move (straddle)','±'+money(wMove)+' (±'+wPct.toFixed(1)+'%)'+wExp+wStradd));
}
function bindChart() {
  if(!hoverSeries) return;
  const series=hoverSeries, svg=document.querySelector('.chart svg[tabindex]'), tip=svg.parentElement.querySelector('.tooltip');
  const cross=byId('cross'), dot=byId('cross-dot');
  const strikeRows=series.strike?new Map([...document.querySelectorAll('[data-gamma-strike]')].map(row=>[Number(row.dataset.gammaStrike),row])):null;
  let activeRow;
  const highlightStrike=strike=>{
    const next=strikeRows?.get(strike);
    if(next===activeRow) return;
    activeRow?.classList.remove('gamma-chart-match');
    next?.classList.add('gamma-chart-match');
    activeRow=next;
    if(!next||!window.matchMedia('(min-width: 1100px)').matches) return;
    const viewport=next.closest('.gamma-table-wrap');
    const bounds=viewport.getBoundingClientRect(), row=next.getBoundingClientRect();
    const top=bounds.top+viewport.querySelector('thead').getBoundingClientRect().height;
    if(row.top<top) viewport.scrollTop+=row.top-top;
    else if(row.bottom>bounds.bottom) viewport.scrollTop+=row.bottom-bounds.bottom;
  };
  let index=series.size-1;
  const draw=i=>{
    index=Math.max(0,Math.min(series.size-1,i));
    const x=series.x(index), y=series.y(index);
    cross.setAttribute('x1',x);cross.setAttribute('x2',x);cross.setAttribute('visibility','visible');
    dot.setAttribute('cx',x);dot.setAttribute('cy',y);dot.setAttribute('visibility','visible');
    tip.innerHTML=series.text(index);tip.hidden=false;
    if(series.strike) highlightStrike(series.strike(index));
    const position=x/W*svg.clientWidth;
    tip.style.left=Math.max(0,Math.min(position+9,svg.clientWidth-tip.offsetWidth))+'px';
    tip.style.top=Math.max(0,Math.min(y/H*svg.clientHeight-36,svg.clientHeight-tip.offsetHeight))+'px';
  };
  const hide=()=>{highlightStrike();tip.hidden=true;cross.setAttribute('visibility','hidden');dot.setAttribute('visibility','hidden');};
  svg.addEventListener('pointermove',e=>{
    const bounds=svg.getBoundingClientRect(), x=(e.clientX-bounds.left)*W/bounds.width;
    let nearest=0;
    for(let i=1;i<series.size;i++) if(Math.abs(x-series.x(i))<Math.abs(x-series.x(nearest))) nearest=i;
    draw(nearest);
  });
  svg.addEventListener('pointerleave',hide);
  svg.addEventListener('blur',hide);
  svg.addEventListener('focus',()=>draw(index));
  svg.addEventListener('keydown',e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();draw(index+(e.key==='ArrowLeft'?-1:1));}});
}
const biasScopes={core:'Core Universe',mag7:'Mag 7 only',indexes:'Major Indexes',sectors:'Sector ETFs',macro:'Macro Assets'};
const biasSelection={scope:'core',ticker:''};
const biasPoints=score=>{
  const n=Number(score);
  return Number.isFinite(n)?(n>0?'+'+n:n<0?'−'+Math.abs(n):'0'):safe(score);
};
const biasTone=score=>score>=25?'up':score<=-25?'down':'muted';
function biasChart(items,selected) {
  const bars=items.map(item=>{
    const {ticker,score,bias_label,bull_count,bear_count}=item;
    const label=ticker+' '+biasPoints(score)+', '+bias_label+', '+bull_count+' bullish and '+bear_count+' bearish confirmations';
    return '<button class="bias-bar-row" data-inspect-bias="'+ticker+'" aria-label="'+label+'" aria-pressed="'+(ticker===selected)+'"><span>'+ticker+'</span><span class="bias-track" aria-hidden="true"><i class="'+biasTone(score)+'" style="--start:'+(50+Math.min(0,score)/2)+'%;--length:'+Math.abs(score)/2+'%;--bar-origin:'+(score<0?'right':'left')+'"></i></span><strong class="'+biasTone(score)+'">'+biasPoints(score)+'</strong></button>';
  }).join('');
  return card('−100 bearish to +100 bullish','Conviction scores','<div class="bias-scale"><span>−100</span><span>0</span><span>+100</span></div><div class="bias-bars" tabindex="0" role="region" aria-label="Scrollable conviction scores">'+bars+'</div>');
}
function biasTable(items,selected) {
  const headings=['Ticker','Price','Score','Bias','Bull','Bear','Status','20-session positive rate','RSI','RVOL','vs. 50 EMA','ATH drawdown'];
  const body=items.map(item=>{
    const m=item.metrics, edge=m.edge_match||{};
    const cells=[money(m.close),'<strong class="'+biasTone(item.score)+'">'+biasPoints(item.score)+'</strong>',safe(item.bias_label),
      item.bull_count+' / 7',item.bear_count+' / 7',safe(item.flicker_status),item.score_version===2&&edge.matches_current&&edge.sample_size>=10?pct(edge.win_rate_20d):'—',
      m.rsi.toFixed(1),formatFactor(m.rvol),signed(m.dist_ema50),signed(m.drawdown_ath)];
    return '<tr'+(selected===item.ticker?' class="bias-selected"':'')+'><th scope="row"><button data-inspect-bias="'+item.ticker+'" aria-label="Inspect '+item.ticker+' confirmations">'+item.ticker+'</button> <small>'+safe(m.date||'')+'</small></th>'+cells.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
  }).join('');
  return card('Asset comparison','Multi-Factor Bias Matrix','<div class="gamma-table-wrap" tabindex="0" role="region" aria-label="Scrollable bias matrix"><table class="gamma-table bias-table"><thead><tr>'+headings.map(v=>'<th scope="col">'+v+'</th>').join('')+'</tr></thead><tbody>'+body+'</tbody></table></div>');
}
function biasInspector(item,items) {
  const options=items.map(asset=>'<option value="'+asset.ticker+'" '+(asset.ticker===item.ticker?'selected':'')+'>'+asset.ticker+'</option>').join('');
  const edge=item.metrics.edge_match||{};
  const layers=item.checklist.map(layer=>{
    const points=Number(layer.points), direction=points>0?'Bullish':points<0?'Bearish':
      layer.available===false?'Unscored':'Neutral';
    return '<article class="bias-layer '+(points>0?'up':points<0?'down':'muted')+'"><div><strong>'+safe(layer.layer)+'</strong><span>'+direction+'</span><b>'+biasPoints(points)+' pts</b></div><p>'+safe(layer.detail)+'</p></article>';
  }).join('');
  const match=edge.matches_current===false?'No current match · Reference only: '+safe(edge.rule_name):edge.sample_size>0?safe(edge.rule_name)+' · '+edge.sample_size+' non-overlapping matches':'No historical matches for this setup';
  const signals=item.checklist.map(layer=>({label:layer.layer,points:Number(layer.points)}));
  const mixed=signals.some(row=>row.points>0)&&signals.some(row=>row.points<0);
  const comparison='Layer total '+biasPoints(item.raw_score??item.checklist.reduce((sum,row)=>sum+Number(row.points),0))+' · Displayed score '+biasPoints(item.score)
    +(item.raw_score!=null&&item.raw_score!==item.score?' (capped at ±100)':'');
  return card(item.ticker+' · '+safe(item.bias_label),'Confirmation Layer Inspector','<div class="bias-layers">'+layers+'</div><p class="bias-match">'+match+'</p>'
    +'<p class="vol-chart-hint">'+(mixed?'Signals disagree · ':'')+comparison+'</p>'+(edge.matches_current===false?'':historicalComparison(edge))+biasStudyPanel(item),
    '<label>Asset <select id="bias-asset">'+options+'</select></label>','bias-inspector');
}

const biasStudies=new Map();
function selectedBiasItem() {
  const items=remoteBias.get(biasSelection.scope);
  return items?.find(item=>item.ticker===biasSelection.ticker)||items?.[0];
}
function biasStudyKey(item) {
  return [item.ticker,item.metrics.date,item.score_version,item.score,item.checklist.map(x=>x.points).join(',')].join('/');
}
async function loadBiasStudy() {
  const item=selectedBiasItem();
  if(!item||item.score_version!==2) return;
  const key=biasStudyKey(item);
  if(biasStudies.has(key)) return;
  biasStudies.set(key,{loading:true});
  try{
    const study=await readBackend('confluence/'+item.ticker+'/study',{cache:'no-store'});
    biasStudies.set(key,study.as_of===item.metrics.date&&study.current_score===item.score&&study.score_version===item.score_version?study:{error:'The study and score use different snapshots. Refresh the matrix.'});
  }catch(error){biasStudies.set(key,{error:error.message});}
  const selected=selectedBiasItem();
  if(route()==='bias'&&selected&&biasStudyKey(selected)===key) render();
}
function biasStudyPanel(item) {
  if(item.score_version!==2) return '<p class="vol-chart-hint">Archived scoring rules. Connect to the API for the current study.</p>';
  const study=biasStudies.get(biasStudyKey(item));
  if(!study||study.loading||study.error) return '<div class="research-detail"><strong>What changed the score?</strong><p>'
    +safe(study?.error||(selectedBiasItem()?'Loading score study…':'Connect the API to compare past scores.'))+'</p></div>';
  const changes=study.changes.map(row=>'<li>'+safe(row.layer)+' '+biasPoints(row.previous)+' → '+biasPoints(row.current)+'</li>').join('');
  const bands=study.bands.map(row=>'<tr><th scope="row">'+safe(row.label)+'</th><td>'+contracts(row.sample_size)+'</td><td>'
    +pct(row.positive_rate)+'</td><td>'+signed(row.median_return)+'</td></tr>').join('');
  return '<div class="research-detail"><strong>What changed the score?</strong><p>'
    +(study.previous_as_of?safe(study.previous_as_of)+' → '+safe(study.as_of)+' · '+biasPoints(study.score_change)+' pts':'Prior session unavailable.')
    +'</p>'+(study.raw_change!=null&&study.raw_change!==study.score_change?'<p>Layers changed by '+biasPoints(study.raw_change)+' points before the ±100 cap.</p>':'')
    +(changes?'<ul>'+changes+'</ul>':study.previous_as_of?'<p>No layer scored differently.</p>':'')
    +'<details><summary>20-session outcomes by score band</summary><p>'+(study.sample_start?'First sampled close '+safe(study.sample_start)+'. ':'')+'Up to five years of non-overlapping observations. Each score uses only information through that close. Baseline across all sampled dates: '
    +pct(study.baseline.positive_rate)+' positive.</p><div class="gamma-table-wrap" tabindex="0" role="region" aria-label="20-session outcomes by score band"><table class="gamma-table"><thead><tr><th>Band</th><th>Samples</th><th>Positive</th><th>Median</th></tr></thead><tbody>'
    +bands+'</tbody></table></div></details></div>';
}
function biasPage() {
  const source=data.bias;
  if(!source?.assets?.length&&!remoteBias.has(biasSelection.scope)) return hero('Market conviction','Bias Matrix','Compare bullish and bearish confirmations across seven factors.',marketSession||data.prices.SPY.at(-1)[0],true)+'<div class="card empty">No Bias Matrix data in this snapshot. Rebuild the local snapshot to load the scores.</div>';
  const group=source?.groups?.[biasSelection.scope], items=remoteBias.get(biasSelection.scope)||(group?source.assets.filter(asset=>group.includes(asset.ticker)):source.assets);
  const current=items.find(asset=>asset.ticker===biasSelection.ticker)||items[0];
  const sessionDate=current?.metrics?.date||items[0]?.metrics?.date||marketSession||data.prices.SPY.at(-1)[0];
  const header=hero('Market conviction','Bias Matrix','Compare seven signals using completed trading sessions.',sessionDate,true,'SELECTED CLOSE');
  const dates=[...new Set(items.map(it=>it.metrics.date))].sort();
  const isLive=items.length&&items.every(it=>it.score_version===2);
  const asOf=dates.length>1?'Mixed close dates: '+dates[0]+' to '+dates.at(-1):'Through '+(dates[0]||'—');
  const omitted=group?.filter(t=>!items.some(row=>row.ticker===t))||[];
  const scopes=Object.entries(biasScopes).map(([key,label])=>'<button data-bias-scope="'+key+'" aria-pressed="'+(biasSelection.scope===key)+'">'+label+'</button>').join('');
  return header+'<div class="bias-toolbar controls" aria-label="Asset universe">'+scopes+'<span>'+items.length+' assets · '+safe(asOf)+(isLive?' · Completed sessions':' · Archived scores')+(omitted.length?' · Missing: '+safe(omitted.join(', ')):'')+'</span></div>'
    +'<p class="vol-chart-hint">Lean starts at ±25 and strong at ±65. Scores are capped at ±100. The 20-session column shows how often the underlying rose after a similar setup. A dash means no current match or fewer than 10 non-overlapping samples.</p>'
    +(backendRequests.get('bias/'+biasSelection.scope)?.status==='failed'?'<p role="status" class="vol-source-note">Refresh failed. These are the last saved scores.</p>':'')
    +(current?'<div class="bias-main">'+biasChart(items,current.ticker)+biasInspector(current,items)+'</div>'+biasTable(items,current.ticker):'<div class="card empty">No saved assets for this universe.</div>');
}

const flowMetrics = new Map((data.bias?.assets||[]).map(asset=>[asset.ticker,asset.metrics]));
const sectorNames = {XLK:'Technology',XLF:'Financials',XLV:'Health care',XLE:'Energy',XLI:'Industrials',XLY:'Consumer discretionary',XLP:'Consumer staples',XLU:'Utilities',XLB:'Materials',XLC:'Communication services',XBI:'Biotechnology',SMH:'Semiconductors'};
const flowBaskets = [
  ['Growth',['XLK','SMH','XLC','XLY']],['Cyclicals',['XLF','XLI','XLB']],['Defensives',['XLU','XLP','XLV']],['Energy',['XLE']]
];
const mag7Palette=['#f4f5fa','#518fff','#a96aff','#ff5ab4','#00d7e8','#a5ea4b','#fde047'];
const mutedMag7 = new Set();
let mag7Relative=false;
let mag7FlowSnapshot=null;
let mag7RefreshMessage='';
const flowChange = value => '<span class="'+tone(value)+'">'+signed(value)+'</span>';
const flowSignal=status=>{
  const text=String(status??'—');
  const match=text.match(/^\[(Signal|Alert)\]\s*(.*)$/i);
  if(!match) return safe(text);
  const cls=match[1].toLowerCase()==='alert'?'flow-signal-badge is-alert':'flow-signal-badge';
  return '<span class="'+cls+'">'+safe(match[1])+'</span>'+safe(match[2]);
};
let sectorSnapshot=null;
function sectorMetric(ticker) {
  return sectorSnapshot ? sectorSnapshot.get(ticker) : flowMetrics.get(ticker);
}
function flowTable(title,subtitle,tickers,mega=false) {
  const headings=['Ticker','Price','1D','5D','20D',...(mega?['vs. 20 EMA']:[]),'vs. 50 EMA','RSI','RVOL',
    ...(!mega?['ATR stretch']:[]),'ATH DD',...(mega?['20D win','Med 20D']:[]),'Technical state'];
  const namesByTicker=mega?Object.fromEntries(megaCaps.map(([t,n])=>[t,n])):{...names,...sectorNames};
  const rows=tickers.map(t=>{
    const m=mega?(mag7FlowSnapshot?.metrics[t]||data.bias.assets.find(asset=>asset.ticker===t)?.metrics):sectorMetric(t);
    const a=m?{close:m.close,day:m.pct_1d,week:m.pct_5d,month:m.pct_20d,status:m.tech_status}:null;
    if(!m||!a) return '';
    const edge=mega&&m.edge_match?.matches_current&&m.edge_match.sample_size>=10?m.edge_match:null;
    const values=[money(a.close),flowChange(a.day),flowChange(a.week),flowChange(a.month),...(mega?[flowChange(m.dist_ema20)]:[]),flowChange(m.dist_ema50),
      Number.isFinite(m.rsi)?m.rsi.toFixed(1):'—',formatFactor(m.rvol),...(!mega?[signed(m.atr_stretch,' ATR')]:[]),signed(m.drawdown_ath),
      ...(mega?[Number.isFinite(edge?.win_rate_20d)?'<span title="'+edge.sample_size+' historical matches">'+pct(edge.win_rate_20d)+'</span>':'—',flowChange(edge?.median_return_20d)]:[])];
    return '<tr><th scope="row"><button data-chart-symbol="'+t+'" aria-label="Open '+t+' price chart">'+t+'</button> <small>'+safe(namesByTicker[t])+' · '+safe(m.date||'')+'</small></th>'
      +values.map(v=>'<td>'+v+'</td>').join('')+'<td class="flow-signal">'+flowSignal(a.status)+'</td></tr>';
  }).filter(Boolean);
  const table='<div class="gamma-table-wrap flow-scroll" tabindex="0" role="region" aria-label="'+title+'"><table class="gamma-table flow-table"><thead><tr>'
    +headings.map(h=>'<th scope="col">'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table></div>';
  return card(subtitle,title,rows.length?table:'<p>No saved data for this group.</p>');
}
function basketVelocity() {
  const baskets=flowBaskets.map(([label,members])=>{
    const metrics=members.map(sectorMetric);
    const dates=new Set(metrics.map(m=>m?.date));
    const values=metrics.map(m=>m?.pct_5d).filter(Number.isFinite);
    if(dates.size!==1||!metrics[0]?.date) return {label,members,value:NaN};
    return {label,members,value:values.length===members.length?values.reduce((a,b)=>a+b,0)/values.length:NaN};
  });
  const limit=Math.max(1,...baskets.map(b=>Math.abs(b.value)).filter(Number.isFinite));
  const scaleRow='<div class="flow-basket-scale" aria-hidden="true"><span></span><div><span>−'+limit.toFixed(1)+'%</span><span>0%</span><span>+'+limit.toFixed(1)+'%</span></div><span></span></div>';
  const bars=baskets.map(({label,members,value})=>{
    const width=Number.isFinite(value)?Math.abs(value)/limit*48:0;
    return '<div class="flow-basket"><span><strong>'+label+'</strong><small>'+members.join(' · ')+'</small></span>'
      +'<span class="bias-track" aria-hidden="true"><i class="'+tone(value)+'" style="--start:'+(value<0?50-width:50)+'%;--length:'+width+'%;--bar-origin:'+(value<0?'right':'left')+'"></i></span>'
      +'<strong class="'+(Number.isFinite(value)?tone(value):'muted')+'">'+signed(value)+'</strong></div>';
  }).join('');
  return card('Mean five-session return','Basket Velocity Barometer',scaleRow+'<div class="flow-basket-bars">'+bars+'</div>');
}
function mag7Series() {
  const tickers=data.bias.groups.mag7;
  const pricesFor=ticker=>new Map(mag7FlowSnapshot?mag7FlowSnapshot.history[ticker].map(r=>[r.date,r.close]):(data.prices[ticker]||[]).slice(-100).map(r=>[r[0],r[4]]));
  const series=tickers.map((ticker,i)=>({ticker,label:ticker,color:mag7Palette[i],prices:pricesFor(ticker)}));
  const benchmark=pricesFor('QQQ');
  const common=[...(series[0]?.prices.keys()||[])].filter(date=>series.every(s=>s.prices.has(date))&&benchmark.has(date));
  return {series,benchmark,common};
}
function normalizedFlow({series,benchmark,common}) {
  const sessions=common.slice(-61);
  if(sessions.length<2) return card('Price performance','Normalized Returns','<p>Not enough shared sessions to plot returns.</p>');
  const benchmarkWealth=date=>mag7Relative?benchmark.get(date)/benchmark.get(sessions[0]):1;
  const scaled=series.map(s=>({...s,values:sessions.map(date=>(s.prices.get(date)/s.prices.get(sessions[0])/benchmarkWealth(date)-1)*100)}));
  const equal={ticker:'MAG7',label:'Equal weight',color:'var(--amber)',
    values:sessions.map((_,i)=>scaled.reduce((sum,s)=>sum+s.values[i],0)/scaled.length)};
  const all=[...scaled,equal];
  const visible=all.filter(s=>!mutedMag7.has(s.ticker));
  const selector='<button type="button" id="mag7-relative" aria-pressed="'+mag7Relative+'">Relative to QQQ</button>'
    +all.map(s=>'<button data-flow-series="'+s.ticker+'" aria-pressed="'+!mutedMag7.has(s.ticker)+'"><i style="background:'+s.color+'" aria-hidden="true"></i>'+s.label+'</button>').join('');
  if(!visible.length) return card('Price performance','Normalized Returns','<p>Select a ticker to show its return.</p>',selector,'flow-normalized');
  const {y,ticks}=scale([0,...visible.flatMap(s=>s.values)]), x=i=>L+(R-L)*i/(sessions.length-1);
  const lines=visible.map(s=>'<path class="flow-series" data-series-path="'+s.ticker+'" d="'+smoothLine(s.values,x,y)+'" fill="none" stroke="'+s.color+'" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>').join('');
  const baseline='<line x1="'+L+'" x2="'+R+'" y1="'+y(0)+'" y2="'+y(0)+'" stroke="var(--muted)" opacity=".48"/>';
  hoverSeries={size:sessions.length,x,y:i=>y(visible[0].values[i]),text:i=>sessions[i]+'<br>'+visible.map(s=>s.label+' '+signed(s.values[i])).join('<br>')};
  return card(sessions.length+' shared closes',mag7Relative?'Returns Relative to QQQ':'Normalized Returns',
    plotFrame('Normalized returns. Use left and right arrows to inspect a session.',grid(y,ticks,pct,false),baseline+lines,axis(sessions,x,short),true)
    +'<div class="chart-note">Starts at 0% on '+short(sessions[0])+' · Through '+safe(sessions.at(-1))+' · Group starts with equal allocations</div>',selector,'flow-normalized');
}
function flowPage(mega) {
  const group=mega?mag7Series():null;
  const symbols=mega?[]:[...data.bias.groups.indexes,...data.bias.groups.sectors];
  const dates=[...new Set(symbols.map(t=>sectorMetric(t)?.date).filter(Boolean))].sort();
  const missing=symbols.filter(t=>!sectorMetric(t)?.date);
  const date=mega?(mag7FlowSnapshot?.freshness?.as_of||group.common.at(-1)||data.prices.SPY.at(-1)[0]):(dates.length>1?'Mixed dates':dates[0]||'Unavailable');
  const title=mega?'Magnificent 7 Flow':'Index and Sector Flow';
  const subtitle=mega?'Compare completed-session returns, technical signals, and historical outcomes.':'Track index performance and rotation across sector ETFs.';
  const header=hero(mega?'Mega-cap equities':'Market rotation',title,subtitle,date,true);
  if(!data.bias?.assets.length) return header+'<div class="card empty">No technical diagnostics in this snapshot.</div>';
  const groups=data.bias.groups;
  const lagging=mag7FlowSnapshot?.freshness?.lagging_tickers||[];
  const controls=mega?'<div class="vol-toolbar controls"><button id="mag7-refresh" type="button">Refresh Flow</button><span class="muted" role="status">'+safe(freshnessLabel(mag7FlowSnapshot?.freshness,date))+(lagging.length?' · Awaiting '+safe(lagging.join(', ')):'')+(mag7RefreshMessage?' · '+safe(mag7RefreshMessage):'')+'</span></div>':'';
  const notice=mega?'':'<p class="muted">'+(sectorSnapshot?'Completed sessions':'Saved snapshot')+(dates.length>1?' · Check individual session dates':'')+(missing.length?' · Missing '+safe(missing.join(', ')):'')+(backendRequests.get('sector')?.status==='failed'?' · Refresh failed':'')+'</p>';
  return header+controls+notice+'<div class="flow-panels in">'+(mega
    ?flowTable('Mega-Cap Diagnostics','20-session outcomes · Minimum 10 matching setups',groups.mag7,true)+normalizedFlow(group)
    :basketVelocity()+flowTable('Sector ETF Diagnostics','Technical and flow metrics',groups.sectors)+flowTable('Major Indexes','Benchmark diagnostics',groups.indexes))+'</div>';
}

const explorerSelection={horizon:'1Y',view:'Trend'};
const ratioSelection={pair:'SPY/RSP'};
const explorerStudies=new Map();
function priceStudies(symbol) {
  if(explorerStudies.has(symbol)) return explorerStudies.get(symbol);
  let peak=0, peakIndex=0, e20, e50, e200;
  const rows=data.prices[symbol].map(([date,,,,close],i)=>{
    if(close>=peak){peak=close;peakIndex=i;}
    e20=i?e20+2/21*(close-e20):close;
    e50=i?e50+2/51*(close-e50):close;
    e200=i?e200+2/201*(close-e200):close;
    return {date,close,e20,e50,e200,dd:(close/peak-1)*100,days:i-peakIndex};
  });
  explorerStudies.set(symbol,rows);
  return rows;
}
function chartPaths(rows, series, x, y) {
  return series.map(({key,color,dash,width})=>{
    let path='', open=false;
    rows.forEach((r,i)=>{
      if(r.skipped) open=false;
      if(!Number.isFinite(r[key])){open=false;return;}
      path+=(open?'L':'M')+x(i).toFixed(2)+','+y(r[key]).toFixed(2);
      open=true;
    });
    return '<path d="'+path+'" fill="none" stroke="'+color+'" stroke-width="'+(width||1.4)+'" stroke-dasharray="'+(dash||'none')+'"/>';
  }).join('');
}
function chartKey(series) {
  return '<div class="gamma-legend">'+series.map(({label,color})=>'<span><i style="background:'+color+'"></i>'+label+'</span>').join('')+'</div>';
}
const trendSeries=[
  {key:'close',label:'Close',color:'var(--text)',width:2},
  {key:'e20',label:'20 EMA',color:'var(--red)'},
  {key:'e50',label:'50 EMA',color:'#9d8df0'},
  {key:'e200',label:'200 EMA',color:'var(--iv)'}
];
function historicalComparison(edge) {
  const comparison=edge?.comparison;
  if(!comparison) return '';
  const {analogue,baseline,horizon}=comparison;
  const lift=Number.isFinite(analogue.positive_rate)&&Number.isFinite(baseline.positive_rate)
    ? analogue.positive_rate-baseline.positive_rate : NaN;
  return '<div class="research-detail"><strong>'+horizon+'-session comparison</strong><p>Share of positive underlying returns, using non-overlapping samples.</p>'
    +'<div class="vol-metrics"><span>Analogue <strong>'+pct(analogue.positive_rate)+'</strong> · '+contracts(analogue.sample_size)+' samples</span>'
    +'<span>Baseline <strong>'+pct(baseline.positive_rate)+'</strong> · '+contracts(baseline.sample_size)+' samples</span>'
    +'<span>Difference <strong>'+signed(lift,' pp')+'</strong></span><span>Median analogue <strong>'+signed(analogue.median_return)
    +'</strong></span><span>Median baseline <strong>'+signed(baseline.median_return)+'</strong></span></div></div>';
}
function explorerEdge(m) {
  const edge=m?.edge_match;
  if(!edge) return card('Historical odds','Historical Analogue Match','<p>Historical diagnostics are unavailable for this ticker.</p>');
  const stats=[['5D positive',pct(edge.win_rate_5d)],['20D positive',pct(edge.win_rate_20d)],['60D positive',pct(edge.win_rate_60d)],
    ['Median 20D return',signed(edge.median_return_20d)],['Median max adverse excursion',signed(edge.max_adverse_excursion)]];
  return card('Historical outcomes','Historical Analogue Match','<p>'+safe(edge.rule_name)+' · '+contracts(edge.sample_size)+' historical matches</p>'
    +'<div class="vol-metrics">'+stats.map(([k,v])=>'<span>'+k+' <strong>'+(edge.sample_size>=5?v:'—')+'</strong></span>').join('')+'</div>'+historicalComparison(edge));
}
function explorerTrend(all) {
  const limit={'1Y':252,'2Y':504,'5Y':1260,'All':all.length}[explorerSelection.horizon];
  const rows=remoteTicker.get(state.symbol+'/'+explorerSelection.horizon)?.series||all.slice(-limit), values=rows.flatMap(row=>trendSeries.map(s=>row[s.key])).filter(Number.isFinite);
  const x=i=>L+(R-L)*i/Math.max(1,rows.length-1);
  const {y,ticks}=scale(values), ddMin=Math.min(-1,...rows.map(row=>row.dd));
  const ddTop=211, ddBottom=268, ddY=v=>ddTop+(ddBottom-ddTop)*v/ddMin;
  const priceY=v=>T+(y(v)-T)*.69;
  const ddPath=line(rows.map(row=>row.dd),x,ddY);
  const drawdown='<line x1="'+L+'" x2="'+R+'" y1="'+ddTop+'" y2="'+ddTop+'" stroke="var(--grid-line)"/>'
    +'<path d="'+ddPath+'L'+x(rows.length-1)+','+ddTop+'L'+x(0)+','+ddTop+'Z" fill="var(--red)" fill-opacity=".14"/>'
    +'<path d="'+ddPath+'" fill="none" stroke="var(--red)" stroke-width="1.4"/>'
    +'<text x="'+(R+8)+'" y="'+(ddTop+4)+'">0%</text><text x="'+(R+8)+'" y="'+(ddBottom+4)+'">'+pct(ddMin)+'</text>'
    +'<text x="'+L+'" y="'+(ddTop-6)+'">ATH drawdown</text>';
  hoverSeries={size:rows.length,x,y:i=>priceY(rows[i].close),text:i=>{
    const row=rows[i];
    return row.date+' · '+money(row.close)+'<br>EMA 20 '+money(row.e20)+' · EMA 50 '+money(row.e50)
      +'<br>EMA 200 '+money(row.e200)+' · Drawdown '+signed(row.dd);
  }};
  return card('Price trend &amp; drawdown',state.symbol+' historical price',
    plotFrame('Price, moving averages and drawdown. Use the arrow keys to inspect a session.',grid(priceY,ticks,money,false),chartPaths(rows,trendSeries,x,priceY)+drawdown,axis(rows,x,r=>short(r.date)),true)
    +'<div class="chart-note"><span>'+contracts(rows.length)+' sessions</span>'+chartKey(trendSeries)+'</div>',
    ['1Y','2Y','5Y','All'].map(v=>'<button data-explorer-horizon="'+v+'" aria-pressed="'+(explorerSelection.horizon===v)+'">'+v+'</button>').join(''),'explorer-chart');
}
function tickerExplorer(date) {
  const symbol=state.symbol, all=priceStudies(symbol), last=all.at(-1);
  const remote=remoteTicker.get(symbol+'/'+explorerSelection.horizon), flow=flowMetrics.get(symbol);
  const m=remote?.metrics||(flow?.date===last.date?flow:undefined);
  date=remote?.metrics?.date||last.date;
  const head=hero(symbol+' / '+safe(names[symbol]||'Daily OHLC'),'Single Ticker Explorer','Inspect price trends, drawdown, and historical setup odds.',date,true);
  const options=[...explorerSymbols].sort().map(t=>'<option value="'+safe(t)+'" '+(t===symbol?'selected':'')+'>'+safe(tickerLabel(t))+'</option>').join('');
  const controls='<div class="vol-toolbar controls"><label>Underlying <select id="explorer-symbol">'+options+'</select></label>'
    +['Trend','OHLC detail'].map(v=>'<button data-explorer-view="'+v+'" aria-pressed="'+(explorerSelection.view===v)+'">'+v+'</button>').join('')
    +'<button id="explorer-refresh" type="button">Refresh Ticker</button>'
    +'<span class="muted" role="status">'+safe(freshnessLabel(remote?.freshness,date))+'</span></div>';
  const day=m?.pct_1d??daily(priceRows()), emaDistance=m?.dist_ema50??(last.close/last.e50-1)*100;
  const spotPrice=m?.close??last?.close;
  const gRec=latest();
  const rows=priceRows();
  const vol=gRec?.current_iv || m?.expected_vol || m?.rv20 || cleanHv(returns(rows).slice(-30));
  const volSource=gRec?.current_iv ? 'Options IV ('+pct(gRec.current_iv)+')' : (m?.expected_vol_source ? m.expected_vol_source+' ('+pct(vol)+')' : 'HV30 ('+pct(vol)+')');

  const dMove=m?.expected_move_1d != null ? m.expected_move_1d : (spotPrice * (vol / 100) / Math.sqrt(252));
  const dPct=m?.expected_move_1d_pct != null ? m.expected_move_1d_pct : (vol / Math.sqrt(252));
  const dRange=m?.expected_range_1d_str || (money(Math.max(0, spotPrice - dMove)) + ' – ' + money(spotPrice + dMove));

  const wMove=m?.expected_move_1w != null ? m.expected_move_1w : (spotPrice * (vol / 100) * Math.sqrt(5 / 252));
  const wPct=m?.expected_move_1w_pct != null ? m.expected_move_1w_pct : (vol * Math.sqrt(5 / 252));
  const wRange=m?.expected_range_1w_str || (money(Math.max(0, spotPrice - wMove)) + ' – ' + money(spotPrice + wMove));

  const dExp = m?.straddle_1d_scaled
    ? ' · Scaled (' + (m.straddle_1d_raw_dte || m.straddle_1d_dte) + 'D)'
    : (m?.straddle_1d_exp ? ' · ' + short(m.straddle_1d_exp) + ' (' + m.straddle_1d_dte + 'D)' : '');
  const dSub = dRange + dExp + (m?.straddle_1d_cost ? ' · $' + m.straddle_1d_cost.toFixed(2) + ' straddle' : '');

  const wExp = m?.straddle_1w_exp ? ' · ' + short(m.straddle_1w_exp) + ' (' + m.straddle_1w_dte + 'D)' : '';
  const wSub = wRange + wExp + (m?.straddle_1w_cost ? ' · $' + m.straddle_1w_cost.toFixed(2) + ' straddle' : '');

  const metrics=[
    ['Current price',money(spotPrice),'<span class="'+tone(day)+'">'+signed(day)+' · 1D</span>'],
    ['Expected 1D move (straddle)','±'+money(dMove)+' <small style="font-size:11px;font-weight:600;color:var(--muted);">(±'+dPct.toFixed(1)+'%)</small>','<span style="color:var(--text);font-weight:600;">'+dSub+'</span>'],
    ['Expected EOW move (straddle)','±'+money(wMove)+' <small style="font-size:11px;font-weight:600;color:var(--muted);">(±'+wPct.toFixed(1)+'%)</small>','<span style="color:var(--text);font-weight:600;">'+wSub+'</span>'],
    ['50-day EMA',money(m?.ema50??last.e50),'<span class="'+tone(emaDistance)+'">'+signed(emaDistance)+' vs. EMA</span>'],
    ['ATH drawdown',signed(m?.drawdown_ath??last.dd),contracts(m?.days_in_drawdown??last.days)+' sessions since peak'],
    ['14D RSI &amp; volume',m?m.rsi.toFixed(1):'—','RVOL '+formatFactor(m?.rvol)]
  ];
  const summary='<section class="explorer-kpis" aria-label="Ticker metrics">'+metrics.map(([label,value,sub])=>'<div class="gamma-kpi"><small>'+label+'</small><strong>'+value+'</strong><small>'+sub+'</small></div>').join('')+'</section>';
  return head+controls+summary+'<div class="flow-panels in">'+(explorerSelection.view==='Trend'?explorerTrend(all):
    '<div class="grid ohlc-grid">'+priceChart()+'<div class="stack">'+priceStats()+gammaStats(latest())+'</div></div>')+explorerEdge(m)+'</div>';
}
function ratioRows(pair) {
  const [base,denominator]=pair.split('/');
  const other=new Map((data.prices[denominator]||[]).filter(row=>Number.isFinite(row[4])&&row[4]>0).map(row=>[row[0],row[4]]));
  let e20,e50;
  const window=[];
  return (data.prices[base]||[]).filter(row=>Number.isFinite(row[4])&&row[4]>0&&other.has(row[0])).map(([date,,,,close],i)=>{
    const value=close/other.get(date);
    e20=i?e20+2/21*(value-e20):value;
    e50=i?e50+2/51*(value-e50):value;
    window.push(value);
    if(window.length>50) window.shift();
    let envelope=NaN;
    if(window.length===50){
      const avg=window.reduce((a,b)=>a+b,0)/50;
      envelope=2*Math.sqrt(window.reduce((sum,val)=>sum+(val-avg)**2,0)/49);
    }
    return {date,close:value,e20,e50,upper:e50+envelope,lower:e50-envelope};
  }).slice(-500);
}
const savedRatioSummaries={...data.overview.ratios};
let ratioRefreshMessage='';
function ratioStudy(pair) {
  const remote=remoteRatios.get(pair), study=remote?.study;
  if(!study) return '';
  const legs=study.legs.map(leg=>'<span>'+safe(leg.ticker)+' <strong>'+signed(leg.return_5d)+'</strong> 5D · <strong>'
    +signed(leg.return_20d)+'</strong> 20D</span>').join('');
  const outcomes=study.events.map(row=>'<tr><th scope="row">'+safe(row.label)+'</th><td>'+contracts(row.sample_size)+'</td><td>'
    +pct(row.positive_rate)+'</td><td class="'+tone(row.median_return)+'">'+signed(row.median_return)+'</td></tr>').join('');
  return card(pair,'Leg Returns and Historical Setups','<div class="vol-metrics ratio-leg-returns">'+legs+'</div>'
    +'<div class="gamma-table-wrap" tabindex="0" role="region" aria-label="Leg returns and historical setups"><table class="gamma-table ratio-study-table"><thead><tr><th>Setup</th><th>Samples</th><th>Positive ratio return</th><th>Median ratio return</th></tr></thead>'
    +'<tbody>'+outcomes+'</tbody></table></div><p class="vol-chart-hint">Through '+safe(remote.freshness.as_of)+' · '+study.horizon+' sessions after each non-overlapping event.</p>','','wide in');
}
function ratioPage() {
  const pair=ratioSelection.pair, remote=remoteRatios.get(pair), rows=remote?.rows||ratioRows(pair);
  const series=[
    {key:'close',label:pair,color:'var(--text)',width:2},
    {key:'e20',label:'20 EMA',color:'#7cd0d9'},
    {key:'e50',label:'50 EMA',color:'var(--iv)'},
    {key:'upper',label:'+2σ',color:'var(--red)',dash:'4 4'},
    {key:'lower',label:'−2σ',color:'var(--green)',dash:'4 4'}
  ];
  const date=rows.at(-1)?.date||'—';
  const head=hero('Relative strength','Synthetic Ratio Rotations','Track breadth, mega-cap concentration, and small-cap rotation.',date,true);
  const lagging=remote?.freshness?.lagging_tickers||[];
  const controls='<div class="vol-toolbar controls"><button id="ratio-refresh" type="button">Refresh Ratios</button><span class="muted" role="status">'+safe(freshnessLabel(remote?.freshness,date))+(lagging.length?' · Awaiting '+safe(lagging.join(', ')):'')+(ratioRefreshMessage?' · '+safe(ratioRefreshMessage):'')+'</span></div>';
  const picker='<label>Ratio <select id="rotation-pair">'+breadthPairs.map(([key,name])=>'<option value="'+key+'" '+(key===pair?'selected':'')+'>'+key+' · '+name+'</option>').join('')+'</select></label>';
  if(!rows.length) return head+controls+card('Relative strength',pair,'<p>No matching sessions for this ratio.</p>',picker);
  const x=i=>L+(R-L)*i/Math.max(1,rows.length-1);
  const {y,ticks}=scale(rows.flatMap(row=>series.map(s=>row[s.key])).filter(Number.isFinite));
  const fmt=v=>Number.isFinite(v)?v.toFixed(4):'—';
  hoverSeries={size:rows.length,x,y:i=>y(rows[i].close),text:i=>{
    const row=rows[i];
    return row.date+' · '+pair+' '+fmt(row.close)+'<br>EMA 20 '+fmt(row.e20)+' · EMA 50 '+fmt(row.e50)
      +'<br>Lower '+fmt(row.lower)+' · Upper '+fmt(row.upper);
  }};
  const summary=breadthPairs.find(([key])=>key===pair);
  const saved=savedRatioSummaries[pair];
  const summaryValues=remote?remote.summary:(saved&&(!saved.freshness?.as_of||saved.freshness.as_of===date)?{...saved,freshness:{status:'saved',as_of:date}}:null);
  const latestRow=rows.at(-1)||{};
  const emaDist=Number.isFinite(latestRow.close)&&Number.isFinite(latestRow.e50)&&latestRow.e50?((latestRow.close/latestRow.e50-1)*100):NaN;
  const bandSpan=Number.isFinite(latestRow.upper)&&Number.isFinite(latestRow.lower)?(latestRow.upper-latestRow.lower):NaN;
  const bandPct=Number.isFinite(bandSpan)&&bandSpan>0?((latestRow.close-latestRow.lower)/bandSpan*100):NaN;
  const levelsCard=card(pair,'Technical Levels',
    stat('Current ratio',fmt(latestRow.close))
    +stat('20-day EMA',fmt(latestRow.e20),'cyan')
    +stat('50-day EMA',fmt(latestRow.e50),'iv')
    +stat('vs. 50-day EMA',Number.isFinite(emaDist)?signed(emaDist):'—',Number.isFinite(emaDist)?tone(emaDist):'')
    +stat('+2σ upper band',fmt(latestRow.upper),'down')
    +stat('−2σ lower band',fmt(latestRow.lower),'up')
    +stat('2σ band position',Number.isFinite(bandPct)?pct(bandPct):'—','amber'));
  return head+controls+'<div class="grid rotation-grid in">'+card(rows.length+'-session view',pair+' ratio',
    plotFrame('Price ratio, moving averages and two-sigma bands. Use the arrow keys to inspect sessions.',grid(y,ticks,fmt,false),chartPaths(rows,series,x,y),axis(rows,x,row=>shortYear(row.date)),true)
    +'<div class="chart-note"><span>'+contracts(rows.length)+' sessions · Through '+safe(date)+' · Bands use the 50-session EMA ± twice the sample standard deviation of 50 ratio closes.</span>'+chartKey(series)+'</div>',picker,'rotation-chart')
    +'<div class="stack rotation-side">'+breadthCard(summary,summaryValues,4)+levelsCard+'</div></div>'
    +ratioStudy(pair);
}

const hiddenRelativeWindows=new Set();
// Searchable pair ideas are independent of the saved price universe.
const relativeNames={
  ADI:'Analog Devices',AMAT:'Applied Materials',ASML:'ASML',KLAC:'KLA',LRCX:'Lam Research',
  MRVL:'Marvell Technology',NXPI:'NXP Semiconductors',ON:'ON Semiconductor',TXN:'Texas Instruments',
  MCHP:'Microchip Technology',WDC:'Western Digital',SNDK:'SanDisk',STX:'Seagate Technology',
  ALAB:'Astera Labs',CRDO:'Credo Technology',DELL:'Dell Technologies',HPE:'Hewlett Packard Enterprise',
  ANET:'Arista Networks',CSCO:'Cisco Systems',IBM:'IBM',SMCI:'Super Micro Computer',
  ADBE:'Adobe',NOW:'ServiceNow',PANW:'Palo Alto Networks',CRWD:'CrowdStrike',NET:'Cloudflare',
  DDOG:'Datadog',APP:'AppLovin',SHOP:'Shopify',UBER:'Uber',ABNB:'Airbnb',TEAM:'Atlassian',
  INTC:'Intel',GOOG:'Alphabet Class C','BRK-B':'Berkshire Hathaway Class B','BRK-A':'Berkshire Hathaway Class A',
  AXP:'American Express',V:'Visa',MA:'Mastercard',C:'Citigroup',WFC:'Wells Fargo',MS:'Morgan Stanley',
  BLK:'BlackRock',SCHW:'Charles Schwab',BX:'Blackstone',KKR:'KKR',CME:'CME Group',
  COST:'Costco',WMT:'Walmart',TGT:'Target',LOW:'Lowes',HD:'Home Depot',MCD:'McDonalds',
  SBUX:'Starbucks',NKE:'Nike',KO:'Coca-Cola',PEP:'PepsiCo',PM:'Philip Morris International',
  T:'AT&T',VZ:'Verizon',TMUS:'T-Mobile',CMCSA:'Comcast',UBS:'UBS Group',
  PFE:'Pfizer',JNJ:'Johnson & Johnson',MRK:'Merck',ABBV:'AbbVie',AMGN:'Amgen',GILD:'Gilead Sciences',
  ISRG:'Intuitive Surgical',NVO:'Novo Nordisk',VRTX:'Vertex Pharmaceuticals',UNH:'UnitedHealth Group',
  GE:'GE Aerospace',GEV:'GE Vernova',VST:'Vistra',CEG:'Constellation Energy',NEE:'NextEra Energy',
  ETN:'Eaton',LMT:'Lockheed Martin',RTX:'RTX',DE:'Deere',UPS:'UPS',FDX:'FedEx',COP:'ConocoPhillips',
  FCX:'Freeport-McMoRan',NEM:'Newmont',BABA:'Alibaba',PDD:'PDD Holdings',JD:'JD.com',
  SOXX:'Semiconductor ETF',SOXL:'3x Semiconductor Bull ETF',SOXS:'3x Semiconductor Bear ETF',
  QQQM:'Nasdaq 100 ETF',TQQQ:'3x Nasdaq 100 Bull ETF',SQQQ:'3x Nasdaq 100 Bear ETF',
  VOO:'Vanguard S&P 500 ETF',VTI:'Total US Stock Market ETF',VEA:'Developed Markets ETF',
  VXUS:'Total International Stock ETF',VUG:'Growth ETF',VTV:'Value ETF',SCHD:'US Dividend Equity ETF',
  IWF:'Russell 1000 Growth ETF',IWD:'Russell 1000 Value ETF',IWB:'Russell 1000 ETF',
  MDY:'S&P MidCap 400 ETF',IJR:'S&P SmallCap 600 ETF',IWM:'Russell 2000 ETF',
  KRE:'Regional Banking ETF',XRT:'Retail ETF',XME:'Metals and Mining ETF',XOP:'Oil and Gas Exploration ETF',
  ITA:'Aerospace and Defense ETF',IGV:'Software ETF',KWEB:'China Internet ETF',ARKK:'ARK Innovation ETF',
  EEM:'Emerging Markets ETF',EFA:'EAFE ETF',EWJ:'Japan ETF',EWZ:'Brazil ETF',INDA:'India ETF',
  AGG:'US Aggregate Bond ETF',BND:'Total Bond Market ETF',LQD:'Investment Grade Corporate Bond ETF',
  SHY:'1-3 Year Treasury ETF',IEI:'3-7 Year Treasury ETF',IEF:'7-10 Year Treasury ETF',TIP:'Inflation-Protected Treasury ETF',
  SGOV:'0-3 Month Treasury ETF',BIL:'1-3 Month Treasury Bill ETF',UUP:'US Dollar Bullish Fund',
  ...names
};
function relativeMatches(query){
  const q=query.trim().toUpperCase();
  const catalog=new Map(Object.entries(relativeNames));
  for(const symbol of explorerSymbols) if(!catalog.has(symbol)) catalog.set(symbol,'');
  for(const row of remoteLeaders?.leaders||[]) if(!catalog.has(row.symbol)) catalog.set(row.symbol,row.name);
  for(const symbol of [relativeSelection.left,relativeSelection.right]) if(!catalog.has(symbol)) catalog.set(symbol,'');
  const rank=t=>t===q?0:t.startsWith(q)?1:2;
  return [...catalog].filter(([t,name])=>/^[A-Z0-9][A-Z0-9.-]{0,14}$/.test(t)&&(t.includes(q)||(name||'').toUpperCase().includes(q)))
    .sort(([a],[b])=>rank(a)-rank(b)||a.localeCompare(b));
}
const relativeSelection={left:'SMH',right:'QQQ',draftLeft:'SMH',draftRight:'QQQ',range:252,bandWindow:20};
const relativeHistories=new Map(), relativeErrors=new Map();
const relativeKey=()=>relativeSelection.left+'/'+relativeSelection.right;
const relativeFmt=(v,digits=2)=>Number.isFinite(v)?v.toFixed(digits):'&mdash;';
function relativeData() {
  const {left,right}=relativeSelection, remote=relativeHistories.get(relativeKey());
  const saved=t=>(data.prices[t]||[]).map(row=>[row[0],row[4]]);
  const a=remote?.histories[left]?.rows||saved(left), b=remote?.histories[right]?.rows||saved(right);
  const result=relativeMath.calculate(a,b,relativeSelection.range,relativeSelection.bandWindow,remote?.sessions);
  return {result,remote,a,b};
}
function relativePage() {
  const {left,right,draftLeft,draftRight,range,bandWindow}=relativeSelection, pair=relativeKey();
  const {result,remote,a,b}=relativeData(), {rows,latest,overall}=result;
  const error=relativeErrors.get(pair)||'';
  const head=hero('Relative value','Relative Trading','Compare two assets, measure their return relationship, and track the price ratio.',latest?.date,true,'LAST MATCHED SESSION');
  const leg=(ticker,draft,side,history)=>{
    const last=latest?.[side], ownDate=history.at(-1)?.[0];
    const name=relativeNames[ticker]||ticker;
    const prev=latest?.skipped?undefined:rows.at(-2)?.[side];
    const change=Number.isFinite(last)&&prev?signed((last/prev-1)*100):'&mdash;';
    return '<section class="relative-leg"><label for="relative-'+side+'">'+(side==='left'?'Numerator / left leg':'Denominator / right leg')+'</label>'
      +'<div class="relative-lookup"><input id="relative-'+side+'" name="'+side+'" role="combobox" aria-autocomplete="list" aria-expanded="false" aria-controls="relative-list-'+side+'" value="'+safe(draft)+'" placeholder="Ticker or company" maxlength="60" autocomplete="off" spellcheck="false" required>'
      +'<div class="relative-list" id="relative-list-'+side+'" role="listbox" aria-label="Ticker suggestions" hidden></div></div>'
      +'<div class="relative-leg-name">'+safe(name)+'</div><strong class="relative-leg-price">'+money(last)+'</strong>'
      +'<span class="'+(Number.isFinite(last)&&prev?tone(last/prev-1):'muted')+'">'+change+' <small>last matched return</small></span>'
      +'<small class="muted">'+(ownDate?'History through '+safe(ownDate):'No history loaded')+'</small></section>';
  };
  const periodLabel=overall.count+(overall.count===1?' return':' returns');
  const rowsOfStats=relativeMath.windows.map(n=>[n+'D rolling',latest?.rolling[n]]).concat([[periodLabel,overall]]);
  const periodDates=result.returnStart?safe(result.returnStart)+' to '+safe(result.returnEnd):'No consecutive session returns';
  const warnings=[];
  if(result.gaps) warnings.push(result.gaps+' missing session'+(result.gaps===1?'':'s')+'. Returns across gaps are excluded.');
  if(latest&&remote?.completed&&latest.date<remote.completed) warnings.push('Last shared close '+safe(latest.date)+'. Expected '+safe(remote.completed)+'.');
  if(latest&&!remote) warnings.push('Saved history. Session completeness is unverified.');
  const stats='<div class="relative-metrics"><div class="relative-stat-title">Return relationship <small>'+safe(left)+' on '+safe(right)+'</small></div><table class="relative-stat-table"><thead><tr><th>Window</th><th>Correlation</th><th>Beta</th></tr></thead><tbody>'
    +rowsOfStats.map(([label,m],i)=>'<tr class="'+(i===3?'relative-full-period':'')+'"><th scope="row">'+label+'</th><td title="'+(m?.count||0)+' matching returns">'+relativeFmt(m?.correlation)+'</td><td>'+relativeFmt(m?.beta)+'</td></tr>').join('')+'</tbody></table><small class="muted">'+periodDates+'</small></div>';
  const definitions='<dl class="relative-definitions">'
    +'<div><dt>Correlation</dt><dd>Correlation measures how closely daily returns move together. At +1 they move in perfect sync, at &minus;1 they move in opposite directions, and at 0 they have no linear relationship.</dd></div>'
    +'<div><dt>Beta</dt><dd>Beta measures how sensitive the left ticker was to the right ticker. For example, a beta of 1.5 means a one percentage point increase in the right ticker&rsquo;s daily return was associated with a 1.5 percentage point increase in the left ticker&rsquo;s return, on average. Swapping the tickers can change beta.</dd></div></dl>';
  const form='<section class="card relative-calc in"><div class="relative-toolbar"><span class="muted" role="status">'+safe(error?error+(latest?' Showing previous available history.':''):remote?'Market data loaded':latest?'Saved snapshot':'Loading daily history...')+'</span></div>'
    +(warnings.length?'<p class="relative-method muted" role="status">'+warnings.join(' ')+'</p>':'')
    +'<form id="relative-form"><div class="relative-pair-grid">'+leg(left,draftLeft,'left',a)+stats+leg(right,draftRight,'right',b)+'</div>'+definitions
    +'<div class="relative-actions controls"><button id="relative-compare" type="submit" class="relative-primary">Compare pair</button><button id="relative-swap" type="button">&#8646; Swap legs</button><button id="relative-refresh" type="button">Reload data</button></div><p class="relative-validation muted" id="relative-validation" role="status"></p></form></section>';
  if(!rows.length) return head+form+card('Price ratio',safe(pair),' <p class="relative-empty">No overlapping daily close history. Choose two symbols with matching market sessions.</p>','','in');
  const ratioSeries=[
    {key:'ratio',label:safe(pair),color:'var(--text)',width:2.3},
    {key:'mean',label:bandWindow+'D mean',color:'var(--amber)',width:1.6},
    {key:'upper2',label:'+2&sigma;',color:'var(--red)',width:1.6},
    {key:'lower2',label:'-2&sigma;',color:'var(--green)',width:1.6}
  ];
  const x=i=>L+(R-L)*i/Math.max(1,rows.length-1), {y,ticks}=scale(rows.flatMap(r=>ratioSeries.map(s=>r[s.key])).filter(Number.isFinite));
  const fmt=v=>relativeFmt(v,4);
  hoverSeries={size:rows.length,x,y:i=>y(rows[i].ratio),text:i=>{
    const r=rows[i]; return safe(r.date)+' &middot; '+safe(pair)+' '+fmt(r.ratio)+'<br>Mean '+fmt(r.mean)+' &middot; Z '+relativeFmt(r.z)+'<br>-2&sigma; '+fmt(r.lower2)+' &middot; +2&sigma; '+fmt(r.upper2)+'<br>20D corr '+relativeFmt(r.corr20)+' &middot; beta '+relativeFmt(r.beta20);
  }};
  const kpi=(label,value,sub)=>'<div class="gamma-kpi"><small>'+label+'</small><strong>'+value+'</strong><small>'+sub+'</small></div>';
  const kpis='<div class="relative-ratio-kpis">'+kpi('Current ratio',fmt(latest.ratio),safe(pair))+kpi('Rolling mean',fmt(latest.mean),bandWindow+' sessions')+kpi('Standard deviation',fmt(latest.sd),'Sample &sigma;')+kpi('Z-score',relativeFmt(latest.z),'Distance from mean')+'</div>';
  const ranges=[[21,'1M'],[63,'3M'],[126,'6M'],[252,'1Y'],[500,'2Y']].map(([n,label])=>'<button type="button" data-relative-range="'+n+'" aria-pressed="'+(range===n)+'">'+label+'</button>').join('');
  const bandPicker='<label>Bands <select id="relative-band">'+[10,20,50,60,120].map(n=>'<option value="'+n+'" '+(bandWindow===n?'selected':'')+'>'+n+'D</option>').join('')+'</select></label>';
  const chart=card('Daily close ratio',safe(pair)+' spread',kpis+plotFrame('Price ratio, rolling mean and two-standard-deviation lines. Use arrow keys to inspect sessions.',grid(y,ticks,fmt),chartPaths(rows,ratioSeries,x,y),axis(rows,x,r=>shortYear(r.date)),true)
    +'<div class="chart-note"><span>'+rows.length+' matched sessions &middot; '+safe(result.first)+' to '+safe(result.last)+'</span>'+chartKey(ratioSeries)+'</div>',ranges+bandPicker,'relative-ratio-card in');
  const trend=(metric,title,colors)=>{
    const choices=relativeMath.windows.map((n,i)=>({key:metric+n,label:n+'D',color:colors[i],width:i===1?2:1.2}));
    const series=choices.filter(item=>!hiddenRelativeWindows.has(item.key));
    const toggles='<div class="relative-window-buttons" role="group" aria-label="'+title+' windows">'+choices.map(({key,label,color})=>
      '<button type="button" data-relative-window="'+key+'" aria-pressed="'+!hiddenRelativeWindows.has(key)+'" style="--window-color:'+color+'">'+label+'</button>'
    ).join('')+'</div>';
    const panel=body=>card('Rolling relationship',title,body,toggles,'relative-trend-card in');
    if(!series.length) return panel('<p class="relative-empty">Select a window to show '+title.toLowerCase()+'.</p>');
    const values=rows.flatMap(r=>series.map(s=>r[s.key])).filter(Number.isFinite);
    if(!values.length) return panel('<p class="relative-empty">Requires consecutive returns and a varying benchmark. Correlation also needs variation in both legs.</p>');
    const {bottom,top,ticks}=relativeMath.rollingAxis(values,metric);
    const domain={y:v=>B-(v-bottom)/(top-bottom)*(B-T),ticks};
    return panel(plotFrame(title+' over time',grid(domain.y,domain.ticks,v=>v.toFixed(2)),chartPaths(rows,series,x,domain.y),axis(rows,x,r=>shortYear(r.date))));
  };
  const source=remote?[...new Set([remote.histories[left].source,remote.histories[right].source])].join(' / '):'Saved dashboard snapshot';
  const note='<p class="relative-method muted">'+safe(source)+' &middot; Statistics use simple returns between consecutive trading sessions with both closes available. The period row uses up to '+range+' daily returns. Rolling statistics and bands restart after a missing session. Bands use the '+bandWindow+'-session simple mean and sample standard deviation. Undefined statistics are shown as a dash.</p>';
  return head+form+chart+'<div class="relative-trends">'+trend('corr','Rolling correlation',['#7cd0d9','var(--amber)','var(--iv)'])+trend('beta','Rolling beta',['#7cd0d9','var(--amber)','var(--iv)'])+'</div>'+note;
}
function relativeSymbolForInput(value){
  const symbol=relativeMath.normalizeSymbol(value);
  if(!symbol) return '';
  const matches=relativeMatches(value);
  if(matches.length===1 && value.trim().length>=5 && matches[0][1]?.toUpperCase().startsWith(value.trim().toUpperCase())) return matches[0][0];
  return symbol;
}
function applyRelativePair(left,right) {
  left=relativeSymbolForInput(left); right=relativeSymbolForInput(right);
  if(![left,right].every(t=>/^[A-Z0-9][A-Z0-9.-]{0,14}$/.test(t))) {
    byId('relative-validation').textContent='Enter valid stock or ETF symbols.'; return;
  }
  Object.assign(relativeSelection,{left,right,draftLeft:left,draftRight:right});
  render();
}
function bindRelative() {
  const s=relativeSelection;
  for(const side of ['left','right']){
    const input=byId('relative-'+side),list=byId('relative-list-'+side);
    if(!input||!list) continue;
    const field=side==='left'?'draftLeft':'draftRight';
    let active=-1, matches=[];
    function closeList(){
      list.hidden=true;
      input.setAttribute('aria-expanded','false');
      input.removeAttribute('aria-activedescendant');
    }
    function showList(query){
      matches=relativeMatches(query);
      active=-1;
      input.removeAttribute('aria-activedescendant');
      list.innerHTML=matches.map(([t,name],i)=>'<div id="'+list.id+'-'+i+'" role="option" aria-selected="false" data-symbol-index="'+i+'"><strong>'+safe(t)+'</strong><span>'+safe(name||'')+'</span></div>').join('')
        ||'<div class="muted">Press Compare pair to look up an unlisted ticker.</div>';
      list.hidden=false;
      list.scrollTop=0;
      input.setAttribute('aria-expanded','true');
    }
    function choose(i){
      input.value=s[field]=matches[i][0];
      closeList();
    }
    input.addEventListener('focus',()=>{input.select();showList('');});
    input.addEventListener('mouseup',e=>{if(input.selectionStart===0&&input.selectionEnd===input.value.length) e.preventDefault();});
    input.addEventListener('click',()=>{if(list.hidden) showList('');});
    input.addEventListener('blur',closeList);
    input.addEventListener('input',()=>{s[field]=input.value;showList(input.value);});
    list.addEventListener('mousedown',e=>e.preventDefault());
    list.addEventListener('click',e=>{
      const option=e.target.closest('[data-symbol-index]');
      if(option) choose(Number(option.dataset.symbolIndex));
    });
    input.addEventListener('keydown',e=>{
      if(e.key==='Escape'){closeList();return;}
      if(e.key==='Enter'&&!list.hidden&&active>=0){e.preventDefault();choose(active);return;}
      if(!['ArrowDown','ArrowUp'].includes(e.key)) return;
      e.preventDefault();
      if(list.hidden) showList('');
      if(!matches.length) return;
      if(active>=0) list.children[active].setAttribute('aria-selected','false');
      active=e.key==='ArrowDown'?(active+1)%matches.length:active<=0?matches.length-1:active-1;
      const item=list.children[active];
      item.setAttribute('aria-selected','true');
      input.setAttribute('aria-activedescendant',item.id);
      item.scrollIntoView({block:'nearest'});
    });
  }
  byId('relative-form')?.addEventListener('submit',e=>{e.preventDefault();applyRelativePair(s.draftLeft,s.draftRight);});
  byId('relative-swap')?.addEventListener('click',()=>applyRelativePair(s.draftRight,s.draftLeft));
  byId('relative-refresh')?.addEventListener('click',e=>{
    const button=e.currentTarget; button.disabled=true; button.textContent='Loading...';
    Promise.resolve(loadPageData(true)).finally(()=>{if(button.isConnected){button.disabled=false;button.textContent='Reload data';}});
  });
  for(const button of document.querySelectorAll('[data-relative-range]')) button.addEventListener('click',()=>{s.range=Number(button.dataset.relativeRange);render();});
  for(const button of document.querySelectorAll('[data-relative-window]')){
    button.addEventListener('click',()=>{
      const key=button.dataset.relativeWindow;
      if(hiddenRelativeWindows.has(key)) hiddenRelativeWindows.delete(key);
      else hiddenRelativeWindows.add(key);
      render();
      document.querySelector('[data-relative-window="'+key+'"]')?.focus({preventScroll:true});
    });
  }
  byId('relative-band')?.addEventListener('change',e=>{s.bandWindow=Number(e.target.value);render();byId('relative-band')?.focus({preventScroll:true});});
}

function compactMoney(value, isSigned = false, trillionDecimals = 3) {
  if (!Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  const sign = isSigned ? (value >= 0 ? '+' : '−') : (value < 0 ? '−' : '');
  if (abs >= 1e12) return sign + '$' + (abs / 1e12).toFixed(trillionDecimals) + ' T';
  if (abs >= 1e9) return sign + '$' + (abs / 1e9).toFixed(abs >= 1e10 ? 1 : 2) + ' B';
  if (abs >= 1e6) return sign + '$' + (abs / 1e6).toFixed(1) + ' M';
  return sign + money(abs);
}
const peText = value => Number.isFinite(value) && value > 0 ? value.toFixed(1) + '×' : '—';
const trianglePct = value => Number.isFinite(value) ? value===0 ? '0.00%' : (value > 0 ? '▴ ' : '▾ ') + Math.abs(value).toFixed(2) + '%' : '—';
const STARRED_LEADERS_KEY = 'leaders-starred-v1';
function loadStarredLeaders() {
  try {
    const raw = localStorage.getItem(STARRED_LEADERS_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(parsed) ? parsed : []);
  } catch {
    return new Set();
  }
}
const starredLeaders = loadStarredLeaders();
function saveStarredLeaders() {
  try { localStorage.setItem(STARRED_LEADERS_KEY, JSON.stringify([...starredLeaders])); } catch {}
}
const leadersSelection = {sort:'market_cap', dir:'desc', query:''};
let remoteLeaders = null;
let leadersRefreshMessage = '';
const leadersPrimarySorts = [
  ['market_cap', 'Market Cap', 'desc'],
  ['implied_earnings', 'Est. TTM Earnings', 'desc'],
  ['trailing_pe', 'P/E ratio', 'asc'],
  ['mcap_gain_1d', 'Est. 1D Cap Change', 'desc'],
];
const leadersAllSorts = leadersPrimarySorts;
function leaderSortField(sortKey) {
  return sortKey === 'trailing_pe_asc' || sortKey === 'trailing_pe_desc' ? 'trailing_pe' : sortKey;
}
function leaderMetricValue(row, field) {
  if (field === 'trailing_pe' || field === 'forward_pe' || field === 'price_to_book') {
    return Number.isFinite(row[field]) && row[field] > 0 ? row[field] : NaN;
  }
  if (field === 'name') return (row.name || row.symbol || '').toUpperCase();
  return row[field];
}
function rankedLeaders() {
  const raw = remoteLeaders?.leaders || [];
  const base = raw.filter(r => !r.secondary_class).slice(0, 100)
    .map((row, idx) => ({...row, cap_rank: idx + 1}));
  const q = leadersSelection.query.trim().toUpperCase();
  const filtered = base.filter(row => {
    if (q && !row.symbol.includes(q) && !row.name.toUpperCase().includes(q) && !(row.full_name || '').toUpperCase().includes(q)) return false;
    return true;
  });
  const field = leaderSortField(leadersSelection.sort);
  const ascending = leadersSelection.dir === 'asc';
  const sorted = [...filtered].sort((a, b) => {
    const va = leaderMetricValue(a, field);
    const vb = leaderMetricValue(b, field);
    if (field === 'name') {
      const cmp = String(va).localeCompare(String(vb));
      return (ascending ? cmp : -cmp) || (a.cap_rank - b.cap_rank);
    }
    const fa = Number.isFinite(va), fb = Number.isFinite(vb);
    if (fa !== fb) return fb - fa;
    if (!fa && !fb) return a.cap_rank - b.cap_rank;
    const diff = ascending ? va - vb : vb - va;
    return diff || (a.cap_rank - b.cap_rank);
  });
  return {base, rows: sorted};
}
function leaderLogo(symbol) {
  const clean = safe(symbol);
  const url = 'https://assets.parqet.com/logos/symbol/' + encodeURIComponent(symbol) + '?format=png';
  return '<span class="leader-logo-wrap">'
    + '<img class="leader-logo" src="' + url + '" alt="" loading="lazy" decoding="async" onerror="this.hidden=true;this.nextElementSibling.hidden=false">'
    + '<span class="leader-monogram" hidden>' + clean.slice(0, 4) + '</span>'
    + '</span>';
}
function formatLeaderCell(row, key) {
  const val = row[key];
  if (key === 'market_cap') return {text: compactMoney(val), cls: ''};
  if (key === 'price') return {text: money(val), cls: ''};
  if (key === 'change_1d_pct' || key === 'change_52w_pct') return {text: trianglePct(val), cls: Number.isFinite(val) ? tone(val) : ''};
  if (key === 'mcap_gain_1d' || key === 'mcap_gain_52w') return {text: compactMoney(val, true), cls: Number.isFinite(val) ? tone(val) : ''};
  if (key === 'implied_earnings') return {text: compactMoney(val, Number.isFinite(val) && val < 0), cls: Number.isFinite(val) ? tone(val) : ''};
  if (key === 'trailing_pe' || key === 'forward_pe' || key === 'price_to_book') return {text: peText(val), cls: ''};
  if (key === 'dist_50dma_pct' || key === 'dist_200dma_pct' || key === 'dd_52w_high_pct' || key === 'fwd_eps_growth_pct') return {text: signed(val), cls: Number.isFinite(val) ? tone(val) : ''};
  if (key === 'rvol') return {text: formatFactor(val), cls: ''};
  return {text: safe(val), cls: ''};
}
function leadersPage() {
  const primary = (remoteLeaders?.leaders || []).filter(row=>!row.secondary_class);
  const times = primary.map(row=>row.quoted_at).filter(t=>Number.isFinite(Date.parse(t))).sort();
  const fetched = times.length ? optionFetchTime(times.at(-1)) : 'Unavailable';
  const quoteRange = times.length && times[0]!==times.at(-1) ? 'Oldest quote '+optionFetchTime(times[0])+' · ' : '';
  const missingTimes = primary.length-times.length;
  const head = hero('US equity universe', 'Market Cap Leaders', 'Top 100 US-listed equities ranked by market cap, earnings, valuation, and estimated cap changes.', fetched, true, 'LATEST QUOTE');
  if (!remoteLeaders?.leaders?.length) {
    const failed = backendRequests.get('leaders')?.status === 'failed';
    const body = failed
      ? '<div class="empty"><p>Could not load top 100 market cap data from Yahoo Finance.</p><p><button id="leaders-retry" type="button">Retry Connection</button></p></div>'
      : '<div class="empty">Loading top 100 US equities by market cap…</div>';
    return head + '<div class="flow-panels in">' + card('Screener', 'Top 100 Equities', body) + '</div>';
  }
  const {base, rows} = rankedLeaders();
  const field = leaderSortField(leadersSelection.sort);
  const sortMeta = {
    cap_rank:'Rank', name:'Name', market_cap:'Market Cap', price:'Price',
    change_1d_pct:'Today', mcap_gain_1d:'Est. 1D Cap Change', mcap_gain_52w:'Est. 52W Cap Change',
    implied_earnings:'Est. TTM Earnings', trailing_pe:'P/E ratio', forward_pe:'Forward P/E',
    price_to_book:'Price / Book', change_52w_pct:'52W %', dist_50dma_pct:'vs. 50 DMA',
    dist_200dma_pct:'vs. 200 DMA', dd_52w_high_pct:'52W High DD', rvol:'Relative Vol',
    fwd_eps_growth_pct:'Fwd EPS Growth'
  };
  const sortLabel = sortMeta[field] || 'Market Cap';
  const statusText = (remoteLeaders.stale || backendRequests.get('leaders')?.status==='failed' ? 'Cached rankings · ' : 'Screener · ') + base.length + ' in universe'
    + ' · '+quoteRange+(missingTimes?missingTimes+' missing quote times · ':'')+'Retrieved '+optionFetchTime(remoteLeaders.fetched_at)
    + (leadersRefreshMessage ? ' · ' + leadersRefreshMessage : '')
    + (remoteLeaders.warning ? ' · ' : '') + (remoteLeaders.warning || '');
  const toolbar = '<div class="vol-toolbar controls leaders-toolbar">'
    + '<div class="leaders-toolbar-group">'
      + '<button id="leaders-refresh" type="button">Refresh Leaders</button>'
    + '</div>'
    + '<div class="leaders-toolbar-group">'
      + '<input id="leaders-query" class="leaders-search" type="search" placeholder="Filter ticker or name" aria-label="Filter top 100 equities" value="' + safe(leadersSelection.query) + '">'
      + '<span class="muted" role="status">' + safe(statusText) + '</span>'
    + '</div></div>';

  const topRow = rows[0];
  const gainRows = rows.filter(r => Number.isFinite(r.market_cap) && Number.isFinite(r.mcap_gain_1d));
  const netGain1d = gainRows.reduce((sum, r) => sum + r.mcap_gain_1d, 0);
  const prevCap1d = gainRows.reduce((sum, r) => sum + (r.market_cap - r.mcap_gain_1d), 0);
  const capFluctuationPct = prevCap1d > 0 ? (netGain1d / prevCap1d) * 100 : NaN;
  const topValue = topRow ? (
    field === 'cap_rank' ? '#' + topRow.cap_rank + ' · ' + compactMoney(topRow.market_cap) :
    field === 'name' ? topRow.name :
    formatLeaderCell(topRow, field).text
  ) : '—';
  const kpis = '<section class="gamma-kpis leaders-kpis in" aria-label="Filtered list summary">'
    + '<div class="gamma-kpi"><small>#1 · ' + safe(sortLabel) + '</small><strong>' + (topRow ? safe(topRow.symbol) : '—') + '</strong><small>' + safe(topValue) + '</small></div>'
    + '<div class="gamma-kpi"><small>Showing</small><strong>' + rows.length + ' / ' + base.length + '</strong><small>' + (leadersSelection.query.trim() ? 'Search filter' : 'Top 100 US equities') + '</small></div>'
    + '<div class="gamma-kpi"><small>Est. 1D Cap Change</small><strong class="' + (gainRows.length ? tone(netGain1d) : '') + '">' + (gainRows.length ? compactMoney(netGain1d, true) : '—') + '</strong><small>' + (Number.isFinite(capFluctuationPct) ? '<span class="' + tone(capFluctuationPct) + '">' + signed(capFluctuationPct) + '</span> across ' + gainRows.length + ' stocks' : 'Visible cohort') + '</small></div>'
    + '</section>';

  const rankBar = '<div class="leaders-rankbar controls" role="group" aria-label="Rank by">'
    + '<span class="leaders-rank-label">Rank by</span>'
    + leadersPrimarySorts.map(([key, label]) => {
        const active = field === key;
        const dirMark = active ? (leadersSelection.dir === 'asc' ? ' ↑' : ' ↓') : '';
        return '<button type="button" class="leaders-pill" data-leaders-sort="' + key + '" aria-pressed="' + active + '">' + label + dirMark + '</button>';
      }).join('')
    + '<span class="muted" style="margin-left:auto">Sorted by ' + safe(sortLabel) + ' (' + (leadersSelection.dir === 'asc' ? 'asc' : 'desc') + ')</span>'
    + '</div>';

  const baseCols = [
    ['star', '', false],
    ['cap_rank', 'Rank', true],
    ['name', 'Name', true],
    ['market_cap', 'Market Cap', true],
    ['price', 'Price', true],
    ['change_1d_pct', 'Today', true],
    ['mcap_gain_1d', 'Est. 1D Cap Change', true],
    ['implied_earnings', 'Est. TTM Earnings', true],
    ['trailing_pe', 'P/E ratio', true],
    ['change_52w_pct', '52W %', true],
  ];
  const cols = baseCols.some(([k]) => k === field)
    ? baseCols
    : [...baseCols, [field, sortMeta[field] || field, true]];

  const thead = '<thead><tr>' + cols.map(([key, label, sortable]) => {
    if (!sortable) return '<th scope="col" aria-label="Favorite"></th>';
    const isSorted = key === field;
    const arrow = isSorted ? (leadersSelection.dir === 'asc' ? '▲' : '▼') : '▲▼';
    const ariaSort = isSorted ? (leadersSelection.dir === 'asc' ? 'ascending' : 'descending') : 'none';
    return '<th scope="col" aria-sort="' + ariaSort + '"' + (isSorted ? ' class="is-sorted"' : '') + '>'
      + '<button type="button" class="leader-sort-btn" data-leaders-col="' + key + '">' + label + '<span class="sort-arrows" aria-hidden="true">' + arrow + '</span></button></th>';
  }).join('') + '</tr></thead>';

  const tbodyRows = rows.map(row => {
    const starred = starredLeaders.has(row.symbol);
    const nameHtml = explorerSymbols.has(row.symbol)
      ? '<button type="button" class="leader-ticker-btn" data-chart-symbol="' + safe(row.symbol) + '" aria-label="Open ' + safe(row.symbol) + ' price chart">' + safe(row.symbol) + '</button>'
      : '<span>' + safe(row.symbol) + '</span>';
    const extraCols = cols.slice(3).map(([key]) => {
      const cell = formatLeaderCell(row, key);
      const cls = ((key === field ? 'is-sorted ' : '') + cell.cls).trim();
      return '<td' + (cls ? ' class="' + cls + '"' : '') + '>' + cell.text + '</td>';
    }).join('');
    return '<tr>'
      + '<td><button type="button" class="leader-star" data-leader-star="' + safe(row.symbol) + '" aria-pressed="' + starred + '" aria-label="' + (starred ? 'Unstar ' : 'Star ') + safe(row.symbol) + '">' + (starred ? '★' : '☆') + '</button></td>'
      + '<td>' + row.cap_rank + '</td>'
      + '<td><div class="leader-company">' + leaderLogo(row.symbol)
        + '<div class="leader-identity"><span class="leader-name">' + safe(row.name) + '</span>'
        + '<span class="leader-ticker-row">' + nameHtml + '<span>· ' + safe(row.exchange) + '</span></span></div></div></td>'
      + extraCols
      + '</tr>';
  }).join('');

  const tableHtml = rows.length
    ? '<div class="gamma-table-wrap leaders-table-wrap" tabindex="0" role="region" aria-label="Ranked market cap leaders"><table class="gamma-table leaders-table">' + thead + '<tbody>' + tbodyRows + '</tbody></table></div>'
    : '<p class="muted">No stocks match the selected filter criteria.</p>';

  const cardBody = rankBar + tableHtml
    + '<p class="vol-chart-hint">Click any column header or Rank by pill to sort (click again to reverse). Cap changes assume a constant share count and use price returns. Estimated trailing earnings use market cap divided by trailing P/E, or trailing EPS times implied shares when P/E is unavailable.</p>';

  return head + toolbar + kpis + '<div class="flow-panels in">' + card(sortLabel, 'Ranked Top 100 List', cardBody) + '</div>';
}
function bindLeaders() {
  byId('leaders-refresh')?.addEventListener('click', e => {
    const button = e.currentTarget, key = dataKey();
    button.disabled = true;
    button.textContent = 'Refreshing…';
    Promise.resolve(pendingPageLoads.get(key)).then(() => {
      if (dataKey() === key) return loadPageData(true);
    }).finally(() => {
      if (button.isConnected) { button.disabled = false; button.textContent = 'Refresh Leaders'; }
    });
  });
  byId('leaders-retry')?.addEventListener('click', () => loadPageData(true));
  byId('leaders-query')?.addEventListener('input', e => {
    const pos = e.target.selectionStart;
    leadersSelection.query = e.target.value;
    render();
    const input = byId('leaders-query');
    if (input) {
      input.focus({preventScroll: true});
      if (Number.isInteger(pos)) input.setSelectionRange(pos, pos);
    }
  });
  const applyLeaderSort = (col, focusSelector) => {
    const currentField = leaderSortField(leadersSelection.sort);
    const meta = leadersAllSorts.find(([k]) => k === col);
    if (currentField === col) {
      leadersSelection.dir = leadersSelection.dir === 'asc' ? 'desc' : 'asc';
    } else {
      leadersSelection.dir = meta?.[2] || (col === 'cap_rank' || col === 'name' ? 'asc' : 'desc');
    }
    leadersSelection.sort = col;
    render();
    document.querySelector(focusSelector)?.focus({preventScroll: true});
  };
  document.querySelectorAll('[data-leaders-sort]').forEach(btn => btn.addEventListener('click', () => {
    const key = btn.dataset.leadersSort;
    applyLeaderSort(key, '[data-leaders-sort="' + key + '"]');
  }));
  document.querySelectorAll('[data-leaders-col]').forEach(btn => btn.addEventListener('click', () => {
    const col = btn.dataset.leadersCol;
    applyLeaderSort(col, '[data-leaders-col="' + col + '"]');
  }));
  document.querySelectorAll('[data-leader-star]').forEach(btn => btn.addEventListener('click', () => {
    const sym = btn.dataset.leaderStar;
    if (starredLeaders.has(sym)) starredLeaders.delete(sym);
    else starredLeaders.add(sym);
    saveStarredLeaders();
    render();
    document.querySelector('[data-leader-star="' + sym + '"]')?.focus({preventScroll: true});
  }));
}

function developerPage() {
  const head = hero('About the Creator', 'Jay R. Pipaliya', 'Lead Financial Analyst', null, true);

  const linkedinIcon = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M19 3a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14m-.5 15.5v-5.3a3.26 3.26 0 0 0-3.26-3.26c-.85 0-1.84.52-2.28 1.3v-1.11h-2.79v8.37h2.79v-4.93c0-.77.62-1.4 1.39-1.4a1.4 1.4 0 0 1 1.4 1.4v4.93h2.75M6.46 10.9v8.37H9.2V10.9H6.46M7.83 6.45c-.88 0-1.6.72-1.6 1.6 0 .88.72 1.6 1.6 1.6.88 0 1.6-.72 1.6-1.6 0-.88-.72-1.6-1.6-1.6Z"/></svg>';

  const connectCard = card(
    'Verification & Network',
    'Connect',
    '<div class="dev-connect-box">'
      + '<a class="dev-linkedin-btn" href="https://www.linkedin.com/in/jayrpipaliya/" target="_blank" rel="noopener noreferrer">'
        + linkedinIcon + '<span>View LinkedIn Profile</span> ↗'
      + '</a>'
    + '</div>'
    + stat('Creator', 'Jay R. Pipaliya')
    + stat('Location', 'Sayreville, NJ')
    + stat('Metro', 'New York City')
    + stat('Email', '<a href="mailto:jayrpipaliya@gmail.com" class="jump" style="margin-top:0">jayrpipaliya@gmail.com</a>')
    + stat('LinkedIn', '<a href="https://www.linkedin.com/in/jayrpipaliya/" target="_blank" rel="noopener noreferrer" class="jump" style="margin-top:0">in/jayrpipaliya ↗</a>')
    + stat('Education', 'Rutgers University')
    + stat('Degree', 'B.S. Information Tech')
    + stat('Minors', 'Economics & Business')
  );

  const deskSpecsCard = card(
    'Architecture',
    'Desk Specifications',
    '<p>Half Past Nine brings together multi-asset market data, estimated options gamma exposure, and multi-factor scores.</p>'
    + stat('Backend Engine', 'FastAPI & Python 3.12')
    + stat('Quantitative Models', 'Estimated GEX, Skew, Confluence')
    + stat('Data Pipelines', 'Yahoo Finance & saved price history')
    + stat('Persistence', 'Vercel Blob Storage')
    + stat('Interface', 'JavaScript')
  );

  const summaryBody = '<p>I work in financial planning and analysis. I have tracked revenue across more than 500 client accounts and analyzed Azure Security performance at Microsoft.</p>'
    + '<p>I built Half Past Nine to see how broadly the market participates in a rally. Are a few large companies driving the S&amp;P 500 higher? I compare SPY with its equal-weight counterpart, RSP, then check which sectors are leading.</p>'
    + '<div class="dev-quote-callout">I used AI to help write the code. I chose the questions and defined the comparisons. For example, I kept the same 50-session window and two-standard-deviation bands on both the overview and rotation pages.</div>';

  const summaryCard = card('Executive Profile', 'Why I built Half Past Nine', summaryBody);

  const experienceBody = '<div class="dev-roles">'
    + '<article class="dev-role">'
      + '<div class="dev-role-head"><strong>Sodali & Co</strong><span>Oct 2025 – Jan 2026</span></div>'
      + '<div class="dev-role-title"><span>Lead Financial Analyst – U.S. Operations</span><span class="dev-contract-badge">Contract</span><span class="dev-role-location">· New York, NY</span></div>'
      + '<ul class="dev-role-bullets">'
        + '<li>Spearheaded financial revenue tracking and commercial pipeline operations for 500+ U.S. client accounts as sole system owner, overseeing deal lifecycle economics and contract data integrity.</li>'
        + '<li>Partnered with senior leadership to streamline deal workflows, eliminating reporting discrepancies and improving data accuracy in annual and quarterly revenue planning models.</li>'
        + '<li>Formulated proprietary trend and cohort analyses on historical deal pipeline data, delivering quantitative insights to executive leadership to guide customer base retention and recurring revenue projections.</li>'
        + '<li>Leveraged automation and AI-assisted analytics to accelerate data validation and report preparation, cutting turnaround time for monthly reporting packages.</li>'
      + '</ul>'
    + '</article>'
    + '<article class="dev-role">'
      + '<div class="dev-role-head"><strong>Microsoft</strong><span>Feb 2025 – Aug 2025</span></div>'
      + '<div class="dev-role-title"><span>Business Strategy Analyst</span><span class="dev-contract-badge">Contract</span><span class="dev-role-location">· Redmond, WA</span></div>'
      + '<ul class="dev-role-bullets">'
        + '<li>Directed Azure Security KPI and operational performance reporting for the Microsoft Security organization, delivering detailed monthly analyses that informed senior leadership on strategic risks and resource allocation.</li>'
        + '<li>Led end-to-end design and deployment of interactive executive reporting models by executing ETL pipelines on large-scale datasets, building relational data models, and creating intuitive Power BI dashboards.</li>'
        + '<li>Conducted quantitative effectiveness and ROI analyses on Value-Based Deliveries tied to enterprise customer accounts to evaluate performance against targets.</li>'
        + '<li>Managed database connectivity and data infrastructure in coordination with engineering teams to ensure high-integrity, reliable data pipelines.</li>'
      + '</ul>'
    + '</article>'
    + '<article class="dev-role">'
      + '<div class="dev-role-head"><strong>Cleanslate</strong><span>Jun 2024 – Dec 2024</span></div>'
      + '<div class="dev-role-title"><span>Data Analyst</span><span class="dev-contract-badge">Contract</span><span class="dev-role-location">· Linden, NJ</span></div>'
      + '<ul class="dev-role-bullets">'
        + '<li>Supervised two analysts in consolidating regional territory sales and performance data, aligning reporting structures with enterprise SAP records through automated ETL processes.</li>'
        + '<li>Developed high-impact performance and revenue dashboards using Power BI and advanced Excel in collaboration with executive leadership to deliver customer behavior analytics that steered strategic business decisions.</li>'
        + '<li>Audited sales and financial reporting models, implementing advanced DAX measures to resolve legacy data integrity issues and boost overall report calculation accuracy by 24%.</li>'
      + '</ul>'
    + '</article>'
    + '<article class="dev-role">'
      + '<div class="dev-role-head"><strong>Billtrust</strong><span>May 2023 – Aug 2023</span></div>'
      + '<div class="dev-role-title"><span>Data Analytics Intern</span><span class="dev-role-location">· Lawrenceville, NJ</span></div>'
      + '<ul class="dev-role-bullets">'
        + '<li>Built an interactive revenue pipeline dashboard, collaborating with marketing teams to enhance lead-to-revenue tracking and optimize commercial reporting.</li>'
        + '<li>Executed in-depth program trend analyses in Salesforce and Excel, delivering actionable quantitative findings that guided strategic planning and surfaced conversion inefficiencies in the marketing funnel.</li>'
        + '<li>Authored a comprehensive 30+ page Quantitative Analytics Standard Operating Procedure (SOP), standardizing KPI calculations and analytical reporting workflows for cross-functional teams.</li>'
      + '</ul>'
    + '</article>'
  + '</div>';

  const experienceCard = card('Track Record', 'Professional Experience', experienceBody);

  const educationBody = '<div class="dev-role">'
    + '<div class="dev-role-head"><strong>Rutgers University, The State University of New Jersey</strong><span>Dec 2024</span></div>'
    + '<div class="dev-role-title"><span>Bachelor’s in Information Technology and Informatics</span><span class="dev-role-location">· New Brunswick, NJ</span></div>'
    + '<p style="margin:4px 0 6px;color:var(--text);font-size:12px;"><strong>Double Minor:</strong> Business Administration and Economics</p>'
    + '<p style="margin:0;color:var(--muted);font-size:12px;"><strong>Core Focus:</strong> Economics, Financial Administration, Quantitative Analysis, Information Systems & Database Management.</p>'
  + '</div>';

  const educationCard = card('Academic Foundation', 'Education', educationBody);

  return head + '<div class="grid in">'
    + '<div class="stack">' + summaryCard + experienceCard + educationCard + '</div>'
    + '<div class="stack">' + connectCard + deskSpecsCard + '</div>'
  + '</div>';
}

function fitOverview() {
  const content = byId('content');
  if (route() !== 'overview') return;
  content.style.removeProperty('--overview-room');
  const page = document.documentElement;
  const naturalBottom = content.closest('.stage').getBoundingClientRect().bottom + window.scrollY;
  const available = page.clientHeight - Math.ceil(naturalBottom);
  // Three section gaps and three single-row grids. Extra wrap rows keep natural spacing.
  const sevenAcross = getComputedStyle(content.querySelector('.overview-quotes')).gridTemplateColumns.split(' ').length === 7;
  if (sevenAcross && available > 0) content.style.setProperty('--overview-room', Math.min(available, 96) + 'px');
}

const reducedMotion=()=>window.matchMedia('(prefers-reduced-motion: reduce)').matches;
function animateGammaMarkers(previous) {
  if(reducedMotion()) return;
  document.querySelectorAll('[data-gamma-marker]').forEach(marker=>{
    const from=previous.get(marker.dataset.gammaMarker);
    const to=Number(marker.getAttribute('x1'));
    if(Number.isFinite(from)&&Math.abs(from-to)>.1) marker.animate(
      [{transform:'translateX('+(from-to)+'px)'},{transform:'translateX(0px)'}],
      {duration:320,easing:'cubic-bezier(.2,.7,.2,1)'});
  });
}
function bindFlowEmphasis() {
  const chart=document.querySelector('.flow-normalized');
  if(!chart) return;
  const emphasis=ticker=>chart.querySelectorAll('[data-series-path]').forEach(path=>{
    path.classList.toggle('flow-emphasized',!!ticker&&path.dataset.seriesPath===ticker);
    path.classList.toggle('flow-dimmed',!!ticker&&path.dataset.seriesPath!==ticker);
  });
  chart.querySelectorAll('[data-flow-series][aria-pressed="true"]').forEach(button=>{
    button.addEventListener('pointerenter',()=>emphasis(button.dataset.flowSeries));
    button.addEventListener('pointerleave',()=>emphasis(''));
    button.addEventListener('focus',()=>emphasis(button.dataset.flowSeries));
    button.addEventListener('blur',()=>emphasis(''));
  });
}
const remoteBias=new Map(), remoteRatios=new Map(), remoteTicker=new Map();
const backendRequests=new Map();
const pendingPageLoads=new Map();
const loadedHistories=new Set();
function dataKey() {
  const page=route();
  if(page==='overview'||page==='sector'||page==='mag7'||page==='opportunities'||page==='leaders') return page;
  if(page==='bias') return page+'/'+biasSelection.scope;
  if(page==='ratios') return page;
  if(page==='relative') return page+'/'+relativeKey();
  if(page==='charts') return page+'/'+state.symbol+'/'+explorerSelection.horizon+'/'+explorerSelection.view;
  if(page==='volatility') return page+'/'+state.symbol+'/'+volSelection.expiry;
  if(page==='gamma') return page+'/'+state.symbol;
}
async function readBackend(path, {allowPayloadError=false,body,cache}={}) {
  const response=await fetch('/api/'+path,{signal:AbortSignal.timeout(70000),
    ...(cache?{cache}:{}),
    ...(body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})});
  const value=await response.json();
  if(!response.ok) throw new Error(value?.error||'API returned '+response.status+'.');
  if(!value||(value.error&&!allowPayloadError)) throw new Error(value?.error||'Empty response.');
  return value;
}
let marketNarrativeNotice='';
function applyMarketResponse(payload) {
  for(const ticker of payload.available_tickers||[]) {
    if(/^[A-Z0-9][A-Z0-9.-]{0,14}$/.test(ticker)) explorerSymbols.add(ticker);
  }
  const market=payload.market_data;
  if(!market||!payload.benchmarks) throw new Error('Invalid market overview response.');
  marketNarrativeNotice=market.narrative_status==='unavailable'?market.narrative_title:'';
  const assets={...payload.benchmarks,...market.macro_assets,...market.mag7,...market.sectors};
  for(const [ticker,m] of Object.entries(assets)){
    if(!Number.isFinite(m?.close)) continue;
    data.overview.assets[ticker]={close:m.close,day:m.pct_1d,week:m.pct_5d,month:m.pct_20d,drawdown:m.drawdown_ath,
      status:m.tech_status||data.overview.assets[ticker]?.status||'Unavailable',freshness:payload.freshness?.[ticker]};
    flowMetrics.set(ticker,m);
  }
  for(const [key,m] of Object.entries(market.ratios||{})){
    if(!Number.isFinite(m?.current)) continue;
    data.overview.ratios[key.replace('_','/')]={close:m.current,z:m.z_score_50d,week:m.pct_5d,state:m.actionable_state,action:m.action_text,freshness:payload.freshness?.[key.replace('/','_')]};
  }
  Object.assign(remoteSparks,payload.sparklines||{});
  if(expiryPattern.test(payload.last_market_session||'')) setMarketSession(payload.last_market_session);
  saveCachedSnapshot({
    last_market_session: marketSession || payload.last_market_session || '',
    overview: data.overview,
    sparklines: remoteSparks,
  });
}
const SNAPSHOT_CACHE_KEY='double-edge-saved-snapshot-v1';
function readCachedSnapshot() {
  try {
    const raw=localStorage.getItem(SNAPSHOT_CACHE_KEY);
    return raw?JSON.parse(raw):null;
  } catch {
    return null;
  }
}
function saveCachedSnapshot(patch) {
  try {
    const current=readCachedSnapshot()||{};
    const next={...current,...patch,saved_at:Date.now()};
    localStorage.setItem(SNAPSHOT_CACHE_KEY,JSON.stringify(next));
  } catch {}
}
const remoteSparks={};
let marketSession='';
try {
  marketSession=sessionStorage.getItem('double-edge-market-session')||'';
} catch {}
function setMarketSession(date) {
  if(expiryPattern.test(date||'')&&(!marketSession||date>=marketSession)) {
    marketSession=date;
    try { sessionStorage.setItem('double-edge-market-session',date); } catch {}
  }
}
(function hydrateCachedSnapshot() {
  const cached=readCachedSnapshot();
  if(!cached) return;
  const bundledDate=data.prices?.SPY?.at(-1)?.[0]||'';
  if(expiryPattern.test(cached.last_market_session||'')&&cached.last_market_session>=bundledDate){
    if(cached.overview?.assets) Object.assign(data.overview.assets,cached.overview.assets);
    if(cached.overview?.ratios) Object.assign(data.overview.ratios,cached.overview.ratios);
    if(cached.sparklines) Object.assign(remoteSparks,cached.sparklines);
    setMarketSession(cached.last_market_session);
  }
  if(cached.gamma&&typeof cached.gamma==='object'){
    for(const [sym,rows] of Object.entries(cached.gamma)){
      if(Array.isArray(rows)&&rows.length){
        const existingLast=data.gamma?.[sym]?.at(-1)?.date||'';
        const cachedLast=rows.at(-1)?.date||'';
        if(cachedLast>=existingLast) data.gamma[sym]=rows;
      }
    }
  }
  if(Array.isArray(cached.bias_assets)&&cached.bias_assets.length){
    const existingDate=data.bias?.assets?.[0]?.metrics?.date||'';
    const cachedDate=cached.bias_assets[0]?.metrics?.date||'';
    if(cachedDate>=existingDate&&cached.bias_assets.every(row=>row.score_version===2)) remoteBias.set('core',cached.bias_assets);
  }
  if(cached.opportunities&&Array.isArray(cached.opportunities.opportunities)){
    const existingScan=data.opportunities?.scan_timestamp||0;
    const cachedScan=cached.opportunities.scan_timestamp||0;
    if(cachedScan>=existingScan) remoteOpportunities=cached.opportunities;
  }
})();
function unpackTimeSeries(payload, fields) {
  if(!Array.isArray(payload.dates)) throw new Error('No dated series returned.');
  const rows=payload.dates.map((date,index)=>Object.fromEntries([['date',date],...Object.entries(fields).map(([key,field])=>[key,payload[field]?.[index]])]))
    .filter(row=>expiryPattern.test(row.date)&&Number.isFinite(row.close));
  if(!rows.length) throw new Error('No valid price rows returned.');
  return rows;
}
// Quote age and contract eligibility are independent. Apply the exchange clock
// to a copy so an in-flight response cannot restore an expired pair.
function eligibleSnapshot(snapshot,now=Date.now()){
  if(!snapshot) return snapshot;
  const chains=snapshot.chains.filter(r=>!r.Close_Epoch||r.Close_Epoch*1000>now);
  if(!chains.length) return null;
  const active=new Set(chains.map(r=>r.Expiration));
  const restricted=new Set(chains.filter(r=>r.Close_Epoch&&r.Close_Epoch*1000-now<=3600000).map(r=>r.Expiration));
  if(chains.length===snapshot.chains.length&&!restricted.size) return snapshot;
  const forwardPairs=new Map();
  for(const [key,marks] of snapshot.forwardPairs||[]){
    const [front,back]=key.split('/');
    if(active.has(front)&&active.has(back))
      forwardPairs.set(key,restricted.has(front)||restricted.has(back)?{...marks,net_theta:null}:marks);
  }
  const kept=chains.map(row=>{
    if(!row.Close_Epoch) return row;
    const days=(row.Close_Epoch*1000-now)/86400000;
    return {...row,Remaining_Days:days,Call_Theta:restricted.has(row.Expiration)?null:row.Call_Theta};
  });
  return {...snapshot,chains:kept,term_chains:kept,forwardPairs,
    selected_expiration:active.has(snapshot.selected_expiration)?snapshot.selected_expiration:kept[0].Expiration,
    smiles:new Map([...snapshot.smiles].filter(([date])=>active.has(date))),
    rv_opportunities:(snapshot.rv_opportunities||[]).filter(p=>active.has(p.front_exp)&&active.has(p.back_exp)
      &&!restricted.has(p.front_exp)&&!restricted.has(p.back_exp)),
    ...(chains.length===snapshot.chains.length?{}:{constant_maturity_iv:{},variance_declines:[],iv_stats:{},term_regime:null,iv_hv_comparison:{}})};
}

let optionBoundaryTimer;
function checkOptionBoundary(){
  clearTimeout(optionBoundaryTimer);
  if(route()!=='volatility') return;
  const snapshot=optionSnapshots.get(state.symbol);
  if(!snapshot) return;
  const now=Date.now();
  if(snapshot.nextBoundary<=now||snapshot.chains.some(r=>r.Close_Epoch*1000<=now)){
    const updated=eligibleSnapshot(snapshot,now);
    if(updated){
      delete updated.nextBoundary;
      updated.receivedAt=0;
      updated.stale=true;
      optionSnapshots.set(state.symbol,updated);
      if(!updated.chains.some(r=>r.Expiration===volSelection.expiry))
        volSelection.expiry=updated.chains[0].Expiration;
    }else{
      optionSnapshots.delete(state.symbol);
      volSelection.expiry='';
    }
    render();
    void loadPageData(true);
    return;
  }
  const next=Math.min(...snapshot.chains.filter(r=>r.Close_Epoch).map(r=>{
    const close=r.Close_Epoch*1000;
    return close-now>3600000?close-3600000:close;
  }));
  snapshot.nextBoundary=next;
  if(Number.isFinite(next))
    optionBoundaryTimer=setTimeout(checkOptionBoundary,Math.min(2147483000,Math.max(1,next-now)));
}

function backendOptionData(payload,symbol) {
  if(payload.ticker!==symbol||!Array.isArray(payload.term_chains)) throw new Error('No expiration chains returned.');
  const chains=payload.term_chains.filter(r=>r&&expiryPattern.test(r.Expiration)&&Number.isFinite(r.DTE)&&r.DTE>=0&&Number.isFinite(r.ATM_IV)&&r.ATM_IV>0).sort(termOrder);
  if(!chains.length) throw new Error('No valid expiration chains returned.');
  const smiles=new Map();
  if(payload.smile?.expiration) smiles.set(payload.smile.expiration,payload.smile);
  const forwardPairs=new Map((payload.rv_opportunities||[]).filter(pair=>pair.marks).map(pair=>[pair.front_exp+'/'+pair.back_exp,pair.marks]));
  const previous=optionSnapshots.get(symbol);
  if(previous?.freshness?.fetched_at&&payload.freshness?.fetched_at&&Date.parse(previous.freshness.fetched_at)>Date.parse(payload.freshness.fetched_at)) return;
  const history=Array.isArray(payload.price_history)&&payload.price_history.length>1 ? payload.price_history : undefined;
  const updated=eligibleSnapshot({...payload,price_history:history,chains,smiles,forwardPairs,receivedAt:Date.now()});
  if(!updated) throw new Error('All available contracts have expired. Refresh options.');
  optionSnapshots.set(symbol,updated);
  if(route()==='volatility'&&state.symbol===symbol){
    volMessage='Options loaded';
  }
}
function gammaSessionDate(payload,fallback) {
  if (payload.date && /^\d{4}-\d{2}-\d{2}$/.test(payload.date)) return payload.date;
  const match=/^([A-Za-z]{3}) (\d{1,2}), (\d{4})/.exec(payload.market_trade_time||'');
  if(!match) return fallback;
  const months=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const month=months.indexOf(match[1])+1;
  return month?match[3]+'-'+String(month).padStart(2,'0')+'-'+match[2].padStart(2,'0'):fallback;
}
async function hydrateView(page,symbol,force) {
  const requestedSession=state.gammaDate;
  if(page==='sector'){
    const items=await readBackend('confluence?scope=core'+(force?'&refresh=1':''));
    const snapshot=new Map(items.filter(a=>a.score_version===2&&a.metrics?.date&&Number.isFinite(a.metrics.close)).map(a=>[a.ticker,a.metrics]));
    if(!snapshot.size) throw new Error('Sector data unavailable');
    sectorSnapshot=snapshot;
  }
  if(page==='overview'){
    applyMarketResponse(await readBackend(force?'market-data?refresh=1':'market-data'));
  }
  if(page==='mag7'){
    if(!force) mag7RefreshMessage='';
    const loadFlow=async(bypass=false)=>{
      const payload=await readBackend(force?'mag7-flow?force=true':bypass?'mag7-flow?refresh=1':'mag7-flow'), date=payload.freshness?.as_of;
      const members=data.bias.groups.mag7, tickers=[...members,'QQQ'];
      if(!expiryPattern.test(date||'')||members.some(t=>payload.metrics?.[t]?.date!==date)||tickers.some(t=>{
        const rows=payload.history?.[t];
        return !Array.isArray(rows)||rows.length<2||rows.at(-1).date!==date||rows.some(row=>!Number.isFinite(row.close)||row.close<=0);
      })) throw new Error('A complete aligned market snapshot is unavailable.');
      mag7FlowSnapshot=payload;
      setMarketSession(date);
      return payload;
    };
    const refreshFlow=async(forceRefresh)=>{
      const result=await requestPreviewSync('mag7?force='+forceRefresh);
      if(!result.ok) throw new Error(result.message);
      mag7RefreshMessage=result.message;
    };
    if(force && mag7FlowSnapshot?.freshness?.source!=='yfinance') await refreshFlow(true);
    const payload=await loadFlow();
    if(payload.freshness?.source==='yfinance'){
      mag7RefreshMessage='Using validated daily closes from Yahoo Finance.';
    }else if(!force&&payload.freshness?.refresh_needed){
      await refreshFlow(false);
      await loadFlow(true);
    }
  }
  if(page==='bias'){
    const scope=biasSelection.scope;
    const items=await readBackend('confluence?scope='+encodeURIComponent(scope)+(force?'&refresh=1':''));
    if(!Array.isArray(items)) throw new Error('No confluence results returned.');
    const validItems=items.filter(item=>item?.metrics?.edge_match&&Array.isArray(item.checklist)).map(item=>({
      ...item,checklist:item.checklist.map(layer=>({...layer,points:Number(layer.points)||0}))
    }));
    if(!validItems.length) throw new Error('No completed-session scores are available for this group.');
    const freshest=validItems.map(row=>row.metrics.date).sort().at(-1);
    if(remoteBias.get(scope)?.some(row=>row.score_version===2&&row.metrics.date>freshest))
      throw new Error('The received scores are older than the saved matrix.');
    remoteBias.set(scope,validItems);
    if(scope==='core'&&validItems.length) saveCachedSnapshot({bias_assets:validItems});
  }
  if(page==='relative'){
    const {left,right}=relativeSelection, key=left+'/'+right;
    const query=new URLSearchParams({left,right});
    const payload=await readBackend('relative-trading?'+query,{cache:'no-store'});
    if(payload.left!==left||payload.right!==right||![left,right].every(t=>Array.isArray(payload.histories?.[t]?.rows)&&payload.histories[t].rows.length>=2)) throw new Error('Incomplete pair history.');
    relativeHistories.set(key,payload);
    relativeErrors.delete(key);
  }
  if(page==='ratios'){
    if(!force) ratioRefreshMessage='';
    const loadRatios=async(bypass=false)=>{
      const payload=await readBackend(force||bypass?'ratio-rotations?refresh=1':'ratio-rotations'), next=new Map();
      for(const [pair] of breadthPairs){
        const item=payload.ratios?.[pair];
        if(!item) throw new Error('A complete ratio snapshot is unavailable.');
        const rows=unpackTimeSeries(item,{close:'close',e20:'ema20',e50:'ema50',upper:'upper2',lower:'lower2'});
        const date=item.freshness?.as_of, m=item.summary;
        if(!date||rows.at(-1).date!==date||m?.current!==rows.at(-1).close||item.study?.legs?.length!==2) throw new Error('Ratio analytics and leg history do not share the same session.');
        next.set(pair,{rows,study:item.study,freshness:item.freshness,summary:{close:m.current,z:m.z_score_50d,week:m.pct_5d,state:m.actionable_state,action:m.action_text,freshness:item.freshness}});
      }
      remoteRatios.clear();
      for(const [pair,item] of next) remoteRatios.set(pair,item);
      return [...next.values()].some(item=>item.freshness.refresh_needed);
    };
    const refreshRatios=async(forceRefresh)=>{
      const result=await requestPreviewSync('ratios?force='+forceRefresh);
      if(!result.ok) throw new Error(result.message);
      ratioRefreshMessage=result.message;
    };
    if(force) await refreshRatios(true);
    const needsRefresh=await loadRatios();
    if(!force&&needsRefresh){
      await refreshRatios(false);
      await loadRatios(true);
    }
  }
  if(page==='leaders'){
    if(!force) leadersRefreshMessage='';
    const payload=await readBackend('market-cap-leaders'+(force?'?force=true':''),{cache:'no-store'});
    if(!Array.isArray(payload.leaders)||!payload.leaders.length) throw new Error('No market cap leaders returned.');
    remoteLeaders=payload;
    leadersRefreshMessage=force&&!payload.stale?'Rankings retrieved.':'';
  }
  if(page==='charts'){
    const horizon=explorerSelection.horizon, ohlc=explorerSelection.view==='OHLC detail';
    const apiHorizon={'1Y':'1 Year','2Y':'2 Years','5Y':'5 Years',All:'All Historical Data'}[horizon];
    if(data.splitHistory&&!loadedHistories.has(symbol)&&['5Y','All'].includes(horizon)&&!ohlc){
      const archived=await fetch('/history/'+symbol+'.json').then(response=>response.ok?response.json():null).catch(()=>null);
      if(Array.isArray(archived)&&archived.length>=data.prices[symbol].length){
        data.prices[symbol]=archived;
        loadedHistories.add(symbol);
        explorerStudies.delete(symbol);
      }
    }
    const path='ticker/'+symbol+'?horizon='+encodeURIComponent(apiHorizon)+'&include_ohlc=true';
    let refreshedDate;
    const loadTicker=async()=>{
      const payload=await readBackend(path);
      const series=unpackTimeSeries(payload,{close:'close',e20:'ema20',e50:'ema50',e200:'ema200',dd:'drawdown_ath'});
      const rows=payload.ohlc_rows;
      if(!Array.isArray(rows)||rows.length<2||rows.at(-1)[0]!==series.at(-1).date||payload.metrics?.date!==series.at(-1).date) throw new Error('Ticker data and OHLC history do not share the same session.');
      if(refreshedDate&&payload.metrics.date<refreshedDate) throw new Error('The updated ticker history is not available yet.');
      for(const [key,cached] of remoteTicker) {
        if(key.startsWith(symbol+'/')&&cached.freshness?.snapshot_id!==payload.freshness?.snapshot_id){
          remoteTicker.delete(key);
          for(const requestKey of backendRequests.keys()) if(requestKey.startsWith('charts/'+key+'/')) backendRequests.delete(requestKey);
        }
      }
      if(expiryPattern.test(payload.metrics.date)) setMarketSession(payload.metrics.date);
      remoteTicker.set(symbol+'/'+horizon,{metrics:payload.metrics,series,ohlc:rows,freshness:payload.freshness});
      return payload;
    };
    const refreshTicker=async(forceRefresh)=>{
      const result=await requestPreviewSync('ticker/'+encodeURIComponent(symbol)+'?force='+forceRefresh);
      if(!result.ok) throw new Error(result.message);
      refreshedDate=result.last_date;
      for(const key of backendRequests.keys()) if(key.startsWith('charts/'+symbol+'/')) backendRequests.delete(key);
    };
    if(force) await refreshTicker(true);
    const payload=await loadTicker();
    if(!force&&payload.freshness?.refresh_needed){
      await refreshTicker(false);
      await loadTicker();
    }
  }
  if(page==='gamma'){
    const p=await readBackend('gamma/'+symbol+(force?'?force=true':''),{allowPayloadError:true});
    const hasHistory=Array.isArray(p.history)&&p.history.length;
    if(hasHistory){
      data.gamma[symbol]=p.history.filter(row=>row&&row.date).sort((a,b)=>a.date.localeCompare(b.date)).slice(-7);
    }
    if(p.error) throw new Error(p.error);
    if(!Array.isArray(p.strikes)||!p.strikes.length||!(p.spot_price>0)) throw new Error('No strike profile returned.');
    const fallbackDay = (data.prices[symbol] && data.prices[symbol].length) ? data.prices[symbol].at(-1)[0] : '';
    const day=gammaSessionDate(p,fallbackDay);
    const strikesMap=Object.fromEntries(p.strikes.map(row=>[row.strike.toFixed(2),row]));
    const liveRecord={...p,date:day,strikes:strikesMap};
    currentGamma.set(symbol,liveRecord);

    if(!hasHistory){
      const existing=(data.gamma[symbol]||[]).filter(row=>row.date!==day);
      existing.push(liveRecord);
      data.gamma[symbol]=existing.sort((a,b)=>a.date.localeCompare(b.date)).slice(-7);
    }

    if(route()===page&&symbol===state.symbol&&(force?state.gammaDate===requestedSession:!state.gammaDate)) state.gammaDate='live';
    saveCachedSnapshot({gamma:{...(readCachedSnapshot()?.gamma||{}),[symbol]:data.gamma[symbol]}});
  }
  if(page==='volatility'){
    const expiry=volSelection.expiry;
    if(force||!optionSnapshots.has(symbol)||Date.now()-optionSnapshots.get(symbol).receivedAt>120000){
      const query=new URLSearchParams();
      if(expiry) query.set('expiration',expiry);
      if(force) query.set('refresh','true');
      backendOptionData(await readBackend('options/'+symbol+'?'+query,{cache:'no-store'}),symbol);
    }
    const current=optionSnapshots.get(symbol);
    if(!current) return;
    if(expiry&&!current.smiles.has(expiry)&&current.chains.some(row=>row.Expiration===expiry)){
      const reply=await readBackend('options/'+symbol+'/smile?expiration='+encodeURIComponent(expiry)+'&spot='+encodeURIComponent(current.spot_price||0)+(force?'&refresh=true':''),{cache:'no-store'});
      if(reply.smile?.expiration!==expiry) throw new Error('No smile returned for this expiration.');
      current.smiles.set(expiry,reply.smile);
    }
  }
  if(page==='opportunities'){
    const p=await readBackend('opportunities'+(force?'?refresh=true':''),{cache:'no-store'});
    if(!p||!Array.isArray(p.opportunities)) throw new Error('No opportunities returned.');
    if(remoteOpportunities?.rules_version===p.rules_version&&(remoteOpportunities?.scan_timestamp||0)>(p.scan_timestamp||0)) throw new Error('The shared scan is older than the saved browser scan.');
    if(remoteOpportunities?.scan_timestamp!==p.scan_timestamp) selectedExpiryByTicker.clear();
    remoteOpportunities=p;
    saveCachedSnapshot({opportunities:p});
  }
}
function updateBackendNotice(message) {

  const node=byId('api-status');
  if(node) node.textContent=message;
  const badge=byId('source-badge');
  if(badge) badge.textContent=message.startsWith('Original API data')?'ORIGINAL API':message.startsWith('Loading')?'CONNECTING':'SAVED SNAPSHOT';
}
function loadPageData(force=false) {
  const key=dataKey();
  if(!key||location.protocol==='file:') return;
  if(pendingPageLoads.has(key)) return pendingPageLoads.get(key);
  const recent=backendRequests.get(key);
  if(!force&&recent&&Date.now()<recent.expiresAt){
    if(recent.status==='ready') updateBackendNotice('Original API data · saved history where applicable');
    if(recent.status==='failed') updateBackendNotice('Saved data shown · original API data unavailable');
    return;
  }
  const request=fetchPageData(key,force).finally(()=>pendingPageLoads.delete(key));
  pendingPageLoads.set(key,request);
  return request;
}

async function fetchPageData(key,force) {
  const page=route(),symbol=state.symbol;
  updateBackendNotice('Loading original API data…');
  try {
    await hydrateView(page,symbol,force);
    backendRequests.set(key,{status:'ready',expiresAt:Date.now()+(page==='opportunities'?60000:page==='volatility'?120000:300000)});
    if(dataKey()===key){
      updateBackendNotice('Original API data · saved history where applicable');
      const focused=document.activeElement;
      const id=focused?.id;
      render();
      if(id) byId(id)?.focus({preventScroll:true});
    }
  } catch(error) {
    backendRequests.set(key,{status:'failed',expiresAt:Date.now()+15000});
    if(dataKey()===key){
      updateBackendNotice('Saved data shown · '+error.message);
      if(page==='charts'||page==='bias') render();
      else if(page==='volatility'){
        const saved=optionSnapshots.get(symbol);
        if(saved) saved.stale=true;
        volMessage='Options refresh failed: '+error.message;
        render();
      }
      else if(page==='mag7'){
        mag7RefreshMessage=error.message;
        render();
      }
      else if(page==='relative'){
        relativeErrors.set(relativeKey(),error.message);
        render();
      }
      else if(page==='ratios'){
        ratioRefreshMessage=error.message;
        render();
      }
      else if(page==='leaders'){
        leadersRefreshMessage='Refresh failed. Showing previous results.';
        render();
      }
      else if(page==='opportunities'||page==='gamma') render();
    }
  }
}

let lastWorkspaceView;
function positionNavIndicator() {
  const nav=document.querySelector('.rail nav'), active=nav.querySelector('[aria-current="page"]');
  if(!active) return;
  nav.style.setProperty('--active-x',active.offsetLeft+'px');
  nav.style.setProperty('--active-y',active.offsetTop+'px');
  nav.style.setProperty('--active-width',active.offsetWidth+'px');
  nav.style.setProperty('--active-height',active.offsetHeight+'px');
  if(!nav.classList.contains('indicator-ready')) {
    requestAnimationFrame(()=>nav.classList.add('indicator-ready'));
  }
}
function workspaceValues() {
  return [...byId('content').querySelectorAll('.gamma-kpi > strong,.vol-kpi-value strong,.ohlc-grid .big,.ohlc-grid .stat strong')];
}
function highlightChanges(elements,before) {
  if(reducedMotion()) return;
  elements.forEach((element,i)=>{
    if(before[i]&&before[i]!==element.textContent&&element.textContent!=='—') element.animate(
      [{backgroundColor:'color-mix(in srgb, var(--amber) 26%, transparent)'},{backgroundColor:'transparent'}],
      {duration:640,easing:'ease-out'});
  });
}

function render() {
  const previousMarkers=new Map([...document.querySelectorAll('[data-gamma-marker]')].map(marker=>
    [marker.dataset.gammaMarker,Number(marker.getAttribute('x1'))]));
  const page=route(), rows=priceRows(), date=marketSession||rows.at(-1)[0];
  const nextView={page,symbol:state.symbol,session:state.gammaDate};
  const entering=lastWorkspaceView?.page!==page;
  const changed=!entering&&(lastWorkspaceView.symbol!==nextView.symbol||lastWorkspaceView.session!==nextView.session);
  const priorValues=changed?workspaceValues().map(el=>el.textContent):[];
  lastWorkspaceView=nextView;
  hoverSeries=null;
  document.querySelectorAll('nav a').forEach(a=>a.hash==='#'+page?a.setAttribute('aria-current','page'):a.removeAttribute('aria-current'));
  positionNavIndicator();
  byId('crumb').textContent='WORKSPACE / '+titles[page].toUpperCase();
  let html;
  if(page==='overview') html=hero('Market overview','Market desk.','Price action, volatility and estimated gamma exposure in one workspace.',(data.overview.assets.SPY?.freshness?.as_of||data.prices.SPY.at(-1)[0])).replace('class="hero"','class="hero market-sheen"')+marketOverview();
  if(page==='charts') html=tickerExplorer(date);
  if(page==='ratios') html=ratioPage();
  if(page==='relative') html=relativePage();
  if(page==='leaders') html=leadersPage();
  if(page==='volatility') html=volatilityPage(date);
  if(page==='opportunities') html=opportunitiesPage();
  if(page==='gamma') html=gammaPage(date);
  if(page==='bias') html=biasPage();
  if(page==='sector'||page==='mag7') html=flowPage(page==='mag7');
  if(page==='developer') html=developerPage();
  byId('content').innerHTML=html;
  byId('content').classList.toggle('workspace-entering',entering);
  if(changed) highlightChanges(workspaceValues(),priorValues);
  byId('content').closest('.stage').classList.toggle('has-overview', page==='overview');
  fitOverview();
  const masthead = document.querySelector('.hero');
  masthead.addEventListener('pointermove', event => {
    if (event.pointerType !== 'mouse') return;
    const bounds = masthead.getBoundingClientRect();
    masthead.style.setProperty('--pointer-x', (event.clientX - bounds.left) + 'px');
    masthead.style.setProperty('--pointer-y', (event.clientY - bounds.top) + 'px');
  });
  bindChart();
  if(page==='gamma') animateGammaMarkers(previousMarkers);
  if(page==='mag7'){
    bindFlowEmphasis();
    byId('mag7-refresh')?.addEventListener('click',e=>{
      const button=e.currentTarget, key=dataKey();
      button.disabled=true;
      button.textContent='Refreshing flow…';
      Promise.resolve(pendingPageLoads.get(key)).then(()=>{
        if(dataKey()===key) return loadPageData(true);
      }).finally(()=>{
        if(button.isConnected){button.disabled=false;button.textContent='Refresh Flow';}
      });
    });
    byId('mag7-relative')?.addEventListener('click',()=>{
      mag7Relative=!mag7Relative;
      render();
      byId('mag7-relative')?.focus({preventScroll:true});
    });
  }
  if(page==='volatility'){bindVolatility();bindVolStudyTips();void loadForwardPair();}
  if(page==='opportunities') bindOpportunities();
  if(page==='leaders') bindLeaders();
  if(page==='relative') bindRelative();
  if(page==='bias') void loadBiasStudy();
  byId('explorer-symbol')?.addEventListener('change',e=>{choose(e.target.value);byId('explorer-symbol')?.focus({preventScroll:true});});
  byId('explorer-refresh')?.addEventListener('click',e=>{
    const btn=e.currentTarget;
    btn.disabled=true;
    btn.textContent='Refreshing…';
    const key=dataKey();
    Promise.resolve(pendingPageLoads.get(key)).then(()=>{
      if(dataKey()===key) return loadPageData(true);
    }).finally(()=>{
      if(btn.isConnected){btn.disabled=false;btn.textContent='Refresh Ticker';}
    });
  });
  byId('rotation-pair')?.addEventListener('change',e=>{ratioSelection.pair=e.target.value;render();byId('rotation-pair')?.focus({preventScroll:true});});
  byId('ratio-refresh')?.addEventListener('click',e=>{
    const button=e.currentTarget, key=dataKey();
    button.disabled=true;
    button.textContent='Refreshing ratios…';
    Promise.resolve(pendingPageLoads.get(key)).then(()=>{
      if(dataKey()===key) return loadPageData(true);
    }).finally(()=>{
      if(button.isConnected){button.disabled=false;button.textContent='Refresh Ratios';}
    });
  });
  byId('bias-asset')?.addEventListener('change',e=>{biasSelection.ticker=e.target.value;render();byId('bias-asset')?.focus({preventScroll:true});});
  byId('gamma-symbol')?.addEventListener('change',e=>{choose(e.target.value);byId('gamma-symbol')?.focus();});
  byId('gamma-recalculate')?.addEventListener('click',()=>loadPageData(true));
  byId('session')?.addEventListener('change',e=>{state.gammaDate=e.target.value;render();byId('session')?.focus();});
  void loadPageData();
}
const finder=byId('finder'), query=byId('query');
let selectionRequest=0;
async function choose(symbol, {navigateToCharts=false}={}) {
  const request=++selectionRequest, startRoute=route();
  if(!Object.hasOwn(data.prices,symbol)){
    if(!explorerSymbols.has(symbol)) return;
    const picker=byId('explorer-symbol')||byId('gamma-symbol')||byId('vol-symbol');
    const status=finder.open?byId('results'):picker?.closest('.controls')?.querySelector('[role="status"]');
    if(status) status.textContent='Loading '+symbol+' history…';
    try {
      const history=await readBackend('preview/history/'+encodeURIComponent(symbol),{cache:'no-store'});
      if(request!==selectionRequest || route()!==startRoute) return;
      if(history.ticker!==symbol || !Array.isArray(history.rows) || history.rows.length<2) throw new Error('Missing history');
      data.prices[symbol]=history.rows;
    } catch {
      if(request!==selectionRequest) return;
      if(status) status.textContent='Could not load '+symbol+'. Select it again to retry.';
      if(picker) picker.value=state.symbol;
      return;
    }
  }
  if(state.symbol!==symbol) resetVolSelections();
  state.symbol=symbol;
  state.gammaDate='';
  if(finder.open) finder.close();
  if(!navigateToCharts && ['charts','gamma','volatility'].includes(route())) render();
  else location.hash='charts';
}
function results() {
  const q=query.value.trim().toUpperCase();
  const matches=[...explorerSymbols].filter(t=>t.includes(q)||(names[t]||'').toUpperCase().includes(q)).sort((a,b)=>(b===q)-(a===q)||a.localeCompare(b));
  byId('results').innerHTML=matches.map(t=>'<button data-symbol="'+t+'">'+safe(tickerLabel(t))+'</button>').join('')||'<p>No matching symbols.</p>';
}
function search() {if(finder.open)return;query.value='';results();finder.showModal();query.focus();}
document.addEventListener('click',e=>{
  const button=e.target.closest('button') ?? e.target.closest('.overview-back:not([inert])')?.querySelector('.flip-close');
  if(!button) return;
  if(button.dataset.explorerView || button.dataset.explorerHorizon) {
    const key=button.dataset.explorerView?'view':'horizon';
    const value=button.dataset.explorerView||button.dataset.explorerHorizon;
    explorerSelection[key]=value;
    render();
    document.querySelector('[data-explorer-'+key+'="'+value+'"]')?.focus({preventScroll:true});
    return;
  }
  if(button.dataset.flowSeries) {
    const ticker=button.dataset.flowSeries;
    const path=document.querySelector('[data-series-path="'+ticker+'"]');
    const toggle=()=>{
      if(!button.isConnected) return;
      if(mutedMag7.has(ticker)) mutedMag7.delete(ticker);
      else mutedMag7.add(ticker);
      render();
      document.querySelector('[data-flow-series="'+ticker+'"]').focus({preventScroll:true});
    };
    if(path&&!reducedMotion()&&document.querySelectorAll('[data-series-path]').length>1){
      if(path.getAnimations().some(animation=>animation.id==='flow-exit')) return;
      const animation=path.animate([{opacity:getComputedStyle(path).opacity},{opacity:0}],{duration:140,fill:'forwards'});
      animation.id='flow-exit';
      animation.finished.then(toggle,()=>{});
    } else toggle();
    return;
  }
  if(button.dataset.biasScope) {
    if(biasSelection.scope===button.dataset.biasScope) return;
    biasSelection.scope=button.dataset.biasScope;
    render();
    document.querySelector('.bias-bars')?.classList.add('bias-bars-entering');
    document.querySelector('[data-bias-scope="'+biasSelection.scope+'"]').focus({preventScroll:true});
    return;
  }
  if(button.dataset.inspectBias) {
    biasSelection.ticker=button.dataset.inspectBias;
    const inspector=button.closest('.bias-table');
    const scrollTop=document.querySelector('.bias-bars').scrollTop;
    render();
    document.querySelector('.bias-bars').scrollTop=scrollTop;
    if(inspector) byId('bias-asset')?.focus();
    else document.querySelector('[data-inspect-bias="'+biasSelection.ticker+'"]').focus({preventScroll:true});
    return;
  }
  if(button.dataset.volFilter) {
    const filter=button.dataset.volFilter;
    volSelection.filter=filter;
    render();
    document.querySelector('[data-vol-filter="'+filter+'"]').focus({preventScroll:true});
    return;
  }
  if(button.dataset.volInspect) {
    volSelection.expiry=button.dataset.volInspect;
    render();
    byId('vol-expiry').focus();
    return;
  }
  if(button.dataset.volPair) {
    [volSelection.front,volSelection.back]=button.dataset.volPair.split('/');
    render();
    byId('vol-front').focus({preventScroll:true});
    return;
  }
  if(button.dataset.flip) {
    const tile=button.closest('.overview-flip');
    const front=tile.querySelector('.overview-front');
    const back=tile.querySelector('.overview-back');
    const open=button.dataset.flip==='open';
    tile.classList.toggle('is-flipped',open);
    front.setAttribute('aria-expanded',String(open));
    front.inert=open;
    back.inert=!open;
    (open?back.querySelector('.flip-close'):front).focus({preventScroll:true});
    return;
  }
  if(button.dataset.chartSymbol) {
    choose(button.dataset.chartSymbol, {navigateToCharts:true});
    return;
  }
  if(button.dataset.symbol) {
    choose(button.dataset.symbol);
  }
  const {key,value}=button.dataset;
  if(!key) return;
  state[key]=key==='ema'?!state.ema:['range','vol'].includes(key)?Number(value):value;
  render();
  document.querySelector('[data-key="'+key+'"][data-value="'+value+'"]')?.focus({preventScroll:true});
});
byId('open-search').addEventListener('click',search);
byId('close-search').addEventListener('click',()=>finder.close());
query.addEventListener('input',results);
query.addEventListener('keydown',e=>{if(e.key==='Enter')byId('results').querySelector('button')?.click();});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape') e.target.closest('.overview-flip.is-flipped')?.querySelector('.flip-close').click();
});
document.addEventListener('keydown',e=>{if(e.key==='/'&&!e.metaKey&&!e.ctrlKey&&!['INPUT','TEXTAREA'].includes(e.target.tagName)){e.preventDefault();search();}});
window.addEventListener('resize', fitOverview);
window.addEventListener('resize', positionNavIndicator);
document.fonts?.ready.then(positionNavIndicator);
window.addEventListener('hashchange',()=>{selectionRequest++;render();window.scrollTo(0,0);});
let ambientFrame=0;
const ambientMotion=window.matchMedia('(prefers-reduced-motion: reduce)');
function ambientPrice(sample) {
  const t=sample*.085;
  return 290+96*Math.sin(t*.42)+49*Math.sin(t*1.13+.7)
    +27*Math.sin(t*2.19+Math.sin(t*.31))+13*Math.sin(t*4.35)+6*Math.sin(t*8.47);
}
function renderAmbientChart() {
  cancelAnimationFrame(ambientFrame);
  ambientFrame=0;
  const host=byId('market-replay');
  host.replaceChildren();
  if(document.documentElement.dataset.sweep!=='replay') return;
  host.innerHTML='<svg viewBox="0 0 1200 560" preserveAspectRatio="none" focusable="false">'
    +'<defs><linearGradient id="ambient-fill" x2="0%" y2="100%"><stop stop-color="var(--iv)" stop-opacity=".18"/><stop offset="1" stop-color="var(--iv)" stop-opacity="0"/></linearGradient></defs>'
    +'<path class="ambient-area" fill="url(#ambient-fill)"/><path class="replay-trace" fill="none"/>'
    +'<circle class="replay-pulse" r="2.8"/></svg>';
  const trace=host.querySelector('.replay-trace'), area=host.querySelector('.ambient-area'), tip=host.querySelector('.replay-pulse');
  const step=8, tipX=1180, points=Math.ceil(tipX/step)+2;
  let start, last=0;
  const draw=sample=>{
    const offset=(sample-Math.floor(sample))*step;
    const nearest=Math.floor(sample);
    let path='';
    for(let i=0;i<points;i++){
      const px=tipX-(points-i-2)*step-offset;
      if(px>=tipX) break;
      const index=nearest-points+i+2, level=ambientPrice(index);
      path+=(i?'L':'M')+px.toFixed(1)+','+level.toFixed(1);
    }
    const tipY=ambientPrice(sample);
    path+='L'+tipX+','+tipY.toFixed(1);
    trace.setAttribute('d',path);
    area.setAttribute('d',path+'L'+tipX+',560L-20,560Z');
    tip.setAttribute('cx',tipX);
    tip.setAttribute('cy',tipY);
  };
  draw(152);
  if(ambientMotion.matches) return;
  const advance=now=>{
    start??=now;
    if(now-last>=32){draw(152+(now-start)*.0028);last=now;}
    ambientFrame=requestAnimationFrame(advance);
  };
  ambientFrame=requestAnimationFrame(advance);
}
ambientMotion.addEventListener('change',renderAmbientChart);

renderAmbientChart();
const syncStatus=byId('sync-status'), syncButton=byId('sync-yfinance');
let resumedAfterSync=false;
try {
  syncStatus.textContent=sessionStorage.getItem('double-edge-sync-result')||'';
  resumedAfterSync=Boolean(syncStatus.textContent);
  sessionStorage.removeItem('double-edge-sync-result');
  const priorSymbol=sessionStorage.getItem('double-edge-sync-symbol');
  sessionStorage.removeItem('double-edge-sync-symbol');
  if(priorSymbol&&Object.hasOwn(data.prices,priorSymbol)) state.symbol=priorSymbol;
} catch {}

async function requestPreviewSync(source) {
  const response=await fetch('/api/preview/sync-'+source,{method:'POST',headers:{'X-Preview-Sync':'1'}});
  const result=await response.json();
  if(result.last_date) setMarketSession(result.last_date);
  const message=result.message||'The preview server could not complete the sync.';
  const warnings=Array.isArray(result.warnings)?result.warnings:[];
  return {ok:response.ok,message:message+(warnings.length?' '+warnings.length+' warnings: '+warnings.map(warning=>warning.split(':')[0]).join(', ')+'.':''),last_date:result.last_date};
}

async function syncPreview() {
  if(location.protocol==='file:'){
    syncStatus.textContent='Open the local server preview to sync data.';
    return;
  }
  syncButton.disabled=true;
  syncStatus.textContent='Requesting yfinance data…';
  try {
    const result=await requestPreviewSync('yfinance');
    syncStatus.textContent=result.message;
    if(result.ok){
      try {
        sessionStorage.setItem('double-edge-sync-result',result.message);
        sessionStorage.setItem('double-edge-sync-symbol',state.symbol);
        if(result.last_date) sessionStorage.setItem('double-edge-market-session',result.last_date);
      } catch {}
      window.location.reload();
      return;
    }
  } catch {
    syncStatus.textContent='The preview server could not complete the sync.';
  }
  syncButton.disabled=false;
}
syncButton.addEventListener('click',syncPreview);
async function syncOnStartup() {
  const isLocalPreview=['127.0.0.1','localhost','::1','[::1]'].includes(location.hostname);
  if(!isLocalPreview||location.protocol==='file:'||resumedAfterSync) return;
  syncButton.disabled=true;
  const results=[];
  for(const [source,label] of [['yfinance','yfinance'],['csv','CSV']]){
    syncStatus.textContent='Startup sync · '+label+'…';
    try {
      results.push(await requestPreviewSync(source));
    } catch {
      results.push({ok:false,message:label+' sync could not reach the preview server.'});
    }
  }
  syncStatus.textContent=results.map(result=>result.message).join(' ');
  syncButton.disabled=false;
  if(results.some(result=>result.ok)){
    backendRequests.clear();
    remoteTicker.clear();
    remoteRatios.clear();
    remoteBias.clear();
    explorerStudies.clear();
    const key=dataKey();
    const pending=pendingPageLoads.get(key);
    if(pending){
      await pending;
      backendRequests.delete(key);
    }
    void loadPageData();
  }
}
document.addEventListener('visibilitychange',()=>{
  if(!document.hidden){
    checkOptionBoundary();
    if(route()==='opportunities'&&displayScan()?.expiredRows) render();
    void loadPageData();
  }
});
setInterval(()=>{if(!document.hidden) void loadPageData();},60000);


function playStartup() {
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  if (motion.matches || document.hidden || !Element.prototype.animate) return;

  const splash = byId('startup-splash');
  const listeners = new AbortController();
  const options = {once:true, signal:listeners.signal};
  const easing = 'cubic-bezier(.2,.7,.2,1)';
  const startupDuration = 4000;
  const timing = milliseconds => milliseconds * startupDuration / 1800;
  const reveal = (element, delay, duration = 460) => element.animate([
    {opacity:0, translate:'0 9px'},
    {opacity:1, translate:'0 0'},
  ], {duration:timing(duration), delay:timing(delay), easing, fill:'backwards'});

  const content = byId('content');
  const panelSelector = '.overview-flip, .chart, .card';
  const panels = [...content.querySelectorAll(panelSelector)]
    .filter(panel => !panel.parentElement.closest(panelSelector)).slice(0, 7);
  splash.hidden = false;
  const animations = [
    splash.animate([{opacity:1}, {opacity:0}], {duration:timing(270), delay:timing(850), fill:'both'}),
    splash.firstElementChild.animate([
      {opacity:0, transform:'translateY(8px) scale(.94)', filter:'blur(7px)'},
      {opacity:1, transform:'none', filter:'none'},
    ], {duration:timing(550), easing}),
    reveal(document.querySelector('.rail'), 810),
    reveal(document.querySelector('.top'), 910),
    reveal(content, 1000, panels.length ? 460 : 800),
  ];
  panels.forEach((panel, index) => {
    const delay = panels.length === 1 ? 1340 : 1040 + index * 300 / (panels.length - 1);
    animations.push(reveal(panel, delay));
  });

  function finish() {
    listeners.abort();
    splash.hidden = true;
    animations.forEach(animation => animation.cancel());
  }
  window.addEventListener('keydown', finish, options);
  window.addEventListener('pointerdown', finish, options);
  window.addEventListener('hashchange', finish, options);
  motion.addEventListener('change', finish, options);
  animations[0].finished.then(() => { splash.hidden = true; }, () => {});
  Promise.allSettled(animations.map(animation => animation.finished)).then(finish);
}

render();
playStartup();
void syncOnStartup();









