(() => {
  const timer = document.getElementById('bell-countdown');
  const label = document.getElementById('bell-date');
  const eastern = new Intl.DateTimeFormat('en-US', {
    timeZone:'America/New_York', weekday:'short', month:'short', day:'numeric',
  });
  let openings = [];
  let offset = 0;
  let pending = false;
  let retryAt = 0;

  async function sync() {
    if (pending || Date.now() < retryAt) return;
    pending = true;
    try {
      const response = await fetch('/api/market-clock', {cache:'no-store', signal:AbortSignal.timeout(15000)});
      if (!response.ok) throw new Error('Calendar unavailable');
      const data = await response.json();
      const times = data.openings.map(Date.parse);
      const now = Date.parse(data.now);
      if (!Number.isFinite(now) || !(times[1] > times[0] && times[0] > now)) throw new Error('Invalid calendar');
      openings = times;
      offset = now - Date.now();
    } catch {
      retryAt = Date.now() + 30000;
      if (!openings.length) label.textContent = 'Calendar unavailable';
    } finally {
      pending = false;
    }
    tick();
  }

  function tick() {
    const now = Date.now() + offset;
    while (openings.length && openings[0] <= now) openings.shift();
    if (openings.length < 2) void sync();
    if (!openings.length) {
      timer.textContent = '--:--:--';
      if (pending) label.textContent = 'Checking calendar…';
      return;
    }
    const seconds = Math.ceil((openings[0] - now) / 1000);
    timer.textContent = [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
      .map(value => String(value).padStart(2,'0')).join(':');
    label.textContent = eastern.format(openings[0]) + ' · 9:30 AM ET';
  }

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) void sync();
  });
  setInterval(tick, 1000);
  void sync();
})();
