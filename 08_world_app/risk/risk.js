// Crash probability under any beliefs, by reweighting the 2,400 stored runs (no new simulation).
// Same formulas as experiments/prob_pavement.py and prob_engine.py.
export const CLASSES = ['dry', 'rain', 'bridge_ice', 'snow', 'ice'];

function erf(x) {                       // Abramowitz & Stegun 7.1.26, |error| < 1.5e-7
  const s = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2));
const lnPdf = (x, med, s) => { const z = (Math.log(x) - Math.log(med)) / s; return -Math.log(x * s * Math.sqrt(2 * Math.PI)) - z * z / 2; };
const lnCdf = (x, med, s) => Phi((Math.log(x) - Math.log(med)) / s);

// beliefs: {shares:[dry,rain,bridge,snow,ice], rainMedian, react:{median,sigma}, glance:{p,median,sigma}}
export function logWeights(runs, bounds, b) {
  const n = runs.lq.length, lw = new Float64Array(n);
  const [rlo, rhi] = bounds.rain, [alo, ahi] = bounds.react, ghi = bounds.glance[1];
  const rainMass = Math.log(lnCdf(rhi, b.rainMedian, 1.0) - lnCdf(rlo, b.rainMedian, 1.0));
  const reactMass = Math.log(lnCdf(ahi, b.react.median, b.react.sigma) - lnCdf(alo, b.react.median, b.react.sigma));
  const gMass = lnCdf(ghi, b.glance.median, b.glance.sigma);
  const lnShare = b.shares.map(s => Math.log(Math.max(s, 1e-12)));
  for (let i = 0; i < n; i++) {
    if (!runs.valid[i]) { lw[i] = -Infinity; continue; }
    let lp = runs.fixed[i] + lnShare[runs.weather[i]];
    lp += lnPdf(runs.rain[i], b.rainMedian, 1.0) - rainMass;
    lp += lnPdf(runs.react[i], b.react.median, b.react.sigma) - reactMass;
    const g = runs.glance[i];
    lp += g === 0 ? Math.log(1 - b.glance.p)
                  : Math.log(Math.max(b.glance.p * Math.exp(lnPdf(g, b.glance.median, b.glance.sigma)) / gMass, 1e-300));
    lw[i] = lp - runs.lq[i];
  }
  return lw;
}

export function estimate(runs, lw) {
  let m = -Infinity; for (const v of lw) if (v > m) m = v;
  const n = lw.length, w = new Float64Array(n);
  let sw = 0, sw2 = 0;
  for (let i = 0; i < n; i++) { w[i] = Number.isFinite(lw[i]) ? Math.exp(lw[i] - m) : 0; sw += w[i]; sw2 += w[i] * w[i]; }
  const out = { ess: sw * sw / sw2 };
  for (const [k, y] of [['rear', runs.rear], ['ped', runs.ped], ['any', null]]) {
    let s = 0;
    const yy = i => y ? y[i] : Math.max(runs.rear[i], runs.ped[i]);
    for (let i = 0; i < n; i++) s += w[i] * yy(i);
    const p = s / sw;
    let v = 0; for (let i = 0; i < n; i++) { const d = w[i] * (yy(i) - p); v += d * d; }
    const se = Math.sqrt(v) / sw;
    out[k] = { p, lo: Math.max(0, p - 1.96 * se), hi: p + 1.96 * se };
  }
  // where the rear-end risk comes from, by weather
  const share = new Float64Array(5); let tot = 0;
  for (let i = 0; i < n; i++) { const c = w[i] * runs.rear[i]; share[runs.weather[i]] += c; tot += c; }
  out.rearByWeather = Array.from(share, v => tot > 0 ? v / tot : 0);
  return out;
}
