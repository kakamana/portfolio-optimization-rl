"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type OptimizeResponse = {
  weights: Record<string, number>;
  expected_sharpe: number;
  expected_return: number;
  expected_vol: number;
  decision_aid_disclaimer: string;
};

const PALETTE = [
  "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
  "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
];

export default function Home() {
  const [weightCap, setWeightCap] = useState(0.20);
  const [riskAversion, setRiskAversion] = useState(5);
  const [horizon, setHorizon] = useState(60);
  const [resp, setResp] = useState<OptimizeResponse | null>(null);
  const [loading, setLoading] = useState(false);

  async function run() {
    setLoading(true);
    const res = await fetch(`${API}/optimize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        constraints: { weight_cap: weightCap },
        risk_aversion: riskAversion,
        horizon_days: horizon,
      }),
    });
    setResp(await res.json());
    setLoading(false);
  }

  return (
    <main className="min-h-screen p-8 max-w-4xl mx-auto">
      <h1 className="text-3xl font-bold">Portfolio Optimization Cockpit</h1>
      <p className="opacity-70 mb-6">
        Markowitz baseline today, RL policy tomorrow — same constraints, same constraints panel.
      </p>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-6">
        <Field label={`Per-asset cap (${(weightCap * 100).toFixed(0)}%)`}>
          <input
            type="range" min={0.05} max={1} step={0.05}
            value={weightCap}
            onChange={(e) => setWeightCap(parseFloat(e.target.value))}
            className="w-full"
          />
        </Field>
        <Field label={`Risk aversion (${riskAversion})`}>
          <input
            type="range" min={1} max={25} step={1}
            value={riskAversion}
            onChange={(e) => setRiskAversion(parseInt(e.target.value))}
            className="w-full"
          />
        </Field>
        <Field label={`Horizon (${horizon}d)`}>
          <input
            type="range" min={20} max={120} step={5}
            value={horizon}
            onChange={(e) => setHorizon(parseInt(e.target.value))}
            className="w-full"
          />
        </Field>
      </div>

      <button
        onClick={run}
        disabled={loading}
        className="rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
      >
        {loading ? "Optimizing..." : "Optimize portfolio"}
      </button>

      {resp && (
        <>
          <div className="mt-8 grid grid-cols-3 gap-4">
            <Stat label="Expected Sharpe" value={resp.expected_sharpe.toFixed(2)} />
            <Stat label="Expected return" value={(resp.expected_return * 100).toFixed(2) + "%"} />
            <Stat label="Expected vol" value={(resp.expected_vol * 100).toFixed(2) + "%"} />
          </div>

          <div className="mt-6 grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="rounded-2xl border p-4">
              <div className="text-xs uppercase opacity-60 mb-2">Allocation</div>
              <Pie weights={resp.weights} />
            </div>
            <div className="rounded-2xl border p-4">
              <div className="text-xs uppercase opacity-60 mb-2">Sharpe gauge</div>
              <Gauge value={resp.expected_sharpe} max={2.0} />
            </div>
          </div>

          <div className="mt-6 rounded-2xl border p-4">
            <div className="text-xs uppercase opacity-60 mb-2">Weights</div>
            <ul className="grid grid-cols-2 sm:grid-cols-3 gap-1 text-sm">
              {Object.entries(resp.weights)
                .filter(([, v]) => v > 1e-4)
                .sort((a, b) => b[1] - a[1])
                .map(([k, v]) => (
                  <li key={k} className="flex justify-between">
                    <span className="font-mono">{k}</span>
                    <span>{(v * 100).toFixed(2)}%</span>
                  </li>
                ))}
            </ul>
          </div>

          <p className="mt-6 text-xs opacity-60 italic">{resp.decision_aid_disclaimer}</p>
        </>
      )}
    </main>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="rounded-2xl border p-4">
      <div className="text-xs uppercase tracking-wide opacity-60 mb-2">{label}</div>
      {children}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl border p-4">
      <div className="text-xs uppercase tracking-wide opacity-60">{label}</div>
      <div className="text-2xl font-semibold mt-1">{value}</div>
    </div>
  );
}

function Pie({ weights }: { weights: Record<string, number> }) {
  const entries = Object.entries(weights).filter(([, v]) => v > 1e-4);
  let cum = 0;
  const total = entries.reduce((s, [, v]) => s + v, 0) || 1;
  const arcs = entries.map(([k, v], i) => {
    const start = cum / total;
    cum += v;
    const end = cum / total;
    return { k, color: PALETTE[i % PALETTE.length], start, end };
  });
  const r = 80;
  const cx = 100, cy = 100;
  return (
    <svg viewBox="0 0 200 200" className="w-full max-w-xs mx-auto">
      {arcs.map((a) => {
        const a0 = 2 * Math.PI * a.start - Math.PI / 2;
        const a1 = 2 * Math.PI * a.end - Math.PI / 2;
        const large = a.end - a.start > 0.5 ? 1 : 0;
        const x0 = cx + r * Math.cos(a0);
        const y0 = cy + r * Math.sin(a0);
        const x1 = cx + r * Math.cos(a1);
        const y1 = cy + r * Math.sin(a1);
        return (
          <path key={a.k}
            d={`M${cx},${cy} L${x0},${y0} A${r},${r} 0 ${large} 1 ${x1},${y1} Z`}
            fill={a.color} stroke="#fff" strokeWidth="1" />
        );
      })}
    </svg>
  );
}

function Gauge({ value, max }: { value: number; max: number }) {
  const pct = Math.max(0, Math.min(1, value / max));
  return (
    <svg viewBox="0 0 200 120" className="w-full max-w-xs mx-auto">
      <path d="M20,100 A80,80 0 0,1 180,100" fill="none" stroke="#eee" strokeWidth="14" />
      <path d="M20,100 A80,80 0 0,1 180,100"
        fill="none" stroke="#16a34a" strokeWidth="14"
        strokeDasharray={`${pct * 251} 251`} />
      <text x="100" y="92" textAnchor="middle" fontSize="28" fontWeight="700">
        {value.toFixed(2)}
      </text>
      <text x="100" y="110" textAnchor="middle" fontSize="10" fill="#666">
        Sharpe (cap {max})
      </text>
    </svg>
  );
}
