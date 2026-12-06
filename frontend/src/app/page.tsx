"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  CreditCard,
  Layers,
  RotateCcw,
  Scale,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sparkles,
  TrendingUp,
  UserCheck,
  XCircle,
} from "lucide-react";
import { PolicyCharts, PolicyRow } from "../components/PolicyCharts";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "";

interface SimulationResponse {
  scenario: { name?: string; currency?: string; average_loan_amount?: number };
  illustrative_limit_bands: {
    max_pd: number;
    tier: string;
    starting_limit: number;
    note: string;
  }[];
  data: {
    source: string;
    total_rows: number;
    test_rows: number;
    default_rate: number;
    missing_income_rate: number;
  };
  defaults: {
    gain: number;
    loss: number;
    effective_loss: number;
    cutoff_min: number;
    cutoff_max: number;
    cutoff_step: number;
    max_default_guardrail: number;
    min_missing_income_ratio: number;
  };
  models: {
    v1_val_auc: number;
    v1_test_auc: number;
    v2_val_auc: number;
    v2_test_auc: number;
  };
  recommended_cutoff: number;
  active_cutoff: number;
  val_at_active: PolicyRow;
  test_at_active: PolicyRow;
  policy_table: PolicyRow[];
  sensitivity: {
    loss_per_default: number;
    best_cutoff: number;
    approval_rate: number;
    bad_rate_approved: number;
    profit_per_1000: number;
  }[];
  v1_vs_v2: {
    model: string;
    val_auc: number;
    test_auc: number;
    val_cutoff: number;
    test_approval_rate: number;
    test_default_rate: number;
    test_profit_per_1000: number;
    explainability: string;
  }[];
  age_comparison: {
    variant: string;
    val_auc: number;
    test_auc: number;
  }[];
}

interface ApplicantResponse {
  index: number;
  total_test: number;
  predicted_pd: number;
  actual_default: number;
  decision: string;
  tier: string;
  starting_limit: number;
  limit_note: string;
  top_reasons: {
    feature: string;
    label: string;
    contribution: number;
    raw_value: number | null;
  }[];
  features: { key: string; label: string; value: number | null }[];
}

const PRODUCT_PRESETS = [
  {
    id: "personal",
    name: "Unsecured Personal Loan",
    loanLabel: "₹50,000 avg loan",
    gain: 6000,
    loss: 37500,
    desc: "Balanced consumer lending: 12% net margin on repaid loans, 75% loss on default.",
  },
  {
    id: "credit_line",
    name: "Starter Credit Card Line",
    loanLabel: "₹20,000 avg limit",
    gain: 2800,
    loss: 15000,
    desc: "Lower ticket revolving credit with tighter unit margins and faster turnover.",
  },
  {
    id: "micro_biz",
    name: "Small Business Micro-Loan",
    loanLabel: "₹1,00,000 avg loan",
    gain: 14000,
    loss: 75000,
    desc: "Higher yield per repaid loan, but every default carries a steep capital hit.",
  },
];

const formatInr = (val: number) => `₹${Math.round(val).toLocaleString("en-IN")}`;

export default function Home() {
  // Guided flow vs Dashboard
  const [enteredDashboard, setEnteredDashboard] = useState(false);
  const [wizardStep, setWizardStep] = useState<1 | 2 | 3>(1);
  const [selectedPresetId, setSelectedPresetId] = useState("personal");
  const [showControls, setShowControls] = useState(false);

  // Dashboard tabs (1-4)
  const [tab, setTab] = useState<"policy" | "applicant" | "sensitivity" | "overview">("policy");

  // Controls (INR only)
  const [includeAge, setIncludeAge] = useState(true);
  const [gain, setGain] = useState(6000);
  const [loss, setLoss] = useState(37500);
  const [stressMult, setStressMult] = useState(1.0);
  const [maxDefaultGuardrail, setMaxDefaultGuardrail] = useState(0.06);
  const [minMissingRatio, setMinMissingRatio] = useState(0.5);
  const [enforceGuardrails, setEnforceGuardrails] = useState(true);
  const [selectedCutoff, setSelectedCutoff] = useState<number | null>(null);

  // API state
  const [sim, setSim] = useState<SimulationResponse | null>(null);
  const [loadingSim, setLoadingSim] = useState(true);
  const [apiError, setApiError] = useState<string | null>(null);

  // Applicant
  const [applicantIdx, setApplicantIdx] = useState(0);
  const [activePreset, setActivePreset] = useState<string | null>(null);
  const [applicant, setApplicant] = useState<ApplicantResponse | null>(null);
  const [loadingApplicant, setLoadingApplicant] = useState(false);

  const runSimulation = useCallback(async () => {
    setLoadingSim(true);
    setApiError(null);
    try {
      const res = await fetch(`${API_BASE}/api/simulate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          include_age: includeAge,
          gain,
          loss,
          stress_mult: stressMult,
          max_default_guardrail: maxDefaultGuardrail,
          min_missing_income_ratio: minMissingRatio,
          enforce_guardrails: enforceGuardrails,
          selected_cutoff: selectedCutoff,
        }),
      });
      if (!res.ok) throw new Error(`API error (${res.status})`);
      const data: SimulationResponse = await res.json();
      setSim(data);
      if (selectedCutoff === null) {
        setSelectedCutoff(data.recommended_cutoff);
      }
    } catch (err) {
      setApiError(
        err instanceof Error
          ? `${err.message}. Could not reach backend (${API_BASE || "local proxy"}). If using Render free tier, wait 20-30s for wake-up and retry.`
          : "Failed to reach API."
      );
    } finally {
      setLoadingSim(false);
    }
  }, [
    includeAge,
    gain,
    loss,
    stressMult,
    maxDefaultGuardrail,
    minMissingRatio,
    enforceGuardrails,
    selectedCutoff,
  ]);

  useEffect(() => {
    runSimulation();
  }, [runSimulation]);

  const fetchApplicant = useCallback(
    async (idx: number, cutoffVal: number) => {
      setLoadingApplicant(true);
      try {
        const res = await fetch(`${API_BASE}/api/applicant`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            index: idx,
            include_age: includeAge,
            cutoff: cutoffVal,
          }),
        });
        if (!res.ok) return;
        const data: ApplicantResponse = await res.json();
        setApplicant(data);
      } finally {
        setLoadingApplicant(false);
      }
    },
    [includeAge]
  );

  const activeCutoff = sim?.active_cutoff ?? 0.12;

  useEffect(() => {
    if (enteredDashboard) {
      fetchApplicant(applicantIdx, activeCutoff);
    }
  }, [enteredDashboard, applicantIdx, activeCutoff, fetchApplicant]);

  const loadPresetApplicant = async (kind: string) => {
    setLoadingApplicant(true);
    setActivePreset(kind);
    try {
      const res = await fetch(
        `${API_BASE}/api/applicant/preset/${kind}?include_age=${includeAge}&cutoff=${activeCutoff}&after=${applicantIdx}`
      );
      if (!res.ok) throw new Error(`Preset error (${res.status})`);
      const data: ApplicantResponse = await res.json();
      setApplicantIdx(data.index);
      setApplicant(data);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Failed to load preset applicant.");
    } finally {
      setLoadingApplicant(false);
    }
  };

  const applyProductPreset = (presetId: string) => {
    setSelectedPresetId(presetId);
    const p = PRODUCT_PRESETS.find((x) => x.id === presetId);
    if (p) {
      setGain(p.gain);
      setLoss(p.loss);
      setSelectedCutoff(null);
    }
  };

  const resetDefaults = () => {
    setSelectedPresetId("personal");
    setIncludeAge(true);
    setGain(6000);
    setLoss(37500);
    setStressMult(1.0);
    setMaxDefaultGuardrail(0.06);
    setMinMissingRatio(0.5);
    setEnforceGuardrails(true);
    setSelectedCutoff(null);
  };

  const selectedPreset =
    PRODUCT_PRESETS.find((p) => p.id === selectedPresetId) || PRODUCT_PRESETS[0];

  return (
    <div className="min-h-screen flex flex-col">
      {/* Clean Top Header */}
      <header className="sticky top-0 z-30 border-b border-[#E6E0D4] bg-[#FAF8F4]/90 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3.5">
            <div className="h-10 w-10 rounded-xl bg-emerald-700 flex items-center justify-center text-white shadow-sm">
              <CreditCard className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2.5">
                <h1 className="text-lg font-semibold tracking-tight text-[#1F1D1A]">
                  Credit Decision Simulator
                </h1>
                <span className="text-[11px] font-medium px-2.5 py-0.5 rounded-full bg-[#EFEAE0] text-[#5C564E] border border-[#DFD8CA]">
                  Teaching Simulator
                </span>
              </div>
              <p className="text-xs text-[#6E675F]">
                Scores are indicators for human review, not real credit decisions
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {enteredDashboard ? (
              <>
                <button
                  onClick={() => setShowControls((v) => !v)}
                  className={`px-3.5 py-2 rounded-xl text-xs font-medium border transition-colors flex items-center gap-1.5 cursor-pointer ${
                    showControls
                      ? "bg-[#1F1D1A] text-white border-[#1F1D1A]"
                      : "bg-white text-[#1F1D1A] border-[#DCD5C7] hover:bg-[#F3EFE6]"
                  }`}
                >
                  <Sliders className="w-3.5 h-3.5" />
                  {showControls ? "Hide Policy Controls" : "Adjust Policy Controls"}
                </button>
                <button
                  onClick={() => {
                    setEnteredDashboard(false);
                    setWizardStep(1);
                  }}
                  className="px-3.5 py-2 rounded-xl text-xs font-medium bg-white text-[#5C564E] border border-[#DCD5C7] hover:text-[#1F1D1A] hover:bg-[#F3EFE6] transition-colors flex items-center gap-1.5 cursor-pointer"
                >
                  <ArrowLeft className="w-3.5 h-3.5" />
                  Change Setup
                </button>
              </>
            ) : (
              <button
                onClick={() => {
                  if (sim) setSelectedCutoff(sim.recommended_cutoff);
                  setEnteredDashboard(true);
                }}
                className="px-4 py-2 rounded-xl text-xs font-semibold bg-white border border-[#DCD5C7] text-[#1F1D1A] hover:bg-[#EFEAE0] transition-colors cursor-pointer"
              >
                Skip setup & open dashboard →
              </button>
            )}
          </div>
        </div>
      </header>

      {/* GUIDED 3-STEP SETUP FLOW */}
      {!enteredDashboard ? (
        <main className="max-w-4xl w-full mx-auto px-6 py-10 flex-1 flex flex-col justify-center">
          {/* Untickable Stepper Indicator (Next button only advances steps) */}
          <div className="flex items-center justify-center gap-3 mb-8 select-none">
            {[
              { n: 1, label: "1. Choose Loan Scenario" },
              { n: 2, label: "2. Set Risk & Profit Rules" },
              { n: 3, label: "3. Preview & Launch" },
            ].map((s, i) => (
              <React.Fragment key={s.n}>
                <div
                  aria-current={wizardStep === s.n ? "step" : undefined}
                  className={`px-4 py-2 rounded-full text-xs font-medium border cursor-default ${
                    wizardStep === s.n
                      ? "bg-[#1F1D1A] text-white border-[#1F1D1A] shadow-sm"
                      : wizardStep > s.n
                        ? "bg-emerald-50 text-emerald-800 border-emerald-200"
                        : "bg-white text-[#8C847A] border-[#E6E0D4]"
                  }`}
                >
                  {s.label}
                </div>
                {i < 2 && <div className="w-6 h-px bg-[#DCD5C7]" />}
              </React.Fragment>
            ))}
          </div>

          <div className="rounded-3xl border border-[#E6E0D4] bg-white p-8 shadow-sm">
            {apiError && (
              <div className="mb-6 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <AlertTriangle className="w-5 h-5 text-red-600 shrink-0" />
                  <div>{apiError}</div>
                </div>
                <button
                  onClick={runSimulation}
                  className="px-3 py-1.5 rounded-lg bg-red-700 text-white text-xs font-semibold hover:bg-red-800 cursor-pointer"
                >
                  Retry
                </button>
              </div>
            )}

            {/* STEP 1 */}
            {wizardStep === 1 && (
              <div className="space-y-6">
                <div>
                  <span className="text-xs font-semibold uppercase tracking-wider text-emerald-700">
                    Step 1 of 3
                  </span>
                  <h2 className="text-2xl font-semibold text-[#1F1D1A] mt-1">
                    What lending product are you setting a credit policy for?
                  </h2>
                  <p className="text-sm text-[#6E675F] mt-1.5">
                    Pick a loan product below. We’ll score 150,000 real borrower records to help
                    you find the sweet spot between customer growth and default losses.
                  </p>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  {PRODUCT_PRESETS.map((p) => {
                    const selected = selectedPresetId === p.id;
                    return (
                      <button
                        key={p.id}
                        onClick={() => applyProductPreset(p.id)}
                        className={`text-left rounded-2xl p-5 border transition-all cursor-pointer ${
                          selected
                            ? "border-emerald-600 bg-emerald-50/50 ring-2 ring-emerald-600/20"
                            : "border-[#E6E0D4] bg-[#FAF8F4] hover:border-[#C8C0B0]"
                        }`}
                      >
                        <div className="text-xs font-mono text-emerald-700 font-medium">
                          {p.loanLabel}
                        </div>
                        <div className="text-base font-semibold text-[#1F1D1A] mt-1">
                          {p.name}
                        </div>
                        <p className="text-xs text-[#6E675F] mt-2 leading-relaxed">
                          {p.desc}
                        </p>
                        <div className="mt-4 pt-3 border-t border-[#E6E0D4] flex justify-between text-xs font-mono text-[#44403C]">
                          <span>Gain: {formatInr(p.gain)}</span>
                          <span>Loss: {formatInr(p.loss)}</span>
                        </div>
                      </button>
                    );
                  })}
                </div>

                <div className="flex justify-end pt-2">
                  <button
                    onClick={() => setWizardStep(2)}
                    className="px-6 py-3 rounded-xl bg-emerald-700 hover:bg-emerald-800 text-white text-sm font-semibold flex items-center gap-2 transition-colors cursor-pointer"
                  >
                    Next: Set Profit & Risk Rules
                    <ArrowRight className="w-4 h-4" />
                  </button>
                </div>
              </div>
            )}

            {/* STEP 2 */}
            {wizardStep === 2 && (
              <div className="space-y-6">
                <div>
                  <span className="text-xs font-semibold uppercase tracking-wider text-emerald-700">
                    Step 2 of 3
                  </span>
                  <h2 className="text-2xl font-semibold text-[#1F1D1A] mt-1">
                    Set your unit economics & risk guardrails
                  </h2>
                  <p className="text-sm text-[#6E675F] mt-1.5">
                    Every cut-off depends on how much one default costs compared to one repaid
                    loan. Adjust your assumptions below.
                  </p>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                  <div className="rounded-2xl bg-[#FAF8F4] border border-[#E6E0D4] p-5 space-y-3">
                    <label className="block text-sm font-semibold text-[#1F1D1A]">
                      Net Profit per Repaid Customer (₹)
                    </label>
                    <p className="text-xs text-[#6E675F]">
                      Interest & fees earned when an approved borrower pays back on time.
                    </p>
                    <input
                      type="number"
                      value={gain}
                      min={500}
                      max={100000}
                      step={500}
                      onChange={(e) => setGain(Number(e.target.value) || 0)}
                      className="w-full rounded-xl bg-white border border-[#DCD5C7] px-4 py-2.5 text-base font-mono text-emerald-700 focus:outline-none focus:border-emerald-600 tabular-nums"
                    />
                  </div>

                  <div className="rounded-2xl bg-[#FAF8F4] border border-[#E6E0D4] p-5 space-y-3">
                    <label className="block text-sm font-semibold text-[#1F1D1A]">
                      Net Loss per Default (₹)
                    </label>
                    <p className="text-xs text-[#6E675F]">
                      Principal lost after collections when an approved borrower defaults.
                    </p>
                    <input
                      type="number"
                      value={loss}
                      min={1000}
                      max={500000}
                      step={2500}
                      onChange={(e) => setLoss(Number(e.target.value) || 0)}
                      className="w-full rounded-xl bg-white border border-[#DCD5C7] px-4 py-2.5 text-base font-mono text-red-700 focus:outline-none focus:border-red-600 tabular-nums"
                    />
                  </div>
                </div>

                <div className="rounded-2xl bg-[#FAF8F4] border border-[#E6E0D4] p-5 space-y-4">
                  <div>
                    <div className="flex justify-between text-sm font-medium text-[#1F1D1A] mb-1.5">
                      <span>Safety Ceiling: Max Approved Default Rate</span>
                      <span className="font-mono text-emerald-800 tabular-nums">
                        {(maxDefaultGuardrail * 100).toFixed(1)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.02}
                      max={0.12}
                      step={0.005}
                      value={maxDefaultGuardrail}
                      onChange={(e) => setMaxDefaultGuardrail(Number(e.target.value))}
                      className="w-full cursor-pointer"
                    />
                    <p className="text-xs text-[#6E675F] mt-1">
                      We won’t recommend a cut-off where approved defaults exceed this ceiling.
                    </p>
                  </div>

                  <label className="flex items-start justify-between gap-4 pt-3 border-t border-[#E6E0D4] cursor-pointer">
                    <div>
                      <div className="text-sm font-medium text-[#1F1D1A]">
                        Include applicant <code className="text-emerald-700">age</code> in the risk model
                      </div>
                      <div className="text-xs text-[#6E675F] mt-0.5">
                        Fair-lending regulations may restrict using age. Toggle to compare compliance impact.
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      checked={includeAge}
                      onChange={(e) => setIncludeAge(e.target.checked)}
                      className="mt-1 h-4 w-4 accent-emerald-700 rounded cursor-pointer"
                    />
                  </label>
                </div>

                <div className="rounded-xl bg-amber-50 border border-amber-200 px-4 py-3 text-xs text-amber-900">
                  <strong>Trade-off Ratio:</strong> At your settings, each default wipes out the
                  profit of <strong>{(loss / Math.max(gain, 1)).toFixed(1)} repaid loans</strong>.
                </div>

                <div className="flex justify-between pt-2">
                  <button
                    onClick={() => setWizardStep(1)}
                    className="px-5 py-2.5 rounded-xl border border-[#DCD5C7] bg-white text-sm font-medium text-[#5C564E] hover:text-[#1F1D1A] cursor-pointer"
                  >
                    ← Back
                  </button>
                  <button
                    onClick={() => setWizardStep(3)}
                    className="px-6 py-3 rounded-xl bg-emerald-700 hover:bg-emerald-800 text-white text-sm font-semibold flex items-center gap-2 transition-colors cursor-pointer"
                  >
                    Next: Review Policy Summary
                    <ArrowRight className="w-4 h-4" />
                  </button>
                </div>
              </div>
            )}

            {/* STEP 3 */}
            {wizardStep === 3 && (
              <div className="space-y-6">
                <div>
                  <span className="text-xs font-semibold uppercase tracking-wider text-emerald-700">
                    Step 3 of 3
                  </span>
                  <h2 className="text-2xl font-semibold text-[#1F1D1A] mt-1">
                    Your Credit Policy Simulation is Ready
                  </h2>
                  <p className="text-sm text-[#6E675F] mt-1.5">
                    We trained the model on 60% of borrowers, picked the safest profit-maximizing
                    cut-off on 20% validation data, and held out 20% for testing.
                  </p>
                </div>

                {sim ? (
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                    <div className="rounded-2xl bg-[#FAF8F4] border border-[#E6E0D4] p-5">
                      <div className="text-xs text-[#6E675F]">Recommended Cut-off</div>
                      <div className="text-2xl font-bold font-mono text-[#1F1D1A] mt-1 tabular-nums">
                        PD ≤ {(sim.recommended_cutoff * 100).toFixed(0)}%
                      </div>
                      <div className="text-xs text-[#6E675F] mt-1">
                        Selected on validation data
                      </div>
                    </div>
                    <div className="rounded-2xl bg-[#FAF8F4] border border-[#E6E0D4] p-5">
                      <div className="text-xs text-[#6E675F]">Expected Approval Rate</div>
                      <div className="text-2xl font-bold font-mono text-sky-700 mt-1 tabular-nums">
                        {(sim.test_at_active.approval_rate * 100).toFixed(1)}%
                      </div>
                      <div className="text-xs text-[#6E675F] mt-1">
                        Default rate: {(sim.test_at_active.bad_rate_approved * 100).toFixed(2)}%
                      </div>
                    </div>
                    <div className="rounded-2xl bg-emerald-50 border border-emerald-200 p-5">
                      <div className="text-xs text-emerald-800">Estimated Profit / 1,000</div>
                      <div className="text-2xl font-bold font-mono text-emerald-800 mt-1 tabular-nums">
                        {formatInr(sim.test_at_active.profit_per_1000)}
                      </div>
                      <div className="text-xs text-emerald-700 mt-1">
                        Scenario: {selectedPreset.name}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="p-6 text-sm text-[#6E675F]">Computing simulation…</div>
                )}

                <div className="flex justify-between pt-2">
                  <button
                    onClick={() => setWizardStep(2)}
                    className="px-5 py-2.5 rounded-xl border border-[#DCD5C7] bg-white text-sm font-medium text-[#5C564E] hover:text-[#1F1D1A] cursor-pointer"
                  >
                    ← Back
                  </button>
                  <button
                    onClick={() => {
                      if (sim) setSelectedCutoff(sim.recommended_cutoff);
                      setEnteredDashboard(true);
                    }}
                    className="px-7 py-3 rounded-xl bg-[#1F1D1A] hover:bg-black text-white text-sm font-semibold flex items-center gap-2 shadow-sm transition-colors cursor-pointer"
                  >
                    Open Interactive Dashboard
                    <ArrowRight className="w-4 h-4" />
                  </button>
                </div>
              </div>
            )}
          </div>
        </main>
      ) : (
        /* SPACIOUS BEIGE & WHITE DASHBOARD */
        <main className="max-w-7xl w-full mx-auto px-6 py-7 space-y-6 flex-1">
          {apiError && (
            <div className="rounded-2xl border border-red-200 bg-red-50 p-4 text-sm text-red-800 flex items-center gap-3">
              <AlertTriangle className="w-5 h-5 text-red-600 shrink-0" />
              <div>{apiError}</div>
            </div>
          )}

          {/* Collapsible Inline Policy Controls */}
          {showControls && (
            <section className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#1F1D1A]">
                    Adjust Policy Controls & Assumptions
                  </h2>
                  <p className="text-xs text-[#6E675F]">
                    All numbers below are invented assumptions for this teaching simulator
                  </p>
                </div>
                <button
                  onClick={resetDefaults}
                  className="text-xs text-[#5C564E] hover:text-[#1F1D1A] flex items-center gap-1 cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" /> Reset defaults
                </button>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
                <div>
                  <label className="block text-xs text-[#6E675F] mb-1">
                    Repaid Gain (₹)
                  </label>
                  <input
                    type="number"
                    value={gain}
                    min={500}
                    max={100000}
                    step={500}
                    onChange={(e) => setGain(Number(e.target.value) || 0)}
                    className="w-full rounded-xl bg-[#FAF8F4] border border-[#DCD5C7] px-3 py-2 text-sm font-mono text-emerald-700"
                  />
                </div>
                <div>
                  <label className="block text-xs text-[#6E675F] mb-1">
                    Default Loss (₹)
                  </label>
                  <input
                    type="number"
                    value={loss}
                    min={1000}
                    max={500000}
                    step={2500}
                    onChange={(e) => setLoss(Number(e.target.value) || 0)}
                    className="w-full rounded-xl bg-[#FAF8F4] border border-[#DCD5C7] px-3 py-2 text-sm font-mono text-red-700"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs text-[#6E675F] mb-1">
                    <span>Recession Stress</span>
                    <span className="font-mono text-amber-700">{stressMult.toFixed(2)}x</span>
                  </div>
                  <input
                    type="range"
                    min={1.0}
                    max={2.5}
                    step={0.25}
                    value={stressMult}
                    onChange={(e) => setStressMult(Number(e.target.value))}
                    className="w-full mt-1.5 cursor-pointer"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs text-[#6E675F] mb-1">
                    <span>Max Default Guardrail</span>
                    <span className="font-mono text-[#1F1D1A]">
                      {(maxDefaultGuardrail * 100).toFixed(1)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.01}
                    max={0.12}
                    step={0.005}
                    value={maxDefaultGuardrail}
                    onChange={(e) => setMaxDefaultGuardrail(Number(e.target.value))}
                    className="w-full mt-1.5 cursor-pointer"
                  />
                </div>
                <div className="flex flex-col justify-center gap-2">
                  <label className="flex items-center gap-2 text-xs text-[#1F1D1A] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={includeAge}
                      onChange={(e) => setIncludeAge(e.target.checked)}
                      className="h-4 w-4 accent-emerald-700 rounded cursor-pointer"
                    />
                    Include <code className="text-emerald-700">age</code>
                  </label>
                  <label className="flex items-center gap-2 text-xs text-[#1F1D1A] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={enforceGuardrails}
                      onChange={(e) => setEnforceGuardrails(e.target.checked)}
                      className="h-4 w-4 accent-emerald-700 rounded cursor-pointer"
                    />
                    Enforce guardrails
                  </label>
                </div>
              </div>
            </section>
          )}

          {/* Navigation Tabs (1-4) */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="inline-flex flex-wrap p-1.5 rounded-2xl bg-[#EDE8DD] border border-[#E0D9CA] gap-1">
              <button
                onClick={() => setTab("policy")}
                className={`px-4 py-2 rounded-xl text-xs font-medium flex items-center gap-2 transition-all cursor-pointer ${
                  tab === "policy"
                    ? "bg-white text-[#1F1D1A] shadow-sm font-semibold"
                    : "text-[#6E675F] hover:text-[#1F1D1A]"
                }`}
              >
                <TrendingUp className="w-4 h-4 text-emerald-700" />
                1. Policy & Cut-off Simulator
              </button>
              <button
                onClick={() => setTab("applicant")}
                className={`px-4 py-2 rounded-xl text-xs font-medium flex items-center gap-2 transition-all cursor-pointer ${
                  tab === "applicant"
                    ? "bg-white text-[#1F1D1A] shadow-sm font-semibold"
                    : "text-[#6E675F] hover:text-[#1F1D1A]"
                }`}
              >
                <UserCheck className="w-4 h-4 text-sky-700" />
                2. Applicant Lookup & Reasons
              </button>
              <button
                onClick={() => setTab("sensitivity")}
                className={`px-4 py-2 rounded-xl text-xs font-medium flex items-center gap-2 transition-all cursor-pointer ${
                  tab === "sensitivity"
                    ? "bg-white text-[#1F1D1A] shadow-sm font-semibold"
                    : "text-[#6E675F] hover:text-[#1F1D1A]"
                }`}
              >
                <Scale className="w-4 h-4 text-amber-700" />
                3. Sensitivity, Models & Fairness
              </button>
              <button
                onClick={() => setTab("overview")}
                className={`px-4 py-2 rounded-xl text-xs font-medium flex items-center gap-2 transition-all cursor-pointer ${
                  tab === "overview"
                    ? "bg-white text-[#1F1D1A] shadow-sm font-semibold"
                    : "text-[#6E675F] hover:text-[#1F1D1A]"
                }`}
              >
                <BookOpen className="w-4 h-4 text-emerald-800" />
                4. Project Overview
              </button>
            </div>

            {loadingSim && (
              <span className="text-xs font-mono text-emerald-700 animate-pulse">
                Updating simulation…
              </span>
            )}
          </div>

          {/* TAB 1: POLICY SIMULATOR */}
          {tab === "policy" && sim && (
            <div className="space-y-6">
              {/* Plain-English Policy Slider */}
              <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm">
                <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
                  <div>
                    <div className="text-xs font-semibold uppercase tracking-wider text-emerald-700">
                      Move the Approval Cut-off ({selectedPreset.name})
                    </div>
                    <p className="text-sm text-[#44403C] mt-1">
                      Approve any applicant whose predicted default risk is at or below{" "}
                      <span className="font-mono font-bold text-[#1F1D1A] bg-[#F7F4EE] px-2 py-0.5 rounded border border-[#E6E0D4]">
                        {(activeCutoff * 100).toFixed(0)}%
                      </span>
                      . This approves{" "}
                      <strong>{(sim.val_at_active.approval_rate * 100).toFixed(1)}%</strong> of
                      applicants with an estimated{" "}
                      <strong className="text-emerald-700">
                        {formatInr(sim.val_at_active.profit_per_1000)}
                      </strong>{" "}
                      profit per 1,000 applications.
                    </p>
                  </div>
                  <button
                    onClick={() => setSelectedCutoff(sim.recommended_cutoff)}
                    className="text-xs font-medium px-3.5 py-2 rounded-xl bg-sky-50 text-sky-800 border border-sky-200 hover:bg-sky-100 transition-colors cursor-pointer"
                  >
                    Reset to Recommended ({sim.recommended_cutoff.toFixed(2)})
                  </button>
                </div>
                <input
                  type="range"
                  min={sim.defaults.cutoff_min}
                  max={sim.defaults.cutoff_max}
                  step={sim.defaults.cutoff_step}
                  value={activeCutoff}
                  onChange={(e) => setSelectedCutoff(Number(e.target.value))}
                  className="w-full cursor-pointer"
                />
                <div className="flex justify-between text-[11px] font-mono text-[#7A736A] mt-1.5">
                  <span>{sim.defaults.cutoff_min.toFixed(2)} (Strict / Fewer Defaults)</span>
                  <span>0.20 (Balanced)</span>
                  <span>{sim.defaults.cutoff_max.toFixed(2)} (Loose / High Growth)</span>
                </div>
              </div>

              {/* 4 Clean KPI Cards */}
              <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
                <div className="rounded-2xl border border-[#E6E0D4] bg-white p-5 shadow-sm">
                  <div className="text-xs font-medium text-[#6E675F]">Approval Rate (Validation)</div>
                  <div className="text-2xl font-bold font-mono text-sky-700 mt-1.5 tabular-nums">
                    {(sim.val_at_active.approval_rate * 100).toFixed(1)}%
                  </div>
                  <div className="text-xs font-mono text-[#7A736A] mt-1 tabular-nums">
                    Held-out Test: {(sim.test_at_active.approval_rate * 100).toFixed(1)}%
                  </div>
                </div>

                <div className="rounded-2xl border border-[#E6E0D4] bg-white p-5 shadow-sm">
                  <div className="text-xs font-medium text-[#6E675F]">Approved Default Rate</div>
                  <div className="text-2xl font-bold font-mono text-red-700 mt-1.5 tabular-nums">
                    {(sim.val_at_active.bad_rate_approved * 100).toFixed(2)}%
                  </div>
                  <div className="text-xs font-mono text-[#7A736A] mt-1 tabular-nums">
                    Held-out Test: {(sim.test_at_active.bad_rate_approved * 100).toFixed(2)}%
                  </div>
                </div>

                <div className="rounded-2xl border border-[#E6E0D4] bg-white p-5 shadow-sm">
                  <div className="text-xs font-medium text-[#6E675F]">Expected Profit / 1,000</div>
                  <div className="text-2xl font-bold font-mono text-emerald-700 mt-1.5 tabular-nums">
                    {formatInr(sim.val_at_active.profit_per_1000)}
                  </div>
                  <div className="text-xs font-mono text-[#7A736A] mt-1 tabular-nums">
                    Held-out Test: {formatInr(sim.test_at_active.profit_per_1000)}
                  </div>
                </div>

                <div className="rounded-2xl border border-[#E6E0D4] bg-white p-5 shadow-sm">
                  <div className="text-xs font-medium text-[#6E675F]">Guardrail Check</div>
                  <div className="mt-2">
                    {sim.val_at_active.passes_guardrails ? (
                      <span className="inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200">
                        <ShieldCheck className="w-4 h-4" /> PASSES GUARDRAILS
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1 rounded-full bg-red-50 text-red-800 border border-red-200">
                        <ShieldAlert className="w-4 h-4" /> GUARDRAIL BREACH
                      </span>
                    )}
                  </div>
                  <div className="text-xs font-mono text-[#7A736A] mt-2 tabular-nums">
                    Missing-Income Appr:{" "}
                    {(sim.val_at_active.missing_income_approval_rate * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              {/* Charts (points are also clickable) */}
              <PolicyCharts
                data={sim.policy_table}
                activeCutoff={activeCutoff}
                recommendedCutoff={sim.recommended_cutoff}
                onSelectCutoff={(c) => setSelectedCutoff(c)}
              />

              {/* Policy Table */}
              <div className="rounded-2xl border border-[#E6E0D4] bg-white overflow-hidden shadow-sm">
                <div className="px-6 py-4 border-b border-[#E6E0D4] flex items-center justify-between bg-[#FAF8F4]">
                  <div>
                    <h3 className="text-sm font-semibold text-[#1F1D1A]">
                      Validation Policy Table
                    </h3>
                    <p className="text-xs text-[#6E675F]">
                      Click any row (or chart dot above) to jump to that cut-off
                    </p>
                  </div>
                </div>
                <div className="overflow-x-auto max-h-80">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-[#FAF8F4] text-[#6E675F] border-b border-[#E6E0D4] sticky top-0">
                      <tr>
                        <th className="px-5 py-3 font-medium">Cut-off</th>
                        <th className="px-5 py-3 font-medium">Approval Rate</th>
                        <th className="px-5 py-3 font-medium">Approved Default</th>
                        <th className="px-5 py-3 font-medium">Profit / 1,000</th>
                        <th className="px-5 py-3 font-medium">Missing-Inc Appr</th>
                        <th className="px-5 py-3 font-medium">Guardrails</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#EFECE4] font-mono tabular-nums">
                      {sim.policy_table.map((row) => {
                        const isActive = Math.abs(row.cutoff - activeCutoff) < 0.005;
                        return (
                          <tr
                            key={row.cutoff}
                            onClick={() => setSelectedCutoff(row.cutoff)}
                            className={`cursor-pointer transition-colors ${
                              isActive
                                ? "bg-emerald-50 text-[#1F1D1A] font-semibold"
                                : "hover:bg-[#FAF8F4] text-[#44403C]"
                            }`}
                          >
                            <td className="px-5 py-3">{row.cutoff.toFixed(2)}</td>
                            <td className="px-5 py-3">{(row.approval_rate * 100).toFixed(1)}%</td>
                            <td className="px-5 py-3">
                              {(row.bad_rate_approved * 100).toFixed(2)}%
                            </td>
                            <td className="px-5 py-3 text-emerald-700">
                              {formatInr(row.profit_per_1000)}
                            </td>
                            <td className="px-5 py-3">
                              {(row.missing_income_approval_rate * 100).toFixed(1)}%
                            </td>
                            <td className="px-5 py-3 font-sans">
                              {row.passes_guardrails ? (
                                <span className="text-emerald-700 font-medium">PASS</span>
                              ) : (
                                <span className="text-red-700 font-medium">FAIL</span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* TAB 2: APPLICANT LOOKUP */}
          {tab === "applicant" && (
            <div className="space-y-6">
              <div className="rounded-2xl border border-[#E6E0D4] bg-white p-5 flex flex-wrap items-center justify-between gap-4 shadow-sm">
                <div className="flex items-center gap-2">
                  <label className="text-xs font-medium text-[#44403C]">
                    Test Applicant #
                  </label>
                  <button
                    onClick={() => setApplicantIdx((i) => Math.max(0, i - 1))}
                    className="p-1.5 rounded-lg border border-[#DCD5C7] bg-[#FAF8F4] hover:bg-[#EFEAE0] cursor-pointer"
                    title="Previous applicant"
                  >
                    <ChevronLeft className="w-4 h-4 text-[#1F1D1A]" />
                  </button>
                  <input
                    type="number"
                    min={0}
                    max={(applicant?.total_test ?? 30000) - 1}
                    value={applicantIdx}
                    onChange={(e) => setApplicantIdx(Math.max(0, Number(e.target.value) || 0))}
                    className="w-24 rounded-xl bg-[#FAF8F4] border border-[#DCD5C7] px-3 py-1.5 text-sm font-mono text-[#1F1D1A] text-center"
                  />
                  <button
                    onClick={() =>
                      setApplicantIdx((i) =>
                        Math.min((applicant?.total_test ?? 30000) - 1, i + 1)
                      )
                    }
                    className="p-1.5 rounded-lg border border-[#DCD5C7] bg-[#FAF8F4] hover:bg-[#EFEAE0] cursor-pointer"
                    title="Next applicant"
                  >
                    <ChevronRight className="w-4 h-4 text-[#1F1D1A]" />
                  </button>
                  <span className="text-xs text-[#7A736A] font-mono ml-1">
                    of {(applicant?.total_test ?? 30000).toLocaleString()}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs text-[#6E675F] mr-1">Try an example:</span>
                  {[
                    ["approved", "Clean Approved"],
                    ["borderline", "Borderline"],
                    ["declined", "High-Risk Declined"],
                    ["false_negative", "Failure: False Neg"],
                    ["false_positive", "Failure: False Pos"],
                  ].map(([kind, label]) => (
                    <button
                      key={kind}
                      onClick={() => loadPresetApplicant(kind)}
                      className={`text-xs px-3 py-1.5 rounded-xl border transition-colors cursor-pointer ${
                        activePreset === kind
                          ? "bg-[#1F1D1A] text-white border-[#1F1D1A]"
                          : "bg-[#FAF8F4] hover:bg-[#EFEAE0] border-[#E0D9CA] text-[#1F1D1A]"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              {applicant && (
                <>
                  <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
                    <div className="rounded-2xl border border-[#E6E0D4] bg-white p-5 shadow-sm">
                      <div className="text-xs text-[#6E675F]">Predicted Default Risk (PD)</div>
                      <div className="text-2xl font-bold font-mono text-[#1F1D1A] mt-1 tabular-nums">
                        {(applicant.predicted_pd * 100).toFixed(2)}%
                      </div>
                      <div className="text-xs text-[#7A736A] mt-1 font-mono">
                        Policy cut-off: {(activeCutoff * 100).toFixed(0)}%
                      </div>
                    </div>

                    <div className="rounded-2xl border border-[#E6E0D4] bg-white p-5 shadow-sm">
                      <div className="text-xs text-[#6E675F]">Policy Decision</div>
                      <div className="mt-1.5 flex items-center gap-2">
                        {applicant.decision === "Approve" ? (
                          <span className="inline-flex items-center gap-1.5 text-base font-semibold text-emerald-700">
                            <CheckCircle2 className="w-5 h-5" /> Approve
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1.5 text-base font-semibold text-red-700">
                            <XCircle className="w-5 h-5" /> {applicant.decision}
                          </span>
                        )}
                      </div>
                      <div className="text-xs text-[#7A736A] mt-1">{applicant.limit_note}</div>
                    </div>

                    <div className="rounded-2xl border border-[#E6E0D4] bg-white p-5 shadow-sm">
                      <div className="text-xs text-[#6E675F]">Starting Limit Tier</div>
                      <div className="text-2xl font-bold font-mono text-sky-700 mt-1 tabular-nums">
                        {applicant.tier} · {formatInr(applicant.starting_limit)}
                      </div>
                      <div className="text-[11px] text-[#7A736A] mt-1">
                        Simulated starting credit limit
                      </div>
                    </div>

                    <div className="rounded-2xl border border-[#E6E0D4] bg-white p-5 shadow-sm">
                      <div className="text-xs text-[#6E675F]">Actual Outcome (Test Set)</div>
                      <div
                        className={`text-xl font-bold mt-1 ${
                          applicant.actual_default === 1 ? "text-red-700" : "text-emerald-700"
                        }`}
                      >
                        {applicant.actual_default === 1 ? "Defaulted (90+ DPD)" : "Repaid On Time"}
                      </div>
                      <div className="text-xs text-[#7A736A] mt-1">
                        {loadingApplicant ? "Loading…" : "Historical ground truth"}
                      </div>
                    </div>
                  </div>

                  {/* Top 3 Risk Drivers */}
                  <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm">
                    <div className="flex items-center gap-2 mb-4">
                      <Activity className="w-4 h-4 text-amber-600" />
                      <h3 className="text-sm font-semibold text-[#1F1D1A]">
                        Top 3 Factors Pushing Risk Up (Plain Reason)
                      </h3>
                    </div>
                    <div className="space-y-3.5">
                      {applicant.top_reasons.map((r, i) => {
                        const maxContrib = Math.max(
                          ...applicant.top_reasons.map((x) => Math.abs(x.contribution)),
                          0.1
                        );
                        const pct = Math.min(
                          100,
                          Math.max(8, (Math.max(0, r.contribution) / maxContrib) * 100)
                        );
                        return (
                          <div key={r.feature} className="space-y-1">
                            <div className="flex justify-between text-xs">
                              <span className="text-[#1F1D1A] font-medium">
                                {i + 1}. {r.label}{" "}
                                <span className="text-[#6E675F] font-mono ml-1">
                                  (value: {r.raw_value === null ? "Missing" : r.raw_value})
                                </span>
                              </span>
                              <span className="font-mono text-amber-700 tabular-nums">
                                +{r.contribution.toFixed(3)} log-odds
                              </span>
                            </div>
                            <div className="h-2.5 rounded-full bg-[#F2EEE6] overflow-hidden">
                              <div
                                className="h-full rounded-full bg-gradient-to-r from-amber-500 to-red-500"
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Raw Feature Grid */}
                  <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm">
                    <h3 className="text-sm font-semibold text-[#1F1D1A] mb-3">
                      Borrower Application Details
                    </h3>
                    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
                      {applicant.features.map((f) => (
                        <div
                          key={f.key}
                          className="rounded-xl bg-[#FAF8F4] border border-[#EFECE4] p-3.5"
                        >
                          <div className="text-[11px] text-[#6E675F] truncate">{f.label}</div>
                          <div className="text-sm font-mono font-semibold text-[#1F1D1A] mt-1 tabular-nums">
                            {f.value === null ? "Missing (NaN)" : f.value}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Step 8: Limit Bands */}
                  {sim && sim.illustrative_limit_bands?.length > 0 && (
                    <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm">
                      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                        <h3 className="text-sm font-semibold text-[#1F1D1A]">
                          Sample Starting Limit Bands
                        </h3>
                        <span className="text-xs text-[#6E675F]">
                          Above cut-off ({activeCutoff.toFixed(2)}) goes to Decline / Manual Review
                        </span>
                      </div>
                      <table className="w-full text-left text-xs">
                        <thead className="text-[#6E675F] border-b border-[#E6E0D4]">
                          <tr>
                            <th className="py-2 pr-4">Tier</th>
                            <th className="py-2 pr-4">Predicted PD Band</th>
                            <th className="py-2 pr-4">Starting Limit</th>
                            <th className="py-2">Note</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#EFECE4] font-mono tabular-nums">
                          {sim.illustrative_limit_bands.map((b) => (
                            <tr key={b.tier} className="text-[#1F1D1A]">
                              <td className="py-2.5 pr-4 font-sans font-semibold text-sky-700">
                                {b.tier}
                              </td>
                              <td className="py-2.5 pr-4">PD ≤ {(b.max_pd * 100).toFixed(0)}%</td>
                              <td className="py-2.5 pr-4 text-emerald-700 font-semibold">
                                {formatInr(b.starting_limit)}
                              </td>
                              <td className="py-2.5 font-sans text-[#6E675F]">{b.note}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          {/* TAB 3: SENSITIVITY, V1 VS V2 & FAIRNESS */}
          {tab === "sensitivity" && sim && (
            <div className="space-y-6">
              {/* v1 vs v2 Comparison */}
              <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm">
                <div className="flex items-center gap-2 mb-3">
                  <Sparkles className="w-4 h-4 text-emerald-700" />
                  <h3 className="text-sm font-semibold text-[#1F1D1A]">
                    Model Benchmark: v1 Logistic Regression vs. v2 Gradient Boosted Tree
                  </h3>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="text-[#6E675F] border-b border-[#E6E0D4]">
                      <tr>
                        <th className="py-2.5 pr-4">Model</th>
                        <th className="py-2.5 pr-4">Val AUC</th>
                        <th className="py-2.5 pr-4">Test AUC</th>
                        <th className="py-2.5 pr-4">Val Cut-off</th>
                        <th className="py-2.5 pr-4">Test Approval</th>
                        <th className="py-2.5 pr-4">Test Profit / 1,000</th>
                        <th className="py-2.5">Explainability</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#EFECE4] font-mono tabular-nums">
                      {sim.v1_vs_v2.map((m) => (
                        <tr key={m.model} className="text-[#1F1D1A]">
                          <td className="py-3 pr-4 font-sans font-semibold">{m.model}</td>
                          <td className="py-3 pr-4">{m.val_auc.toFixed(3)}</td>
                          <td className="py-3 pr-4 text-sky-700 font-semibold">
                            {m.test_auc.toFixed(3)}
                          </td>
                          <td className="py-3 pr-4">{m.val_cutoff.toFixed(2)}</td>
                          <td className="py-3 pr-4">{(m.test_approval_rate * 100).toFixed(1)}%</td>
                          <td className="py-3 pr-4 text-emerald-700 font-semibold">
                            {formatInr(m.test_profit_per_1000)}
                          </td>
                          <td className="py-3 font-sans text-[#6E675F]">{m.explainability}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* 3-Scenario Loss Sensitivity (Clickable to apply scenario!) */}
              <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <div className="flex items-center gap-2">
                    <Layers className="w-4 h-4 text-sky-700" />
                    <h3 className="text-sm font-semibold text-[#1F1D1A]">
                      Loss Assumption Sensitivity (Validation)
                    </h3>
                  </div>
                  <span className="text-xs text-[#6E675F]">
                    Click any card to apply that loss assumption
                  </span>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  {sim.sensitivity.map((s) => {
                    const isSelectedLoss = Math.abs(loss - s.loss_per_default) < 1;
                    return (
                      <button
                        key={s.loss_per_default}
                        onClick={() => {
                          setLoss(s.loss_per_default);
                          setStressMult(1.0);
                          setSelectedCutoff(s.best_cutoff);
                        }}
                        className={`text-left rounded-2xl p-4 space-y-1.5 border transition-all cursor-pointer ${
                          isSelectedLoss
                            ? "bg-emerald-50/50 border-emerald-600 ring-2 ring-emerald-600/20"
                            : "bg-[#FAF8F4] border-[#E6E0D4] hover:border-[#C8C0B0]"
                        }`}
                      >
                        <div className="text-xs text-[#6E675F]">Assumed Loss per Default</div>
                        <div className="text-lg font-bold font-mono text-red-700 tabular-nums">
                          {formatInr(s.loss_per_default)}
                        </div>
                        <div className="pt-2 border-t border-[#E6E0D4] text-xs font-mono text-[#44403C] space-y-1 tabular-nums">
                          <div>
                            Best Cut-off:{" "}
                            <span className="text-[#1F1D1A] font-semibold">
                              {s.best_cutoff.toFixed(2)}
                            </span>
                          </div>
                          <div>Approval: {(s.approval_rate * 100).toFixed(1)}%</div>
                          <div>Default Rate: {(s.bad_rate_approved * 100).toFixed(2)}%</div>
                          <div className="text-emerald-700 font-semibold">
                            Profit/1k: {formatInr(s.profit_per_1000)}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* With vs Without Age + Reject Inference */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm">
                  <h3 className="text-sm font-semibold text-[#1F1D1A] mb-3">
                    Fair Lending Check: With vs. Without{" "}
                    <code className="text-emerald-700">age</code>
                  </h3>
                  <table className="w-full text-left text-xs">
                    <thead className="text-[#6E675F] border-b border-[#E6E0D4]">
                      <tr>
                        <th className="py-2">Variant</th>
                        <th className="py-2">Validation AUC</th>
                        <th className="py-2">Test AUC</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#EFECE4] font-mono tabular-nums">
                      {sim.age_comparison.map((a) => (
                        <tr key={a.variant} className="text-[#1F1D1A]">
                          <td className="py-2.5 font-sans">{a.variant}</td>
                          <td className="py-2.5">{a.val_auc.toFixed(4)}</td>
                          <td className="py-2.5 text-sky-700 font-semibold">
                            {a.test_auc.toFixed(4)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="rounded-2xl border border-amber-200 bg-amber-50 p-6 flex gap-3">
                  <AlertTriangle className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
                  <div className="text-xs text-amber-950 space-y-1.5 leading-relaxed">
                    <div className="font-semibold text-amber-900 text-sm">
                      Reject Inference & Regulatory Limits
                    </div>
                    <p>
                      A real lender only observes repayment outcomes for borrowers it approved.
                      Training solely on approved history misses the counterfactual behavior of
                      declined applicants (<strong>reject inference bias</strong>).
                    </p>
                    <p>
                      Additionally, using attributes like <code>age</code> can be restricted by
                      fair-lending rules. Always verify legal compliance before production use.
                    </p>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 4: PROJECT OVERVIEW WRITE-UP */}
          {tab === "overview" && sim && (
            <div className="space-y-6">
              <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm space-y-2">
                <div className="text-xs font-semibold uppercase tracking-wider text-emerald-700">
                  Project Write-Up & Architecture
                </div>
                <h2 className="text-xl font-semibold text-[#1F1D1A]">
                  What This Credit Decision Simulator Does & Why It Matters
                </h2>
                <p className="text-sm text-[#5C564E] leading-relaxed">
                  Setting a credit approval policy is a classic fintech product trade-off:
                  approving more applicants grows revenue, while approving too many risky
                  borrowers creates heavy default losses. This simulator scores{" "}
                  <strong>{sim.data.total_rows.toLocaleString("en-IN")} real borrower records</strong>{" "}
                  and connects model risk predictions directly to unit economics, guardrails, and
                  human-readable decline reasons.
                </p>
              </div>

              {/* Setup Steps 1, 2, 3 */}
              <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm space-y-4">
                <h3 className="text-sm font-semibold text-[#1F1D1A]">
                  Setup Flow (Steps 1 to 3 Before Entering the Dashboard)
                </h3>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div className="rounded-xl bg-[#FAF8F4] border border-[#E6E0D4] p-4 space-y-1.5">
                    <div className="text-xs font-mono font-semibold text-emerald-700">
                      Step 1: Choose Loan Scenario
                    </div>
                    <p className="text-xs text-[#44403C] leading-relaxed">
                      Select the lending product (₹50,000 Personal Loan, ₹20,000 Credit Card Line,
                      or ₹1,00,000 Business Micro-Loan). This sets the starting profit-per-repaid
                      loan and loss-per-default assumptions.
                    </p>
                  </div>
                  <div className="rounded-xl bg-[#FAF8F4] border border-[#E6E0D4] p-4 space-y-1.5">
                    <div className="text-xs font-mono font-semibold text-emerald-700">
                      Step 2: Set Risk & Profit Rules
                    </div>
                    <p className="text-xs text-[#44403C] leading-relaxed">
                      Customize net profit per good customer ({formatInr(gain)}), net loss per
                      default ({formatInr(loss)}), the maximum allowed default rate guardrail (
                      {(maxDefaultGuardrail * 100).toFixed(1)}%), and whether <code>age</code> is
                      included in scoring.
                    </p>
                  </div>
                  <div className="rounded-xl bg-[#FAF8F4] border border-[#E6E0D4] p-4 space-y-1.5">
                    <div className="text-xs font-mono font-semibold text-emerald-700">
                      Step 3: Preview & Launch
                    </div>
                    <p className="text-xs text-[#44403C] leading-relaxed">
                      Reviews the recommended cut-off chosen on the 20% validation split (PD ≤{" "}
                      {(sim.recommended_cutoff * 100).toFixed(0)}%), expected approval rate, and
                      estimated profit per 1,000 applicants before opening the interactive workspace.
                    </p>
                  </div>
                </div>
              </div>

              {/* Inside the Dashboard: What each tab does & shows */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm space-y-2">
                  <div className="text-sm font-semibold text-[#1F1D1A]">
                    1. Policy & Cut-off Simulator (What It Does & Shows)
                  </div>
                  <p className="text-xs text-[#5C564E] leading-relaxed">
                    Lets Risk and Growth leads move the Probability of Default (PD) cut-off slider
                    from 0.02 to 0.40 and see live Validation vs. Test metrics: Approval Rate,
                    Approved Default Rate, Expected Profit per 1,000 applicants, and Guardrail
                    status (default ceiling + missing-income protection). Interactive charts plot
                    the profit curve and growth-vs-risk curve so you can spot where extra approvals
                    stop being profitable.
                  </p>
                </div>

                <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm space-y-2">
                  <div className="text-sm font-semibold text-[#1F1D1A]">
                    2. Applicant Lookup & Reasons (What It Shows)
                  </div>
                  <p className="text-xs text-[#5C564E] leading-relaxed">
                    Inspects any individual borrower from the 30,000 held-out test records (or
                    quick examples like Clean Approved, Borderline, False Negative, and False
                    Positive). It shows the predicted PD, Approve/Decline decision, assigned credit
                    limit tier, actual historical outcome, full borrower profile, and the{" "}
                    <strong>top 3 risk-driving features</strong> explaining why risk went up.
                  </p>
                </div>

                <div className="rounded-2xl border border-[#E6E0D4] bg-white p-6 shadow-sm space-y-2">
                  <div className="text-sm font-semibold text-[#1F1D1A]">
                    3. Sensitivity, Models & Fairness (Model Comparison)
                  </div>
                  <p className="text-xs text-[#5C564E] leading-relaxed">
                    Benchmarks the interpretable <strong>v1 Logistic Regression</strong> (Test AUC{" "}
                    {sim.models.v1_test_auc.toFixed(3)}) against the{" "}
                    <strong>v2 HistGradientBoosting Tree</strong> (Test AUC{" "}
                    {sim.models.v2_test_auc.toFixed(3)}), highlighting the trade-off between
                    higher predictive lift and direct explainability. Also stress-tests three
                    loss scenarios (₹25,000, ₹37,500, ₹50,000), checks model performance with vs.
                    without <code>age</code>, and documents reject-inference limits.
                  </p>
                </div>

                <div className="rounded-2xl border border-emerald-200 bg-emerald-50/70 p-6 shadow-sm space-y-2">
                  <div className="text-sm font-semibold text-emerald-950">
                    Value Created by This Project
                  </div>
                  <p className="text-xs text-emerald-900 leading-relaxed">
                    Instead of judging an imbalanced lending dataset (6.68% defaults) by raw
                    accuracy, this tool aligns Product, Credit Risk, and Growth around{" "}
                    <strong>expected profit per 1,000 applicants</strong> under explicit
                    assumptions, prevents data leakage via a strict 60/20/20 split, enforces
                    fairness and default guardrails, and ensures every credit decision can be
                    explained in plain language.
                  </p>
                </div>
              </div>
            </div>
          )}
        </main>
      )}
    </div>
  );
}
