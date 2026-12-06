import type { PolicyRow } from "../components/PolicyCharts";

export interface LimitBand {
  max_pd: number;
  tier: string;
  starting_limit: number;
  note: string;
}

export interface ModelParams {
  feature_names: string[];
  feature_labels: string[];
  medians: number[];
  means: number[];
  scales: number[];
  coefs: number[];
}

export interface SimBundle {
  scenario: { name?: string; currency?: string; average_loan_amount?: number };
  illustrative_limit_bands: LimitBand[];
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
    sensitivity_loss_scenarios: number[];
    cutoff_min: number;
    cutoff_max: number;
    cutoff_step: number;
    max_default_guardrail: number;
    min_missing_income_ratio: number;
  };
  models: {
    v1_val_auc: number;
    v1_test_auc: number;
    v1_no_age_val_auc: number;
    v1_no_age_test_auc: number;
    v2_val_auc: number;
    v2_test_auc: number;
  };
  val: {
    y: number[];
    inc_miss: number[];
    v1_pd_with_age: number[];
    v1_pd_no_age: number[];
    v2_pd: number[];
  };
  test: {
    y: number[];
    inc_miss: number[];
    v1_pd_with_age: number[];
    v1_pd_no_age: number[];
    v2_pd: number[];
    rows: (number | null)[][];
  };
  explain_with_age: ModelParams;
  explain_no_age: ModelParams;
}

export interface SimulateParams {
  include_age: boolean;
  gain: number;
  loss: number;
  stress_mult: number;
  max_default_guardrail: number;
  min_missing_income_ratio: number;
  enforce_guardrails: boolean;
  selected_cutoff: number | null;
}

export interface SimulationResult {
  scenario: { name?: string; currency?: string; average_loan_amount?: number };
  illustrative_limit_bands: LimitBand[];
  data: SimBundle["data"];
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

export interface ApplicantResult {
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

function roundTo(val: number, decimals: number): number {
  const factor = Math.pow(10, decimals);
  return Math.round(val * factor) / factor;
}

export function buildPolicyTable(
  pdScores: number[],
  yTrue: number[],
  cutoffs: number[],
  gain: number,
  loss: number,
  incMissMask: number[],
  maxDefaultGuardrail: number | null,
  minMissingIncomeRatio: number | null
): PolicyRow[] {
  const nTotal = yTrue.length;
  let missCount = 0;
  for (let i = 0; i < nTotal; i++) {
    if (incMissMask[i] === 1) missCount++;
  }

  return cutoffs.map((c) => {
    let nOk = 0;
    let bad = 0;
    let missOk = 0;

    for (let i = 0; i < nTotal; i++) {
      if (pdScores[i] <= c) {
        nOk++;
        if (yTrue[i] === 1) bad++;
        if (incMissMask[i] === 1) missOk++;
      }
    }

    const approvalRate = nTotal > 0 ? nOk / nTotal : 0;
    const badRateApproved = bad / Math.max(nOk, 1);
    const profitPer1000 = (1000 * ((nOk - bad) * gain - bad * loss)) / Math.max(nTotal, 1);
    const missApprovalRate = missCount > 0 ? missOk / missCount : approvalRate;

    const passesDefault =
      maxDefaultGuardrail === null ? true : nOk > 0 && badRateApproved <= maxDefaultGuardrail;
    const passesMissing =
      minMissingIncomeRatio === null || approvalRate === 0
        ? true
        : missApprovalRate >= approvalRate * minMissingIncomeRatio;

    return {
      cutoff: roundTo(c, 3),
      approved_count: nOk,
      default_count: bad,
      approval_rate: roundTo(approvalRate, 4),
      bad_rate_approved: roundTo(badRateApproved, 4),
      profit_per_1000: roundTo(profitPer1000, 2),
      missing_income_approval_rate: roundTo(missApprovalRate, 4),
      passes_guardrails: passesDefault && passesMissing,
    };
  });
}

export function selectBestCutoff(
  table: PolicyRow[],
  enforceGuardrails: boolean
): PolicyRow {
  let candidates = table;
  if (enforceGuardrails) {
    const valid = table.filter((r) => r.passes_guardrails);
    if (valid.length > 0) candidates = valid;
  }
  let best = candidates[0];
  for (let i = 1; i < candidates.length; i++) {
    if (candidates[i].profit_per_1000 > best.profit_per_1000) {
      best = candidates[i];
    }
  }
  return best;
}

export function computeSimulation(
  bundle: SimBundle,
  params: SimulateParams
): SimulationResult {
  const effectiveLoss = params.loss * params.stress_mult;
  const cutoffs: number[] = [];
  for (
    let c = bundle.defaults.cutoff_min;
    c <= bundle.defaults.cutoff_max + 1e-9;
    c += bundle.defaults.cutoff_step
  ) {
    cutoffs.push(roundTo(c, 3));
  }

  const valPd = params.include_age ? bundle.val.v1_pd_with_age : bundle.val.v1_pd_no_age;
  const testPd = params.include_age ? bundle.test.v1_pd_with_age : bundle.test.v1_pd_no_age;

  const valTable = buildPolicyTable(
    valPd,
    bundle.val.y,
    cutoffs,
    params.gain,
    effectiveLoss,
    bundle.val.inc_miss,
    params.max_default_guardrail,
    params.min_missing_income_ratio
  );

  const bestVal = selectBestCutoff(valTable, params.enforce_guardrails);
  const recommendedCutoff = bestVal.cutoff;
  const activeCutoff =
    params.selected_cutoff !== null ? params.selected_cutoff : recommendedCutoff;

  let valAtActive = valTable[0];
  let minDiff = Math.abs(valTable[0].cutoff - activeCutoff);
  for (const row of valTable) {
    const d = Math.abs(row.cutoff - activeCutoff);
    if (d < minDiff) {
      minDiff = d;
      valAtActive = row;
    }
  }

  const testAtActive = buildPolicyTable(
    testPd,
    bundle.test.y,
    [activeCutoff],
    params.gain,
    effectiveLoss,
    bundle.test.inc_miss,
    params.max_default_guardrail,
    params.min_missing_income_ratio
  )[0];

  // v2 Tree comparison
  const treeValTable = buildPolicyTable(
    bundle.val.v2_pd,
    bundle.val.y,
    cutoffs,
    params.gain,
    effectiveLoss,
    bundle.val.inc_miss,
    params.max_default_guardrail,
    params.min_missing_income_ratio
  );
  const treeBestVal = selectBestCutoff(treeValTable, params.enforce_guardrails);
  const treeTestBest = buildPolicyTable(
    bundle.test.v2_pd,
    bundle.test.y,
    [treeBestVal.cutoff],
    params.gain,
    effectiveLoss,
    bundle.test.inc_miss,
    null,
    null
  )[0];

  const lrTestBest = buildPolicyTable(
    testPd,
    bundle.test.y,
    [recommendedCutoff],
    params.gain,
    effectiveLoss,
    bundle.test.inc_miss,
    null,
    null
  )[0];

  // 3-Scenario Loss Sensitivity
  const sensitivity = bundle.defaults.sensitivity_loss_scenarios.map((lossScenario) => {
    const tab = buildPolicyTable(
      valPd,
      bundle.val.y,
      cutoffs,
      params.gain,
      lossScenario,
      bundle.val.inc_miss,
      null,
      null
    );
    const best = selectBestCutoff(tab, false);
    return {
      loss_per_default: lossScenario,
      best_cutoff: best.cutoff,
      approval_rate: best.approval_rate,
      bad_rate_approved: best.bad_rate_approved,
      profit_per_1000: best.profit_per_1000,
    };
  });

  const v1ValAuc = params.include_age ? bundle.models.v1_val_auc : bundle.models.v1_no_age_val_auc;
  const v1TestAuc = params.include_age
    ? bundle.models.v1_test_auc
    : bundle.models.v1_no_age_test_auc;

  return {
    scenario: bundle.scenario,
    illustrative_limit_bands: bundle.illustrative_limit_bands,
    data: bundle.data,
    defaults: {
      gain: params.gain,
      loss: params.loss,
      effective_loss: effectiveLoss,
      cutoff_min: bundle.defaults.cutoff_min,
      cutoff_max: bundle.defaults.cutoff_max,
      cutoff_step: bundle.defaults.cutoff_step,
      max_default_guardrail: params.max_default_guardrail,
      min_missing_income_ratio: params.min_missing_income_ratio,
    },
    models: {
      v1_val_auc: v1ValAuc,
      v1_test_auc: v1TestAuc,
      v2_val_auc: bundle.models.v2_val_auc,
      v2_test_auc: bundle.models.v2_test_auc,
    },
    recommended_cutoff: recommendedCutoff,
    active_cutoff: roundTo(activeCutoff, 3),
    val_at_active: valAtActive,
    test_at_active: testAtActive,
    policy_table: valTable,
    sensitivity,
    v1_vs_v2: [
      {
        model: "v1 Logistic Regression",
        val_auc: v1ValAuc,
        test_auc: v1TestAuc,
        val_cutoff: recommendedCutoff,
        test_approval_rate: lrTestBest.approval_rate,
        test_default_rate: lrTestBest.bad_rate_approved,
        test_profit_per_1000: lrTestBest.profit_per_1000,
        explainability: "Direct feature weights (Top 3 reasons)",
      },
      {
        model: "v2 HistGradientBoosting",
        val_auc: bundle.models.v2_val_auc,
        test_auc: bundle.models.v2_test_auc,
        val_cutoff: treeBestVal.cutoff,
        test_approval_rate: treeTestBest.approval_rate,
        test_default_rate: treeTestBest.bad_rate_approved,
        test_profit_per_1000: treeTestBest.profit_per_1000,
        explainability: "Requires SHAP / post-hoc explanations",
      },
    ],
    age_comparison: [
      {
        variant: "With 'age'",
        val_auc: bundle.models.v1_val_auc,
        test_auc: bundle.models.v1_test_auc,
      },
      {
        variant: "Without 'age'",
        val_auc: bundle.models.v1_no_age_val_auc,
        test_auc: bundle.models.v1_no_age_test_auc,
      },
    ],
  };
}

export function getApplicantFromBundle(
  bundle: SimBundle,
  index: number,
  includeAge: boolean,
  cutoff: number
): ApplicantResult {
  const nTest = bundle.test.rows.length;
  const safeIdx = Math.max(0, Math.min(nTest - 1, index));
  const rawWithAge = bundle.test.rows[safeIdx];
  const fullNames = bundle.explain_with_age.feature_names;

  const valueByName: Record<string, number | null> = {};
  for (let i = 0; i < fullNames.length; i++) {
    valueByName[fullNames[i]] = rawWithAge[i];
  }

  const modelParams = includeAge ? bundle.explain_with_age : bundle.explain_no_age;
  const predPd = includeAge
    ? bundle.test.v1_pd_with_age[safeIdx]
    : bundle.test.v1_pd_no_age[safeIdx];
  const actualDefault = bundle.test.y[safeIdx];

  // Limit band
  let decision = "Approve";
  let tier = "Standard";
  let startingLimit = 10000;
  let limitNote = "Approved near cut-off; minimum limit.";

  if (predPd > cutoff) {
    decision = "Decline / Manual Review";
    tier = "Declined";
    startingLimit = 0;
    limitNote = "Predicted PD exceeds policy cut-off.";
  } else {
    const sorted = [...bundle.illustrative_limit_bands].sort((a, b) => a.max_pd - b.max_pd);
    for (const band of sorted) {
      if (predPd <= band.max_pd) {
        tier = band.tier;
        startingLimit = band.starting_limit;
        limitNote = band.note || "Sample policy tier";
        break;
      }
    }
  }

  // Top 3 risk reasons
  const contribs = modelParams.feature_names.map((feat, idx) => {
    const rawVal = valueByName[feat];
    const imputed = rawVal === null ? modelParams.medians[idx] : rawVal;
    const scaled = (imputed - modelParams.means[idx]) / modelParams.scales[idx];
    return {
      feature: feat,
      label: modelParams.feature_labels[idx],
      contribution: roundTo(scaled * modelParams.coefs[idx], 4),
      raw_value: rawVal,
    };
  });

  contribs.sort((a, b) => b.contribution - a.contribution);

  const features = modelParams.feature_names.map((feat, idx) => ({
    key: feat,
    label: modelParams.feature_labels[idx],
    value: valueByName[feat],
  }));

  return {
    index: safeIdx,
    total_test: nTest,
    predicted_pd: roundTo(predPd, 5),
    actual_default: actualDefault,
    decision,
    tier,
    starting_limit: startingLimit,
    limit_note: limitNote,
    top_reasons: contribs.slice(0, 3),
    features,
  };
}

export function getPresetApplicantFromBundle(
  bundle: SimBundle,
  kind: string,
  includeAge: boolean,
  cutoff: number,
  afterIdx: number
): ApplicantResult {
  const pds = includeAge ? bundle.test.v1_pd_with_age : bundle.test.v1_pd_no_age;
  const yTest = bundle.test.y;
  const matches: number[] = [];

  for (let i = 0; i < pds.length; i++) {
    const pd = pds[i];
    const y = yTest[i];
    if (kind === "approved" && pd <= cutoff && y === 0) matches.push(i);
    else if (kind === "declined" && pd > cutoff && y === 1) matches.push(i);
    else if (kind === "borderline" && Math.abs(pd - cutoff) < 0.015) matches.push(i);
    else if (kind === "false_negative" && pd <= cutoff && y === 1) matches.push(i);
    else if (kind === "false_positive" && pd > cutoff && y === 0) matches.push(i);
  }

  let chosen = 0;
  if (matches.length > 0) {
    const next = matches.find((idx) => idx > afterIdx);
    chosen = next !== undefined ? next : matches[0];
  }

  return getApplicantFromBundle(bundle, chosen, includeAge, cutoff);
}
