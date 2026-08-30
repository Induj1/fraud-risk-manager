/**
 * Types mirroring the FastAPI contract exactly.
 *
 * These are transcribed from live responses, not guessed. Optional fields are
 * marked optional because they genuinely can be absent: `ground_truth_is_fraud`
 * only exists on replayed held-out rows, and `stage_timings_ms` only exists on
 * records written after timing instrumentation was added.
 */

export type Decision = "AUTO_BLOCK" | "ESCALATE_TO_REVIEW" | "AUTO_ALLOW";

export interface ModelScores {
  detector_score: number;
  detector_threshold: number;
  detector_flags_high_risk: boolean;
  verifier_anomaly_score: number;
  verifier_flags_anomalous: boolean;
  models_agree: boolean;
}

export interface Contribution {
  feature: string;
  plain_name: string;
  value: number | null;
  shap_value: number;
  direction: "raised" | "lowered";
  share_of_evidence: number;
}

export interface Explanation {
  top_contributions: Contribution[];
  summary: string;
  base_log_odds: number;
  output_log_odds: number;
  generated_by: string;
}

export interface StageTimings {
  basis: "exact" | "batch_mean";
  batch_size: number;
  features_ms: number;
  detector_ms: number;
  verifier_ms: number;
  explain_ms: number;
  total_ms: number;
}

export interface AuditRecord {
  sequence: number;
  transaction_id: number;
  received_at?: string;
  decided_at: string;
  stage_timings_ms?: StageTimings | null;
  transaction_dt: number;
  amount_inr: number;
  action: Decision;
  reason: string;
  models: ModelScores;
  explanation: Explanation | null;
  pipeline_version: string;
  model_trained_at: string;
  ground_truth_is_fraud?: number;
  prev_hash: string;
  record_hash: string;
}

export interface AuditLogResponse {
  total_matching: number;
  returned: number;
  latest_sequence: number;
  records: AuditRecord[];
}

export interface HeldOutEvaluation {
  roc_auc: number;
  pr_auc: number;
  precision: number;
  recall: number;
  threshold: number;
  savings_vs_baseline_inr: number;
  savings_vs_baseline_pct: number;
  f1_choice_would_cost_extra_inr: number;
}

export interface Metrics {
  transactions_scored: number;
  actions: Record<Decision, number>;
  action_rates: Record<Decision, number>;
  escalation_rate: number;
  auto_block_rate: number;
  labelled_transactions: number;
  fraud_caught: number;
  fraud_missed: number;
  fraud_value_caught_inr: number;
  fraud_value_missed_inr: number;
  our_cost_inr: number;
  naive_baseline_cost_inr: number;
  money_saved_vs_baseline_inr: number;
  assumptions: {
    escalations_resolved_correctly_by_human: boolean;
    manual_review_cost_inr: number;
    false_positive_cost_inr: number;
    note: string;
  };
  held_out_evaluation: HeldOutEvaluation | null;
}

export interface Health {
  status: "ok" | "degraded";
  pipeline_version: string;
  models_loaded: { detector: boolean; verifier: boolean; feature_engineer: boolean };
  decision_threshold: number | null;
  model_trained_at: string | null;
  data_source: string;
  dataset?: string;
  /** Multiplier applied to TransactionAmt to get INR (1.0 for synthetic). */
  amount_to_inr?: number;
  audit_log_records: number;
  cost_model: { false_negative: string; false_positive_inr: number };
}

export interface ChainVerification {
  valid: boolean;
  records: number;
  first_broken_index: number | null;
  first_broken_transaction_id?: number;
}

/** The scoring payload. Only TransactionAmt is required by the API. */
export interface TransactionInput {
  TransactionAmt: number;
  ProductCD?: string;
  card6?: string;
  P_emaildomain?: string;
  R_emaildomain?: string;
  DeviceType?: string;
  DeviceInfo?: string;
  addr1?: number;
  C1?: number;
  C13?: number;
  D1?: number;
  [key: string]: string | number | undefined;
}

export interface SampleTransactionResponse {
  kind: string;
  /** The subset the form renders as editable inputs. */
  transaction: Record<string, string | number>;
  /** Every field of the held-out row, so a scored sample matches the real one. */
  full_transaction: Record<string, string | number>;
  note: string;
}
