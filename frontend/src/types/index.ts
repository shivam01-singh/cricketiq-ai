export interface WinResp {
  teamA: { name: string; winProbability: number }
  teamB: { name: string; winProbability: number }
  predictedWinner: string; confidence: number
  derived: { crr: number; rrr: number; recentRate: number; runsLeft: number; ballsLeft: number; wicketsLeft: number; recentRunsEstimated: boolean }
  model: { name: string; dataSource: string; synthetic: boolean; trainedAt: string }
  timestamp: string
}
export interface ScoreResp {
  predictedFinalScore: number; treeSpread: { p10: number; p90: number }
  model: { name: string; synthetic: boolean }; timestamp: string
}
export interface Health { status: string; modelsLoaded: { win: boolean; score: boolean }; dataset: { available: boolean; source: string | null; synthetic: boolean | null; matches: number | null } }
export interface Demo { id: string; title: string; battingTeam: string; bowlingTeam: string; venue: string; target: number; season: number; result: string; events: string[] }
export interface Meta { teams: string[]; venues: string[]; synthetic: boolean | null }
export interface Player { name: string; team: string; role: string; matches: number; runs: number; balls: number; avg: number; strike_rate: number; fours: number; sixes: number; bat_pos: number; wickets: number; bowl_balls: number; economy: number | null; recent: number[] }
export interface HistoryRow { match_id: number; season: number; venue: string; format: string; team1: string; team2: string; score1: string; score2: string; result: string; actual_winner: string; predicted_winner: string; chase_win_prob_at_checkpoint: number; checkpoint_overs: string; correct: boolean | null }
export interface Metrics {
  evaluated_at: string
  classification: { accuracy: number; precision: number; recall: number; f1: number; roc_auc: number; brier: number; brier_baseline_train_base_rate: number
    confusion_matrix: { tn: number; fp: number; fn: number; tp: number }
    calibration: { bin: string; mean_predicted: number; observed: number; count: number }[]
    accuracy_by_balls_left: { range: string; accuracy: number; count: number }[]
    feature_importance: { feature: string; importance: number }[]; n_test_states: number; train_matches: number; test_matches: number }
  regression: { mae: number; rmse: number; r2: number; n_test_states: number
    mae_by_overs_completed: { range: string; mae: number; count: number }[]
    actual_vs_predicted_at_10_overs: { actual: number; predicted: number }[]
    feature_importance: { feature: string; importance: number }[] }
  dataset: { matches: number; deliveries: number; teams: string[]; venues: string[]; seasons: number[]; avg_first_innings_score: number; chase_win_rate: number; source: string; synthetic: boolean }
}
export interface ModelInfo { trained: boolean; trained_at: string; synthetic: boolean; data_source: string; win_model: string; score_model: string; win_features: string[]; score_features: string[]; seed: number; split: string; limitations: string[] }
