from __future__ import annotations

import os
from datetime import datetime
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

try:
    from hmmlearn.hmm import GaussianHMM

    HMM_AVAILABLE = True
except Exception:
    GaussianHMM = None
    HMM_AVAILABLE = False


@dataclass
class EnsembleArtifacts:
    model_feature_cols: List[str]
    hmm_feature_cols: List[str]
    seq_id_col: str
    min_seq_len: int
    max_seq_len: int
    stride: int
    threshold: float
    weights: Dict[str, float]
    tree_model: RandomForestClassifier
    nn_model: MLPClassifier
    nn_scaler: StandardScaler
    hmm_scaler: Optional[StandardScaler]
    hmm_legit: Optional[Any]
    hmm_laund: Optional[Any]
    hmm_score_mu: float
    hmm_score_std: float
    medians: pd.Series
    train_report: Dict[str, float]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    report = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    if len(np.unique(y_true)) == 2:
        report["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        report["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        report["roc_auc"] = float("nan")
        report["pr_auc"] = float("nan")

    return report


def select_threshold(
    val_probs: np.ndarray,
    y_val_true: np.ndarray,
    min_precision: float = 0.60,
) -> Tuple[float, pd.DataFrame]:
    thresholds = np.linspace(0.05, 0.95, 37)
    records = []

    for thr in thresholds:
        pred = (val_probs >= thr).astype(int)
        records.append(
            {
                "Threshold": float(thr),
                "Precision": precision_score(y_val_true, pred, zero_division=0),
                "Recall": recall_score(y_val_true, pred, zero_division=0),
                "F1": f1_score(y_val_true, pred, zero_division=0),
                "Accuracy": accuracy_score(y_val_true, pred),
            }
        )

    scan_df = pd.DataFrame(records)
    eligible = scan_df[scan_df["Precision"] >= min_precision].copy()

    if eligible.empty:
        selected = scan_df.sort_values(["F1", "Accuracy", "Recall"], ascending=[False, False, False]).iloc[0]
    else:
        selected = eligible.sort_values(["F1", "Recall", "Accuracy"], ascending=[False, False, False]).iloc[0]

    return float(selected["Threshold"]), scan_df


def choose_sequence_id_column(df: pd.DataFrame) -> Optional[str]:
    seq_id_candidates = ["Sender_account", "account_id", "customer_id", "transaction_id"]
    for col in seq_id_candidates:
        if col in df.columns:
            return col
    return None


def ensure_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" in df.columns:
        df["timestamp_parsed"] = pd.to_datetime(df["timestamp"], errors="coerce")
    elif "Date" in df.columns and "Time" in df.columns:
        df["timestamp_parsed"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df["Time"].astype(str),
            errors="coerce",
        )
    elif "Date" in df.columns:
        df["timestamp_parsed"] = pd.to_datetime(df["Date"], errors="coerce")
    else:
        df["timestamp_parsed"] = pd.to_datetime(np.arange(len(df)), unit="s")

    df["timestamp_parsed"] = df["timestamp_parsed"].fillna(pd.Timestamp("1970-01-01"))
    return df


def safe_train_test_split(
    data: np.ndarray,
    labels: Optional[np.ndarray],
    test_size: float,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if labels is None or len(np.unique(labels)) < 2:
        return train_test_split(data, test_size=test_size, random_state=random_state)

    try:
        return train_test_split(
            data,
            test_size=test_size,
            random_state=random_state,
            stratify=labels,
        )
    except ValueError:
        return train_test_split(data, test_size=test_size, random_state=random_state)


def build_training_frame(
    df: pd.DataFrame,
    seq_id_col: str,
    target_col: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, List[str], pd.Series]:
    df_model = df.copy()
    for col in df_model.select_dtypes(include=["bool"]).columns:
        df_model[col] = df_model[col].astype(int)

    df_model = ensure_timestamp(df_model)
    df_model = df_model.sort_values([seq_id_col, "timestamp_parsed"]).reset_index(drop=True)

    exclude_cols_common = [
        target_col,
        "Laundering_type",
        "timestamp",
        "timestamp_parsed",
        "id",
        "transaction_id",
        "account_id",
        "customer_id",
        seq_id_col,
    ]

    model_feature_cols = [c for c in df_model.columns if c not in exclude_cols_common]

    X_all = df_model[model_feature_cols].apply(pd.to_numeric, errors="coerce")
    medians = X_all.median(numeric_only=True).fillna(0.0)
    X_all = X_all.fillna(medians).fillna(0.0).astype(float)
    y_all = df_model[target_col].astype(int).to_numpy()

    return df_model, X_all, y_all, model_feature_cols, medians


def build_sequence_records(
    dataframe: pd.DataFrame,
    seq_id_col: str,
    feature_cols: List[str],
    target_col: Optional[str] = None,
    min_seq_len: int = 5,
    max_seq_len: int = 20,
    stride: int = 5,
    positive_ratio_threshold: float = 0.30,
    include_short: bool = False,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    grouped = dataframe.groupby(seq_id_col, sort=False)

    for seq_id, group in grouped:
        group = group.sort_values("timestamp_parsed")
        row_idx = group.index.to_numpy()
        x_vals = group[feature_cols].to_numpy(dtype=float)

        y_vals = None
        if target_col is not None and target_col in group.columns:
            y_vals = group[target_col].to_numpy(dtype=int)

        if len(group) < min_seq_len:
            if include_short and len(group) > 0:
                label = None
                if y_vals is not None:
                    label = int(float(y_vals.mean()) >= positive_ratio_threshold)
                records.append(
                    {
                        "seq_id": seq_id,
                        "X": x_vals,
                        "row_idx": row_idx,
                        "label": label,
                        "length": int(len(group)),
                    }
                )
            continue

        local_stride = max(1, min(stride, min_seq_len))
        for start in range(0, len(group) - min_seq_len + 1, local_stride):
            end = min(start + max_seq_len, len(group))
            if end - start < min_seq_len:
                continue

            seq_x = x_vals[start:end]
            seq_row_idx = row_idx[start:end]
            label = None
            if y_vals is not None:
                seq_y = y_vals[start:end]
                label = int(float(seq_y.mean()) >= positive_ratio_threshold)

            records.append(
                {
                    "seq_id": seq_id,
                    "X": seq_x,
                    "row_idx": seq_row_idx,
                    "label": label,
                    "length": int(end - start),
                }
            )

    return records


def aggregate_probs_to_sequences(records: List[Dict[str, Any]], probs: np.ndarray) -> np.ndarray:
    return np.array([float(np.mean(probs[r["row_idx"]])) for r in records], dtype=float)


def fit_two_class_hmms(
    seq_train_scaled: List[np.ndarray],
    y_train_seq: np.ndarray,
    n_components: int = 3,
    covariance_type: str = "full",
    n_iter: int = 180,
    min_covar: float = 1e-3,
) -> Tuple[Any, Any]:
    seq_legit = [seq for seq, yv in zip(seq_train_scaled, y_train_seq) if yv == 0]
    seq_laund = [seq for seq, yv in zip(seq_train_scaled, y_train_seq) if yv == 1]

    if len(seq_legit) == 0 or len(seq_laund) == 0:
        raise ValueError("Need both classes for HMM fitting")

    x_legit = np.vstack(seq_legit)
    len_legit = [len(seq) for seq in seq_legit]
    x_laund = np.vstack(seq_laund)
    len_laund = [len(seq) for seq in seq_laund]

    model_legit = GaussianHMM(
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=42,
        min_covar=min_covar,
    )
    model_laund = GaussianHMM(
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=42,
        min_covar=min_covar,
    )

    model_legit.fit(x_legit, len_legit)
    model_laund.fit(x_laund, len_laund)

    return model_legit, model_laund


def score_sequences_hmm(
    model_legit: Any,
    model_laund: Any,
    sequence_list: List[np.ndarray],
    normalize_by_length: bool = True,
) -> np.ndarray:
    scores = []
    for seq in sequence_list:
        score_legit = model_legit.score(seq)
        score_laund = model_laund.score(seq)
        llr = score_laund - score_legit
        if normalize_by_length:
            llr = llr / max(len(seq), 1)
        scores.append(llr)
    return np.array(scores)


@st.cache_resource(show_spinner=False)
def train_ensemble_artifacts(features_path: str) -> EnsembleArtifacts:
    target_col = "Is_laundering"

    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Features file not found: {features_path}")

    df = pd.read_csv(features_path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' is missing from {features_path}")

    seq_id_col = choose_sequence_id_column(df)
    if seq_id_col is None:
        df["_sequence_id"] = np.arange(len(df)) // 8
        seq_id_col = "_sequence_id"

    df_model, X_all, y_all, model_feature_cols, medians = build_training_frame(df, seq_id_col, target_col)

    if len(np.unique(y_all)) < 2:
        raise ValueError("Target contains only one class. Cannot train AML detector.")

    group_labels = df_model.groupby(seq_id_col)[target_col].max().reset_index()
    group_ids = group_labels[seq_id_col].to_numpy()
    group_y = group_labels[target_col].to_numpy()
    group_to_label = dict(zip(group_labels[seq_id_col], group_labels[target_col]))

    train_groups, test_groups = safe_train_test_split(
        group_ids,
        group_y,
        test_size=0.2,
        random_state=42,
    )

    train_group_y = np.array([group_to_label[g] for g in train_groups])
    subtrain_groups, val_groups = safe_train_test_split(
        train_groups,
        train_group_y,
        test_size=0.25,
        random_state=42,
    )

    subtrain_group_set = set(subtrain_groups)
    val_group_set = set(val_groups)
    test_group_set = set(test_groups)

    subtrain_mask = df_model[seq_id_col].isin(subtrain_group_set).to_numpy()

    X_subtrain = X_all[subtrain_mask]
    y_subtrain = y_all[subtrain_mask]

    tree_model = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    tree_model.fit(X_subtrain, y_subtrain)
    tree_prob_all = tree_model.predict_proba(X_all)[:, 1]

    nn_scaler = StandardScaler()
    X_subtrain_scaled = nn_scaler.fit_transform(X_subtrain)
    X_all_scaled = nn_scaler.transform(X_all)

    nn_model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        batch_size=256,
        alpha=1e-4,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=6,
        max_iter=90,
        random_state=42,
    )
    nn_model.fit(X_subtrain_scaled, y_subtrain)
    nn_prob_all = nn_model.predict_proba(X_all_scaled)[:, 1]

    max_hmm_features = min(18, X_all.shape[1])
    hmm_feature_variance = X_all.var().sort_values(ascending=False)
    hmm_feature_cols = hmm_feature_variance.head(max_hmm_features).index.tolist()

    if len(hmm_feature_cols) == 0:
        raise ValueError("No usable numeric features were found for model training.")

    selected_min_seq_len = 5
    all_seq_records: List[Dict[str, Any]] = []
    for min_len in (5, 3, 1):
        candidate_records = build_sequence_records(
            df_model,
            seq_id_col=seq_id_col,
            feature_cols=hmm_feature_cols,
            target_col=target_col,
            min_seq_len=min_len,
            max_seq_len=20,
            stride=5,
            positive_ratio_threshold=0.30,
            include_short=False,
        )
        if len(candidate_records) >= 30 or min_len == 1:
            all_seq_records = candidate_records
            selected_min_seq_len = min_len
            break

    subtrain_records = [r for r in all_seq_records if r["seq_id"] in subtrain_group_set]
    val_records = [r for r in all_seq_records if r["seq_id"] in val_group_set]
    test_records = [r for r in all_seq_records if r["seq_id"] in test_group_set]

    if len(val_records) == 0 or len(test_records) == 0:
        all_seq_records = build_sequence_records(
            df_model,
            seq_id_col=seq_id_col,
            feature_cols=hmm_feature_cols,
            target_col=target_col,
            min_seq_len=selected_min_seq_len,
            max_seq_len=20,
            stride=5,
            positive_ratio_threshold=0.30,
            include_short=True,
        )
        subtrain_records = [r for r in all_seq_records if r["seq_id"] in subtrain_group_set]
        val_records = [r for r in all_seq_records if r["seq_id"] in val_group_set]
        test_records = [r for r in all_seq_records if r["seq_id"] in test_group_set]

    if len(val_records) == 0 or len(test_records) == 0:
        raise ValueError("Could not build enough sequence records for validation and testing.")

    y_val_seq = np.array([int(r["label"]) for r in val_records], dtype=int)
    y_test_seq = np.array([int(r["label"]) for r in test_records], dtype=int)

    tree_val_component = aggregate_probs_to_sequences(val_records, tree_prob_all)
    tree_test_component = aggregate_probs_to_sequences(test_records, tree_prob_all)
    nn_val_component = aggregate_probs_to_sequences(val_records, nn_prob_all)
    nn_test_component = aggregate_probs_to_sequences(test_records, nn_prob_all)

    hmm_scaler: Optional[StandardScaler] = None
    hmm_legit: Optional[Any] = None
    hmm_laund: Optional[Any] = None
    hmm_score_mu = 0.0
    hmm_score_std = 1.0

    hmm_val_component = np.full(len(val_records), 0.5, dtype=float)
    hmm_test_component = np.full(len(test_records), 0.5, dtype=float)

    seq_subtrain = [r["X"] for r in subtrain_records]
    y_subtrain_seq = np.array([int(r["label"]) for r in subtrain_records], dtype=int)
    seq_val = [r["X"] for r in val_records]
    seq_test = [r["X"] for r in test_records]

    if HMM_AVAILABLE and len(seq_subtrain) > 0 and len(np.unique(y_subtrain_seq)) == 2:
        hmm_scaler = StandardScaler()
        hmm_scaler.fit(np.vstack(seq_subtrain))

        seq_subtrain_scaled = [hmm_scaler.transform(s) for s in seq_subtrain]
        seq_val_scaled = [hmm_scaler.transform(s) for s in seq_val]
        seq_test_scaled = [hmm_scaler.transform(s) for s in seq_test]

        hmm_candidates = [
            {"n_components": 3, "covariance_type": "full", "n_iter": 180, "min_covar": 1e-3},
            {"n_components": 3, "covariance_type": "diag", "n_iter": 180, "min_covar": 1e-3},
            {"n_components": 2, "covariance_type": "diag", "n_iter": 160, "min_covar": 1e-3},
        ]

        for cfg in hmm_candidates:
            try:
                cand_legit, cand_laund = fit_two_class_hmms(
                    seq_subtrain_scaled,
                    y_subtrain_seq,
                    n_components=cfg["n_components"],
                    covariance_type=cfg["covariance_type"],
                    n_iter=cfg["n_iter"],
                    min_covar=cfg["min_covar"],
                )

                val_scores = score_sequences_hmm(cand_legit, cand_laund, seq_val_scaled, normalize_by_length=True)
                test_scores = score_sequences_hmm(cand_legit, cand_laund, seq_test_scaled, normalize_by_length=True)

                hmm_legit = cand_legit
                hmm_laund = cand_laund
                hmm_score_mu = float(np.mean(val_scores))
                hmm_score_std = float(np.std(val_scores) + 1e-6)

                hmm_val_component = expit((val_scores - hmm_score_mu) / hmm_score_std)
                hmm_test_component = expit((test_scores - hmm_score_mu) / hmm_score_std)
                break
            except Exception:
                continue

    best_ensemble: Optional[Dict[str, float]] = None
    weight_values = np.arange(0.1, 0.9, 0.1)

    for w_tree in weight_values:
        for w_nn in weight_values:
            w_hmm = 1.0 - w_tree - w_nn
            if w_hmm < 0.1 or w_hmm > 0.8:
                continue

            val_ensemble_score = (
                w_tree * tree_val_component
                + w_nn * nn_val_component
                + w_hmm * hmm_val_component
            )

            threshold, _ = select_threshold(val_ensemble_score, y_val_seq, min_precision=0.60)
            val_pred = (val_ensemble_score >= threshold).astype(int)

            candidate = {
                "w_tree": float(w_tree),
                "w_nn": float(w_nn),
                "w_hmm": float(w_hmm),
                "threshold": float(threshold),
                "val_f1": float(f1_score(y_val_seq, val_pred, zero_division=0)),
                "val_precision": float(precision_score(y_val_seq, val_pred, zero_division=0)),
                "val_recall": float(recall_score(y_val_seq, val_pred, zero_division=0)),
            }

            if best_ensemble is None:
                best_ensemble = candidate
            else:
                is_better = (
                    (candidate["val_f1"] > best_ensemble["val_f1"])
                    or (
                        candidate["val_f1"] == best_ensemble["val_f1"]
                        and candidate["val_precision"] > best_ensemble["val_precision"]
                    )
                    or (
                        candidate["val_f1"] == best_ensemble["val_f1"]
                        and candidate["val_precision"] == best_ensemble["val_precision"]
                        and candidate["val_recall"] > best_ensemble["val_recall"]
                    )
                )
                if is_better:
                    best_ensemble = candidate

    if best_ensemble is None:
        best_ensemble = {
            "w_tree": 0.45,
            "w_nn": 0.45,
            "w_hmm": 0.10,
            "threshold": 0.50,
            "val_f1": 0.0,
            "val_precision": 0.0,
            "val_recall": 0.0,
        }

    test_ensemble_score = (
        best_ensemble["w_tree"] * tree_test_component
        + best_ensemble["w_nn"] * nn_test_component
        + best_ensemble["w_hmm"] * hmm_test_component
    )
    test_pred = (test_ensemble_score >= best_ensemble["threshold"]).astype(int)

    test_report = evaluate_predictions(y_test_seq, test_pred, test_ensemble_score)
    test_report["threshold"] = float(best_ensemble["threshold"])
    test_report["w_tree"] = float(best_ensemble["w_tree"])
    test_report["w_nn"] = float(best_ensemble["w_nn"])
    test_report["w_hmm"] = float(best_ensemble["w_hmm"])

    return EnsembleArtifacts(
        model_feature_cols=model_feature_cols,
        hmm_feature_cols=hmm_feature_cols,
        seq_id_col=seq_id_col,
        min_seq_len=selected_min_seq_len,
        max_seq_len=20,
        stride=5,
        threshold=float(best_ensemble["threshold"]),
        weights={
            "tree": float(best_ensemble["w_tree"]),
            "nn": float(best_ensemble["w_nn"]),
            "hmm": float(best_ensemble["w_hmm"]),
        },
        tree_model=tree_model,
        nn_model=nn_model,
        nn_scaler=nn_scaler,
        hmm_scaler=hmm_scaler,
        hmm_legit=hmm_legit,
        hmm_laund=hmm_laund,
        hmm_score_mu=float(hmm_score_mu),
        hmm_score_std=float(hmm_score_std),
        medians=medians,
        train_report=test_report,
    )


def score_input_dataframe(
    df_input: pd.DataFrame,
    artifacts: EnsembleArtifacts,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if df_input.empty:
        raise ValueError("Uploaded file is empty.")

    df_scoring = df_input.copy()

    if artifacts.seq_id_col not in df_scoring.columns:
        df_scoring[artifacts.seq_id_col] = np.arange(len(df_scoring)) // 8

    for col in df_scoring.select_dtypes(include=["bool"]).columns:
        df_scoring[col] = df_scoring[col].astype(int)

    df_scoring = ensure_timestamp(df_scoring)

    for col in artifacts.model_feature_cols:
        if col not in df_scoring.columns:
            df_scoring[col] = np.nan

    X_input = df_scoring[artifacts.model_feature_cols].apply(pd.to_numeric, errors="coerce")
    X_input = X_input.fillna(artifacts.medians).fillna(0.0).astype(float)

    df_scoring[artifacts.model_feature_cols] = X_input
    df_scoring = df_scoring.sort_values([artifacts.seq_id_col, "timestamp_parsed"]).reset_index(drop=True)

    X_sorted = df_scoring[artifacts.model_feature_cols]
    tree_prob = artifacts.tree_model.predict_proba(X_sorted)[:, 1]
    nn_prob = artifacts.nn_model.predict_proba(artifacts.nn_scaler.transform(X_sorted))[:, 1]

    records = build_sequence_records(
        df_scoring,
        seq_id_col=artifacts.seq_id_col,
        feature_cols=artifacts.hmm_feature_cols,
        target_col=None,
        min_seq_len=artifacts.min_seq_len,
        max_seq_len=artifacts.max_seq_len,
        stride=artifacts.stride,
        include_short=True,
    )

    if len(records) == 0:
        raise ValueError("Could not create sequence windows from the uploaded data.")

    window_rows = []
    for record in records:
        idx = record["row_idx"]

        tree_component = float(np.mean(tree_prob[idx]))
        nn_component = float(np.mean(nn_prob[idx]))
        hmm_component = 0.5

        if (
            artifacts.hmm_scaler is not None
            and artifacts.hmm_legit is not None
            and artifacts.hmm_laund is not None
        ):
            seq_scaled = artifacts.hmm_scaler.transform(record["X"])
            llr = artifacts.hmm_laund.score(seq_scaled) - artifacts.hmm_legit.score(seq_scaled)
            llr = llr / max(len(seq_scaled), 1)
            hmm_component = float(expit((llr - artifacts.hmm_score_mu) / artifacts.hmm_score_std))

        score = (
            artifacts.weights["tree"] * tree_component
            + artifacts.weights["nn"] * nn_component
            + artifacts.weights["hmm"] * hmm_component
        )

        window_rows.append(
            {
                "seq_id": record["seq_id"],
                "window_score": score,
                "tree_component": tree_component,
                "nn_component": nn_component,
                "hmm_component": hmm_component,
                "window_length": record["length"],
            }
        )

    window_df = pd.DataFrame(window_rows)

    summary_df = (
        window_df.groupby("seq_id", as_index=False)
        .agg(
            risk_score=("window_score", "max"),
            tree_component=("tree_component", "mean"),
            nn_component=("nn_component", "mean"),
            hmm_component=("hmm_component", "mean"),
            windows_scored=("window_score", "count"),
        )
        .reset_index(drop=True)
    )

    txn_counts = df_scoring.groupby(artifacts.seq_id_col).size().rename("transactions_count").reset_index()
    txn_counts = txn_counts.rename(columns={artifacts.seq_id_col: "seq_id"})

    seq_time = (
        df_scoring.groupby(artifacts.seq_id_col)["timestamp_parsed"]
        .max()
        .rename("latest_transaction_time")
        .reset_index()
        .rename(columns={artifacts.seq_id_col: "seq_id"})
    )
    seq_time["latest_transaction_date"] = pd.to_datetime(
        seq_time["latest_transaction_time"], errors="coerce"
    ).dt.date

    summary_df = summary_df.merge(txn_counts, on="seq_id", how="left")
    summary_df = summary_df.merge(seq_time, on="seq_id", how="left")
    summary_df["is_flagged"] = (summary_df["risk_score"] >= artifacts.threshold).astype(int)
    summary_df["risk_level"] = pd.cut(
        summary_df["risk_score"],
        bins=[-0.01, 0.40, 0.70, 1.01],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    summary_df = summary_df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    return summary_df, window_df


def build_template_dataframe(artifacts: EnsembleArtifacts, rows: int = 8) -> pd.DataFrame:
    rows_data = []
    for i in range(rows):
        base = {col: float(artifacts.medians.get(col, 0.0)) for col in artifacts.model_feature_cols}
        base[artifacts.seq_id_col] = "ACC_001" if i < rows // 2 else "ACC_002"
        base["timestamp"] = f"2026-01-01 09:{10 + i:02d}:00"
        rows_data.append(base)

    ordered_cols = [artifacts.seq_id_col, "timestamp"] + artifacts.model_feature_cols
    return pd.DataFrame(rows_data)[ordered_cols]


def get_threshold_from_mode(base_threshold: float, mode: str) -> float:
    adjustments = {
        "Conservative": 0.08,
        "Balanced": 0.0,
        "Aggressive": -0.08,
    }
    adjusted = base_threshold + adjustments.get(mode, 0.0)
    return float(np.clip(adjusted, 0.05, 0.95))


def evaluate_input_quality(df_input: pd.DataFrame, artifacts: EnsembleArtifacts) -> Dict[str, Any]:
    warnings: List[str] = []
    notes: List[str] = []
    score = 100

    if artifacts.seq_id_col not in df_input.columns:
        warnings.append("Sequence ID column is missing. The app will create synthetic sequence IDs.")
        score -= 10
    else:
        seq_counts = df_input.groupby(artifacts.seq_id_col).size()
        short_ratio = float((seq_counts < artifacts.min_seq_len).mean()) if len(seq_counts) > 0 else 1.0
        if short_ratio > 0.5:
            warnings.append(
                f"Many sequences are short for sequence modeling ({short_ratio * 100:.1f}% shorter than {artifacts.min_seq_len} rows)."
            )
            score -= 15

    has_time = any(c in df_input.columns for c in ["timestamp", "Date", "Time"])
    if not has_time:
        warnings.append("No timestamp-like columns found. Sequence ordering may be less informative.")
        score -= 12

    missing_feature_cols = [c for c in artifacts.model_feature_cols if c not in df_input.columns]
    if len(missing_feature_cols) > 0:
        ratio = len(missing_feature_cols) / max(len(artifacts.model_feature_cols), 1)
        notes.append(
            f"{len(missing_feature_cols)} model features are missing ({ratio * 100:.1f}%). They will be auto-filled with training medians."
        )
        score -= int(min(20, ratio * 25))

    dup_count = int(df_input.duplicated().sum())
    if dup_count > 0:
        notes.append(f"{dup_count} duplicate rows found.")
        score -= 5

    numeric_part = df_input.select_dtypes(include=[np.number])
    if not numeric_part.empty:
        missing_rate = float(numeric_part.isna().mean().mean())
        if missing_rate > 0.10:
            warnings.append(f"Numeric columns have {missing_rate * 100:.1f}% missing values on average.")
            score -= 15

    score = int(np.clip(score, 0, 100))
    return {
        "score": score,
        "warnings": warnings,
        "notes": notes,
    }


def build_manual_input_dataframe(
    artifacts: EnsembleArtifacts,
    seq_id: str,
    timestamp_text: str,
    seq_len: int,
    amount: float,
    total_outgoing: float,
    total_incoming: float,
    num_outgoing: int,
    num_incoming: int,
    number_transactions: int,
) -> pd.DataFrame:
    base_time = pd.to_datetime(timestamp_text, errors="coerce")
    if pd.isna(base_time):
        base_time = pd.Timestamp("2026-01-01 12:00:00")

    rows = []
    for i in range(max(1, seq_len)):
        row = {col: float(artifacts.medians.get(col, 0.0)) for col in artifacts.model_feature_cols}

        row_amount = max(0.0, amount * (1 + 0.03 * i))
        if "Amount" in row:
            row["Amount"] = row_amount
        if "amount" in row:
            row["amount"] = row_amount
        if "log_amount" in row:
            row["log_amount"] = float(np.log1p(max(row_amount, 0.0)))

        for col, value in [
            ("total_outgoing", total_outgoing),
            ("total_incoming", total_incoming),
            ("num_outgoing", num_outgoing),
            ("num_incoming", num_incoming),
            ("number_transactions", number_transactions),
        ]:
            if col in row:
                row[col] = float(value)

        ts = base_time + pd.Timedelta(minutes=5 * i)
        if "hour" in row:
            row["hour"] = int(ts.hour)
        if "weekday" in row:
            row["weekday"] = int(ts.weekday())

        row[artifacts.seq_id_col] = seq_id
        row["timestamp"] = ts.strftime("%Y-%m-%d %H:%M:%S")
        rows.append(row)

    output_cols = [artifacts.seq_id_col, "timestamp"] + artifacts.model_feature_cols
    manual_df = pd.DataFrame(rows)
    return manual_df[output_cols]


def explain_sequence_reason(sequence_row: pd.Series, decision_threshold: float) -> List[str]:
    reasons: List[str] = []
    risk_score = float(sequence_row["risk_score"])
    risk_level = str(sequence_row["risk_level"])

    if risk_score >= decision_threshold:
        reasons.append(
            f"Risk score {risk_score:.3f} is above the alert threshold ({decision_threshold:.3f})."
        )

    if risk_level == "High":
        reasons.append("The sequence is in the High risk band.")

    if float(sequence_row.get("tree_component", 0.0)) >= 0.65:
        reasons.append("Tree-based pattern detection is strongly suspicious for this sequence.")

    if float(sequence_row.get("nn_component", 0.0)) >= 0.65:
        reasons.append("Neural-network behavior pattern is strongly suspicious for this sequence.")

    if float(sequence_row.get("hmm_component", 0.0)) >= 0.65:
        reasons.append("Sequence behavior over time looks unusual compared to typical activity.")

    if int(sequence_row.get("transactions_count", 0)) >= 20:
        reasons.append("This sequence has a high number of transactions, increasing investigation priority.")

    if not reasons:
        reasons.append("No strong red flags detected. This sequence is currently low concern.")

    return reasons


def get_plain_alert_message(high_pct: float, flagged_pct: float) -> Tuple[str, str]:
    if high_pct >= 20:
        return (
            "high",
            f"High alert: {high_pct:.1f}% of sequences are High risk. Prioritize immediate analyst review.",
        )
    if flagged_pct >= 20:
        return (
            "medium",
            f"Attention needed: {flagged_pct:.1f}% of sequences were flagged for review.",
        )
    return (
        "low",
        f"Screening complete: {flagged_pct:.1f}% of sequences were flagged.",
    )


def render_kpi_cards(
    total_sequences: int,
    flagged_count: int,
    high_count: int,
    medium_count: int,
    low_count: int,
    avg_risk: float,
    flagged_pct: float,
    high_pct: float,
) -> None:
    cards = [
        {
            "title": "Total Sequences",
            "value": f"{total_sequences}",
            "subtitle": "screened groups",
            "tone": "primary",
        },
        {
            "title": "Flagged",
            "value": f"{flagged_count}",
            "subtitle": f"{flagged_pct:.1f}% need review",
            "tone": "warn",
        },
        {
            "title": "High Risk",
            "value": f"{high_count}",
            "subtitle": f"{high_pct:.1f}% critical",
            "tone": "danger",
        },
        {
            "title": "Average Risk",
            "value": f"{avg_risk:.3f}",
            "subtitle": "overall score",
            "tone": "info",
        },
        {
            "title": "Medium Risk",
            "value": f"{medium_count}",
            "subtitle": "needs quick checks",
            "tone": "medium",
        },
        {
            "title": "Low Risk",
            "value": f"{low_count}",
            "subtitle": "normal monitoring",
            "tone": "safe",
        },
    ]

    html = '<div class="kpi-grid">'
    for card in cards:
        html += (
            f'<div class="kpi-card kpi-{card["tone"]}">'
            f'<div class="kpi-title">{card["title"]}</div>'
            f'<div class="kpi-value">{card["value"]}</div>'
            f'<div class="kpi-sub">{card["subtitle"]}</div>'
            '</div>'
        )
    html += "</div>"

    st.markdown(html, unsafe_allow_html=True)


def render_action_guide(high_pct: float, flagged_pct: float) -> None:
    st.markdown("### Recommended Next Steps")
    if high_pct >= 20:
        st.write("1. Start with High risk sequences first.")
        st.write("2. Escalate confirmed suspicious cases immediately.")
        st.write("3. Assign extra reviewers to reduce response time.")
    elif flagged_pct >= 20:
        st.write("1. Focus on flagged sequences in the Action Queue.")
        st.write("2. Tag false alarms to improve future filtering.")
        st.write("3. Review threshold mode if alert volume is too high.")
    else:
        st.write("1. Continue routine monitoring.")
        st.write("2. Review medium-risk sequences in periodic batches.")
        st.write("3. Keep current threshold mode unless risk volume changes.")


def render_header() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Source+Sans+3:wght@400;600&display=swap');

        :root {
            --aml-ink: #13293d;
            --aml-navy: #0b2540;
            --aml-soft-bg: rgba(255, 255, 255, 0.90);
            --aml-line: rgba(19, 41, 61, 0.12);
            --aml-primary: #0d4c92;
            --aml-info: #146c94;
            --aml-warn: #b75d00;
            --aml-danger: #a11f3a;
            --aml-safe: #157347;
            --aml-medium: #816400;
        }

        .stApp {
            background:
                radial-gradient(circle at 10% 10%, rgba(224, 198, 145, 0.35) 0%, rgba(224, 198, 145, 0) 45%),
                radial-gradient(circle at 85% 15%, rgba(81, 118, 158, 0.30) 0%, rgba(81, 118, 158, 0) 45%),
                linear-gradient(180deg, #f9f6ef 0%, #eef3f8 100%);
        }

        html, body, [class*="css"] {
            font-family: 'Source Sans 3', sans-serif;
            color: #13293d;
        }

        h1, h2, h3 {
            font-family: 'Space Grotesk', sans-serif;
            color: #0b2540;
            letter-spacing: 0.2px;
        }

        .aml-card {
            border: 1px solid rgba(19, 41, 61, 0.10);
            border-radius: 12px;
            padding: 12px 14px;
            background: rgba(255, 255, 255, 0.86);
        }

        .aml-caption {
            color: #375a7f;
            font-size: 0.95rem;
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(190px, 1fr));
            gap: 12px;
            margin-top: 8px;
            margin-bottom: 10px;
        }

        .kpi-card {
            border: 1px solid var(--aml-line);
            border-left: 6px solid var(--aml-primary);
            border-radius: 12px;
            background: var(--aml-soft-bg);
            padding: 12px 14px;
            box-shadow: 0 6px 14px rgba(19, 41, 61, 0.05);
        }

        .kpi-title {
            font-size: 0.88rem;
            color: #4f6d89;
            margin-bottom: 2px;
        }

        .kpi-value {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.7rem;
            font-weight: 700;
            line-height: 1.1;
            color: var(--aml-navy);
        }

        .kpi-sub {
            font-size: 0.86rem;
            color: #547291;
            margin-top: 3px;
        }

        .kpi-primary { border-left-color: var(--aml-primary); }
        .kpi-info { border-left-color: var(--aml-info); }
        .kpi-warn { border-left-color: var(--aml-warn); }
        .kpi-danger { border-left-color: var(--aml-danger); }
        .kpi-safe { border-left-color: var(--aml-safe); }
        .kpi-medium { border-left-color: var(--aml-medium); }

        .alert-banner {
            border-radius: 10px;
            padding: 10px 12px;
            margin-bottom: 10px;
            border: 1px solid;
            font-weight: 600;
        }

        .alert-high {
            border-color: rgba(161, 31, 58, 0.35);
            background: rgba(161, 31, 58, 0.08);
            color: #7f1630;
        }

        .alert-medium {
            border-color: rgba(183, 93, 0, 0.35);
            background: rgba(183, 93, 0, 0.09);
            color: #7c4600;
        }

        .alert-low {
            border-color: rgba(21, 115, 71, 0.35);
            background: rgba(21, 115, 71, 0.09);
            color: #155738;
        }

        .chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 8px;
        }

        .chip {
            border-radius: 999px;
            padding: 4px 10px;
            font-size: 0.82rem;
            border: 1px solid;
            background: rgba(255, 255, 255, 0.8);
        }

        .chip-low { color: #155738; border-color: rgba(21, 115, 71, 0.35); }
        .chip-medium { color: #7c4600; border-color: rgba(183, 93, 0, 0.35); }
        .chip-high { color: #7f1630; border-color: rgba(161, 31, 58, 0.35); }
        .chip-flag { color: #0b2540; border-color: rgba(13, 76, 146, 0.35); }

        @media (max-width: 900px) {
            .kpi-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("AML Detection UI")
    st.markdown(
        "<p class='aml-caption'>Simple screening interface using the final ensemble model (Tree + NN + HMM).</p>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="AML Detection UI", layout="wide")
    render_header()

    default_features_path = os.path.abspath(os.path.join("data", "processed", "features.csv"))

    with st.sidebar:
        st.header("Configuration")
        features_path = st.text_input("Features CSV path", value=default_features_path)
        view_mode = st.radio(
            "Interface mode",
            ["User", "Admin"],
            index=0,
            horizontal=True,
            help="User mode hides technical metrics. Admin mode shows full details.",
        )
        threshold_mode = st.selectbox(
            "Alert sensitivity",
            ["Balanced", "Conservative", "Aggressive"],
            index=0,
            help="Conservative sends fewer alerts. Aggressive sends more alerts.",
        )

        if st.button("Reload Model"):
            st.cache_resource.clear()
            st.rerun()

        st.write(f"hmmlearn available: {HMM_AVAILABLE}")

    with st.spinner("Training final ensemble from processed features..."):
        try:
            artifacts = train_ensemble_artifacts(features_path)
        except Exception as exc:
            st.error(f"Model setup failed: {exc}")
            st.stop()

    active_threshold = get_threshold_from_mode(artifacts.threshold, threshold_mode)

    st.success("Model is ready. You can now screen transactions and get simple risk levels.")
    st.info(
        "Choose an input method, run detection, then review the Overview and Charts tabs for plain-language results."
    )
    st.caption(
        f"Current alert mode: {threshold_mode}. Active threshold: {active_threshold:.3f} (base model threshold: {artifacts.threshold:.3f})."
    )

    if view_mode == "Admin":
        with st.expander("Technical Model Settings", expanded=False):
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Threshold", f"{artifacts.threshold:.3f}")
            col2.metric("Tree Weight", f"{artifacts.weights['tree']:.2f}")
            col3.metric("NN Weight", f"{artifacts.weights['nn']:.2f}")
            col4.metric("HMM Weight", f"{artifacts.weights['hmm']:.2f}")

            report_df = pd.DataFrame([artifacts.train_report])
            st.dataframe(report_df, use_container_width=True)

    st.subheader("1) Choose Input Method")
    template_df = build_template_dataframe(artifacts)
    st.download_button(
        "Download CSV Template",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="aml_input_template.csv",
        mime="text/csv",
        help="Template for CSV upload mode.",
    )

    st.caption(
        "Include at least your sequence id column and model feature columns. Missing feature columns are auto-filled with training medians."
    )

    input_mode = st.radio(
        "Input source",
        ["Upload CSV", "Use Project Dataset", "Manual Form"],
        horizontal=True,
        help="Pick how you want to provide transactions for screening.",
    )

    input_df: Optional[pd.DataFrame] = None
    input_source = ""

    if input_mode == "Upload CSV":
        uploaded_file = st.file_uploader("Upload transaction CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                input_df = pd.read_csv(uploaded_file)
                input_source = uploaded_file.name
            except Exception as exc:
                st.error(f"Could not read the uploaded CSV: {exc}")
                return

    elif input_mode == "Use Project Dataset":
        candidate_paths = [
            os.path.join("data", "processed", "features_synthetic_input.csv"),
            os.path.join("data", "processed", "features_synthetic.csv"),
            os.path.join("data", "processed", "features.csv"),
            os.path.join("data", "raw", "SAML-D-synthetic.csv"),
            os.path.join("data", "raw", "SAML-D.csv"),
        ]
        existing_paths = [p for p in candidate_paths if os.path.exists(p)]

        if not existing_paths:
            st.warning("No known project datasets were found.")
        else:
            selected_path = st.selectbox("Select project file", options=existing_paths)
            if selected_path:
                try:
                    input_df = pd.read_csv(selected_path)
                    input_source = selected_path
                except Exception as exc:
                    st.error(f"Could not read selected file: {exc}")
                    return

    else:
        with st.form("manual_input_form"):
            st.markdown("### Manual Sequence Form")
            st.caption("Create a sample sequence without uploading a CSV.")

            c1, c2, c3 = st.columns(3)
            seq_id = c1.text_input("Sequence ID", value="MANUAL_001")
            timestamp_text = c2.text_input("Start timestamp", value="2026-01-15 10:30:00")
            seq_len = c3.slider(
                "Number of transactions",
                min_value=1,
                max_value=20,
                value=max(artifacts.min_seq_len, 5),
            )

            c4, c5, c6 = st.columns(3)
            amount = c4.number_input("Typical amount", min_value=0.0, value=5000.0, step=100.0)
            total_outgoing = c5.number_input("Total outgoing", min_value=0.0, value=15000.0, step=100.0)
            total_incoming = c6.number_input("Total incoming", min_value=0.0, value=6000.0, step=100.0)

            c7, c8, c9 = st.columns(3)
            num_outgoing = c7.number_input("Num outgoing", min_value=0, value=5, step=1)
            num_incoming = c8.number_input("Num incoming", min_value=0, value=2, step=1)
            number_transactions = c9.number_input("Account total transactions", min_value=0, value=7, step=1)

            create_manual = st.form_submit_button("Create Manual Input")

        if create_manual:
            try:
                st.session_state["manual_input_df"] = build_manual_input_dataframe(
                    artifacts=artifacts,
                    seq_id=seq_id,
                    timestamp_text=timestamp_text,
                    seq_len=int(seq_len),
                    amount=float(amount),
                    total_outgoing=float(total_outgoing),
                    total_incoming=float(total_incoming),
                    num_outgoing=int(num_outgoing),
                    num_incoming=int(num_incoming),
                    number_transactions=int(number_transactions),
                )
                st.success("Manual input sequence created.")
            except Exception as exc:
                st.error(f"Could not create manual input: {exc}")

        if "manual_input_df" in st.session_state:
            input_df = st.session_state["manual_input_df"]
            input_source = "Manual Form"

    if input_df is not None:
        st.subheader("2) Input Preview")
        st.dataframe(input_df.head(15), use_container_width=True)

        quality = evaluate_input_quality(input_df, artifacts)
        st.markdown("### Data Quality Check")
        st.progress(quality["score"] / 100)
        st.write(f"Data quality score: {quality['score']}/100")
        for msg in quality["warnings"]:
            st.warning(msg)
        for msg in quality["notes"]:
            st.info(msg)

        if st.button("Run AML Detection", type="primary"):
            with st.spinner("Scoring uploaded sequences..."):
                try:
                    summary_df, window_df = score_input_dataframe(input_df, artifacts)
                except Exception as exc:
                    st.error(f"Scoring failed: {exc}")
                    return

            st.session_state["latest_summary_df"] = summary_df
            st.session_state["latest_window_df"] = window_df
            st.session_state["latest_source"] = input_source

    if "latest_summary_df" not in st.session_state or "latest_window_df" not in st.session_state:
        st.info("Provide input data and click Run AML Detection to view results.")
        return

    summary_df = st.session_state["latest_summary_df"].copy()
    window_df = st.session_state["latest_window_df"].copy()

    summary_df["is_flagged"] = (summary_df["risk_score"] >= active_threshold).astype(int)
    summary_df["recommended_action"] = np.where(
        summary_df["risk_level"] == "High",
        "Escalate",
        np.where(summary_df["is_flagged"] == 1, "Quick Review", "Clear"),
    )

    total_sequences = int(len(summary_df))
    flagged_count = int(summary_df["is_flagged"].sum())
    high_count = int((summary_df["risk_level"] == "High").sum())
    medium_count = int((summary_df["risk_level"] == "Medium").sum())
    low_count = int((summary_df["risk_level"] == "Low").sum())
    flagged_pct = (flagged_count / max(total_sequences, 1)) * 100
    high_pct = (high_count / max(total_sequences, 1)) * 100
    avg_risk = float(summary_df["risk_score"].mean())

    st.subheader("3) Results Overview")
    st.caption(f"Showing results for source: {st.session_state.get('latest_source', 'Unknown')}")

    alert_tone, alert_text = get_plain_alert_message(high_pct, flagged_pct)
    st.markdown(
        f"<div class='alert-banner alert-{alert_tone}'>{alert_text}</div>",
        unsafe_allow_html=True,
    )

    render_kpi_cards(
        total_sequences=total_sequences,
        flagged_count=flagged_count,
        high_count=high_count,
        medium_count=medium_count,
        low_count=low_count,
        avg_risk=avg_risk,
        flagged_pct=flagged_pct,
        high_pct=high_pct,
    )
    render_action_guide(high_pct=high_pct, flagged_pct=flagged_pct)

    tab_names = ["Overview", "Charts", "Action Queue", "How To Read"]
    if view_mode == "Admin":
        tab_names.append("Detailed Data")
    tabs = st.tabs(tab_names)
    tab_map = {name: tab for name, tab in zip(tab_names, tabs)}

    with tab_map["Overview"]:
        st.markdown("### Quick Meaning")
        st.write(
            "Each sequence is a group of related transactions. The model gives each sequence a risk score from 0 to 1."
        )
        st.markdown(
            """
            <div class='chip-row'>
                <span class='chip chip-low'>Low: routine monitoring</span>
                <span class='chip chip-medium'>Medium: quick review</span>
                <span class='chip chip-high'>High: priority review</span>
                <span class='chip chip-flag'>Flagged: above threshold</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        f1, f2, f3 = st.columns(3)
        selected_levels = f1.multiselect(
            "Risk levels",
            options=["Low", "Medium", "High"],
            default=["Low", "Medium", "High"],
        )
        flagged_only = f2.checkbox("Show flagged only", value=False)
        seq_search = f3.text_input("Search sequence ID", value="")

        filtered_df = summary_df[summary_df["risk_level"].isin(selected_levels)].copy()
        if flagged_only:
            filtered_df = filtered_df[filtered_df["is_flagged"] == 1]
        if seq_search.strip():
            filtered_df = filtered_df[
                filtered_df["seq_id"].astype(str).str.contains(seq_search.strip(), case=False, na=False)
            ]

        simple_view = filtered_df[
            [
                "seq_id",
                "risk_level",
                "risk_score",
                "is_flagged",
                "transactions_count",
                "recommended_action",
            ]
        ].copy()
        simple_view["risk_score"] = simple_view["risk_score"].round(3)
        simple_view["is_flagged"] = simple_view["is_flagged"].map({1: "Yes", 0: "No"})
        simple_view = simple_view.rename(
            columns={
                "seq_id": "Sequence",
                "risk_level": "Risk Level",
                "risk_score": "Risk Score",
                "is_flagged": "Flagged",
                "transactions_count": "Transactions",
                "recommended_action": "Recommended Action",
            }
        )
        st.dataframe(simple_view.head(200), use_container_width=True)

        if filtered_df.empty:
            st.warning("No sequences match your filters.")
        else:
            selected_seq = st.selectbox(
                "Inspect one sequence",
                options=filtered_df["seq_id"].astype(str).tolist(),
                index=0,
                key="inspect_sequence_key",
            )

            selected_row = summary_df[summary_df["seq_id"].astype(str) == selected_seq].iloc[0]
            selected_score = float(selected_row["risk_score"])

            st.write(
                f"Sequence {selected_seq}: score {selected_score:.3f}, level {selected_row['risk_level']}, flagged = {int(selected_row['is_flagged'])}."
            )
            st.progress(min(max(selected_score, 0.0), 1.0))

            st.markdown("### Why this sequence may be risky")
            for reason in explain_sequence_reason(selected_row, active_threshold):
                st.write(f"- {reason}")

            component_df = pd.DataFrame(
                {
                    "Signal": ["Tree Pattern", "Neural Pattern", "Sequence Behavior"],
                    "Contribution": [
                        float(selected_row["tree_component"]),
                        float(selected_row["nn_component"]),
                        float(selected_row["hmm_component"]),
                    ],
                }
            )
            st.bar_chart(component_df.set_index("Signal"))

            action_map = st.session_state.get("case_actions", {})
            action_state = action_map.get(
                selected_seq,
                {"status": "New", "note": "", "updated_at": "-"},
            )
            report_text = "\n".join(
                [
                    "AML Case Report",
                    f"Sequence ID: {selected_seq}",
                    f"Risk Score: {selected_score:.3f}",
                    f"Risk Level: {selected_row['risk_level']}",
                    f"Flagged: {int(selected_row['is_flagged'])}",
                    f"Recommended Action: {selected_row['recommended_action']}",
                    f"Case Status: {action_state['status']}",
                    f"Case Note: {action_state['note']}",
                    f"Last Updated: {action_state['updated_at']}",
                ]
            )
            st.download_button(
                "Download Case Report (.txt)",
                data=report_text.encode("utf-8"),
                file_name=f"case_report_{selected_seq}.txt",
                mime="text/plain",
            )

    with tab_map["Charts"]:
        st.markdown("### Risk Level Count")
        st.caption("How many sequences fall into Low, Medium, and High risk bands.")
        risk_counts = (
            summary_df["risk_level"]
            .value_counts()
            .reindex(["Low", "Medium", "High"], fill_value=0)
        )
        st.bar_chart(risk_counts)

        st.markdown("### Flagged vs Clear")
        st.caption("Flagged sequences need analyst review based on the active threshold.")
        flagged_chart = pd.Series(
            {
                "Clear": max(total_sequences - flagged_count, 0),
                "Flagged": flagged_count,
            }
        )
        st.bar_chart(flagged_chart)

        st.markdown("### Risk Score Distribution")
        st.caption("Shows how scores are spread from 0.0 to 1.0.")
        hist_counts, bin_edges = np.histogram(summary_df["risk_score"], bins=np.linspace(0, 1, 11))
        hist_df = pd.DataFrame(
            {
                "Score Range": [
                    f"{bin_edges[i]:.1f}-{bin_edges[i + 1]:.1f}"
                    for i in range(len(hist_counts))
                ],
                "Sequences": hist_counts,
            }
        )
        st.bar_chart(hist_df.set_index("Score Range"))

        st.markdown("### Top 20 Highest Risk Sequences")
        st.caption("The highest-risk sequences to check first.")
        top_risk = summary_df[["seq_id", "risk_score"]].head(20).set_index("seq_id")
        st.bar_chart(top_risk)

        st.markdown("### Daily Alert Trend")
        st.caption("Daily movement of flagged and high-risk sequences.")
        trend_df = summary_df.copy()
        trend_df["latest_transaction_date"] = pd.to_datetime(
            trend_df["latest_transaction_date"],
            errors="coerce",
        )
        trend_df = trend_df.dropna(subset=["latest_transaction_date"])

        if trend_df.empty:
            st.info("No usable transaction dates were found for trend charts.")
        else:
            daily = (
                trend_df.groupby(trend_df["latest_transaction_date"].dt.date)
                .agg(
                    total_sequences=("seq_id", "count"),
                    flagged_sequences=("is_flagged", "sum"),
                    high_risk_sequences=("risk_level", lambda x: int((x == "High").sum())),
                )
                .reset_index()
                .rename(columns={"latest_transaction_date": "date"})
            )
            daily["date"] = pd.to_datetime(daily["date"])
            daily = daily.sort_values("date")
            st.line_chart(daily.set_index("date")[["flagged_sequences", "high_risk_sequences"]])

    with tab_map["Action Queue"]:
        st.markdown("### Investigation Queue")

        if "case_actions" not in st.session_state:
            st.session_state["case_actions"] = {}

        case_actions = st.session_state["case_actions"]
        status_options = ["New", "Under Review", "Escalated", "False Alarm", "Closed"]

        seq_options = summary_df["seq_id"].astype(str).tolist()
        if not seq_options:
            st.info("No sequences available.")
        else:
            chosen_seq = st.selectbox(
                "Select sequence to update",
                options=seq_options,
                key="case_action_sequence",
            )
            existing_case = case_actions.get(
                chosen_seq,
                {"status": "New", "note": "", "updated_at": "-"},
            )
            default_status_idx = (
                status_options.index(existing_case["status"])
                if existing_case["status"] in status_options
                else 0
            )

            with st.form("case_action_form"):
                status_choice = st.selectbox(
                    "Case status",
                    options=status_options,
                    index=default_status_idx,
                )
                note_text = st.text_area(
                    "Investigator note",
                    value=existing_case["note"],
                    height=100,
                )
                save_case = st.form_submit_button("Save Case Action")

            if save_case:
                case_actions[chosen_seq] = {
                    "status": status_choice,
                    "note": note_text.strip(),
                    "updated_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
                }
                st.session_state["case_actions"] = case_actions
                st.success(f"Case action saved for sequence {chosen_seq}.")

            queue_rows = []
            for _, row in summary_df.sort_values("risk_score", ascending=False).iterrows():
                seq_key = str(row["seq_id"])
                meta = case_actions.get(
                    seq_key,
                    {"status": "New", "note": "", "updated_at": "-"},
                )
                queue_rows.append(
                    {
                        "Sequence": seq_key,
                        "Risk Level": row["risk_level"],
                        "Risk Score": round(float(row["risk_score"]), 3),
                        "Flagged": int(row["is_flagged"]),
                        "Status": meta["status"],
                        "Note": meta["note"],
                        "Updated": meta["updated_at"],
                    }
                )

            queue_df = pd.DataFrame(queue_rows)
            st.dataframe(queue_df.head(300), use_container_width=True)
            st.download_button(
                "Download Case Queue",
                data=queue_df.to_csv(index=False).encode("utf-8"),
                file_name="aml_case_queue.csv",
                mime="text/csv",
            )

    with tab_map["How To Read"]:
        st.markdown("### What The Scores Mean")
        st.write("Risk Score: a value from 0 to 1. The closer to 1, the more suspicious the behavior.")
        st.write("Flagged: the sequence crossed the current alert threshold and should be reviewed.")
        st.write("Risk Level bands:")
        st.write("Low: 0.00 to 0.40")
        st.write("Medium: 0.41 to 0.70")
        st.write("High: 0.71 to 1.00")
        st.write(f"Active threshold now: {active_threshold:.3f}")

        st.markdown("### Sensitivity Modes")
        st.write("Conservative: fewer alerts, higher threshold.")
        st.write("Balanced: default behavior.")
        st.write("Aggressive: more alerts, lower threshold.")

        st.markdown("### Suggested Actions")
        st.write("Low: Keep normal monitoring.")
        st.write("Medium: Perform quick manual checks.")
        st.write("High: Prioritize investigation and escalation.")

    if view_mode == "Admin":
        with tab_map["Detailed Data"]:
            st.markdown("### Full Sequence Results")
            st.dataframe(summary_df, use_container_width=True)

            results_csv = summary_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Results",
                data=results_csv,
                file_name="aml_detection_results.csv",
                mime="text/csv",
            )

            with st.expander("Window-Level Scores", expanded=False):
                st.dataframe(
                    window_df.sort_values("window_score", ascending=False).head(200),
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
