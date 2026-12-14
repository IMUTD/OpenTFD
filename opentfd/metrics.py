"""OpenTFD scores keep old head ids. TGCD scores use one Hungarian match on every test row."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def _correct_under_match(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    labels = np.unique(y_true)
    preds = np.unique(y_pred)
    label_index = {int(v): i for i, v in enumerate(labels)}
    pred_index = {int(v): i for i, v in enumerate(preds)}
    table = np.zeros((len(labels), len(preds)), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        table[label_index[int(truth)], pred_index[int(pred)]] += 1
    row, col = linear_sum_assignment(-table)
    pred_to_label = {int(preds[c]): int(labels[r]) for r, c in zip(row, col)}
    return np.asarray([pred_to_label.get(int(pred)) == int(truth) for truth, pred in zip(y_true, y_pred)])


def tgcd_accuracies(y_true: np.ndarray, y_pred: np.ndarray, known_labels: np.ndarray) -> dict:
    known = np.isin(y_true, np.asarray(known_labels))
    correct = _correct_under_match(y_true, y_pred)
    return {
        "eta_all": float(correct.mean()),
        "eta_k": float(correct[known].mean()) if known.any() else float("nan"),
        "eta_uk": float(correct[~known].mean()) if (~known).any() else float("nan"),
    }


def _new_head_correct(y_true: np.ndarray, y_pred: np.ndarray, registered_heads: np.ndarray) -> np.ndarray:
    """Hungarian only among registered new heads. An old-head prediction scores as wrong."""
    labels = np.unique(y_true)
    heads = np.asarray(registered_heads, dtype=np.int64)
    label_index = {int(v): i for i, v in enumerate(labels)}
    head_index = {int(v): i for i, v in enumerate(heads)}
    table = np.zeros((len(labels), len(heads)), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        column = head_index.get(int(pred))
        if column is not None:
            table[label_index[int(truth)], column] += 1
    row, col = linear_sum_assignment(-table)
    head_to_label = {int(heads[c]): int(labels[r]) for r, c in zip(row, col) if table[r, c] > 0}
    return np.asarray([head_to_label.get(int(pred)) == int(truth) for truth, pred in zip(y_true, y_pred)])


def opentfd_accuracies(y_true: np.ndarray, y_pred: np.ndarray, known_labels: np.ndarray, registered_heads: np.ndarray) -> dict:
    known_labels = np.asarray(known_labels)
    known = np.isin(y_true, known_labels)
    head_of = {int(label): i for i, label in enumerate(known_labels)}
    known_correct = np.asarray(
        [int(pred) == head_of[int(truth)] for truth, pred in zip(y_true[known], y_pred[known])]
    )
    unknown = ~known
    if unknown.any() and len(registered_heads):
        new_correct = _new_head_correct(y_true[unknown], y_pred[unknown], registered_heads)
    else:
        new_correct = np.zeros(int(unknown.sum()), dtype=bool)
    n_known_hit = int(known_correct.sum()) if known.any() else 0
    n_new_hit = int(new_correct.sum()) if unknown.any() else 0
    total = len(y_true)

    def _original(label: int) -> float:
        if label not in head_of:
            return float("nan")
        mask = y_true == label
        if not mask.any():
            return float("nan")
        return float((y_pred[mask] == head_of[label]).mean())

    return {
        "accuracy": (n_known_hit + n_new_hit) / total if total else float("nan"),
        "known_accuracy": float(known_correct.mean()) if known.any() else float("nan"),
        "new_accuracy": float(new_correct.mean()) if unknown.any() else float("nan"),
        "class0_accuracy": _original(0),
        "class1_accuracy": _original(1),
    }


def match_new_heads(y_true: np.ndarray, y_pred: np.ndarray, registered_heads: np.ndarray) -> dict[int, int]:
    """Map a true new label to its head. Pass only this round's new-class test rows."""
    labels = np.unique(y_true)
    heads = np.asarray(registered_heads, dtype=np.int64)
    if len(labels) == 0 or len(heads) == 0:
        return {}
    # #region agent log
    try:
        import json as _json
        import time as _time
        with open(r"c:\Users\admin\Desktop\workplace\.cursor\debug-ace899.log", "a", encoding="utf-8") as _fh:
            _fh.write(_json.dumps({
                "sessionId": "ace899",
                "hypothesisId": "C",
                "location": "metrics.py:match_new_heads",
                "message": "new-class match sees only passed rows and new heads",
                "data": {
                    "n_rows": int(len(y_true)),
                    "true_labels": [int(v) for v in labels.tolist()],
                    "new_heads": [int(v) for v in heads.tolist()],
                },
                "timestamp": int(_time.time() * 1000),
            }, ensure_ascii=False) + "\n")
    except Exception:
        pass
    # #endregion
    label_index = {int(v): i for i, v in enumerate(labels)}
    head_index = {int(v): i for i, v in enumerate(heads)}
    table = np.zeros((len(labels), len(heads)), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        column = head_index.get(int(pred))
        if column is not None:
            table[label_index[int(truth)], column] += 1
    row, col = linear_sum_assignment(-table)
    return {int(labels[r]): int(heads[c]) for r, c in zip(row, col) if table[r, c] > 0}


def joint_accuracies(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    old_labels: np.ndarray,
    new_labels: np.ndarray,
) -> tuple[dict, dict[int, int]]:
    """One Hungarian match on the whole test packet. Old and new labels only slice that match."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    old_labels = np.asarray(old_labels, dtype=np.int64)
    new_labels = np.asarray(new_labels, dtype=np.int64)
    labels = np.unique(y_true)
    preds = np.unique(y_pred)
    label_index = {int(v): i for i, v in enumerate(labels)}
    pred_index = {int(v): i for i, v in enumerate(preds)}
    table = np.zeros((len(labels), len(preds)), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        table[label_index[int(truth)], pred_index[int(pred)]] += 1
    row, col = linear_sum_assignment(-table)
    label_to_head = {int(labels[r]): int(preds[c]) for r, c in zip(row, col)}
    correct = np.asarray([label_to_head.get(int(truth)) == int(pred) for truth, pred in zip(y_true, y_pred)])
    is_old = np.isin(y_true, old_labels) if len(old_labels) else np.zeros(len(y_true), dtype=bool)
    is_new = np.isin(y_true, new_labels) if len(new_labels) else np.zeros(len(y_true), dtype=bool)
    # #region agent log
    try:
        import json as _json
        import time as _time
        with open(r"c:\Users\admin\Desktop\workplace\.cursor\debug-ace899.log", "a", encoding="utf-8") as _fh:
            _fh.write(_json.dumps({
                "sessionId": "ace899",
                "runId": "post-fix",
                "hypothesisId": "A",
                "location": "metrics.py:joint_accuracies",
                "message": "one match on the whole test packet before any old/new slice",
                "data": {
                    "n_test": int(len(y_true)),
                    "n_true_labels": int(len(labels)),
                    "n_pred_heads": int(len(preds)),
                    "split_before_match": False,
                    "accuracy": float(correct.mean()) if len(y_true) else float("nan"),
                    "n_old_rows_after": int(is_old.sum()),
                    "n_new_rows_after": int(is_new.sum()),
                },
                "timestamp": int(_time.time() * 1000),
            }, ensure_ascii=False) + "\n")
    except Exception:
        pass
    # #endregion

    def _issued(label: int) -> float:
        head = label_to_head.get(label)
        if head is None:
            return float("nan")
        mask = y_true == label
        if not mask.any():
            return float("nan")
        return float((y_pred[mask] == head).mean())

    total = len(y_true)
    score = {
        "accuracy": float(correct.mean()) if total else float("nan"),
        "known_accuracy": float(correct[is_old].mean()) if is_old.any() else float("nan"),
        "new_accuracy": float(correct[is_new].mean()) if is_new.any() else float("nan"),
        "class0_accuracy": _issued(0),
        "class1_accuracy": _issued(1),
        "n_test": int(total),
        "n_old": int(is_old.sum()),
        "n_new": int(is_new.sum()),
    }
    return score, label_to_head


def session_accuracies(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_to_head: dict[int, int],
    old_labels: np.ndarray,
    new_labels: np.ndarray,
    new_heads: np.ndarray,
) -> dict:
    """Old classes use the head id issued earlier. New classes are matched only here."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    old_labels = np.asarray(old_labels, dtype=np.int64)
    new_labels = np.asarray(new_labels, dtype=np.int64)
    is_old = np.isin(y_true, old_labels) if len(old_labels) else np.zeros(len(y_true), dtype=bool)
    is_new = np.isin(y_true, new_labels) if len(new_labels) else np.zeros(len(y_true), dtype=bool)
    # #region agent log
    try:
        import json as _json
        import time as _time
        with open(r"c:\Users\admin\Desktop\workplace\.cursor\debug-ace899.log", "a", encoding="utf-8") as _fh:
            _fh.write(_json.dumps({
                "sessionId": "ace899",
                "hypothesisId": "A",
                "location": "metrics.py:session_accuracies",
                "message": "score splits test rows by true class",
                "data": {
                    "n_test": int(len(y_true)),
                    "n_old_rows": int(is_old.sum()),
                    "n_new_rows": int(is_new.sum()),
                    "old_labels": [int(v) for v in old_labels.tolist()],
                    "new_labels": [int(v) for v in new_labels.tolist()],
                    "n_new_heads": int(len(new_heads)),
                },
                "timestamp": int(_time.time() * 1000),
            }, ensure_ascii=False) + "\n")
    except Exception:
        pass
    # #endregion
    if is_old.any():
        old_correct = np.asarray(
            [int(label_to_head.get(int(truth), -1)) == int(pred) for truth, pred in zip(y_true[is_old], y_pred[is_old])]
        )
    else:
        old_correct = np.zeros(0, dtype=bool)
    if is_new.any() and len(new_heads):
        new_correct = _new_head_correct(y_true[is_new], y_pred[is_new], new_heads)
    else:
        new_correct = np.zeros(int(is_new.sum()), dtype=bool)

    def _issued(label: int) -> float:
        head = label_to_head.get(label)
        if head is None:
            return float("nan")
        mask = y_true == label
        if not mask.any():
            return float("nan")
        return float((y_pred[mask] == head).mean())

    total = len(y_true)
    hits = int(old_correct.sum()) + int(new_correct.sum())
    return {
        "accuracy": hits / total if total else float("nan"),
        "known_accuracy": float(old_correct.mean()) if is_old.any() else float("nan"),
        "new_accuracy": float(new_correct.mean()) if is_new.any() else float("nan"),
        "class0_accuracy": _issued(0),
        "class1_accuracy": _issued(1),
        "n_test": int(total),
        "n_old": int(is_old.sum()),
        "n_new": int(is_new.sum()),
    }


def leak_in(y_true: np.ndarray, y_pred: np.ndarray, known_labels: np.ndarray, n_old: int) -> float:
    known = np.isin(y_true, np.asarray(known_labels))
    if not known.any():
        return float("nan")
    return float((y_pred[known] >= n_old).mean())
