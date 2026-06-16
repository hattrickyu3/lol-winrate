"""
LoLの5v5構成データからMLモデルを訓練して保存する。

モデル: LogisticRegression (解釈性が高く、競技データのサイズに適切)
保存先: models/model.joblib, models/meta.json
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

# 月単位の指数減衰: weight = exp(-λ * months_ago)
# λ=0.1 → 6ヶ月前=55%, 12ヶ月前=30%, 24ヶ月前=9%
TIME_DECAY_LAMBDA = 0.1

sys.path.insert(0, str(Path(__file__).parent))
from data_processor import (
    build_feature_matrix,
    extract_compositions,
    get_all_champions,
    load_raw_data,
)

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


def compute_time_weights(comp_df: pd.DataFrame) -> np.ndarray:
    """
    各試合の日付から月単位の指数減衰重みを計算する。
    最新の試合を weight=1.0 とし、古いものほど小さくなる。
    """
    dates = pd.to_datetime(comp_df["date"], errors="coerce")
    latest = dates.max()
    months_ago = (latest - dates).dt.days / 30.44
    months_ago = months_ago.fillna(months_ago.median())
    weights = np.exp(-TIME_DECAY_LAMBDA * months_ago.values)
    return weights.astype(np.float64)


def train():
    print("=== データ読み込み ===")
    raw = load_raw_data()
    print(f"総行数: {len(raw):,}")

    print("\n=== 構成データ抽出 ===")
    comp = extract_compositions(raw)
    print(f"有効ゲーム数: {len(comp):,}")
    print(f"Blue勝率: {comp['blue_win'].mean():.3f}")

    champions = get_all_champions(comp)
    print(f"ユニークチャンピオン数: {len(champions)}")

    print("\n=== 特徴量構築 ===")
    X = build_feature_matrix(comp, champions)
    y = comp["blue_win"].values
    print(f"特徴量行列: {X.shape}")

    print("\n=== 時系列重み付け ===")
    weights = compute_time_weights(comp)
    print(f"重み範囲: {weights.min():.4f} 〜 {weights.max():.4f}")
    print(f"有効サンプル数(重み合計): {weights.sum():.1f} / {len(weights)}")

    print("\n=== モデル訓練 ===")
    X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
        X, y, weights, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler(with_mean=False)
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(
        C=0.1,
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
    )
    model.fit(X_train_s, y_train, sample_weight=w_train)

    train_acc = model.score(X_train_s, y_train)
    test_acc = model.score(X_test_s, y_test)
    print(f"訓練精度: {train_acc:.4f}")
    print(f"テスト精度: {test_acc:.4f}")

    cv_scores = cross_val_score(model, X_train_s, y_train, cv=5, scoring="accuracy")
    print(f"CV精度 (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    print("\n=== モデル保存 ===")
    joblib.dump(model, MODELS_DIR / "model.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")

    meta = {
        "champions": champions,
        "n_features": int(X.shape[1]),
        "n_games": int(len(comp)),
        "test_accuracy": float(test_acc),
        "blue_win_rate": float(comp["blue_win"].mean()),
    }
    with open(MODELS_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"保存完了: {MODELS_DIR}")
    print(f"  - model.joblib")
    print(f"  - scaler.joblib")
    print(f"  - meta.json (チャンピオン数: {len(champions)})")


if __name__ == "__main__":
    train()
