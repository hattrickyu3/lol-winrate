"""
Step 2: 重み付きロジスティック回帰でベースライン正解率を計測

重み付け:
  weight = 0.5 ^ (elapsed_patches / half_life)
  half_life = 6 パッチ（初期値・後で検証調整）

検証:
  時系列ホールドアウト（古い順に学習、最新パッチで検証）
  実効サンプル数 N_eff = (Σw)^2 / Σw^2 を確認
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

DATA_PATH  = Path(__file__).parent.parent / "data" / "processed" / "games.parquet"
MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

POSITIONS   = ["top", "jng", "mid", "bot", "sup"]
HALF_LIFE   = 6       # パッチ数（0.5になる間隔）
TEST_PATCHES = 4      # 末尾N パッチをテストセットに使う


# ── 重み計算 ────────────────────────────────────────────
def compute_weights(patch_ord: np.ndarray, half_life: float = HALF_LIFE) -> np.ndarray:
    elapsed = patch_ord.max() - patch_ord
    return 0.5 ** (elapsed / half_life)


def n_eff(weights: np.ndarray) -> float:
    return float(weights.sum() ** 2 / (weights ** 2).sum())


# ── 特徴量 ──────────────────────────────────────────────
def get_champions(games: pd.DataFrame) -> list[str]:
    cols = [f"blue_{p}" for p in POSITIONS] + [f"red_{p}" for p in POSITIONS]
    champs: set[str] = set()
    for c in cols:
        champs.update(games[c].dropna().unique())
    return sorted(champs)


def build_features(games: pd.DataFrame, champions: list[str]) -> np.ndarray:
    """ポジション別 one-hot (10 slots × n_champs)"""
    champ_idx = {c: i for i, c in enumerate(champions)}
    n = len(games)
    n_c = len(champions)
    slots = [f"blue_{p}" for p in POSITIONS] + [f"red_{p}" for p in POSITIONS]
    X = np.zeros((n, len(slots) * n_c), dtype=np.float32)
    for row_i, (_, row) in enumerate(games.iterrows()):
        for slot_i, col in enumerate(slots):
            c = row[col]
            if c in champ_idx:
                X[row_i, slot_i * n_c + champ_idx[c]] = 1.0
    return X


# ── 時系列分割 ───────────────────────────────────────────
def time_series_split(games: pd.DataFrame, n_test_patches: int):
    max_ord = games["patch_ord"].max()
    test_mask = games["patch_ord"] >= (max_ord - n_test_patches + 1)
    return ~test_mask, test_mask


# ── メイン ──────────────────────────────────────────────
def main():
    print("=== データ読み込み ===")
    games = pd.read_parquet(DATA_PATH)
    print(f"  試合数: {len(games):,}  パッチ数: {games['patch_ord'].nunique()}")

    # 時系列分割
    train_mask, test_mask = time_series_split(games, TEST_PATCHES)
    train = games[train_mask].copy()
    test  = games[test_mask].copy()
    print(f"\n=== 時系列ホールドアウト ===")
    print(f"  学習: {len(train):,} 試合  パッチ {train['patch'].min():.2f}〜{train['patch'].max():.2f}")
    print(f"  検証: {len(test):,}  試合  パッチ {test['patch'].min():.2f}〜{test['patch'].max():.2f}")

    # 重み付け（学習データのみ）
    w_train = compute_weights(train["patch_ord"].values)
    print(f"\n=== 重み付け (half_life={HALF_LIFE} パッチ) ===")
    print(f"  重み範囲: {w_train.min():.4f} 〜 {w_train.max():.4f}")
    print(f"  N_eff: {n_eff(w_train):.1f} / {len(train):,}")
    print(f"  (全体の {n_eff(w_train)/len(train)*100:.1f}% が有効)")

    print("\n=== 特徴量構築 ===")
    champions = get_champions(games)
    print(f"  チャンピオン数: {len(champions)}")
    X_train = build_features(train, champions)
    X_test  = build_features(test,  champions)
    y_train = train["blue_win"].values
    y_test  = test["blue_win"].values
    print(f"  特徴量行列: {X_train.shape}")

    print("\n=== モデル訓練 ===")
    scaler = StandardScaler(with_mean=False)
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = LogisticRegression(C=0.1, max_iter=1000, solver="lbfgs", random_state=42)
    model.fit(X_train_s, y_train, sample_weight=w_train)

    train_acc = accuracy_score(y_train, model.predict(X_train_s))
    test_acc  = accuracy_score(y_test,  model.predict(X_test_s))
    test_ll   = log_loss(y_test, model.predict_proba(X_test_s))
    baseline_ll = log_loss(y_test, np.full((len(y_test), 2),
                                           [1 - y_test.mean(), y_test.mean()]))

    print(f"  学習精度:  {train_acc:.4f}")
    print(f"  検証精度:  {test_acc:.4f}  (ベースライン: {y_test.mean():.4f})")
    print(f"  検証 LogLoss: {test_ll:.4f}  (定数予測: {baseline_ll:.4f})")

    print("\n=== 保存 ===")
    joblib.dump(model,     MODELS_DIR / "model.joblib")
    joblib.dump(scaler,    MODELS_DIR / "scaler.joblib")

    import json
    meta = {
        "champions": champions,
        "n_features": int(X_train.shape[1]),
        "n_games_train": int(len(train)),
        "n_games_test":  int(len(test)),
        "test_accuracy": float(test_acc),
        "test_log_loss": float(test_ll),
        "half_life": HALF_LIFE,
        "test_patches": TEST_PATCHES,
        "blue_win_rate": float(games["blue_win"].mean()),
    }
    with open(MODELS_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"  → {MODELS_DIR}/")


if __name__ == "__main__":
    main()
