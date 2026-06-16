"""
Step 3 + 4: LightGBM + SHAP + レーン別マッチアップ特徴量

特徴量:
  - ポジション別チャンピオン (カテゴリ変数、LGBMネイティブ処理)
  - patch_ord (数値)
  - lane_gdiff_{pos} × 5 (学習データのマッチアップ統計から算出した期待 golddiff15)

検証:
  - 学習データ末尾2パッチ → LGB early stopping 用バリデーション
  - 末尾4パッチ → テスト（ベースラインと同条件）

SHAP:
  - TreeExplainer でチャンピオン×ポジション別の寄与を計算
  - 平均|SHAP| をモデルメタに保存（API でのコメント生成に使用）
"""

import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).parent))
from lane_stats import build_lane_stats, add_lane_features, save_stats

DATA_PATH  = Path(__file__).parent.parent / "data" / "processed" / "games.parquet"
MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

POSITIONS    = ["top", "jng", "mid", "bot", "sup"]
CHAMP_SLOTS  = [f"blue_{p}" for p in POSITIONS] + [f"red_{p}" for p in POSITIONS]
HALF_LIFE    = 6
TEST_PATCHES = 4
VAL_PATCHES  = 2   # early stopping 用（学習末尾から）


def compute_weights(patch_ord: np.ndarray, half_life: float = HALF_LIFE) -> np.ndarray:
    elapsed = patch_ord.max() - patch_ord
    return 0.5 ** (elapsed / half_life)


def encode_champions(games: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """各ポジション列をラベルエンコード。未知チャンピオンは -1 に変換する。"""
    encoders: dict[str, LabelEncoder] = {}
    out = games.copy()
    for col in CHAMP_SLOTS:
        le = LabelEncoder()
        le.fit(games[col].dropna().unique())
        out[f"{col}_enc"] = games[col].map(
            lambda x, le=le: le.transform([x])[0] if x in le.classes_ else -1
        )
        encoders[col] = le
    return out, encoders


LANE_FEAT_COLS = [f"lane_gdiff_{p}" for p in POSITIONS]

def build_features(games: pd.DataFrame) -> pd.DataFrame:
    feat_cols = [f"{c}_enc" for c in CHAMP_SLOTS] + ["patch_ord"] + LANE_FEAT_COLS
    return games[feat_cols].copy()


def time_split(games: pd.DataFrame):
    max_ord = games["patch_ord"].max()
    test_mask  = games["patch_ord"] >= (max_ord - TEST_PATCHES + 1)
    val_mask   = (~test_mask) & (games["patch_ord"] >= (max_ord - TEST_PATCHES - VAL_PATCHES + 1))
    train_mask = (~test_mask) & (~val_mask)
    return train_mask, val_mask, test_mask


def main():
    print("=== データ読み込み ===")
    games = pd.read_parquet(DATA_PATH)
    print(f"  試合数: {len(games):,}  パッチ数: {games['patch_ord'].nunique()}")

    print("\n=== チャンピオンエンコード ===")
    games, encoders = encode_champions(games)
    n_champs = {col: len(enc.classes_) for col, enc in encoders.items()}
    print(f"  ポジション別チャンピオン数: {list(n_champs.values())}")

    print("\n=== 時系列分割 ===")
    train_mask, val_mask, test_mask = time_split(games)
    print(f"  学習: {train_mask.sum():,}  パッチ {games[train_mask]['patch'].min():.2f}〜{games[train_mask]['patch'].max():.2f}")
    print(f"  検証: {val_mask.sum():,}  パッチ {games[val_mask]['patch'].min():.2f}〜{games[val_mask]['patch'].max():.2f}")
    print(f"  テスト: {test_mask.sum():,}  パッチ {games[test_mask]['patch'].min():.2f}〜{games[test_mask]['patch'].max():.2f}")

    print("\n=== レーン統計構築（学習データのみ）===")
    lane_stats = build_lane_stats(games[train_mask])
    for pos in POSITIONS:
        n = len(lane_stats[pos]["matchup"])
        gm = lane_stats[pos]["global"]["mean"]
        print(f"  {pos:4s}: {n:4d} マッチアップ  全体平均 gdiff15={gm:+.0f}")
    games = add_lane_features(games, lane_stats)
    save_stats(lane_stats)

    tr = games[train_mask]
    va = games[val_mask]
    te = games[test_mask]

    w_train = compute_weights(tr["patch_ord"].values)
    w_val   = compute_weights(va["patch_ord"].values)

    X_tr = build_features(tr)
    X_va = build_features(va)
    X_te = build_features(te)
    y_tr = tr["blue_win"].values
    y_va = va["blue_win"].values
    y_te = te["blue_win"].values

    cat_cols = [f"{c}_enc" for c in CHAMP_SLOTS]

    print("\n=== LightGBM 訓練 ===")
    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_train,
                         categorical_feature=cat_cols, free_raw_data=False)
    dval   = lgb.Dataset(X_va, label=y_va, weight=w_val,
                         categorical_feature=cat_cols, reference=dtrain, free_raw_data=False)

    params = {
        "objective":        "binary",
        "metric":           "binary_logloss",
        "learning_rate":    0.05,
        "num_leaves":       63,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq":     5,
        "lambda_l1":        0.1,
        "lambda_l2":        0.1,
        "verbose":          -1,
        "seed":             42,
    }

    callbacks = [
        lgb.early_stopping(stopping_rounds=50, verbose=False),
        lgb.log_evaluation(period=100),
    ]

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        valid_sets=[dval],
        callbacks=callbacks,
    )

    print(f"  最適イテレーション: {model.best_iteration}")

    prob_tr = model.predict(X_tr)
    prob_va = model.predict(X_va)
    prob_te = model.predict(X_te)

    print(f"\n=== 評価 ===")
    print(f"  学習精度:  {accuracy_score(y_tr, prob_tr >= 0.5):.4f}")
    print(f"  検証精度:  {accuracy_score(y_va, prob_va >= 0.5):.4f}")
    print(f"  テスト精度: {accuracy_score(y_te, prob_te >= 0.5):.4f}"
          f"  (ベースライン: {y_te.mean():.4f})")
    print(f"  テスト LogLoss: {log_loss(y_te, prob_te):.4f}")

    print("\n=== SHAP 計算 ===")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_te)   # shape: (n_test, n_features)

    feat_names = list(X_tr.columns)
    mean_abs_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=feat_names)
    print("  平均|SHAP| Top10:")
    print(mean_abs_shap.sort_values(ascending=False).head(10).to_string())

    # SHAP をポジション単位で集計（チャンピオン + レーン特徴量）
    slot_shap: dict[str, float] = {}
    for slot in CHAMP_SLOTS:
        col = f"{slot}_enc"
        if col in feat_names:
            slot_shap[slot] = float(mean_abs_shap[col])

    lane_shap: dict[str, float] = {}
    for pos in POSITIONS:
        col = f"lane_gdiff_{pos}"
        if col in feat_names:
            lane_shap[pos] = float(mean_abs_shap[col])

    print("\n=== 保存 ===")
    model.save_model(str(MODELS_DIR / "lgbm_model.txt"))
    joblib.dump(encoders, MODELS_DIR / "encoders.joblib")

    max_patch_ord = int(games["patch_ord"].max())
    meta = {
        "champions":        sorted(set(
            c for enc in encoders.values() for c in enc.classes_
        )),
        "n_games_train":    int(len(tr)),
        "n_games_test":     int(len(te)),
        "test_accuracy":    float(accuracy_score(y_te, prob_te >= 0.5)),
        "test_log_loss":    float(log_loss(y_te, prob_te)),
        "half_life":        HALF_LIFE,
        "max_patch_ord":    max_patch_ord,
        "blue_win_rate":    float(games["blue_win"].mean()),
        "slot_shap":        slot_shap,
        "lane_shap":        lane_shap,
    }
    with open(MODELS_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"  → lgbm_model.txt")
    print(f"  → encoders.joblib")
    print(f"  → meta.json")


if __name__ == "__main__":
    main()
