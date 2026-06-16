"""
Step 4: レーン別マッチアップ統計

各 (position, blue_champ, red_champ) ごとに平均 golddiffat15 を計算し
ルックアップテーブルとして保存する。

フォールバック戦略（サンプルが少ない場合）:
  1. チャンピオン対面別平均（n < THRESH_MATCHUP）
  2. チャンピオン単体の位置別平均（n < THRESH_CHAMP）
  3. グローバル平均（= 0 付近）

予測時は "そのマッチアップで過去どちらが有利だったか" を返す。
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR     = Path(__file__).parent.parent / "models"
POSITIONS      = ["top", "jng", "mid", "bot", "sup"]
THRESH_MATCHUP = 5    # これ未満なら champion 単体平均にフォールバック
THRESH_CHAMP   = 3    # これ未満なら全体平均にフォールバック


def build_lane_stats(games: pd.DataFrame) -> dict:
    """
    学習データから各レーンのマッチアップ統計を構築する。
    返り値は辞書ツリー:
      stats[pos]["matchup"][(blue_champ, red_champ)] = {"mean": float, "n": int}
      stats[pos]["blue"][blue_champ]                  = {"mean": float, "n": int}
      stats[pos]["red"][red_champ]                    = {"mean": float, "n": int}
      stats[pos]["global"]                            = {"mean": float, "n": int}
    """
    stats: dict = {}

    for pos in POSITIONS:
        gdiff_col = f"blue_{pos}_gdiff15"
        blue_col  = f"blue_{pos}"
        red_col   = f"red_{pos}"

        df = games[[blue_col, red_col, gdiff_col]].dropna()

        # マッチアップ別
        matchup = (
            df.groupby([blue_col, red_col])[gdiff_col]
            .agg(["mean", "count"])
            .rename(columns={"count": "n"})
        )

        # チャンピオン単体別（blue 視点）
        blue_avg = (
            df.groupby(blue_col)[gdiff_col]
            .agg(["mean", "count"])
            .rename(columns={"count": "n"})
        )
        red_avg = (
            df.groupby(red_col)[gdiff_col]
            .agg(["mean", "count"])
            .rename(columns={"count": "n"})
        )

        global_mean = float(df[gdiff_col].mean())
        global_n    = int(len(df))

        stats[pos] = {
            "matchup": {
                (bc, rc): {"mean": float(row["mean"]), "n": int(row["n"])}
                for (bc, rc), row in matchup.iterrows()
            },
            "blue": {
                bc: {"mean": float(row["mean"]), "n": int(row["n"])}
                for bc, row in blue_avg.iterrows()
            },
            "red": {
                rc: {"mean": float(row["mean"]) * -1, "n": int(row["n"])}
                for rc, row in red_avg.iterrows()
            },
            "global": {"mean": global_mean, "n": global_n},
        }

    return stats


def lookup_gdiff(stats: dict, pos: str, blue_champ: str, red_champ: str) -> float:
    """
    (pos, blue_champ, red_champ) の期待 golddiffat15 を返す（正=Blue有利）。
    """
    ps = stats[pos]

    # マッチアップ別
    entry = ps["matchup"].get((blue_champ, red_champ))
    if entry and entry["n"] >= THRESH_MATCHUP:
        return entry["mean"]

    # チャンピオン単体フォールバック（blue と red の平均を合成）
    b_entry = ps["blue"].get(blue_champ)
    r_entry = ps["red"].get(red_champ)

    b_ok = b_entry and b_entry["n"] >= THRESH_CHAMP
    r_ok = r_entry and r_entry["n"] >= THRESH_CHAMP

    if b_ok and r_ok:
        return (b_entry["mean"] + r_entry["mean"]) / 2
    elif b_ok:
        return b_entry["mean"]
    elif r_ok:
        return r_entry["mean"]

    return ps["global"]["mean"]


def add_lane_features(games: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """games DataFrame に 5 列の期待 golddiffat15 を追加する。"""
    out = games.copy()
    for pos in POSITIONS:
        col = f"lane_gdiff_{pos}"
        out[col] = [
            lookup_gdiff(stats, pos, row[f"blue_{pos}"], row[f"red_{pos}"])
            for _, row in games.iterrows()
        ]
    return out


def print_summary(stats: dict):
    print("\nレーン別マッチアップ数:")
    for pos in POSITIONS:
        n_matchup = len(stats[pos]["matchup"])
        global_m  = stats[pos]["global"]["mean"]
        print(f"  {pos:4s}: {n_matchup:4d} 種  全体平均 golddiff15={global_m:+.0f}")


def save_stats(stats: dict):
    """tuple キーを文字列に変換して JSON 保存できる形式にして joblib で保存。"""
    joblib.dump(stats, MODELS_DIR / "lane_stats.joblib")


def load_stats() -> dict:
    return joblib.load(MODELS_DIR / "lane_stats.joblib")


if __name__ == "__main__":
    DATA_PATH = Path(__file__).parent.parent / "data" / "processed" / "games.parquet"
    games = pd.read_parquet(DATA_PATH)

    print("=== レーン統計構築 ===")
    stats = build_lane_stats(games)
    print_summary(stats)
    save_stats(stats)

    # サンプル: アーリ vs シンドラ mid
    ex = lookup_gdiff(stats, "mid", "Ahri", "Syndra")
    print(f"\n例: Ahri vs Syndra (mid) 期待 golddiff15 = {ex:+.0f}")

    ex2 = lookup_gdiff(stats, "top", "Gnar", "K'Sante")
    print(f"例: Gnar vs K'Sante (top) 期待 golddiff15 = {ex2:+.0f}")

    print(f"\n保存: {MODELS_DIR}/lane_stats.joblib")
