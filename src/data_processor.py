"""
Oracle's ElixirのCSVデータを読み込み、ML用の特徴量を生成する。

各ゲームをBlue/Redサイドのチャンピオン5体 + 勝敗として表現する。
特徴量: ポジション別にチャンピオンをone-hotエンコード
  - blue_top_<champ>, blue_jng_<champ>, ..., red_sup_<champ>
"""

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
POSITIONS = ["top", "jng", "mid", "bot", "sup"]
SIDES = ["Blue", "Red"]


def load_raw_data() -> pd.DataFrame:
    csv_files = sorted(glob.glob(str(DATA_DIR / "*.csv")))
    frames = []
    for f in csv_files:
        df = pd.read_csv(f, low_memory=False)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def extract_compositions(df: pd.DataFrame) -> pd.DataFrame:
    """
    各ゲームのチャンピオン構成と勝敗を抽出する。

    Returns DataFrame with columns:
        gameid, blue_top, blue_jng, blue_mid, blue_bot, blue_sup,
        red_top, red_jng, red_mid, red_bot, red_sup, blue_win
    """
    player_rows = df[df["position"].isin(POSITIONS)].copy()
    player_rows["position"] = player_rows["position"].str.lower()
    player_rows["champion"] = player_rows["champion"].str.strip()

    player_rows = player_rows.dropna(subset=["champion", "result"])
    player_rows = player_rows[player_rows["champion"] != ""]

    records = []
    for gameid, game in player_rows.groupby("gameid"):
        blue = game[game["side"] == "Blue"]
        red = game[game["side"] == "Red"]

        if len(blue) != 5 or len(red) != 5:
            continue

        blue_picks = blue.set_index("position")["champion"]
        red_picks = red.set_index("position")["champion"]

        if not all(pos in blue_picks.index for pos in POSITIONS):
            continue
        if not all(pos in red_picks.index for pos in POSITIONS):
            continue

        blue_result = blue["result"].iloc[0]
        if blue_result not in (0, 1):
            continue

        date_val = blue["date"].iloc[0] if "date" in blue.columns else None

        records.append({
            "gameid": gameid,
            "date": date_val,
            "blue_top": blue_picks["top"],
            "blue_jng": blue_picks["jng"],
            "blue_mid": blue_picks["mid"],
            "blue_bot": blue_picks["bot"],
            "blue_sup": blue_picks["sup"],
            "red_top": red_picks["top"],
            "red_jng": red_picks["jng"],
            "red_mid": red_picks["mid"],
            "red_bot": red_picks["bot"],
            "red_sup": red_picks["sup"],
            "blue_win": int(blue_result),
        })

    return pd.DataFrame(records)


def get_all_champions(comp_df: pd.DataFrame) -> list[str]:
    champ_cols = [c for c in comp_df.columns if c not in ("gameid", "blue_win", "date")]
    champs = set()
    for col in champ_cols:
        champs.update(comp_df[col].dropna().unique())
    return sorted(champs)


def build_feature_matrix(comp_df: pd.DataFrame, champions: list[str]) -> np.ndarray:
    """
    ポジション別one-hot特徴量を構築する。
    features: [blue_top_A, blue_top_B, ..., red_sup_Z]
    """
    champ_idx = {c: i for i, c in enumerate(champions)}
    n_champs = len(champions)
    n_slots = len(SIDES) * len(POSITIONS)  # 10
    X = np.zeros((len(comp_df), n_slots * n_champs), dtype=np.float32)

    slot_cols = [
        ("Blue", "top"), ("Blue", "jng"), ("Blue", "mid"), ("Blue", "bot"), ("Blue", "sup"),
        ("Red", "top"), ("Red", "jng"), ("Red", "mid"), ("Red", "bot"), ("Red", "sup"),
    ]
    col_names = [
        "blue_top", "blue_jng", "blue_mid", "blue_bot", "blue_sup",
        "red_top", "red_jng", "red_mid", "red_bot", "red_sup",
    ]

    for row_idx, (_, row) in enumerate(comp_df.iterrows()):
        for slot_idx, col in enumerate(col_names):
            champ = row[col]
            if champ in champ_idx:
                feat_idx = slot_idx * n_champs + champ_idx[champ]
                X[row_idx, feat_idx] = 1.0

    return X


def get_feature_names(champions: list[str]) -> list[str]:
    names = []
    for slot in ["blue_top", "blue_jng", "blue_mid", "blue_bot", "blue_sup",
                 "red_top", "red_jng", "red_mid", "red_bot", "red_sup"]:
        for champ in champions:
            names.append(f"{slot}_{champ}")
    return names


if __name__ == "__main__":
    print("CSVを読み込み中...")
    raw = load_raw_data()
    print(f"  総行数: {len(raw):,}")

    print("構成データを抽出中...")
    comp = extract_compositions(raw)
    print(f"  有効ゲーム数: {len(comp):,}")
    print(f"  Blue勝率: {comp['blue_win'].mean():.3f}")

    champs = get_all_champions(comp)
    print(f"  ユニークチャンピオン数: {len(champs)}")
    print("\nサンプル:")
    print(comp.head(3).to_string())
