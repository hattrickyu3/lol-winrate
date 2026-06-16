"""
Step 1: CSV読み込みと整形（12行/試合 → 1行/試合）

出力: data/processed/games.parquet
列:
  gameid, date, patch, patch_ord (パッチ通し番号),
  blue_top, blue_jng, blue_mid, blue_bot, blue_sup,
  red_top,  red_jng,  red_mid,  red_bot,  red_sup,
  blue_top_gdiff15, blue_jng_gdiff15, blue_mid_gdiff15,
  blue_bot_gdiff15, blue_sup_gdiff15,
  blue_top_xpdiff15, blue_jng_xpdiff15, blue_mid_xpdiff15,
  blue_bot_xpdiff15, blue_sup_xpdiff15,
  blue_win

注意:
  - datacompleteness == "complete" のみ使用
  - 当面は 2024〜2025 のデータを主軸（2026は除外）
"""

import glob
from pathlib import Path

import pandas as pd

DATA_DIR   = Path(__file__).parent.parent / "data" / "raw"
OUT_DIR    = Path(__file__).parent.parent / "data" / "processed"
POSITIONS  = ["top", "jng", "mid", "bot", "sup"]
USE_YEARS  = {2024, 2025}       # 2026は一部ドラフトデータが不正確なため除外


def load_raw() -> pd.DataFrame:
    files = sorted(glob.glob(str(DATA_DIR / "*.csv")))
    frames = []
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        # year列がなければファイル名から補完
        if "year" not in df.columns:
            year = int(Path(f).stem[:4])
            df["year"] = year
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    print(f"[load]  総行数: {len(raw):,}  列数: {len(raw.columns)}")
    return raw


def filter_player_rows(raw: pd.DataFrame) -> pd.DataFrame:
    pos_lower = [p.lower() for p in POSITIONS]
    df = raw[
        (raw["datacompleteness"] == "complete") &
        (raw["position"].str.lower().isin(pos_lower)) &
        (raw["year"].isin(USE_YEARS))
    ].copy()
    df["position"] = df["position"].str.lower()
    df["champion"]  = df["champion"].astype(str).str.strip()
    df = df.dropna(subset=["champion", "result", "patch"])
    df = df[df["champion"] != ""]
    print(f"[filter] 選手行数: {len(df):,}  対象年: {sorted(USE_YEARS)}")
    return df


def parse_patch_ordinal(patches: pd.Series) -> pd.Series:
    """
    パッチ値（float: 14.01, 14.10→14.1 など）を通し番号に変換する。
    float でのソートは LoL パッチ体系（.01〜.24）で正しく機能する。
    """
    unique_sorted = sorted(set(patches.dropna()))
    rank = {v: i for i, v in enumerate(unique_sorted)}
    return patches.map(lambda x: rank.get(x, -1)).fillna(-1).astype(int)


def extract_games(df: pd.DataFrame) -> pd.DataFrame:
    records = []

    for gameid, game in df.groupby("gameid"):
        blue = game[game["side"] == "Blue"]
        red  = game[game["side"] == "Red"]

        if len(blue) != 5 or len(red) != 5:
            continue

        bp = blue.set_index("position")["champion"]
        rp = red.set_index("position")["champion"]

        if not all(p in bp.index for p in POSITIONS):
            continue
        if not all(p in rp.index for p in POSITIONS):
            continue

        blue_result = blue["result"].iloc[0]
        if blue_result not in (0, 1):
            continue

        row: dict = {
            "gameid":   gameid,
            "date":     blue["date"].iloc[0],
            "patch":    blue["patch"].iloc[0],
            "blue_win": int(blue_result),
        }

        for pos in POSITIONS:
            row[f"blue_{pos}"] = bp[pos]
            row[f"red_{pos}"]  = rp[pos]

        # レーン別ゴールド差・経験値差（ブルー視点。正=ブルー有利）
        blue_by_pos = blue.set_index("position")
        for pos in POSITIONS:
            if pos not in blue_by_pos.index:
                row[f"blue_{pos}_gdiff15"]   = None
                row[f"blue_{pos}_xpdiff15"]  = None
                continue
            p_row = blue_by_pos.loc[pos]
            row[f"blue_{pos}_gdiff15"]  = _safe_float(p_row.get("golddiffat15"))
            row[f"blue_{pos}_xpdiff15"] = _safe_float(p_row.get("xpdiffat15"))

        records.append(row)

    games = pd.DataFrame(records)
    return games


def _safe_float(val) -> float | None:
    try:
        f = float(val)
        return f if f == f else None   # NaN check
    except (TypeError, ValueError):
        return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw   = load_raw()
    df    = filter_player_rows(raw)
    games = extract_games(df)

    # パッチ通し番号を付与
    games["patch_ord"] = parse_patch_ordinal(games["patch"])

    # 日付型に変換
    games["date"] = pd.to_datetime(games["date"], errors="coerce")

    games = games.sort_values("date").reset_index(drop=True)

    print(f"\n[result] 試合数: {len(games):,}")
    print(f"         Blue勝率: {games['blue_win'].mean():.3f}")
    print(f"         ユニークチャンピオン: {_count_unique_champs(games)}")
    print(f"         パッチ範囲: {games['patch'].min()} 〜 {games['patch'].max()}")
    print(f"         期間: {games['date'].min().date()} 〜 {games['date'].max().date()}")

    # golddiffat15 カバー率（データ品質確認）
    gdiff_cover = games["blue_top_gdiff15"].notna().mean()
    print(f"         golddiffat15 カバー率: {gdiff_cover:.1%}")

    out_path = OUT_DIR / "games.parquet"
    games.to_parquet(out_path, index=False)
    print(f"\n[saved]  {out_path}")
    print("\n列一覧:")
    print(games.dtypes.to_string())


def _count_unique_champs(games: pd.DataFrame) -> int:
    champ_cols = [c for c in games.columns
                  if c.startswith(("blue_", "red_")) and "_gdiff" not in c and "_xpdiff" not in c]
    champs = set()
    for col in champ_cols:
        champs.update(games[col].dropna().unique())
    return len(champs)


if __name__ == "__main__":
    main()
