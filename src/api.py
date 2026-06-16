"""
Step 5: FastAPI 推論 API

POST /predict  → 全体勝率 + レーン別期待ゴールド差 + SHAP 上位因子
GET  /champions → チャンピオンリスト
GET  /          → フロントエンド配信
"""

import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))
from lane_stats import load_stats, lookup_gdiff

MODELS_DIR   = Path(__file__).parent.parent / "models"
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
POSITIONS    = ["top", "jng", "mid", "bot", "sup"]
CHAMP_SLOTS  = [f"blue_{p}" for p in POSITIONS] + [f"red_{p}" for p in POSITIONS]
LANE_FEATS   = [f"lane_gdiff_{p}" for p in POSITIONS]


def load_artifacts():
    model    = lgb.Booster(model_file=str(MODELS_DIR / "lgbm_model.txt"))
    encoders = joblib.load(MODELS_DIR / "encoders.joblib")
    stats    = load_stats()
    with open(MODELS_DIR / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    explainer = shap.TreeExplainer(model)
    return model, encoders, stats, meta, explainer


model, encoders, lane_stats, meta, explainer = load_artifacts()
CHAMPIONS: list[str] = meta["champions"]
MAX_PATCH_ORD: int   = meta["max_patch_ord"]


app = FastAPI(title="LoL Comp Predictor")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ── スキーマ ────────────────────────────────────────────
class CompRequest(BaseModel):
    blue: dict[str, str]   # {"top": "Gnar", "jng": "Maokai", ...}
    red:  dict[str, str]


class LaneResult(BaseModel):
    gdiff15: float         # 正 = Blue 有利
    label:   str           # "Blue有利" | "互角" | "Red有利"


class PredictResponse(BaseModel):
    blue_win_prob:   float
    red_win_prob:    float
    confidence:      str
    winner:          str
    lane_advantages: dict[str, LaneResult]
    key_factors:     list[str]


# ── ルーティング ─────────────────────────────────────────
@app.get("/")
def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/champions")
def champions():
    return {"champions": CHAMPIONS}


@app.post("/predict", response_model=PredictResponse)
def predict(req: CompRequest):
    # バリデーション
    for pos in POSITIONS:
        for side, d in [("Blue", req.blue), ("Red", req.red)]:
            if pos not in d:
                raise HTTPException(400, f"{side} の {pos} が未入力です")
            if d[pos] not in CHAMPIONS:
                raise HTTPException(400, f"不明なチャンピオン: {d[pos]}")

    # ── 特徴量構築 ──────────────────────────────────────
    row: dict = {}

    # チャンピオン（ラベルエンコード）
    for slot in CHAMP_SLOTS:
        side, pos = slot.split("_", 1)
        champ = req.blue[pos] if side == "blue" else req.red[pos]
        le = encoders[slot]
        row[f"{slot}_enc"] = int(le.transform([champ])[0]) if champ in le.classes_ else -1

    # パッチ（常に最新パッチを使用）
    row["patch_ord"] = MAX_PATCH_ORD

    # レーン期待ゴールド差
    lane_gdiffs: dict[str, float] = {}
    for pos in POSITIONS:
        gd = lookup_gdiff(lane_stats, pos, req.blue[pos], req.red[pos])
        row[f"lane_gdiff_{pos}"] = gd
        lane_gdiffs[pos] = gd

    feat_cols = [f"{c}_enc" for c in CHAMP_SLOTS] + ["patch_ord"] + LANE_FEATS
    X = pd.DataFrame([row])[feat_cols]

    # ── 予測 ────────────────────────────────────────────
    blue_prob = float(model.predict(X)[0])
    red_prob  = 1.0 - blue_prob

    diff = abs(blue_prob - 0.5)
    if diff < 0.03:
        confidence = "互角"
    elif diff < 0.08:
        confidence = "やや有利"
    elif diff < 0.13:
        confidence = "有利"
    else:
        confidence = "大幅有利"

    winner = "Blue" if blue_prob >= 0.5 else "Red"

    # ── レーン別結果 ─────────────────────────────────────
    lane_advantages: dict[str, LaneResult] = {}
    for pos in POSITIONS:
        gd = lane_gdiffs[pos]
        if gd > 200:
            label = "Blue大幅有利"
        elif gd > 60:
            label = "Blueやや有利"
        elif gd > -60:
            label = "互角"
        elif gd > -200:
            label = "Redやや有利"
        else:
            label = "Red大幅有利"
        lane_advantages[pos] = LaneResult(gdiff15=round(gd), label=label)

    # ── SHAP 説明 ─────────────────────────────────────────
    shap_vals = explainer.shap_values(X)
    if isinstance(shap_vals, list):
        sv = shap_vals[1][0]   # クラス1（Blue勝利）の SHAP
    else:
        sv = shap_vals[0]

    shap_map = dict(zip(feat_cols, sv))
    key_factors = _make_key_factors(shap_map, req, lane_gdiffs, blue_prob)

    return PredictResponse(
        blue_win_prob=round(blue_prob, 4),
        red_win_prob=round(red_prob, 4),
        confidence=confidence,
        winner=winner,
        lane_advantages=lane_advantages,
        key_factors=key_factors,
    )


def _make_key_factors(
    shap_map: dict[str, float],
    req: CompRequest,
    lane_gdiffs: dict[str, float],
    blue_prob: float,
) -> list[str]:
    """SHAP 上位の寄与を日本語テキストに変換する。"""
    POS_JA = {"top": "Top", "jng": "ジャングル", "mid": "Mid", "bot": "Bot", "sup": "サポート"}

    items: list[tuple[float, str]] = []

    # チャンピオン寄与（SHAP = 勝率全体への貢献。レーニングとは別）
    for slot in CHAMP_SLOTS:
        sv = shap_map.get(f"{slot}_enc", 0.0)
        if abs(sv) < 0.01:
            continue
        side, pos = slot.split("_", 1)
        champ = req.blue[pos] if side == "blue" else req.red[pos]
        side_ja = "Blue" if side == "blue" else "Red"
        if sv > 0:
            text = f"{champ}（{side_ja} {POS_JA[pos]}）は競技全体での勝率貢献が高い傾向"
        else:
            text = f"{champ}（{side_ja} {POS_JA[pos]}）は競技全体での勝率貢献が低い傾向"
        items.append((abs(sv), text))

    # レーン期待ゴールド差の寄与（こちらはレーニング0〜15分の相性）
    for pos in POSITIONS:
        sv = shap_map.get(f"lane_gdiff_{pos}", 0.0)
        if abs(sv) < 0.01:
            continue
        gd = lane_gdiffs[pos]
        adv_side = "Blue" if gd >= 0 else "Red"
        items.append((abs(sv), f"{POS_JA[pos]} のレーン相性は {adv_side} 有利（15分期待差 {gd:+.0f}G）"))

    # パッチ寄与
    sv_patch = shap_map.get("patch_ord", 0.0)
    if abs(sv_patch) >= 0.01:
        side_ja = "Blue" if sv_patch > 0 else "Red"
        items.append((abs(sv_patch), f"現パッチの傾向では {side_ja} が有利"))

    items.sort(key=lambda x: x[0], reverse=True)
    return [text for _, text in items[:3]]


if __name__ == "__main__":
    import os
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("api:app", host="0.0.0.0", port=port, reload=False)
