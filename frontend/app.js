const DD_VERSION = "14.24.1";
const DD_BASE    = `https://ddragon.leagueoflegends.com/cdn/${DD_VERSION}/img/champion`;

const DD_NAME_MAP = {
  "Aurelion Sol": "AurelionSol", "Bel'Veth": "Belveth",
  "Cho'Gath": "Chogath", "Dr. Mundo": "DrMundo",
  "Jarvan IV": "JarvanIV", "Kai'Sa": "Kaisa",
  "Kha'Zix": "Khazix", "K'Sante": "KSante",
  "Kog'Maw": "KogMaw", "Lee Sin": "LeeSin",
  "Master Yi": "MasterYi", "Miss Fortune": "MissFortune",
  "Nunu & Willump": "Nunu", "Rek'Sai": "RekSai",
  "Renata Glasc": "Renata", "Tahm Kench": "TahmKench",
  "Twisted Fate": "TwistedFate", "Vel'Koz": "Velkoz",
  "Wukong": "MonkeyKing", "Xin Zhao": "XinZhao",
};

const POSITIONS   = ["top", "jng", "mid", "bot", "sup"];
const POS_LABEL   = { top: "Top", jng: "JNG", mid: "Mid", bot: "Bot", sup: "SUP" };

let championsEn = [];
let championsJa = [];
const selections = { blue: {}, red: {} };

function getDDName(en) {
  return DD_NAME_MAP[en] || en.replace(/[^a-zA-Z0-9]/g, "");
}

// ── 初期化 ────────────────────────────────────────────
async function init() {
  const data = await (await fetch("/champions")).json();
  championsEn = data.champions;
  championsJa = (typeof EN_TO_JA !== "undefined")
    ? championsEn.map(e => EN_TO_JA[e] || e)
    : [...championsEn];

  buildSlots("blue");
  buildSlots("red");
}

function buildSlots(side) {
  const container = document.getElementById(`slots-${side}`);
  container.innerHTML = "";
  for (const pos of POSITIONS) {
    const slot = document.createElement("div");
    slot.className = "slot";
    slot.dataset.side = side;
    slot.dataset.pos  = pos;
    slot.innerHTML = `
      <label>${POS_LABEL[pos]}</label>
      <div class="champ-input-wrap">
        <input type="text" placeholder="名前を入力" autocomplete="off">
        <ul class="autocomplete-list hidden"></ul>
      </div>
      <div class="champ-icon"><span class="icon-placeholder">?</span></div>`;
    setupSlot(slot, side, pos);
    container.appendChild(slot);
  }
}

function setupSlot(slot, side, pos) {
  const input   = slot.querySelector("input");
  const list    = slot.querySelector(".autocomplete-list");
  const iconDiv = slot.querySelector(".champ-icon");

  input.addEventListener("input", () => {
    const matches = getMatches(input.value);
    matches.length ? renderList(list, matches, idx => selectChamp(side, pos, idx, input, iconDiv, list))
                   : hideList(list);
  });
  input.addEventListener("keydown", e => { if (e.key === "Escape") hideList(list); });
  document.addEventListener("click", e => { if (!slot.contains(e.target)) hideList(list); });
}

function getMatches(query) {
  const q = query.trim().toLowerCase();
  if (!q) return [];
  return championsEn
    .map((en, i) => ({ i, en, ja: championsJa[i] }))
    .filter(({ en, ja }) => ja.toLowerCase().includes(q) || en.toLowerCase().includes(q))
    .slice(0, 10)
    .map(({ i }) => i);
}

function renderList(list, indices, onSelect) {
  list.innerHTML = "";
  indices.forEach(idx => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="ja">${championsJa[idx]}</span><span class="en">${championsEn[idx]}</span>`;
    li.addEventListener("mousedown", e => { e.preventDefault(); onSelect(idx); });
    list.appendChild(li);
  });
  list.classList.remove("hidden");
}

function hideList(list) { list.classList.add("hidden"); }

function selectChamp(side, pos, idx, input, iconDiv, list) {
  const en = championsEn[idx];
  const ja = championsJa[idx];
  selections[side][pos] = en;
  input.value = ja;
  input.classList.remove("invalid");
  input.classList.add("valid");
  hideList(list);

  const img = document.createElement("img");
  img.src = `${DD_BASE}/${getDDName(en)}.png`;
  img.alt = ja;
  img.onerror = () => { iconDiv.innerHTML = '<span class="icon-placeholder">?</span>'; };
  iconDiv.innerHTML = "";
  iconDiv.appendChild(img);

  updateBtn();
}

function updateBtn() {
  const ok = POSITIONS.every(p => selections.blue[p] && selections.red[p]);
  document.getElementById("predict-btn").disabled = !ok;
}

// ── 予測 ──────────────────────────────────────────────
document.getElementById("predict-btn").addEventListener("click", async () => {
  const btn = document.getElementById("predict-btn");
  btn.textContent = "予測中...";
  btn.disabled = true;
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ blue: selections.blue, red: selections.red }),
    });
    if (!res.ok) { alert("エラー: " + (await res.json()).detail); return; }
    showResult(await res.json());
  } catch (e) {
    alert("通信エラー: " + e.message);
  } finally {
    btn.textContent = "予測する";
    btn.disabled = false;
  }
});

function showResult(data) {
  const bp = data.blue_win_prob;
  const rp = data.red_win_prob;

  document.getElementById("bar-blue").style.width = `${bp * 100}%`;
  document.getElementById("bar-red").style.width  = `${rp * 100}%`;
  document.getElementById("prob-blue").textContent = `Blue ${(bp * 100).toFixed(1)}%`;
  document.getElementById("prob-red").textContent  = `${(rp * 100).toFixed(1)}% Red`;

  const verdict = document.getElementById("verdict");
  verdict.textContent = `${data.winner} Side が${data.confidence}`;
  verdict.style.color = data.winner === "Blue" ? "var(--blue)" : "var(--red)";

  renderLanes(data.lane_advantages);
  renderFactors(data.key_factors);

  document.getElementById("result-area").classList.remove("hidden");
}

// MAX_GDIFF: バーを100%にする基準値（ゴールド差）
const MAX_GDIFF = 400;

function renderLanes(lanes) {
  const container = document.getElementById("lane-rows");
  container.innerHTML = "";
  for (const pos of POSITIONS) {
    const { gdiff15, label } = lanes[pos];
    const clamped = Math.max(-MAX_GDIFF, Math.min(MAX_GDIFF, gdiff15));
    // 中央からどちらに何%伸びるか
    const pct  = Math.abs(clamped) / MAX_GDIFF * 50;
    const isBlue = clamped >= 0;

    const row = document.createElement("div");
    row.className = "lane-row";

    const fill = document.createElement("div");
    fill.className   = "lane-bar-fill";
    fill.style.width = `${pct}%`;
    if (isBlue) {
      fill.style.background = "var(--blue)";
      fill.style.right      = "50%";
      fill.style.left       = "auto";
    } else {
      fill.style.background = "var(--red)";
      fill.style.left       = "50%";
      fill.style.right      = "auto";
    }

    const bg = document.createElement("div");
    bg.className = "lane-bar-bg";
    // 中央線（参考用）
    bg.style.position = "relative";
    bg.appendChild(fill);

    const gdClass = clamped > 30 ? "blue" : clamped < -30 ? "red" : "even";
    const gdText  = clamped === 0 ? "±0" : `${clamped > 0 ? "+" : ""}${Math.round(clamped)}`;

    row.innerHTML = `<div class="lane-name">${POS_LABEL[pos]}</div>`;
    row.appendChild(bg);
    row.innerHTML += `<div class="lane-gdiff ${gdClass}">${gdText}G</div>`;
    // bg を正しい位置に挿入
    row.insertBefore(bg, row.children[1]);

    container.appendChild(row);
  }
}

function renderFactors(factors) {
  const ul = document.getElementById("key-factors");
  ul.innerHTML = "";
  factors.forEach(f => {
    const li = document.createElement("li");
    li.textContent = f;
    ul.appendChild(li);
  });
}

// ── リセット ──────────────────────────────────────────
document.getElementById("reset-btn").addEventListener("click", () => {
  selections.blue = {};
  selections.red  = {};
  document.querySelectorAll(".slot input").forEach(inp => {
    inp.value = "";
    inp.classList.remove("valid", "invalid");
  });
  document.querySelectorAll(".champ-icon").forEach(div => {
    div.innerHTML = '<span class="icon-placeholder">?</span>';
  });
  document.getElementById("result-area").classList.add("hidden");
  document.getElementById("predict-btn").disabled = true;
});

init();
