"""[전환 분석 · 6팀] 데모 서버 (FastAPI) — 세 팀 결과를 하나로 연결해 시연

    uvicorn experiment.server:app --reload --port 8000
    → http://localhost:8000/docs  (자동 API 문서·테스트 화면)
    → http://localhost:8000/      (간단한 시연 화면: 사용자 추천 + 유사 상품)

엔드포인트
  GET /models                                      사용 가능한 추천 결과 목록
  GET /recommend/{user_id}?model=ttA_test&k=12     사용자 추천 (모르는 사용자는 인기순)
  GET /similar/{item_id}?k=10                      검색팀 FAISS 유사 상품
  GET /image/{item_id}                             상품 이미지

[200명 실사용 테스트]
  GET  /test                       휴대폰용 테스트 화면 (상품 5개 선택 → 추천 12개 → 클릭·찜)
  GET  /api/onboarding             첫 화면 상품 (검색팀 onboarding_items.parquet)
  POST /api/session                무작위 참여 ID 발급
  POST /api/recommend              {anon_id, picks} → A안·B안 interleaving 12개 (출처는 서버에만 기록)
  POST /api/event                  {anon_id, item_id, event: click|like}
  로그: artifacts/logs/events.jsonl → python -m experiment.analyze_live

다른 팀 결과가 아직 없어도 돌아갑니다: recs_*.parquet가 없으면 인기순만, FAISS가 없으면 /similar만 503.
새 결과 파일이 생기면 서버를 재시작하거나 GET /reload 를 호출하세요.
"""
import json
import secrets
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from common.interfaces import Recommender, load_items  # noqa: E402

STATE = {}


def load_all():
    items = load_items().set_index("item_id")
    names = sorted(p.stem.replace("recs_", "") for p in C.ART_DIR.glob("recs_*.parquet"))
    pop = next((n for n in names if n.startswith("pop_test")), None) or next((n for n in names if n.startswith("pop")), None)
    fallback = Recommender(pop) if pop else None
    recs = {n: Recommender(n, fallback=fallback if n != pop else None) for n in names}
    try:
        from search.faiss_index import SimilarSearch
        sim = SimilarSearch("img")
    except Exception as e:  # 검색팀 인덱스가 아직 없음
        sim, STATE["sim_error"] = None, str(e)
    STATE.update(items=items, recs=recs, sim=sim, default=next(iter(n for n in names if not n.startswith("pop")), pop))
    load_live()


# ── 200명 실사용 테스트 ──────────────────────────────────────
LOG_PATH = C.ART_DIR / "logs" / "events.jsonl"
LOG_LOCK = threading.Lock()
SESSIONS = {}   # anon_id → {item_id: (source, position)}  (출처는 화면에 보내지 않음)


def load_live():
    try:
        from ranking.live import LiveRecommender
        STATE["live"] = {"A": LiveRecommender("A"), "B": LiveRecommender("B")}
        STATE.pop("live_error", None)
    except Exception as e:  # 추천팀 모델이 아직 없음
        STATE["live"], STATE["live_error"] = None, str(e)
    p = C.ART_DIR / "onboarding_items.parquet"
    STATE["onboarding"] = pd.read_parquet(p)["item_id"].tolist() if p.exists() else []


def log_event(anon_id, event, item_id=None, position=None, source=None, team=None):
    rec = {"ts": datetime.now().isoformat(timespec="seconds"), "anon_id": anon_id, "event": event,
           "item_id": item_id, "position": position, "source": source, "team": team}
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_LOCK, open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def item_card(iid):
    it = STATE["items"]
    row = it.loc[iid] if iid in it.index else None
    return {"item_id": iid, "text": None if row is None else row["text"],
            "category": None if row is None else row["category"], "image": f"/image/{iid}"}


@asynccontextmanager
async def lifespan(_app):
    load_all()
    yield


app = FastAPI(title="KKU 멀티모달 추천 데모", lifespan=lifespan)


@app.get("/users")
def users(n: int = 10, model: str | None = None):
    """시연용 예시 사용자 (해당 모델이 추천을 만든 사용자 중 앞에서 n명)."""
    r = STATE["recs"].get(model or STATE["default"])
    return {"users": sorted(r.table)[:n] if r else []}


@app.get("/reload")
def reload():
    load_all()
    return {"models": list(STATE["recs"]), "similar": STATE["sim"] is not None}


@app.get("/models")
def models():
    return {"models": list(STATE["recs"]), "default": STATE["default"], "similar_ready": STATE["sim"] is not None}


@app.get("/recommend/{user_id}")
def recommend(user_id: str, model: str | None = None, k: int = C.K):
    name = model or STATE["default"]
    if name not in STATE["recs"]:
        raise HTTPException(404, f"모델 '{name}' 없음. 사용 가능: {list(STATE['recs'])}")
    r = STATE["recs"][name]
    known = user_id in r.table
    return {"user_id": user_id, "model": name, "known_user": known,
            "items": [item_card(i) for i in r.recommend(user_id, k)]}


@app.get("/similar/{item_id}")
def similar(item_id: str, k: int = 10):
    if STATE["sim"] is None:
        raise HTTPException(503, f"검색팀 FAISS 인덱스 없음: {STATE.get('sim_error')}")
    try:
        res = STATE["sim"].search_similar(item_id, k)
    except KeyError as e:
        raise HTTPException(404, str(e))
    return {"item_id": item_id, "items": [{**item_card(i), "score": round(s, 4)} for i, s in res]}


@app.get("/image/{item_id}")
def image(item_id: str):
    it = STATE["items"]
    if item_id not in it.index:
        raise HTTPException(404)
    p = C.ROOT / it.loc[item_id, "image_path"]
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>추천 데모</title><style>
body{font-family:system-ui,sans-serif;margin:24px;background:#f6f8fb;color:#1e2430}
input,select,button{font-size:15px;padding:6px 10px;margin-right:6px}
.grid{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0 28px}
.card{background:#fff;border:1px solid #d5dbe5;border-radius:8px;width:150px;padding:6px;font-size:12px;cursor:pointer}
.card img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:4px;background:#eee}
h2{font-size:17px;margin:18px 0 4px}.muted{color:#5b6475;font-size:13px}</style>
<h1>멀티모달 추천 데모</h1>
<div><input id="u" placeholder="user_id"><select id="m"></select><button onclick="rec()">추천</button>
<span class="muted">상품 카드를 누르면 비슷한 상품(검색팀 FAISS)을 찾습니다</span>
<div class="muted" id="ex"></div></div>
<h2 id="rt"></h2><div class="grid" id="r"></div><h2 id="st"></h2><div class="grid" id="s"></div>
<script>
const card=(it,extra='')=>`<div class="card" onclick="sim('${it.item_id}')"><img src="${it.image}" onerror="this.style.visibility='hidden'">
<div><b>${it.item_id}</b>${extra}</div><div class="muted">${it.category??''}</div></div>`;
fetch('/models').then(r=>r.json()).then(j=>{m.innerHTML=j.models.map(n=>`<option ${n==j.default?'selected':''}>${n}</option>`).join('')});
fetch('/users?n=8').then(r=>r.json()).then(j=>{ex.innerHTML='예시 사용자: '+j.users.map(x=>`<a href="#" onclick="u.value='${x}';rec();return false">${x}</a>`).join(' · ')});
async function rec(){const j=await (await fetch(`/recommend/${u.value}?model=${m.value}`)).json();
 rt.textContent=j.items?`추천 (${j.model}${j.known_user?'':' · 처음 보는 사용자 → 인기순'})`:j.detail; r.innerHTML=(j.items||[]).map(it=>card(it)).join('')}
async function sim(id){const res=await fetch(`/similar/${id}`);const j=await res.json();
 st.textContent=res.ok?`${id} 와 비슷한 상품`:j.detail; s.innerHTML=(j.items||[]).map(it=>card(it,` · ${it.score}`)).join('')}
</script></html>"""


class RecReq(BaseModel):
    anon_id: str
    picks: list[str]


class EventReq(BaseModel):
    anon_id: str
    item_id: str
    event: str


@app.get("/api/onboarding")
def onboarding():
    if not STATE["onboarding"]:
        raise HTTPException(503, "검색팀 onboarding_items.parquet 없음 → python -m search.onboarding")
    return {"items": [item_card(i) for i in STATE["onboarding"]]}


@app.post("/api/session")
def session():
    anon = secrets.token_hex(3)
    SESSIONS[anon] = {}
    log_event(anon, "session")
    return {"anon_id": anon}


@app.post("/api/recommend")
def recommend_live(req: RecReq, k: int = C.K):
    from experiment.interleaving import team_draft
    if STATE["live"] is None:
        raise HTTPException(503, f"추천팀 실사용 모델 없음: {STATE.get('live_error')}")
    if req.anon_id not in SESSIONS:
        raise HTTPException(404, "세션 없음 — /api/session 먼저")
    for i in req.picks:
        log_event(req.anon_id, "pick", i)
    a = STATE["live"]["A"].recommend_from_items(req.picks, k)
    b = STATE["live"]["B"].recommend_from_items(req.picks, k)
    rng = np.random.default_rng(int(req.anon_id, 16))
    mixed = team_draft(a, b, k, rng)
    in_a, in_b = set(a), set(b)
    SESSIONS[req.anon_id] = {}
    for pos, (iid, team) in enumerate(mixed, 1):
        src = "both" if (iid in in_a and iid in in_b) else team   # 양쪽 다 추천한 상품은 승부에서 제외
        SESSIONS[req.anon_id][iid] = (src, pos, team)
        log_event(req.anon_id, "impression", iid, pos, src, team)
    return {"items": [item_card(i) for i, _ in mixed]}


@app.post("/api/event")
def event(req: EventReq):
    if req.event not in ("click", "like"):
        raise HTTPException(400, "event는 click 또는 like")
    src, pos, team = SESSIONS.get(req.anon_id, {}).get(req.item_id, (None, None, None))
    if src is None:
        raise HTTPException(404, "이 사용자에게 노출되지 않은 상품")
    log_event(req.anon_id, req.event, req.item_id, pos, src, team)
    return {"ok": True}


TEST_PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>추천 실험</title><style>
body{font-family:system-ui,sans-serif;margin:0;padding:16px;background:#f6f8fb;color:#1e2430;max-width:720px;margin:auto}
h1{font-size:19px}.muted{color:#5b6475;font-size:13px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.card{background:#fff;border:2px solid #d5dbe5;border-radius:10px;padding:4px;font-size:11px;position:relative}
.card img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px;background:#eee;display:block}
.card.on{border-color:#2e6db4;box-shadow:0 0 0 2px #2e6db455}
.row{display:flex;gap:4px;margin-top:4px}.row button{flex:1;font-size:12px;padding:6px 0;border:1px solid #c9d1dd;border-radius:6px;background:#fff}
.row button.done{background:#2e6db4;color:#fff;border-color:#2e6db4}
.go{width:100%;font-size:16px;padding:12px;margin:14px 0;border:0;border-radius:10px;background:#1f3864;color:#fff;position:sticky;bottom:10px;box-shadow:0 4px 14px #0003}
.go:disabled{background:#9aa6b8}.notice{background:#fff;border:1px solid #d5dbe5;border-radius:10px;padding:10px;font-size:13px;margin-bottom:12px}
</style>
<h1>추천 실험에 참여해 주셔서 감사합니다</h1>
<div class="notice">이 실험은 상품 추천 방식 비교를 위한 것입니다. 이름·학번 등 개인정보는 받지 않으며,
무작위 참여 번호와 <b>고른 상품·클릭·찜 기록만</b> 저장합니다. 언제든 창을 닫아 중단할 수 있습니다.</div>
<div id="step1"><p><b>1단계.</b> 마음에 드는 상품을 <b>5개</b> 골라 주세요 <span id="cnt" class="muted">(0/5)</span></p>
<div class="grid" id="ob"></div><button class="go" id="go" disabled onclick="rec()">추천 받기</button></div>
<div id="step2" style="display:none"><p><b>2단계.</b> 추천 상품입니다. 궁금한 상품은 <b>보기</b>, 갖고 싶은 상품은 <b>찜</b>을 눌러 주세요.</p>
<div class="grid" id="rs"></div><p class="muted" id="thx"></p></div>
<script>
let anon=null,picks=new Set();
const post=(u,b)=>fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}).then(r=>r.json());
post('/api/session',{}).then(j=>anon=j.anon_id);
fetch('/api/onboarding').then(r=>r.json()).then(j=>{ob.innerHTML=(j.items||[]).map(it=>
 `<div class="card" id="o${it.item_id}" onclick="tog('${it.item_id}')"><img src="${it.image}"><div>${it.category??''}</div></div>`).join('')||j.detail});
function tog(id){const el=document.getElementById('o'+id);
 if(picks.has(id)){picks.delete(id);el.classList.remove('on')}else if(picks.size<5){picks.add(id);el.classList.add('on')}
 cnt.textContent=`(${picks.size}/5)`;go.disabled=picks.size!==5}
async function rec(){go.disabled=true;const j=await post('/api/recommend',{anon_id:anon,picks:[...picks]});
 if(!j.items){alert(j.detail);go.disabled=false;return}
 step1.style.display='none';step2.style.display='block';
 rs.innerHTML=j.items.map(it=>`<div class="card"><img src="${it.image}"><div>${it.category??''}</div>
 <div class="row"><button onclick="ev(this,'${it.item_id}','click')">보기</button><button onclick="ev(this,'${it.item_id}','like')">찜</button></div></div>`).join('')}
function ev(btn,id,e){if(btn.classList.contains('done'))return;btn.classList.add('done');
 post('/api/event',{anon_id:anon,item_id:id,event:e});thx.textContent='기록되었습니다. 마음껏 둘러보신 뒤 창을 닫으셔도 됩니다.'}
</script></html>"""


@app.get("/test", response_class=HTMLResponse)
def test_page():
    return TEST_PAGE


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
