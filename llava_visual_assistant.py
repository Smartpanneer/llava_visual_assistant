"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   LLaVA Visual Learning Assistant  ·  Single-File  ·  FastAPI Edition      ║
║   Stack : FastAPI + Uvicorn  ·  LLaVA-1.5-7B  ·  Vanilla HTML/CSS/JS      ║
╚══════════════════════════════════════════════════════════════════════════════╝

Run:
    pip install fastapi uvicorn transformers accelerate bitsandbytes pillow torch
    python llava_visual_assistant.py

Then open:  http://localhost:8000
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import re, json, time, base64, io, traceback
from contextlib import asynccontextmanager
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    BitsAndBytesConfig,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
MODEL_NAME             = "llava-hf/llava-1.5-7b-hf"
DEVICE                 = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW_TOKENS_EXPLAIN = 512
MAX_NEW_TOKENS_QUIZ    = 900

# ─────────────────────────────────────────────────────────────────────────────
# MODEL  (loaded once on startup)
# ─────────────────────────────────────────────────────────────────────────────
_model     = None
_processor = None

def load_model():
    global _model, _processor
    if _model is not None:
        return
    print(f"[INFO] Loading LLaVA on {DEVICE} ...")
    _processor = AutoProcessor.from_pretrained(MODEL_NAME)
    if DEVICE == "cuda":
        _model = LlavaForConditionalGeneration.from_pretrained(
            MODEL_NAME,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            ),
            device_map="cuda", low_cpu_mem_usage=True,
        )
    else:
        _model = LlavaForConditionalGeneration.from_pretrained(
            MODEL_NAME, torch_dtype=torch.float32,
            device_map="cpu", low_cpu_mem_usage=True,
        )
    _model.eval()
    print("[INFO] Model ready.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield

# ─────────────────────────────────────────────────────────────────────────────
# PROMPT BUILDERS
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_BASE = (
    "You are an expert visual AI tutor. Analyse images accurately and educationally.\n"
    "RULES: Be factual. Never hallucinate. Flag unclear images. "
    "Add medical disclaimer for clinical images. Keep language clear."
)
DIFF_MAP = {
    "easy":   "Simple language for a beginner (age 12-14). No jargon.",
    "medium": "Moderately technical for a high-school or college student.",
    "hard":   "Advanced technical language for an expert or researcher.",
}

def prompt_explain(user_prompt: str, difficulty: str) -> str:
    level = DIFF_MAP.get(difficulty.lower(), DIFF_MAP["medium"])
    return (
        f"USER: <image>\n{SYSTEM_BASE}\n\nDIFFICULTY: {difficulty} -- {level}\n\n"
        f"TASK: {user_prompt}\n\n"
        "Structure your response as:\n"
        "1. **Overview** -- What you see\n"
        "2. **Details** -- Key features / patterns\n"
        "3. **Key Takeaways** -- 2-3 points\n\nASSISTANT:"
    )

def prompt_quiz(difficulty: str, n: int = 4) -> str:
    level = DIFF_MAP.get(difficulty.lower(), DIFF_MAP["medium"])
    return (
        f"USER: <image>\n{SYSTEM_BASE}\n\n"
        f"TASK: Generate exactly {n} MCQs from this image. DIFFICULTY: {difficulty} -- {level}.\n\n"
        'Return ONLY valid JSON:\n'
        '{"topic":"...","questions":[{"id":1,"question":"...","options":{"A":"...","B":"...","C":"...","D":"..."},'
        '"correct_answer":"A","explanation":"..."}]}\n\nASSISTANT:'
    )

# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
def run_inference(image: Image.Image, prompt: str, max_tokens: int, temperature: float) -> str:
    inputs = _processor(images=image, text=prompt, return_tensors="pt")
    if DEVICE == "cuda":
        inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in inputs.items()}
    kwargs = dict(max_new_tokens=max_tokens, do_sample=(temperature > 0.01))
    if temperature > 0.01:
        kwargs["temperature"] = temperature
    t0 = time.time()
    with torch.no_grad():
        ids = _model.generate(**inputs, **kwargs)
    print(f"[INFO] {time.time()-t0:.1f}s")
    text = _processor.decode(ids[0], skip_special_tokens=True)
    return text.split("ASSISTANT:")[-1].strip() if "ASSISTANT:" in text else text.strip()

def parse_json(raw: str) -> Optional[dict]:
    for fn in [
        lambda t: json.loads(t.strip()),
        lambda t: json.loads(t[t.find("{"):t.rfind("}")+1]),
        lambda t: json.loads(re.sub(r"```(?:json)?", "", t).strip()),
    ]:
        try:
            return fn(raw)
        except Exception:
            pass
    return None

# ─────────────────────────────────────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="LLaVA Visual Learning Assistant", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class ExplainRequest(BaseModel):
    image_b64: str
    prompt: str
    difficulty: str = "medium"
    temperature: float = 0.2

class QuizRequest(BaseModel):
    image_b64: str
    difficulty: str = "medium"
    temperature: float = 0.2

class SubmitRequest(BaseModel):
    mcq_data: dict
    answers: dict

def decode_image(b64: str) -> Image.Image:
    data = base64.b64decode(b64.split(",")[-1])
    return Image.open(io.BytesIO(data)).convert("RGB").resize((512, 512))

MEDICAL_KW = ["x-ray","mri","ct scan","ecg","echocardiogram","ultrasound",
              "biopsy","pathology","anatomy","xray"]

@app.post("/api/explain")
async def api_explain(req: ExplainRequest):
    try:
        img    = decode_image(req.image_b64)
        result = run_inference(img, prompt_explain(req.prompt, req.difficulty),
                               MAX_NEW_TOKENS_EXPLAIN, req.temperature)
        lower  = result.lower() + req.prompt.lower()
        if any(kw in lower for kw in MEDICAL_KW):
            result += "\n\n---\nEducational use only -- not a clinical diagnosis."
        return {"ok": True, "result": result}
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

@app.post("/api/quiz/generate")
async def api_quiz_generate(req: QuizRequest):
    try:
        img      = decode_image(req.image_b64)
        raw      = run_inference(img, prompt_quiz(req.difficulty),
                                 MAX_NEW_TOKENS_QUIZ, req.temperature)
        mcq_data = parse_json(raw)
        if not mcq_data or "questions" not in mcq_data:
            return JSONResponse({"ok": False, "error": "Could not parse quiz JSON.",
                                 "raw": raw}, status_code=422)
        return {"ok": True, "mcq_data": mcq_data}
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

@app.post("/api/quiz/submit")
async def api_quiz_submit(req: SubmitRequest):
    questions = req.mcq_data.get("questions", [])
    correct_cnt, feedback = 0, []
    for q in questions:
        qid      = str(q["id"])
        correct  = q["correct_answer"].upper()
        selected = req.answers.get(qid, "").upper()
        is_right = selected == correct
        if is_right:
            correct_cnt += 1
        feedback.append({
            "id": q["id"], "question": q["question"],
            "your_answer": selected or "--",
            "correct": correct, "is_correct": is_right,
            "explanation": q.get("explanation", ""),
        })
    pct = round((correct_cnt / len(questions)) * 100) if questions else 0
    if pct == 100:   sug = "Trophy! Perfect score -- you have mastered this topic."
    elif pct >= 75:  sug = "Great job! Review your misses to reach 100%."
    elif pct >= 50:  sug = "Good effort! Re-read the Explain section and retry."
    else:            sug = "Try Explain mode first, then attempt the quiz again."
    return {"ok": True, "score": correct_cnt, "total": len(questions),
            "percentage": pct, "feedback": feedback, "suggestion": sug}

# ─────────────────────────────────────────────────────────────────────────────
# FRONT-END
# ─────────────────────────────────────────────────────────────────────────────
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LLaVA Visual Learning Assistant</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&family=DM+Serif+Display:ital@0;1&display=swap" rel="stylesheet">
<style>
:root {
  --bg:#080b12; --surface:#0f1219; --surface2:#161b26; --surface3:#1d2535;
  --border:rgba(255,255,255,0.07); --border2:rgba(255,255,255,0.12);
  --accent:#6c7ef8; --accent-h:#8b9bff; --green:#34d399; --amber:#f59e0b;
  --red:#f87171; --text:#e2e8f6; --muted:#64748b; --muted2:#94a3b8;
  --font:'DM Sans',sans-serif; --serif:'DM Serif Display',serif;
  --r:14px; --r-sm:8px; --shadow:0 20px 60px rgba(0,0,0,0.55);
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{font-family:var(--font);background:var(--bg);color:var(--text);min-height:100vh;line-height:1.6;-webkit-font-smoothing:antialiased}
::-webkit-scrollbar{width:5px}
::-webkit-scrollbar-track{background:var(--bg)}
::-webkit-scrollbar-thumb{background:rgba(255,255,255,0.12);border-radius:99px}
.app{display:grid;grid-template-rows:auto 1fr auto;min-height:100vh;max-width:1360px;margin:0 auto;padding:0 24px 60px}

/* HEADER */
header{position:relative;overflow:hidden;border-radius:0 0 24px 24px;padding:52px 48px 44px;margin-bottom:36px;text-align:center;background:linear-gradient(160deg,#0e1120 0%,#111523 60%,#0a0e1a 100%);border:1px solid var(--border);border-top:none}
header::before{content:'';position:absolute;inset:0;background:radial-gradient(ellipse 70% 90% at 15% 60%,rgba(108,126,248,0.18) 0%,transparent 65%),radial-gradient(ellipse 55% 70% at 85% 20%,rgba(167,139,250,0.13) 0%,transparent 60%),radial-gradient(ellipse 40% 55% at 55% 100%,rgba(52,211,153,0.09) 0%,transparent 55%);pointer-events:none}
.hbadge{display:inline-flex;align-items:center;gap:6px;background:rgba(108,126,248,0.15);border:1px solid rgba(108,126,248,0.30);border-radius:100px;font-size:11px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:#a5b4fc;padding:5px 16px;margin-bottom:20px}
header h1{font-family:var(--serif);font-size:clamp(2rem,5vw,3.2rem);background:linear-gradient(135deg,#dde4ff 0%,#a5b4fc 35%,#818cf8 60%,#34d399 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;letter-spacing:-0.01em;line-height:1.1;margin-bottom:12px}
header p{font-size:1rem;color:var(--muted2);font-weight:400}
.hpills{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin-top:20px}
.hpill{background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.09);border-radius:100px;padding:5px 14px;font-size:12px;color:var(--muted);font-weight:500}

/* BODY */
.body{display:grid;grid-template-columns:300px 1fr;gap:20px;align-items:start}
@media(max-width:860px){.body{grid-template-columns:1fr}}

/* CARD */
.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--r);overflow:hidden}
.card-hdr{padding:14px 18px;border-bottom:1px solid var(--border);font-size:11px;font-weight:700;letter-spacing:.10em;text-transform:uppercase;color:var(--muted);display:flex;align-items:center;gap:7px}
.card-body{padding:18px}

/* SIDEBAR */
.sidebar{display:flex;flex-direction:column;gap:16px}

/* DROP ZONE */
#drop-zone{border:2px dashed rgba(108,126,248,0.30);border-radius:var(--r-sm);background:rgba(108,126,248,0.04);min-height:200px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;cursor:pointer;transition:all .25s;position:relative;overflow:hidden}
#drop-zone:hover,#drop-zone.over{border-color:rgba(108,126,248,0.65);background:rgba(108,126,248,0.09);transform:scale(1.01)}
#drop-zone .dz-icon{font-size:32px;opacity:.5;transition:.25s}
#drop-zone:hover .dz-icon{opacity:.85}
#drop-zone p{font-size:13px;color:var(--muted);font-weight:500;text-align:center;padding:0 16px}
#drop-zone input{position:absolute;inset:0;opacity:0;cursor:pointer}
#preview{width:100%;border-radius:var(--r-sm);display:none;object-fit:cover;max-height:220px}
#drop-zone.has-image .dz-icon,#drop-zone.has-image p{display:none}
#drop-zone.has-image{padding:0;border-style:solid}

/* FIELD */
.flabel{font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin-bottom:8px;display:block}

/* PILLS */
.pill-group{display:flex;gap:6px;flex-wrap:wrap}
.pill-btn{padding:6px 16px;border-radius:100px;font-size:13px;font-weight:600;background:var(--surface2);border:1.5px solid var(--border);color:var(--muted2);cursor:pointer;transition:all .2s;font-family:var(--font)}
.pill-btn:hover{border-color:var(--accent);color:#c7d2fe}
.pill-btn.active{background:rgba(108,126,248,0.18);border-color:var(--accent);color:#c7d2fe}

/* RANGE */
input[type=range]{-webkit-appearance:none;width:100%;height:4px;background:linear-gradient(to right,var(--accent) 0%,var(--accent) var(--pct,20%),var(--surface3) var(--pct,20%),var(--surface3) 100%);border-radius:99px;cursor:pointer;outline:none}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:16px;height:16px;border-radius:50%;background:#fff;box-shadow:0 0 0 3px rgba(108,126,248,0.35);transition:.15s}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.2)}
.rlabels{display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-top:6px}

/* QUICK CHIPS sidebar */
.qpgrid{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.qpchip{background:var(--surface2);border:1px solid var(--border);border-radius:var(--r-sm);padding:8px 10px;font-size:12px;font-weight:600;color:var(--muted2);cursor:pointer;transition:all .2s;text-align:left;font-family:var(--font);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.qpchip:hover{background:rgba(108,126,248,0.14);border-color:rgba(108,126,248,0.45);color:#a5b4fc;transform:translateY(-1px);box-shadow:0 4px 16px rgba(108,126,248,0.18)}

/* TABS */
.tab-bar{display:flex;background:var(--surface2);border-bottom:1px solid var(--border);padding:0 4px}
.tab-btn{padding:14px 20px;font-size:13px;font-weight:600;color:var(--muted);border:none;background:none;border-bottom:2px solid transparent;cursor:pointer;transition:all .2s;font-family:var(--font);white-space:nowrap}
.tab-btn:hover{color:var(--text)}
.tab-btn.active{color:#a5b4fc;border-bottom-color:#a5b4fc}
.tab-content{display:none;padding:24px}
.tab-content.active{display:block}

/* TEXTAREA */
.fgroup{margin-bottom:18px}
textarea,input[type=text]{width:100%;background:var(--surface2);border:1px solid var(--border);border-radius:var(--r-sm);color:var(--text);font-family:var(--font);font-size:14px;padding:12px 14px;resize:vertical;transition:border-color .2s,box-shadow .2s;outline:none}
textarea{min-height:90px}
textarea:focus,input:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(108,126,248,0.15)}
textarea::placeholder,input::placeholder{color:var(--muted);font-size:13px}

/* TAB CHIPS */
.tchips{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:18px}
.tchip{background:var(--surface3);border:1px solid var(--border);border-radius:100px;padding:5px 13px;font-size:12px;font-weight:600;color:var(--muted2);cursor:pointer;transition:all .2s;font-family:var(--font)}
.tchip:hover{background:rgba(108,126,248,0.12);border-color:var(--accent);color:#a5b4fc}

/* BUTTONS */
.btn{width:100%;padding:13px;border-radius:var(--r-sm);font-family:var(--font);font-size:14px;font-weight:700;letter-spacing:.02em;border:none;cursor:pointer;transition:all .25s;display:flex;align-items:center;justify-content:center;gap:8px}
.btn-primary{background:linear-gradient(135deg,#4f5ef0 0%,#7c3aed 100%);color:#fff;box-shadow:0 4px 20px rgba(108,126,248,0.38)}
.btn-primary:hover{transform:translateY(-2px);box-shadow:0 8px 28px rgba(108,126,248,0.55);filter:brightness(1.08)}
.btn-primary:active{transform:translateY(0)}
.btn-primary:disabled{opacity:.45;cursor:not-allowed;transform:none;box-shadow:none}
.btn-secondary{background:linear-gradient(135deg,#059669 0%,#0d9488 100%);color:#fff;box-shadow:0 4px 18px rgba(16,185,129,0.30)}
.btn-secondary:hover{transform:translateY(-2px);box-shadow:0 8px 24px rgba(16,185,129,0.45)}
.btn-secondary:disabled{opacity:.45;cursor:not-allowed;transform:none;box-shadow:none}

/* STATUS */
.status{font-size:13px;font-weight:500;color:var(--muted2);min-height:22px;margin:10px 0;display:flex;align-items:center;gap:7px}
.status.ok{color:var(--green)} .status.err{color:var(--red)} .status.loading{color:var(--accent)}

/* SPINNER */
@keyframes spin{to{transform:rotate(360deg)}}
.spinner{width:16px;height:16px;border:2px solid rgba(108,126,248,0.25);border-top-color:var(--accent);border-radius:50%;animation:spin .8s linear infinite;flex-shrink:0}

/* RESULT */
.result-box{background:var(--surface2);border:1px solid var(--border);border-radius:var(--r);padding:20px 22px;font-size:14.5px;line-height:1.75;color:var(--text);font-family:var(--font);min-height:100px;white-space:pre-wrap;word-break:break-word}
.result-box:empty::before{content:'Your result will appear here...';color:var(--muted);font-style:italic}
.result-box strong{color:#c7d2fe}
.result-box h1,.result-box h2,.result-box h3{font-family:var(--serif);color:var(--text);margin:16px 0 8px;line-height:1.2}
.result-box hr{border:none;border-top:1px solid var(--border);margin:16px 0}

/* INFO BANNER */
.infobanner{background:rgba(108,126,248,0.08);border:1px solid rgba(108,126,248,0.20);border-radius:10px;padding:13px 17px;font-size:13.5px;color:var(--muted2);margin-bottom:18px}
.infobanner strong{color:#a5b4fc}

/* MCQ */
.mcq-card{background:var(--surface2);border:1px solid var(--border);border-radius:var(--r);padding:18px 20px;margin-bottom:12px;transition:border-color .2s}
.mcq-card:hover{border-color:rgba(108,126,248,0.35)}
.mcq-question{font-size:14px;font-weight:600;color:var(--text);margin-bottom:12px;line-height:1.5}
.mcq-options{display:grid;grid-template-columns:1fr 1fr;gap:6px}
@media(max-width:500px){.mcq-options{grid-template-columns:1fr}}
.mcq-opt{display:flex;align-items:center;gap:9px;background:var(--surface3);border:1.5px solid var(--border);border-radius:var(--r-sm);padding:9px 13px;cursor:pointer;transition:all .2s}
.mcq-opt:hover{border-color:var(--accent);background:rgba(108,126,248,0.10)}
.mcq-opt.selected{border-color:var(--accent);background:rgba(108,126,248,0.18)}
.mcq-opt.correct{border-color:var(--green);background:rgba(52,211,153,0.14)}
.mcq-opt.wrong{border-color:var(--red);background:rgba(248,113,113,0.12)}
.mcq-opt input[type=radio]{accent-color:var(--accent);width:15px;height:15px;flex-shrink:0;cursor:pointer}
.mcq-opt label{font-size:13.5px;cursor:pointer;color:var(--muted2);transition:color .2s}
.mcq-opt.selected label,.mcq-opt.correct label{color:var(--text)}
.okey{font-size:11px;font-weight:800;letter-spacing:.06em;background:rgba(108,126,248,0.20);color:var(--accent);border-radius:5px;padding:2px 6px;flex-shrink:0}
.mcq-opt.correct .okey{background:rgba(52,211,153,0.20);color:var(--green)}
.mcq-opt.wrong .okey{background:rgba(248,113,113,0.20);color:var(--red)}

/* SCORE */
.score-hdr{background:linear-gradient(135deg,rgba(52,211,153,0.10),rgba(16,185,129,0.06));border:1px solid rgba(52,211,153,0.22);border-radius:var(--r);padding:20px 24px;margin-bottom:16px}
.score-big{font-size:2.5rem;font-family:var(--serif);font-weight:700;color:var(--green);line-height:1}
.score-sub{font-size:14px;color:var(--muted2);margin-top:6px}
.bar-track{background:var(--surface3);border-radius:99px;height:8px;overflow:hidden;margin:12px 0 4px}
.bar-fill{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--green),#0ea5e9);transition:width 1s cubic-bezier(.4,0,.2,1)}
.suggestion{font-size:14px;color:var(--muted2);margin-top:8px}
.fb-card{background:var(--surface2);border:1px solid var(--border);border-radius:var(--r);padding:16px 18px;margin-bottom:10px}
.fb-hdr{display:flex;align-items:flex-start;gap:10px;margin-bottom:8px}
.fb-icon{font-size:18px;flex-shrink:0;margin-top:1px}
.fb-q{font-size:14px;font-weight:600;color:var(--text)}
.fb-meta{font-size:13px;color:var(--muted2);margin-top:6px}
.fb-meta .c{color:var(--green);font-weight:700}
.fb-meta .w{color:var(--red);font-weight:700}
.fb-exp{font-size:13px;color:var(--muted);font-style:italic;margin-top:6px;border-top:1px solid var(--border);padding-top:6px}

/* ABOUT */
.about-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(175px,1fr));gap:12px;margin:20px 0}
.acard{background:var(--surface2);border:1px solid var(--border);border-radius:var(--r-sm);padding:16px}
.acard .ai{font-size:22px;margin-bottom:8px}
.acard .al{font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin-bottom:4px}
.acard .av{font-size:13.5px;font-weight:600;color:var(--text)}
.fgrid{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin:12px 0}
.fi{font-size:13.5px;color:var(--muted2)}
.warnbox{background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.25);border-radius:10px;padding:14px 18px;font-size:13px;color:#d97706;margin-top:18px}

/* FOOTER */
footer{text-align:center;padding-top:32px;font-size:13px;color:var(--muted);border-top:1px solid var(--border);margin-top:40px}

/* ANIM */
@keyframes fadeUp{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
.afu{animation:fadeUp .4s ease both}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.5}}
.pulse{animation:pulse 1.6s ease infinite}

/* TOAST */
#toast{position:fixed;bottom:28px;right:28px;z-index:9999;background:var(--surface);border:1px solid var(--border2);border-radius:12px;padding:13px 20px;font-size:13.5px;font-weight:600;box-shadow:var(--shadow);display:none;align-items:center;gap:10px;max-width:340px;animation:fadeUp .3s ease}
</style>
</head>
<body>
<div class="app">

<header>
  <div class="hbadge">&#10022; AI-Powered Vision</div>
  <h1>LLaVA Visual Learning Assistant</h1>
  <p>Upload any image &middot; Get instant AI explanations &middot; Take adaptive quizzes &middot; Track your score</p>
  <div class="hpills">
    <span class="hpill">&#128248; Any image type</span>
    <span class="hpill">&#127919; Adaptive difficulty</span>
    <span class="hpill">&#127942; Live scoring</span>
    <span class="hpill">&#128300; Medical-safe</span>
    <span class="hpill">&#9889; LLaVA-1.5-7B</span>
  </div>
</header>

<div class="body">
  <aside class="sidebar">

    <div class="card">
      <div class="card-hdr">&#128247; Upload Image</div>
      <div class="card-body">
        <div id="drop-zone">
          <input type="file" id="file-input" accept="image/*">
          <img id="preview" alt="preview">
          <span class="dz-icon">&#128193;</span>
          <p>Drop an image here<br>or click to browse</p>
        </div>
        <p id="file-name" style="font-size:12px;color:var(--muted);margin-top:8px;text-align:center"></p>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">&#9881; Settings</div>
      <div class="card-body">
        <div class="fgroup">
          <span class="flabel">Difficulty Level</span>
          <div class="pill-group" id="diff-group">
            <button class="pill-btn" data-val="easy">Easy</button>
            <button class="pill-btn active" data-val="medium">Medium</button>
            <button class="pill-btn" data-val="hard">Hard</button>
          </div>
        </div>
        <div class="fgroup" style="margin-bottom:0">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
            <span class="flabel" style="margin:0">&#127777; Creativity</span>
            <span id="temp-val" style="font-size:13px;font-weight:600;color:var(--accent)">0.2</span>
          </div>
          <input type="range" id="temperature" min="0" max="1" step="0.05" value="0.2" style="--pct:20%">
          <div class="rlabels"><span>Precise</span><span>Creative</span></div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">&#128161; Quick Prompts</div>
      <div class="card-body">
        <div class="qpgrid">
          <button class="qpchip" data-prompt="Explain what you see in this image in detail.">&#128269; Explain</button>
          <button class="qpchip" data-prompt="Summarise the key information shown in this image concisely.">&#128203; Summarise</button>
          <button class="qpchip" data-prompt="List the 5 most important key points or concepts visible in this image.">&#128273; Key Points</button>
          <button class="qpchip" data-prompt="Analyse any medical or anatomical features visible. Educational use only.">&#127973; Medical</button>
          <button class="qpchip" data-prompt="Identify and label all distinct objects or components visible in the image." style="grid-column:1/-1">&#128208; Identify Objects</button>
        </div>
      </div>
    </div>

  </aside>

  <main class="card">
    <div class="tab-bar">
      <button class="tab-btn active" data-tab="explain">&#128214; Explain &amp; Analyse</button>
      <button class="tab-btn" data-tab="quiz">&#127919; Quiz Mode</button>
      <button class="tab-btn" data-tab="about">&#8505; About</button>
    </div>

    <!-- EXPLAIN TAB -->
    <div class="tab-content active" id="tab-explain">
      <div class="fgroup">
        <label class="flabel" for="prompt-input">Your Question / Prompt</label>
        <textarea id="prompt-input" placeholder="e.g. What type of cell is shown? Describe the key structures and their functions."></textarea>
      </div>
      <div class="tchips" id="explain-chips">
        <button class="tchip" data-prompt="Explain what you see in this image in detail.">&#128269; Explain</button>
        <button class="tchip" data-prompt="Summarise the key information shown in this image concisely.">&#128203; Summarise</button>
        <button class="tchip" data-prompt="List the 5 most important key points or concepts visible.">&#128273; Key Points</button>
        <button class="tchip" data-prompt="Analyse any medical or anatomical features visible. Educational use only.">&#127973; Medical Analysis</button>
        <button class="tchip" data-prompt="Identify and label all distinct objects or components visible.">&#128208; Identify Objects</button>
      </div>
      <button class="btn btn-primary" id="explain-btn" disabled>
        <span>&#128640; Generate Explanation</span>
      </button>
      <div class="status" id="explain-status"></div>
      <div style="margin-top:4px">
        <span class="flabel">&#128196; Explanation</span>
        <div class="result-box afu" id="explain-output"></div>
      </div>
    </div>

    <!-- QUIZ TAB -->
    <div class="tab-content" id="tab-quiz">
      <div class="infobanner">
        Upload an image, select difficulty, then hit <strong>Generate Quiz</strong>.
        Answer all 4 questions and submit to see your score with detailed feedback.
      </div>
      <button class="btn btn-primary" id="quiz-gen-btn" disabled>
        <span>&#9889; Generate Quiz Questions</span>
      </button>
      <div class="status" id="quiz-status"></div>
      <div id="quiz-questions" style="display:none;margin-top:20px"></div>
      <button class="btn btn-secondary" id="quiz-submit-btn" style="display:none;margin-top:4px" disabled>
        <span>&#9989; Submit Answers &amp; See Results</span>
      </button>
      <div id="quiz-results" style="display:none;margin-top:20px"></div>
    </div>

    <!-- ABOUT TAB -->
    <div class="tab-content" id="tab-about">
      <h2 style="font-family:var(--serif);font-size:1.7rem;background:linear-gradient(135deg,#dde4ff,#a5b4fc,#34d399);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin-bottom:6px">LLaVA Visual Learning Assistant</h2>
      <p style="color:var(--muted);font-size:14px;margin-bottom:24px">An AI-powered educational tool combining vision and language understanding via LLaVA-1.5-7B.</p>
      <span class="flabel">Supported Image Types</span>
      <div class="about-grid">
        <div class="acard"><div class="ai">&#128218;</div><div class="al">Educational</div><div class="av">Textbooks, diagrams, charts</div></div>
        <div class="acard"><div class="ai">&#128300;</div><div class="al">Scientific</div><div class="av">Microscopy, lab setups, anatomy</div></div>
        <div class="acard"><div class="ai">&#127973;</div><div class="al">Medical (edu)</div><div class="av">X-rays, MRI, ECG scans</div></div>
        <div class="acard"><div class="ai">&#128221;</div><div class="al">Notes</div><div class="av">Handwriting, whiteboards</div></div>
        <div class="acard"><div class="ai">&#128444;</div><div class="al">General</div><div class="av">Objects, scenes, artwork</div></div>
        <div class="acard"><div class="ai">&#129302;</div><div class="al">Model</div><div class="av">LLaVA-1.5-7B &middot; 4-bit NF4</div></div>
      </div>
      <span class="flabel" style="margin-top:8px">Features</span>
      <div class="fgrid">
        <div class="fi">&#9989; Free-form Q&amp;A</div><div class="fi">&#9989; Smart quick prompts</div>
        <div class="fi">&#9989; Easy / Medium / Hard</div><div class="fi">&#9989; MCQ quiz generation</div>
        <div class="fi">&#9989; Live scoring</div><div class="fi">&#9989; Per-question feedback</div>
        <div class="fi">&#9989; Medical disclaimer</div><div class="fi">&#9989; Creativity slider</div>
      </div>
      <div class="warnbox">&#9888;&#65039; <strong>Medical Disclaimer:</strong> All medical image analysis is for <em>educational purposes only</em> and does not constitute a clinical diagnosis. Always consult a qualified medical professional.</div>
      <p style="margin-top:18px;font-size:12px;color:var(--muted)">Built with &#10084;&#65039; &middot; LLaVA-1.5-7B (HuggingFace) &middot; FastAPI &middot; Vanilla JS</p>
    </div>
  </main>
</div>

<footer>Built with &#10084;&#65039; using LLaVA-1.5-7B + FastAPI &nbsp;&middot;&nbsp; For educational use only</footer>
</div>

<div id="toast"></div>

<script>
const state = { imageB64:null, difficulty:'medium', temperature:0.2, mcqData:null, answers:{} };
const $=id=>document.getElementById(id), qs=sel=>document.querySelector(sel);

function toast(msg,type='ok'){
  const el=$('toast');
  el.innerHTML=(type==='ok'?'&#9989;':type==='err'?'&#10060;':'&#8505;&#65039;')+' '+msg;
  el.style.display='flex';
  el.style.color=type==='ok'?'var(--green)':type==='err'?'var(--red)':'var(--accent)';
  clearTimeout(toast._t);
  toast._t=setTimeout(()=>el.style.display='none',3200);
}
function setStatus(el,msg,type=''){
  el.className='status'+(type?' '+type:'');
  el.innerHTML=type==='loading'?`<span class="spinner"></span><span>${msg}</span>`:msg;
}
function renderMd(t){
  return t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
   .replace(/\\*\\*(.+?)\\*\\*/g,'<strong>$1</strong>').replace(/\\*(.+?)\\*/g,'<em>$1</em>')
   .replace(/^### (.+)$/gm,'<h3>$1</h3>').replace(/^## (.+)$/gm,'<h2>$1</h2>')
   .replace(/^# (.+)$/gm,'<h1>$1</h1>').replace(/^---$/gm,'<hr>').replace(/\\n/g,'<br>');
}
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
function updateBtns(){$('explain-btn').disabled=!state.imageB64;$('quiz-gen-btn').disabled=!state.imageB64}

// TABS
document.querySelectorAll('.tab-btn').forEach(b=>{
  b.addEventListener('click',()=>{
    document.querySelectorAll('.tab-btn').forEach(x=>x.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(x=>x.classList.remove('active'));
    b.classList.add('active');
    $('tab-'+b.dataset.tab).classList.add('active');
  });
});

// IMAGE UPLOAD
function loadImage(file){
  if(!file||!file.type.startsWith('image/')){toast('Please select an image file.','err');return}
  const r=new FileReader();
  r.onload=e=>{
    state.imageB64=e.target.result;
    const pr=$('preview'),dz=$('drop-zone');
    pr.src=e.target.result;pr.style.display='block';
    dz.classList.add('has-image');
    $('file-name').textContent=file.name;
    updateBtns();toast('Image loaded — ready to go!');
  };
  r.readAsDataURL(file);
}
$('file-input').addEventListener('change',e=>loadImage(e.target.files[0]));
const dz=$('drop-zone');
dz.addEventListener('dragover',e=>{e.preventDefault();dz.classList.add('over')});
dz.addEventListener('dragleave',()=>dz.classList.remove('over'));
dz.addEventListener('drop',e=>{e.preventDefault();dz.classList.remove('over');loadImage(e.dataTransfer.files[0])});
document.addEventListener('paste',e=>{
  for(const item of(e.clipboardData?.items||[])){
    if(item.type.startsWith('image/')){loadImage(item.getAsFile());break}
  }
});

// DIFFICULTY
document.querySelectorAll('#diff-group .pill-btn').forEach(b=>{
  b.addEventListener('click',()=>{
    document.querySelectorAll('#diff-group .pill-btn').forEach(x=>x.classList.remove('active'));
    b.classList.add('active');state.difficulty=b.dataset.val;
  });
});

// TEMPERATURE
const slider=$('temperature');
function updateTemp(){
  state.temperature=parseFloat(slider.value);
  $('temp-val').textContent=state.temperature.toFixed(2);
  slider.style.setProperty('--pct',(state.temperature*100)+'%');
}
slider.addEventListener('input',updateTemp);updateTemp();

// QUICK CHIPS
function wireChips(sel){
  document.querySelectorAll(sel).forEach(c=>c.addEventListener('click',()=>{
    $('prompt-input').value=c.dataset.prompt;$('prompt-input').focus();
  }));
}
wireChips('.qpchip');wireChips('.tchip');

// EXPLAIN
$('explain-btn').addEventListener('click',async()=>{
  if(!state.imageB64){toast('Upload an image first.','err');return}
  const prompt=$('prompt-input').value.trim()||'Explain what you see in this image in detail.';
  const btn=$('explain-btn'),status=$('explain-status'),output=$('explain-output');
  btn.disabled=true;btn.innerHTML='<span class="spinner"></span><span>Generating...</span>';
  setStatus(status,'Sending to LLaVA model...','loading');output.textContent='';
  try{
    const res=await fetch('/api/explain',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({image_b64:state.imageB64,prompt,difficulty:state.difficulty,temperature:state.temperature})});
    const data=await res.json();
    if(data.ok){output.innerHTML=renderMd(data.result);setStatus(status,'&#9989; Explanation generated!','ok');toast('Explanation ready!')}
    else{output.textContent='Error: '+(data.error||'Unknown error');setStatus(status,'Error','err');toast(data.error||'Failed','err')}
  }catch(e){output.textContent='Network error: '+e.message;setStatus(status,'Network error','err')}
  finally{btn.disabled=false;btn.innerHTML='<span>&#128640; Generate Explanation</span>'}
});

// QUIZ GENERATE
$('quiz-gen-btn').addEventListener('click',async()=>{
  if(!state.imageB64){toast('Upload an image first.','err');return}
  const btn=$('quiz-gen-btn'),status=$('quiz-status');
  btn.disabled=true;btn.innerHTML='<span class="spinner"></span><span>Generating questions...</span>';
  setStatus(status,'Asking LLaVA to create quiz questions...','loading');
  $('quiz-questions').style.display='none';$('quiz-submit-btn').style.display='none';
  $('quiz-results').style.display='none';state.mcqData=null;state.answers={};
  try{
    const res=await fetch('/api/quiz/generate',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({image_b64:state.imageB64,difficulty:state.difficulty,temperature:state.temperature})});
    const data=await res.json();
    if(data.ok){
      state.mcqData=data.mcq_data;renderQuestions(data.mcq_data);
      setStatus(status,'&#9989; '+data.mcq_data.questions.length+' questions on: '+(data.mcq_data.topic||'this image'),'ok');
      toast('Quiz ready! Answer all questions.');
    }else{setStatus(status,'Error: '+(data.error||'Failed'),'err');toast(data.error||'Failed','err')}
  }catch(e){setStatus(status,'Network error: '+e.message,'err');toast('Network error','err')}
  finally{btn.disabled=false;btn.innerHTML='<span>&#9889; Generate Quiz Questions</span>'}
});

function renderQuestions(mcqData){
  const qs=mcqData.questions||[];
  $('quiz-questions').innerHTML=qs.map(q=>`
    <div class="mcq-card afu" id="qcard-${q.id}">
      <div class="mcq-question">Q${q.id}: ${esc(q.question)}</div>
      <div class="mcq-options" id="opts-${q.id}">
        ${Object.entries(q.options).map(([k,v])=>`
          <div class="mcq-opt" id="opt-${q.id}-${k}" onclick="pick(${q.id},'${k}')">
            <input type="radio" name="q${q.id}" id="r-${q.id}-${k}" value="${k}">
            <span class="okey">${k}</span>
            <label for="r-${q.id}-${k}">${esc(v)}</label>
          </div>`).join('')}
      </div>
    </div>`).join('');
  $('quiz-questions').style.display='block';
  $('quiz-submit-btn').style.display='block';$('quiz-submit-btn').disabled=true;
  checkAnswered();
}

function pick(qid,key){
  document.querySelectorAll('#opts-'+qid+' .mcq-opt').forEach(o=>o.classList.remove('selected'));
  const o=$('opt-'+qid+'-'+key);
  if(o){o.classList.add('selected');o.querySelector('input').checked=true}
  state.answers[String(qid)]=key;checkAnswered();
}

function checkAnswered(){
  if(!state.mcqData)return;
  const total=state.mcqData.questions.length,done=Object.keys(state.answers).length;
  $('quiz-submit-btn').disabled=done<total;
  const lbl=done===total?'&#9989; Submit Answers &amp; See Results':`&#9989; Submit (${done}/${total} answered)`;
  $('quiz-submit-btn').querySelector('span').innerHTML=lbl;
}

// QUIZ SUBMIT
$('quiz-submit-btn').addEventListener('click',async()=>{
  if(!state.mcqData)return;
  const btn=$('quiz-submit-btn');
  btn.disabled=true;btn.innerHTML='<span class="spinner"></span><span>Scoring...</span>';
  try{
    const res=await fetch('/api/quiz/submit',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({mcq_data:state.mcqData,answers:state.answers})});
    const data=await res.json();
    if(data.ok){highlightAnswers(data.feedback);renderResults(data);toast('Score: '+data.percentage+'% — '+data.score+'/'+data.total+' correct')}
    else{toast(data.error||'Submit failed','err');btn.disabled=false}
  }catch(e){toast('Network error','err');btn.disabled=false}
  finally{btn.innerHTML='<span>&#9989; Submitted</span>'}
});

function highlightAnswers(feedback){
  feedback.forEach(fb=>{
    document.querySelectorAll('#opts-'+fb.id+' .mcq-opt').forEach(o=>{
      const k=o.id.split('-').pop();
      if(k===fb.correct)o.classList.add('correct');
      else if(k===fb.your_answer&&!fb.is_correct)o.classList.add('wrong');
      o.style.pointerEvents='none';
    });
  });
}

function renderResults(data){
  $('quiz-results').innerHTML=`
    <div class="score-hdr afu">
      <div class="score-big">${data.percentage}%</div>
      <div class="score-sub">${data.score} out of ${data.total} correct</div>
      <div class="bar-track"><div class="bar-fill" style="width:0%" id="sbar"></div></div>
      <div class="suggestion">${esc(data.suggestion)}</div>
    </div>
    <span class="flabel">&#128221; Question Review</span>
    ${data.feedback.map(fb=>`
      <div class="fb-card afu">
        <div class="fb-hdr">
          <span class="fb-icon">${fb.is_correct?'&#9989;':'&#10060;'}</span>
          <div class="fb-q">Q${fb.id}: ${esc(fb.question)}</div>
        </div>
        <div class="fb-meta">
          Your answer: <span class="${fb.is_correct?'c':'w'}">${fb.your_answer}</span>
          &nbsp;&middot;&nbsp; Correct: <span class="c">${fb.correct}</span>
        </div>
        ${!fb.is_correct&&fb.explanation?`<div class="fb-exp">&#128161; ${esc(fb.explanation)}</div>`:''}
      </div>`).join('')}`;
  $('quiz-results').style.display='block';
  requestAnimationFrame(()=>setTimeout(()=>$('sbar').style.width=data.percentage+'%',100));
  $('quiz-results').scrollIntoView({behavior:'smooth',block:'start'});
}
</script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    return HTMLResponse(content=HTML_PAGE)

# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("llava_visual_assistant:app", host="0.0.0.0", port=8000, reload=False)
