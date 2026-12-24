import html
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# --- Konfigurasi Halaman ---
st.set_page_config(
    page_title="AI Quest RPG - Modul 6",
    page_icon="👾",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR = Path("models")


# ==================== INISIALISASI SESSION STATE ====================
def init_session_state():
    defaults = {
        "active_page": "arena",        # arena | info_img | info_txt | info_tab
        "arena_stage": "img",          # img | txt | tab
        "player_exp": 0,
        "tested_models": set(),
        "battle_log": [],
        "grandmaster_celebrated": False,
        "text_input_box": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def go_to_page(page_name: str):
    st.session_state.active_page = page_name


def go_to_arena(stage_name: str):
    st.session_state.active_page = "arena"
    st.session_state.arena_stage = stage_name


def record_prediction(model_key: str, stage_label: str, result_text: str, confidence: float):
    st.session_state.player_exp += 25
    st.session_state.tested_models.add(model_key)
    st.session_state.battle_log.insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "stage": stage_label,
            "result": result_text,
            "conf": f"{confidence:.1f}%",
        },
    )
    st.session_state.battle_log = st.session_state.battle_log[:5]


def get_player_rank(exp: int) -> tuple[int, int, str]:
    level = (exp // 50) + 1
    progress = (exp % 50) * 2  # 0..100%
    ranks = [
        "NOVICE EXPLORER",
        "DATA APPRENTICE",
        "MODEL TACTICIAN",
        "AI PALADIN",
        "GRAND ORACLE",
    ]
    rank_name = ranks[min(level - 1, len(ranks) - 1)]
    return level, progress, rank_name


# ==================== UTILITAS HTML & PIXEL ART SVG ====================
def render_html(raw_html: str):
    compact = re.sub(r"\n\s+", "", raw_html).strip()
    st.markdown(compact, unsafe_allow_html=True)


SVG_COIN = """
<svg width="22" height="22" viewBox="0 0 12 12" shape-rendering="crispEdges" style="vertical-align:middle;">
  <rect x="3" y="1" width="6" height="10" fill="#5c3a00"/>
  <rect x="1" y="3" width="10" height="6" fill="#5c3a00"/>
  <rect x="2" y="2" width="8" height="8" fill="#5c3a00"/>
  <rect x="3" y="2" width="6" height="8" fill="#ffd700"/>
  <rect x="2" y="3" width="8" height="6" fill="#ffd700"/>
  <rect x="3" y="3" width="2" height="2" fill="#fff7b2"/>
  <rect x="5" y="4" width="2" height="4" fill="#c97a00"/>
</svg>
"""

SVG_HEART = """
<svg width="22" height="22" viewBox="0 0 11 10" shape-rendering="crispEdges" style="vertical-align:middle;">
  <rect x="2" y="0" width="3" height="1" fill="#000"/>
  <rect x="6" y="0" width="3" height="1" fill="#000"/>
  <rect x="1" y="1" width="4" height="1" fill="#ff3b5c"/>
  <rect x="6" y="1" width="4" height="1" fill="#ff3b5c"/>
  <rect x="0" y="2" width="11" height="3" fill="#ff3b5c"/>
  <rect x="1" y="5" width="9" height="1" fill="#ff3b5c"/>
  <rect x="2" y="6" width="7" height="1" fill="#e01e37"/>
  <rect x="3" y="7" width="5" height="1" fill="#e01e37"/>
  <rect x="4" y="8" width="3" height="1" fill="#b5172c"/>
  <rect x="5" y="9" width="1" height="1" fill="#000"/>
  <rect x="2" y="2" width="2" height="1" fill="#ffd6de"/>
</svg>
"""

SVG_HEART_EMPTY = """
<svg width="22" height="22" viewBox="0 0 11 10" shape-rendering="crispEdges" style="vertical-align:middle;opacity:0.35;">
  <rect x="1" y="1" width="4" height="1" fill="#64748b"/>
  <rect x="6" y="1" width="4" height="1" fill="#64748b"/>
  <rect x="0" y="2" width="11" height="3" fill="#475569"/>
  <rect x="1" y="5" width="9" height="1" fill="#475569"/>
  <rect x="2" y="6" width="7" height="1" fill="#334155"/>
  <rect x="3" y="7" width="5" height="1" fill="#334155"/>
  <rect x="4" y="8" width="3" height="1" fill="#1e293b"/>
</svg>
"""

SVG_SWORD = """
<svg width="22" height="22" viewBox="0 0 12 12" shape-rendering="crispEdges" style="vertical-align:middle;">
  <rect x="9" y="1" width="2" height="2" fill="#e2e8f0"/>
  <rect x="8" y="2" width="2" height="2" fill="#cbd5e1"/>
  <rect x="7" y="3" width="2" height="2" fill="#e2e8f0"/>
  <rect x="6" y="4" width="2" height="2" fill="#cbd5e1"/>
  <rect x="5" y="5" width="2" height="2" fill="#94a3b8"/>
  <rect x="3" y="5" width="2" height="2" fill="#ffd700"/>
  <rect x="5" y="7" width="2" height="2" fill="#ffd700"/>
  <rect x="4" y="6" width="2" height="2" fill="#f59e0b"/>
  <rect x="2" y="8" width="2" height="2" fill="#8b5a2b"/>
  <rect x="1" y="9" width="2" height="2" fill="#ffd700"/>
</svg>
"""

SVG_SCROLL = """
<svg width="22" height="22" viewBox="0 0 12 12" shape-rendering="crispEdges" style="vertical-align:middle;">
  <rect x="2" y="1" width="8" height="2" fill="#d97706"/>
  <rect x="3" y="3" width="6" height="6" fill="#fef3c7"/>
  <rect x="4" y="4" width="4" height="1" fill="#1e293b"/>
  <rect x="4" y="6" width="3" height="1" fill="#1e293b"/>
  <rect x="2" y="9" width="8" height="2" fill="#d97706"/>
</svg>
"""

SVG_TROPHY = """
<svg width="22" height="22" viewBox="0 0 12 12" shape-rendering="crispEdges" style="vertical-align:middle;">
  <rect x="3" y="1" width="6" height="5" fill="#ffd700"/>
  <rect x="1" y="2" width="2" height="3" fill="#f59e0b"/>
  <rect x="9" y="2" width="2" height="3" fill="#f59e0b"/>
  <rect x="4" y="2" width="2" height="2" fill="#fff7b2"/>
  <rect x="4" y="6" width="4" height="1" fill="#d97706"/>
  <rect x="5" y="7" width="2" height="2" fill="#ffd700"/>
  <rect x="3" y="9" width="6" height="2" fill="#b45309"/>
</svg>
"""

SVG_ORACLE_AVATAR = """
<svg width="58" height="58" viewBox="0 0 16 16" shape-rendering="crispEdges" style="display:block;">
  <rect x="0" y="0" width="16" height="16" fill="#0d132b"/>
  <rect x="7" y="1" width="2" height="1" fill="#ffd700"/>
  <rect x="6" y="2" width="4" height="1" fill="#4f46e5"/>
  <rect x="5" y="3" width="6" height="2" fill="#4f46e5"/>
  <rect x="3" y="5" width="10" height="1" fill="#ffd700"/>
  <rect x="4" y="6" width="8" height="6" fill="#1e293b"/>
  <rect x="5" y="7" width="6" height="4" fill="#0f172a"/>
  <rect x="5" y="8" width="2" height="2" fill="#38bdf8"/>
  <rect x="9" y="8" width="2" height="2" fill="#38bdf8"/>
  <rect x="5" y="8" width="1" height="1" fill="#e0f2fe"/>
  <rect x="9" y="8" width="1" height="1" fill="#e0f2fe"/>
  <rect x="3" y="12" width="10" height="4" fill="#4338ca"/>
  <rect x="6" y="12" width="4" height="4" fill="#ffd700"/>
  <rect x="7" y="13" width="2" height="2" fill="#ef4444"/>
</svg>
"""

SVG_HERO_KNIGHT = """
<svg width="128" height="128" viewBox="0 0 16 16" shape-rendering="crispEdges" style="display:block;margin:0 auto;">
  <rect x="0" y="0" width="16" height="16" fill="#0b132b"/>
  <rect x="6" y="1" width="4" height="1" fill="#38e54d"/>
  <rect x="5" y="2" width="6" height="1" fill="#22c55e"/>
  <rect x="4" y="3" width="8" height="6" fill="#cbd5e1"/>
  <rect x="5" y="4" width="6" height="4" fill="#94a3b8"/>
  <rect x="5" y="5" width="6" height="2" fill="#0f172a"/>
  <rect x="6" y="5" width="1" height="2" fill="#38e54d"/>
  <rect x="9" y="5" width="1" height="2" fill="#38e54d"/>
  <rect x="3" y="9" width="10" height="6" fill="#475569"/>
  <rect x="5" y="10" width="6" height="4" fill="#38e54d"/>
  <rect x="7" y="10" width="2" height="4" fill="#ffd700"/>
  <rect x="13" y="4" width="1" height="8" fill="#e2e8f0"/>
  <rect x="12" y="10" width="3" height="1" fill="#ffd700"/>
  <rect x="13" y="11" width="1" height="2" fill="#92400e"/>
</svg>
"""

SVG_HERO_MAGE = """
<svg width="128" height="128" viewBox="0 0 16 16" shape-rendering="crispEdges" style="display:block;margin:0 auto;">
  <rect x="0" y="0" width="16" height="16" fill="#0b132b"/>
  <rect x="7" y="1" width="2" height="1" fill="#38bdf8"/>
  <rect x="6" y="2" width="4" height="2" fill="#1d4ed8"/>
  <rect x="4" y="4" width="8" height="2" fill="#2563eb"/>
  <rect x="2" y="6" width="12" height="1" fill="#ffd700"/>
  <rect x="4" y="7" width="8" height="4" fill="#0f172a"/>
  <rect x="5" y="8" width="2" height="2" fill="#38bdf8"/>
  <rect x="9" y="8" width="2" height="2" fill="#38bdf8"/>
  <rect x="3" y="11" width="10" height="5" fill="#1e40af"/>
  <rect x="6" y="11" width="4" height="5" fill="#38bdf8"/>
  <rect x="7" y="12" width="2" height="2" fill="#ffd700"/>
  <rect x="13" y="3" width="2" height="2" fill="#38bdf8"/>
  <rect x="13" y="5" width="1" height="10" fill="#92400e"/>
</svg>
"""

SVG_HERO_MERCHANT = """
<svg width="128" height="128" viewBox="0 0 16 16" shape-rendering="crispEdges" style="display:block;margin:0 auto;">
  <rect x="0" y="0" width="16" height="16" fill="#0b132b"/>
  <rect x="4" y="2" width="8" height="2" fill="#b45309"/>
  <rect x="3" y="4" width="10" height="2" fill="#ffd700"/>
  <rect x="7" y="3" width="2" height="2" fill="#ef4444"/>
  <rect x="4" y="6" width="8" height="5" fill="#fde68a"/>
  <rect x="5" y="7" width="2" height="2" fill="#1e293b"/>
  <rect x="9" y="7" width="2" height="2" fill="#1e293b"/>
  <rect x="6" y="9" width="4" height="1" fill="#92400e"/>
  <rect x="3" y="11" width="10" height="5" fill="#7c2d12"/>
  <rect x="5" y="11" width="6" height="5" fill="#f59e0b"/>
  <rect x="7" y="12" width="2" height="3" fill="#fff7b2"/>
  <rect x="1" y="10" width="3" height="4" fill="#ffd700"/>
  <rect x="2" y="11" width="1" height="2" fill="#b45309"/>
</svg>
"""


def inject_rpg_css():
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap');

        .stApp {
            background-color: #141428;
            background-image:
                linear-gradient(rgba(255, 255, 255, 0.03) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255, 255, 255, 0.03) 1px, transparent 1px);
            background-size: 24px 24px;
            color: #f8f9fa;
            font-family: 'VT323', 'Courier New', monospace;
        }

        h1, h2, h3, .rpg-pixel-font {
            font-family: 'Press Start 2P', 'Courier New', monospace !important;
            letter-spacing: 0.5px;
        }
        p, label, span, div, input, textarea, select {
            font-family: 'VT323', 'Courier New', monospace;
        }
        .stMarkdown p, .stMarkdown li {
            font-size: 1.25rem;
        }

        * {
            border-radius: 0px !important;
        }

        /* Sidebar bergaya RPG Command Panel */
        section[data-testid="stSidebar"] {
            background-color: #0e142e !important;
            border-right: 4px solid #ffffff !important;
            box-shadow: 4px 0 0 #000000;
        }

        /* Tombol Navigasi Interaktif di Sidebar */
        section[data-testid="stSidebar"] div.stButton > button {
            text-align: left !important;
            justify-content: flex-start !important;
            padding: 12px 14px !important;
            margin-bottom: 6px !important;
            line-height: 1.45 !important;
            white-space: pre-line !important;
            transition: transform 0.08s ease, box-shadow 0.08s ease;
        }
        section[data-testid="stSidebar"] div.stButton > button p {
            font-family: 'Press Start 2P', monospace !important;
            font-size: 0.64rem !important;
            line-height: 1.55 !important;
            margin: 0 !important;
        }
        section[data-testid="stSidebar"] button[kind="secondary"],
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
            background-color: #10183c !important;
            color: #e2e8f0 !important;
            border: 3px solid #94a3b8 !important;
            box-shadow: 4px 4px 0 #000000 !important;
        }
        section[data-testid="stSidebar"] button[kind="secondary"]:hover,
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
            background-color: #1b2a6b !important;
            border-color: #ffd700 !important;
            color: #ffd700 !important;
            transform: translate(-2px, -2px);
            box-shadow: 6px 6px 0 #000000 !important;
        }
        section[data-testid="stSidebar"] button[kind="primary"],
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(180deg, #2563eb 0%, #1d4ed8 100%) !important;
            color: #ffd700 !important;
            border: 3px solid #ffd700 !important;
            box-shadow: inset 3px 3px 0 rgba(255,255,255,0.2), 5px 5px 0 #000000 !important;
            transform: translate(-1px, -1px);
        }

        /* Tombol Utama di Main Canvas */
        .main div.stButton > button[kind="primary"],
        .main div.stButton > button[data-testid="stBaseButton-primary"],
        .main div.stFormSubmitButton > button {
            font-family: 'Press Start 2P', monospace !important;
            font-size: 0.74rem !important;
            background-color: #ffd700 !important;
            color: #000000 !important;
            border: 3px solid #000000 !important;
            box-shadow: inset -4px -4px 0 #b8860b, inset 4px 4px 0 #fff7b2, 4px 4px 0 #000000 !important;
            padding: 12px 18px !important;
            text-transform: uppercase;
        }
        .main div.stButton > button[kind="primary"] p,
        .main div.stButton > button[data-testid="stBaseButton-primary"] p,
        .main div.stFormSubmitButton > button p {
            font-family: 'Press Start 2P', monospace !important;
            font-size: 0.72rem !important;
            color: #000000 !important;
        }
        .main div.stButton > button[kind="secondary"],
        .main div.stButton > button[data-testid="stBaseButton-secondary"] {
            background-color: #10183c !important;
            color: #e2e8f0 !important;
            border: 3px solid #64748b !important;
            box-shadow: 4px 4px 0 #000000 !important;
            padding: 10px 14px !important;
        }
        .main div.stButton > button[kind="secondary"] p,
        .main div.stButton > button[data-testid="stBaseButton-secondary"] p {
            font-family: 'Press Start 2P', monospace !important;
            font-size: 0.66rem !important;
        }
        .main div.stButton > button[kind="secondary"]:hover,
        .main div.stButton > button[data-testid="stBaseButton-secondary"]:hover {
            border-color: #ffd700 !important;
            color: #ffd700 !important;
            background-color: #1b2a6b !important;
            transform: translate(-1px, -1px);
        }

        /* Header Banner RPG */
        .rpg-banner {
            background: linear-gradient(180deg, #1d2b64 0%, #10183c 100%);
            border: 4px solid #ffffff;
            box-shadow: 0 0 0 4px #000000, 8px 8px 0 0 #000000;
            padding: 16px 20px;
            margin-bottom: 18px;
        }
        .rpg-banner-title {
            font-family: 'Press Start 2P', monospace;
            font-size: 1.25rem;
            color: #ffd700;
            text-shadow: 3px 3px 0 #000000;
            margin: 0 0 8px 0;
            line-height: 1.5;
        }
        .rpg-banner-sub {
            font-family: 'VT323', monospace;
            font-size: 1.35rem;
            color: #c7d2fe;
            margin: 0;
        }

        /* Kartu Panel RPG */
        .rpg-box {
            background-color: #10183c;
            border: 4px solid #ffffff;
            box-shadow: 0 0 0 4px #000000, 6px 6px 0 0 #000000;
            padding: 16px 18px;
            margin-bottom: 16px;
        }
        .rpg-box-title {
            font-family: 'Press Start 2P', monospace;
            font-size: 0.78rem;
            color: #ffd700;
            text-shadow: 2px 2px 0 #000;
            margin-bottom: 12px;
            border-bottom: 2px dashed #475569;
            padding-bottom: 8px;
        }

        /* Input, TextArea, Selectbox, FileUploader */
        div[data-baseweb="input"] > div,
        div[data-baseweb="textarea"] > div,
        div[data-baseweb="select"] > div,
        section[data-testid="stFileUploaderDropzone"] {
            background-color: #0b1026 !important;
            border: 3px solid #64748b !important;
            box-shadow: 3px 3px 0 #000000 !important;
            color: #f8f9fa !important;
        }
        label[data-testid="stWidgetLabel"] p {
            font-size: 1.25rem !important;
            color: #e2e8f0 !important;
        }

        /* HP / EXP Bar Piksel */
        .rpg-stat-row {
            margin-bottom: 12px;
        }
        .rpg-stat-header {
            display: flex;
            justify-content: space-between;
            font-family: 'Press Start 2P', monospace;
            font-size: 0.68rem;
            margin-bottom: 5px;
            color: #f8f9fa;
        }
        .rpg-bar-outer {
            width: 100%;
            height: 20px;
            background-color: #090d1f;
            border: 3px solid #ffffff;
            box-shadow: 3px 3px 0 #000000;
            overflow: hidden;
        }
        .rpg-bar-fill {
            height: 100%;
            background-image: repeating-linear-gradient(
                90deg,
                rgba(255,255,255,0.22) 0px,
                rgba(255,255,255,0.22) 10px,
                transparent 10px,
                transparent 14px
            );
            transition: width 0.4s steps(12);
        }

        /* Badge Hasil Utama */
        .rpg-result-badge {
            background: #0b1026;
            border: 4px solid #ffd700;
            box-shadow: 0 0 0 3px #000, 6px 6px 0 #000;
            padding: 16px;
            text-align: center;
            margin-bottom: 14px;
        }
        .rpg-result-label {
            font-family: 'Press Start 2P', monospace;
            font-size: 0.66rem;
            color: #94a3b8;
            margin-bottom: 8px;
        }
        .rpg-result-value {
            font-family: 'Press Start 2P', monospace;
            font-size: 1.15rem;
            color: #ffd700;
            text-shadow: 3px 3px 0 #000;
            margin-bottom: 8px;
            word-break: break-word;
        }

        /* Kotak Dialog Karakter RPG */
        .rpg-dialog-box {
            display: flex;
            gap: 14px;
            align-items: flex-start;
            background: linear-gradient(180deg, #16245c 0%, #0c1438 100%);
            border: 4px solid #ffffff;
            box-shadow: inset 0 0 0 3px #3b82f6, 0 0 0 4px #000000, 8px 8px 0 0 #000000;
            padding: 14px 16px;
            margin-top: 14px;
            position: relative;
        }
        .rpg-dialog-portrait {
            border: 3px solid #ffd700;
            box-shadow: 3px 3px 0 #000;
            flex-shrink: 0;
            background: #0d132b;
        }
        .rpg-dialog-speaker {
            display: inline-block;
            background: #ffd700;
            color: #000000;
            font-family: 'Press Start 2P', monospace;
            font-size: 0.6rem;
            padding: 4px 8px;
            border: 2px solid #000000;
            margin-bottom: 8px;
        }
        .rpg-dialog-text {
            font-family: 'VT323', monospace;
            font-size: 1.32rem;
            line-height: 1.3;
            color: #ffffff;
            text-shadow: 2px 2px 0 #000000;
            margin: 0;
        }
        .rpg-blink {
            color: #ffd700;
            font-family: 'Press Start 2P', monospace;
            font-size: 0.65rem;
            position: absolute;
            right: 12px;
            bottom: 8px;
            animation: blink-step 1s steps(2, start) infinite;
        }
        @keyframes blink-step {
            to { visibility: hidden; }
        }

        /* Kartu Skill / Pipeline & Spec Tag */
        .skill-chip {
            background: #0b1026;
            border: 3px solid #475569;
            box-shadow: 3px 3px 0 #000;
            padding: 10px 12px;
            margin-bottom: 10px;
        }
        .skill-title {
            font-family: 'Press Start 2P', monospace;
            font-size: 0.65rem;
            color: #38bdf8;
            margin-bottom: 6px;
        }
        .skill-desc {
            font-size: 1.2rem;
            color: #e2e8f0;
            line-height: 1.3;
        }
        .quest-pill {
            display: inline-block;
            padding: 4px 10px;
            border: 2px solid #000;
            font-family: 'Press Start 2P', monospace;
            font-size: 0.56rem;
            margin-right: 6px;
            margin-bottom: 6px;
        }
        .hud-bar {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            background: #0b1026;
            border: 3px solid #ffd700;
            box-shadow: 4px 4px 0 #000;
            padding: 10px 14px;
            margin-bottom: 16px;
        }
        .battle-log-row {
            background: #0b1026;
            border-left: 4px solid #ffd700;
            padding: 6px 10px;
            margin-bottom: 6px;
            font-size: 1.15rem;
            color: #e2e8f0;
        }
        </style>
        """
    )


def render_hearts(confidence_pct: float, total: int = 5) -> str:
    filled = max(1, min(total, int(round((confidence_pct / 100.0) * total))))
    return (SVG_HEART * filled) + (SVG_HEART_EMPTY * (total - filled))


def render_rpg_bar(label: str, pct: float, bar_color: str, tag: str = "EXP"):
    pct_clamped = max(0.0, min(100.0, float(pct)))
    safe_label = html.escape(label.upper())
    render_html(
        f"""
        <div class="rpg-stat-row">
            <div class="rpg-stat-header">
                <span>{safe_label}</span>
                <span>{tag} {pct_clamped:.1f}%</span>
            </div>
            <div class="rpg-bar-outer">
                <div class="rpg-bar-fill" style="width:{pct_clamped:.2f}%; background-color:{bar_color};"></div>
            </div>
        </div>
        """
    )


def render_rpg_dialog(speaker: str, message: str):
    render_html(
        f"""
        <div class="rpg-dialog-box">
            <div class="rpg-dialog-portrait">{SVG_ORACLE_AVATAR}</div>
            <div style="flex:1; padding-right:16px;">
                <div class="rpg-dialog-speaker">{html.escape(speaker)}</div>
                <p class="rpg-dialog-text">{message}</p>
            </div>
            <div class="rpg-blink">▼</div>
        </div>
        """
    )


def render_result_card(title: str, value: str, confidence: float, icon_svg: str):
    hearts_html = render_hearts(confidence)
    safe_value = html.escape(str(value))
    render_html(
        f"""
        <div class="rpg-result-badge">
            <div class="rpg-result-label">{icon_svg} {html.escape(title)}</div>
            <div class="rpg-result-value">{safe_value}</div>
            <div style="margin-bottom:6px;">{hearts_html}</div>
            <div style="font-size:1.2rem; color:#38e54d;">CONFIDENCE POWER: {confidence:.2f}%</div>
        </div>
        """
    )


def render_player_hud():
    level, progress, rank_name = get_player_rank(st.session_state.player_exp)
    tested = st.session_state.tested_models

    def pill(label: str, done: bool) -> str:
        bg = "#38e54d" if done else "#1e293b"
        fg = "#000000" if done else "#94a3b8"
        mark = "✓" if done else "○"
        return f'<span class="quest-pill" style="background:{bg};color:{fg};">{mark} {label}</span>'

    pills_html = (
        pill("CITRA", "img" in tested)
        + pill("TEKS", "txt" in tested)
        + pill("TABULAR", "tab" in tested)
    )

    render_html(
        f"""
        <div class="hud-bar">
            <div>
                <div style="font-family:'Press Start 2P',monospace;font-size:0.7rem;color:#ffd700;margin-bottom:4px;">
                    {SVG_TROPHY} LV.{level} {rank_name} &nbsp;|&nbsp; EXP: {st.session_state.player_exp}
                </div>
                <div style="width:240px;height:12px;background:#1e293b;border:2px solid #fff;">
                    <div style="width:{progress}%;height:100%;background:#38e54d;"></div>
                </div>
            </div>
            <div>
                <div style="font-family:'Press Start 2P',monospace;font-size:0.58rem;color:#94a3b8;margin-bottom:6px;">
                    QUEST CHECKLIST ({len(tested)}/3 MODELS TESTED)
                </div>
                <div>{pills_html}</div>
            </div>
        </div>
        """
    )

    if len(tested) == 3 and not st.session_state.grandmaster_celebrated:
        st.session_state.grandmaster_celebrated = True
        st.balloons()
        render_html(
            f"""
            <div class="rpg-box" style="border-color:#ffd700;background:#1b2a4a;">
                <div style="font-family:'Press Start 2P',monospace;font-size:0.78rem;color:#ffd700;">
                    {SVG_TROPHY} ACHIEVEMENT UNLOCKED: TRI-MODEL GRANDMASTER!
                </div>
                <div style="font-size:1.25rem;color:#e2e8f0;margin-top:6px;">
                    Kamu berhasil menguji ketiga model Transfer Learning (EfficientNetB0, DistilBERT, dan TabNet) dalam satu sesi!
                </div>
            </div>
            """
        )


# ==================== HELPER & LOADER: CITRA ====================
@st.cache_resource
def load_image_assets():
    meta_path = MODELS_DIR / "image_meta.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        class_names = meta.get("class_names", ["paper", "rock", "scissors"])
        img_size = tuple(meta.get("img_size", [224, 224]))
    else:
        class_names = ["paper", "rock", "scissors"]
        img_size = (224, 224)

    import keras
    from keras.applications.efficientnet import preprocess_input

    custom_objects = {"preprocess_input": preprocess_input}
    keras.saving.get_custom_objects().update(custom_objects)

    keras_path = MODELS_DIR / "image_model.keras"
    h5_path = MODELS_DIR / "image_model.h5"
    errors = []

    with keras.saving.custom_object_scope(custom_objects):
        if keras_path.exists():
            try:
                model = keras.saving.load_model(
                    keras_path,
                    custom_objects=custom_objects,
                    compile=False,
                    safe_mode=False,
                )
                return model, class_names, img_size, keras_path.name
            except Exception as err:
                errors.append(f"{keras_path.name}: {err}")

        if h5_path.exists():
            try:
                import tensorflow as tf

                model = tf.keras.models.load_model(
                    h5_path,
                    custom_objects=custom_objects,
                    compile=False,
                )
                return model, class_names, img_size, h5_path.name
            except Exception as err:
                errors.append(f"{h5_path.name}: {err}")

    if errors:
        raise RuntimeError(" | ".join(errors))

    raise FileNotFoundError(
        "File model citra belum ditemukan di folder models/ "
        "(butuh image_model.keras atau image_model.h5)."
    )


def predict_image(model, pil_image: Image.Image, img_size: tuple[int, int]):
    img_rgb = pil_image.convert("RGB").resize(img_size)
    img_array = np.asarray(img_rgb, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_batch, verbose=0)[0]
    preds = np.asarray(preds, dtype=np.float32)

    if np.any(preds < 0) or not np.isclose(np.sum(preds), 1.0, atol=1e-2):
        exp_preds = np.exp(preds - np.max(preds))
        preds = exp_preds / np.sum(exp_preds)

    return preds


# ==================== HELPER & LOADER: TEKS ====================
@st.cache_resource
def load_text_assets():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    bert_dir = MODELS_DIR / "bert_text_model"
    if not (bert_dir / "config.json").exists() and (
        bert_dir / "bert_text_model" / "config.json"
    ).exists():
        bert_dir = bert_dir / "bert_text_model"

    if not (bert_dir / "config.json").exists():
        raise FileNotFoundError(
            "Folder model teks belum ditemukan di models/bert_text_model/ "
            "(pastikan bert_text_model.zip sudah di-extract)."
        )

    tokenizer = AutoTokenizer.from_pretrained(str(bert_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(bert_dir))
    model.to(torch.device("cpu"))
    model.eval()

    meta_path = bert_dir / "text_meta.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        class_names = meta.get("class_names", ["negative", "neutral", "positive"])
        max_length = int(meta.get("max_length", 128))
    else:
        id2label = getattr(model.config, "id2label", None)
        if id2label:
            class_names = [
                str(id2label[i]) if i in id2label else str(id2label[str(i)])
                for i in range(len(id2label))
            ]
        else:
            class_names = ["negative", "neutral", "positive"]
        max_length = 128

    return model, tokenizer, class_names, max_length


def clean_input_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_text(model, tokenizer, text: str, max_length: int, apply_clean: bool = True):
    import torch

    processed = clean_input_text(text) if apply_clean else text.strip()
    inputs = tokenizer(
        processed,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=max_length,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    return probs, processed


# ==================== HELPER & LOADER: TABULAR ====================
@st.cache_resource
def load_tabular_assets():
    import joblib
    from pytorch_tabnet.tab_model import TabNetClassifier

    model_path = MODELS_DIR / "tabnet_model.zip"
    scaler_path = MODELS_DIR / "tabular_scaler.pkl"
    meta_path = MODELS_DIR / "tabular_features.json"

    for p in (model_path, scaler_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(f"File belum ditemukan: {p}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if not isinstance(meta, dict):
        raise ValueError(
            "Format tabular_features.json masih berupa list. "
            "Jalankan ulang sel simpan verifikasi di Colab."
        )

    scaler = joblib.load(scaler_path)
    model = TabNetClassifier(device_name="cpu")
    model.load_model(str(model_path))
    return model, scaler, meta


# ==================== GENERATOR INSIGHT AI DIALOG ====================
def get_image_insight(label: str, confidence: float) -> str:
    counters = {"rock": "PAPER", "paper": "SCISSORS", "scissors": "ROCK"}
    counter_move = counters.get(label.lower(), "UNKNOWN")
    if confidence >= 85:
        tone = "CRITICAL SCAN! Sinyal visual sangat jernih."
    elif confidence >= 60:
        tone = "Scan berhasil, meski ada sedikit noise pada pencahayaan atau sudut tangan."
    else:
        tone = "Sinyal agak kabur! Coba latar belakang polos agar akurasi meningkat."
    return (
        f"{tone} Lawan mengeluarkan jurus <b>{html.escape(label.upper())}</b> ({confidence:.1f}%). "
        f"Rekomendasi taktik: balas dengan <b>{counter_move}</b> untuk menang!"
    )


def get_text_insight(label: str, confidence: float) -> str:
    lbl = label.lower()
    if lbl == "positive":
        mood = "Aura ulasan ini PENUH SEMANGAT (+HP)! Pengguna terlihat sangat puas."
    elif lbl == "negative":
        mood = "Peringatan! Terdeteksi aura NEGATIF (-HP). Ada keluhan penting yang perlu ditangani."
    else:
        mood = "Aura ulasan cenderung NETRAL (Balanced). Pesan bersifat informatif atau biasa saja."
    return f"{mood} DistilBERT mencatat tingkat keyakinan sebesar <b>{confidence:.1f}%</b>."


def get_tabular_insight(label: str, confidence: float, raw_inputs: dict) -> str:
    age = raw_inputs.get("age", "-")
    hrs = raw_inputs.get("hours-per-week", "-")
    cap = raw_inputs.get("capital-gain", 0)
    if ">50K" in label:
        rank = "GOLD GUILD TIER (&gt;50K)! Profil ini diprediksi memiliki potensi pendapatan tinggi."
    else:
        rank = "APPRENTICE TIER (&lt;=50K). Profil ini berada pada kategori pendapatan standar."
    return (
        f"{rank} Analisis TabNet mempertimbangkan kombinasi atribut seperti usia ({age}), "
        f"jam kerja ({hrs}/minggu), dan capital gain ({cap}) dengan keyakinan <b>{confidence:.1f}%</b>."
    )


# ==================== HALAMAN PENJELASAN MODEL (HERO CODEX) ====================
HERO_CODEX = {
    "info_img": {
        "stage_key": "img",
        "title": "KNIGHT: EFFICIENTNET-B0",
        "subtitle": "CLASS: VISION GUARDIAN • TASK 1 (KLASIFIKASI CITRA)",
        "accent": "#38e54d",
        "avatar_svg": SVG_HERO_KNIGHT,
        "icon_svg": SVG_SWORD,
        "file_check": lambda: (MODELS_DIR / "image_model.keras").exists()
        or (MODELS_DIR / "image_model.h5").exists(),
        "overview": (
            "EfficientNetB0 adalah arsitektur Convolutional Neural Network (CNN) modern yang menerapkan "
            "<b>Compound Scaling</b>—menyeimbangkan kedalaman (depth), lebar (width), dan resolusi gambar secara "
            "proporsional. Pada proyek ini, bobot <i>pretrained</i> ImageNet digunakan sebagai fondasi <i>transfer learning</i> "
            "untuk mengenali gestur tangan <b>Rock, Paper, dan Scissors</b>."
        ),
        "specs": [
            ("Arsitektur Dasar", "EfficientNetB0 (Keras 3 / TensorFlow)"),
            ("Format Model", "image_model.keras + image_meta.json"),
            ("Input Resolusi", "224 × 224 piksel (RGB, 3 kanal)"),
            ("Kelas Target", "3 Kelas: paper, rock, scissors"),
            ("Custom Object", "Layer Lambda memanggil efficientnet.preprocess_input"),
        ],
        "skills": [
            ("SKILL 1: RGB RESIZE", "Mengonversi gambar upload/kamera menjadi RGB dan mengubah ukurannya ke 224×224 piksel."),
            ("SKILL 2: PREPROCESS SHIELD", "Layer Lambda internal menjalankan preprocess_input bawaan EfficientNet secara otomatis."),
            ("SKILL 3: FEATURE EXTRACTION", "Blok MBConv + Squeeze-and-Excitation mengekstrak pola jari dan siluet tangan."),
            ("SKILL 4: SOFTMAX STRIKE", "Menghasilkan probabilitas 3 kelas yang diubah menjadi EXP Bar & counter move."),
        ],
        "oracle_tip": "Knight ini sangat lincah di foto berlatar terang dan kontras jelas. Klik tombol di bawah untuk langsung duel di Vision Arena!",
    },
    "info_txt": {
        "stage_key": "txt",
        "title": "MAGE: DISTILBERT",
        "subtitle": "CLASS: SENTIMENT ORACLE • TASK 2 (KLASIFIKASI TEKS)",
        "accent": "#38bdf8",
        "avatar_svg": SVG_HERO_MAGE,
        "icon_svg": SVG_SCROLL,
        "file_check": lambda: (MODELS_DIR / "bert_text_model" / "config.json").exists()
        or (MODELS_DIR / "bert_text_model" / "bert_text_model" / "config.json").exists(),
        "overview": (
            "DistilBERT adalah versi ringan dari BERT hasil teknik <b>Knowledge Distillation</b> yang tetap "
            "mempertahankan pemahaman konteks dua arah (<i>bidirectional self-attention</i>) dengan ukuran jauh lebih ramping. "
            "Pada proyek ini, model dilatih sebagai <code>TFDistilBertForSequenceClassification</code> pada 17.337 ulasan "
            "lalu bobotnya dikonversi ke format <b>PyTorch</b> agar berjalan mulus berdampingan dengan Keras 3 tanpa bentrok."
        ),
        "specs": [
            ("Arsitektur Dasar", "DistilBertForSequenceClassification (PyTorch)"),
            ("Asal Konversi", "TFDistilBert → PyTorch via load_tf2_weights_in_pytorch_model"),
            ("Folder Model", "models/bert_text_model/ + text_meta.json"),
            ("Tokenizer & Panjang", "DistilBertTokenizerFast (max_length = 128 token)"),
            ("Kelas Target", "3 Kelas: negative (0), neutral (1), positive (2)"),
        ],
        "skills": [
            ("SKILL 1: TEXT PURIFY", "Membersihkan teks ke huruf kecil dan menghapus tanda baca agar seragam dengan data latih."),
            ("SKILL 2: WORDPIECE TOKENIZE", "Memecah kalimat menjadi token ID dan attention mask hingga batas max_length."),
            ("SKILL 3: SELF-ATTENTION", "6 layer Transformer membaca hubungan antarkata (termasuk negasi seperti 'not good')."),
            ("SKILL 4: AURA SOFTMAX", "Mengonversi logits menjadi skor probabilitas Negative, Neutral, dan Positive."),
        ],
        "oracle_tip": "Karena dilatih pada ulasan berbahasa Inggris, gunakan kalimat Bahasa Inggris saat menguji Mage ini agar pembacaan auranya paling akurat!",
    },
    "info_tab": {
        "stage_key": "tab",
        "title": "MERCHANT: TABNET",
        "subtitle": "CLASS: GOLD APPRAISER • TASK 3 (KLASIFIKASI TABULAR)",
        "accent": "#ffd700",
        "avatar_svg": SVG_HERO_MERCHANT,
        "icon_svg": SVG_COIN,
        "file_check": lambda: (MODELS_DIR / "tabnet_model.zip").exists()
        and (MODELS_DIR / "tabular_scaler.pkl").exists()
        and (MODELS_DIR / "tabular_features.json").exists(),
        "overview": (
            "TabNet adalah arsitektur <i>deep learning</i> khusus data tabular yang menggunakan mekanisme "
            "<b>Sequential Attention</b> untuk memilih fitur paling relevan di setiap langkah keputusan—mirip seperti "
            "pohon keputusan namun tetap bisa dilatih secara <i>end-to-end</i> dengan <i>self-supervised pretraining</i> "
            "(<code>TabNetPretrainer</code> → <code>TabNetClassifier</code>). Model memprediksi apakah penghasilan berada di kelas <b>&lt;=50K</b> atau <b>&gt;50K</b>."
        ),
        "specs": [
            ("Arsitektur Dasar", "TabNetClassifier (PyTorch TabNet • Transfer Learning)"),
            ("File Aset", "tabnet_model.zip + tabular_scaler.pkl + tabular_features.json"),
            ("Dataset Latih", "tabular.csv (43.957 baris, 14 fitur + 1 target)"),
            ("Komposisi Fitur", "6 fitur numerik & 8 fitur kategorikal"),
            ("Preprocessing", "LabelEncoder per kategori + StandardScaler (CPU mode)"),
        ],
        "skills": [
            ("SKILL 1: CATEGORY ENCODE", "Menerjemahkan 8 pilihan dropdown (education, occupation, dll.) ke kode numerik persis seperti saat training."),
            ("SKILL 2: STANDARD SCALER", "Menormalkan 14 fitur menggunakan mean & standar deviasi dari tabular_scaler.pkl."),
            ("SKILL 3: SPARSEMAX ATTENTION", "Memfokuskan bobot pada fitur kunci seperti capital-gain, education-num, dan hours-per-week."),
            ("SKILL 4: GOLD VERDICT", "Menentukan tier pendapatan (<=50K vs >50K) lengkap dengan probabilitas GP Bar."),
        ],
        "oracle_tip": "Ingat! File tabnet_model.zip tidak boleh diekstrak karena pytorch-tabnet membacanya langsung sebagai arsip. Klik tombol di bawah untuk menguji Merchant!",
    },
}


def render_hero_codex(page_key: str):
    hero = HERO_CODEX[page_key]
    ready = hero["file_check"]()
    status_color = "#38e54d" if ready else "#ff4757"
    status_text = "ONLINE & READY IN MODELS/" if ready else "MISSING FILE IN MODELS/"

    render_html(
        f"""
        <div class="rpg-banner" style="border-color:{hero['accent']};">
            <div class="rpg-banner-title" style="color:{hero['accent']};">
                {hero['icon_svg']} HERO CODEX — {hero['title']}
            </div>
            <p class="rpg-banner-sub">{hero['subtitle']}</p>
        </div>
        """
    )

    col_left, col_right = st.columns([1, 1.8])
    with col_left:
        render_html(
            f"""
            <div class="rpg-box" style="text-align:center;border-color:{hero['accent']};">
                <div class="rpg-box-title">HERO SPRITE</div>
                <div style="border:4px solid {hero['accent']};display:inline-block;box-shadow:4px 4px 0 #000;margin-bottom:12px;">
                    {hero['avatar_svg']}
                </div>
                <div style="font-family:'Press Start 2P',monospace;font-size:0.65rem;color:{status_color};margin-bottom:12px;">
                    ● {status_text}
                </div>
            </div>
            """
        )
        st.button(
            "⚔️ TEST HERO INI DI ARENA",
            type="primary",
            use_container_width=True,
            on_click=go_to_arena,
            args=(hero["stage_key"],),
        )
        st.button(
            "↩ KEMBALI KE TESTING ARENA",
            type="secondary",
            use_container_width=True,
            on_click=go_to_page,
            args=("arena",),
        )

    with col_right:
        render_html(
            f"""
            <div class="rpg-box">
                <div class="rpg-box-title">LORE & PENJELASAN ARSITEKTUR</div>
                <p style="font-size:1.3rem;line-height:1.4;color:#f1f5f9;margin:0;">{hero['overview']}</p>
            </div>
            """
        )

        rows_html = "".join(
            f"""
            <div style="display:flex;justify-content:space-between;gap:12px;padding:7px 0;border-bottom:2px dashed #334155;font-size:1.2rem;">
                <span style="color:#94a3b8;">{html.escape(k)}</span>
                <span style="color:#ffd700;text-align:right;">{html.escape(v)}</span>
            </div>
            """
            for k, v in hero["specs"]
        )
        render_html(
            f"""
            <div class="rpg-box">
                <div class="rpg-box-title">TECHNICAL CHARACTER SHEET</div>
                {rows_html}
            </div>
            """
        )

    render_html('<div class="rpg-box-title" style="margin-top:6px;">PIPELINE SKILL TREE (ALUR KERJA MODEL)</div>')
    sk_cols = st.columns(2)
    for idx, (sk_title, sk_desc) in enumerate(hero["skills"]):
        with sk_cols[idx % 2]:
            render_html(
                f"""
                <div class="skill-chip">
                    <div class="skill-title" style="color:{hero['accent']};">{html.escape(sk_title)}</div>
                    <div class="skill-desc">{html.escape(sk_desc)}</div>
                </div>
                """
            )

    render_rpg_dialog("AI ORACLE", hero["oracle_tip"])


# ==================== STAGE ARENA: CITRA ====================
def render_stage_image():
    try:
        img_model, class_names, img_size, loaded_file = load_image_assets()
        render_html(
            f"""
            <div class="rpg-box">
                <div class="rpg-box-title">{SVG_SWORD} STAGE 1: ROCK / PAPER / SCISSORS SCANNER</div>
                <div style="font-size:1.25rem; color:#38e54d;">
                    [READY] Model: <b>{html.escape(loaded_file)}</b> &nbsp;|&nbsp; Input: <b>{img_size[0]}x{img_size[1]}</b> &nbsp;|&nbsp; Kelas: <b>{html.escape(', '.join(class_names).upper())}</b>
                </div>
            </div>
            """
        )
    except Exception as e:
        st.error(f"Gagal memuat model citra: {e}")
        return

    input_mode = st.radio(
        "Pilih metode input gambar:",
        ["📁 Upload File Gambar", "📷 Ambil dari Kamera"],
        horizontal=True,
    )

    image_source = None
    if input_mode == "📁 Upload File Gambar":
        image_source = st.file_uploader(
            "Upload gambar tangan (JPG / JPEG / PNG) untuk memulai duel:",
            type=["jpg", "jpeg", "png"],
        )
    else:
        image_source = st.camera_input("Arahkan tangan (Rock / Paper / Scissors) lalu ambil foto:")

    if image_source is not None:
        image = Image.open(image_source)

        col_kiri, col_kanan = st.columns([1, 1.3])
        with col_kiri:
            render_html('<div class="rpg-box-title">TARGET SPRITE</div>')
            st.image(image, caption="Input Citra", use_container_width=True)

        with col_kanan:
            with st.spinner("Memindai jurus lawan..."):
                probs = predict_image(img_model, image, img_size)

            pred_idx = int(np.argmax(probs))
            pred_label = class_names[pred_idx]
            confidence = float(probs[pred_idx]) * 100

            # Catat EXP sekali per file baru agar tidak spam saat rerun UI
            sig = f"img:{getattr(image_source, 'name', 'cam')}:{getattr(image_source, 'size', 0)}"
            if st.session_state.get("last_img_sig") != sig:
                st.session_state["last_img_sig"] = sig
                record_prediction("img", "VISION ARENA", pred_label.upper(), confidence)

            render_result_card("DETECTED MOVE", pred_label.upper(), confidence, SVG_SWORD)

            render_html('<div class="rpg-box-title">PROBABILITY EXP BARS</div>')
            bar_colors = ["#38e54d", "#ffd700", "#38bdf8"]
            for idx, cls in enumerate(class_names):
                pct = float(probs[idx]) * 100
                color = "#38e54d" if idx == pred_idx else bar_colors[idx % len(bar_colors)]
                render_rpg_bar(cls, pct, color, tag="EXP")

        render_rpg_dialog("AI ORACLE", get_image_insight(pred_label, confidence))
    else:
        render_rpg_dialog(
            "AI ORACLE",
            "Selamat datang di Vision Arena! Unggah foto tangan atau gunakan kamera (Rock, Paper, Scissors) untuk memulai duel +25 EXP.",
        )


# ==================== STAGE ARENA: TEKS ====================
def set_sample_text(sample: str):
    st.session_state["text_input_box"] = sample


def render_stage_text():
    try:
        txt_model, txt_tokenizer, txt_classes, txt_max_len = load_text_assets()
        render_html(
            f"""
            <div class="rpg-box">
                <div class="rpg-box-title">{SVG_SCROLL} STAGE 2: DISTILBERT SENTIMENT ORACLE</div>
                <div style="font-size:1.25rem; color:#38bdf8;">
                    [READY] Model: <b>bert_text_model/</b> &nbsp;|&nbsp; Max Tokens: <b>{txt_max_len}</b> &nbsp;|&nbsp; Kelas: <b>{html.escape(', '.join(txt_classes).upper())}</b>
                </div>
            </div>
            """
        )
    except Exception as e:
        st.error(f"Gagal memuat model teks: {e}")
        return

    st.caption("Coba cepat dengan mantra contoh:")
    p1, p2, p3 = st.columns(3)
    with p1:
        st.button(
            "✨ CONTOH POSITIF",
            use_container_width=True,
            on_click=set_sample_text,
            args=("I wish I would have gotten one earlier, love it so much and works great!",),
        )
    with p2:
        st.button(
            "⚖️ CONTOH NETRAL",
            use_container_width=True,
            on_click=set_sample_text,
            args=("The package arrived yesterday in standard condition as described.",),
        )
    with p3:
        st.button(
            "🔥 CONTOH NEGATIF",
            use_container_width=True,
            on_click=set_sample_text,
            args=("Terrible quality, broke on the first day. Total waste of money.",),
        )

    user_text = st.text_area(
        "Tulis mantra / ulasan (Bahasa Inggris):",
        placeholder="Contoh: I wish I would have gotten one earlier, love it so much!",
        height=125,
        key="text_input_box",
    )
    apply_clean = st.checkbox(
        "Aktifkan pembersihan teks otomatis (lowercase & hapus tanda baca)",
        value=True,
    )

    if st.button("ANALISIS SENTIMEN (+25 EXP)", type="primary"):
        if not user_text.strip():
            st.warning("Masukkan kalimat terlebih dahulu sebelum memanggil Oracle!")
        else:
            with st.spinner("Membaca aura kalimat..."):
                probs, processed_text = predict_text(
                    txt_model, txt_tokenizer, user_text, txt_max_len, apply_clean
                )

            pred_idx = int(np.argmax(probs))
            pred_label = txt_classes[pred_idx]
            confidence = float(probs[pred_idx]) * 100

            record_prediction("txt", "SENTIMENT ORACLE", pred_label.upper(), confidence)

            if apply_clean:
                st.caption(f"Teks terproses: `{processed_text}`")

            res_kiri, res_kanan = st.columns([1, 1.3])
            with res_kiri:
                render_result_card("SENTIMENT AURA", pred_label.upper(), confidence, SVG_HEART)
            with res_kanan:
                render_html('<div class="rpg-box-title">AURA HP BARS</div>')
                sentiment_colors = {
                    "negative": "#ff4757",
                    "neutral": "#ffd700",
                    "positive": "#38e54d",
                }
                for idx, cls in enumerate(txt_classes):
                    pct = float(probs[idx]) * 100
                    color = sentiment_colors.get(cls.lower(), "#38bdf8")
                    render_rpg_bar(cls, pct, color, tag="HP")

            render_rpg_dialog("AI ORACLE", get_text_insight(pred_label, confidence))
    else:
        render_rpg_dialog(
            "AI ORACLE",
            "Pilih salah satu tombol contoh di atas atau ketik ulasan Bahasa Inggris sendiri, lalu tekan ANALISIS SENTIMEN!",
        )


# ==================== STAGE ARENA: TABULAR ====================
def apply_tabular_preset(preset_kind: str, num_cols, num_stats, cat_cols, cat_mappings):
    if preset_kind == "high":
        num_targets = {
            "age": 67,
            "fnlwgt": 366425,
            "educational-num": 16,
            "capital-gain": 99999,
            "capital-loss": 0,
            "hours-per-week": 60,
        }
        cat_targets = {
            "workclass": "Private",
            "education": "Doctorate",
            "marital-status": "Married-civ-spouse",
            "occupation": "Exec-managerial",
            "relationship": "Husband",
            "gender": "Male",
            "native-country": "United-States",
        }
    else:
        num_targets = {
            "age": 19,
            "fnlwgt": 244602,
            "educational-num": 8,
            "capital-gain": 0,
            "capital-loss": 0,
            "hours-per-week": 15,
        }
        cat_targets = {
            "workclass": "Private",
            "education": "12th",
            "marital-status": "Never-married",
            "occupation": "Other-service",
            "relationship": "Own-child",
            "native-country": "United-States",
        }

    for col in num_cols:
        stats = num_stats[col]
        mn, mx, med = stats["min"], stats["max"], stats["median"]
        is_int = all(float(v).is_integer() for v in (mn, mx, med))
        val = num_targets.get(col, med)
        clamped = min(max(val, mn), mx)
        st.session_state[f"tab_num_{col}"] = int(round(clamped)) if is_int else float(clamped)

    for col in cat_cols:
        options = list(cat_mappings[col].keys())
        desired = cat_targets.get(col)
        matched = next((opt for opt in options if opt.strip() == str(desired).strip()), None)
        st.session_state[f"tab_cat_{col}"] = matched if matched is not None else options[0]


def render_stage_tabular():
    try:
        tab_model, tab_scaler, tab_meta = load_tabular_assets()
        render_html(
            f"""
            <div class="rpg-box">
                <div class="rpg-box-title">{SVG_COIN} STAGE 3: TABNET GOLD GUILD PREDICTOR</div>
                <div style="font-size:1.25rem; color:#ffd700;">
                    [READY] Model: <b>tabnet_model.zip</b> &nbsp;|&nbsp; Atribut: <b>{len(tab_meta['feature_cols'])}</b> &nbsp;|&nbsp; Tier: <b>{html.escape(' vs '.join(tab_meta['class_names']))}</b>
                </div>
            </div>
            """
        )
    except Exception as e:
        st.error(f"Gagal memuat model tabular: {e}")
        return

    feature_cols = tab_meta["feature_cols"]
    num_cols = tab_meta["numeric_cols"]
    cat_cols = tab_meta["categorical_cols"]
    cat_mappings = tab_meta["cat_mappings"]
    num_stats = tab_meta["numeric_stats"]
    tab_classes = tab_meta["class_names"]

    # Inisialisasi default nilai form di session_state agar preset berjalan mulus
    for col in num_cols:
        key = f"tab_num_{col}"
        stats = num_stats[col]
        mn, mx, med = stats["min"], stats["max"], stats["median"]
        is_int = all(float(v).is_integer() for v in (mn, mx, med))
        if key not in st.session_state:
            clamped = min(max(med, mn), mx)
            st.session_state[key] = int(round(clamped)) if is_int else float(clamped)

    for col in cat_cols:
        key = f"tab_cat_{col}"
        options = list(cat_mappings[col].keys())
        if key not in st.session_state or st.session_state[key] not in options:
            st.session_state[key] = options[0]

    st.caption("Isi cepat profil karakter contoh:")
    pr1, pr2 = st.columns(2)
    with pr1:
        st.button(
            "🪙 PRESET: APPRENTICE (<=50K)",
            use_container_width=True,
            on_click=apply_tabular_preset,
            args=("low", num_cols, num_stats, cat_cols, cat_mappings),
        )
    with pr2:
        st.button(
            "👑 PRESET: GUILD MASTER (>50K)",
            use_container_width=True,
            on_click=apply_tabular_preset,
            args=("high", num_cols, num_stats, cat_cols, cat_mappings),
        )

    with st.form("tabular_form"):
        col_num, col_cat = st.columns(2)
        raw_inputs = {}

        with col_num:
            render_html('<div class="rpg-box-title">ATRIBUT NUMERIK (STATS)</div>')
            for col in num_cols:
                stats = num_stats[col]
                mn, mx, med = stats["min"], stats["max"], stats["median"]
                is_int = all(float(v).is_integer() for v in (mn, mx, med))
                if is_int:
                    raw_inputs[col] = st.number_input(
                        col,
                        min_value=int(mn),
                        max_value=int(mx),
                        step=1,
                        key=f"tab_num_{col}",
                    )
                else:
                    raw_inputs[col] = st.number_input(
                        col,
                        min_value=float(mn),
                        max_value=float(mx),
                        key=f"tab_num_{col}",
                    )

        with col_cat:
            render_html('<div class="rpg-box-title">ATRIBUT KATEGORIKAL (CLASS)</div>')
            for col in cat_cols:
                options = list(cat_mappings[col].keys())
                selected = st.selectbox(col, options=options, key=f"tab_cat_{col}")
                raw_inputs[col] = cat_mappings[col][selected]

        submitted = st.form_submit_button("HITUNG GOLD TIER (+25 EXP)", type="primary")

    if submitted:
        input_df = pd.DataFrame(
            [[raw_inputs[c] for c in feature_cols]], columns=feature_cols
        )
        X_in = (
            input_df
            if hasattr(tab_scaler, "feature_names_in_")
            else input_df.to_numpy(dtype=np.float32)
        )
        X_scaled = tab_scaler.transform(X_in).astype(np.float32)

        probs = tab_model.predict_proba(X_scaled)[0]
        pred_idx = int(np.argmax(probs))
        pred_label = tab_classes[pred_idx]
        confidence = float(probs[pred_idx]) * 100

        record_prediction("tab", "GOLD GUILD", pred_label, confidence)

        res_kiri, res_kanan = st.columns([1, 1.3])
        with res_kiri:
            render_result_card("INCOME TIER", pred_label, confidence, SVG_COIN)
        with res_kanan:
            render_html('<div class="rpg-box-title">GOLD PROBABILITY BARS</div>')
            for idx, cls in enumerate(tab_classes):
                pct = float(probs[idx]) * 100
                color = "#ffd700" if ">50K" in cls else "#38bdf8"
                render_rpg_bar(cls, pct, color, tag="GP")

        render_rpg_dialog("AI ORACLE", get_tabular_insight(pred_label, confidence, raw_inputs))
    else:
        render_rpg_dialog(
            "AI ORACLE",
            "Gunakan tombol Preset di atas atau ubah atribut karakter secara manual, lalu klik HITUNG GOLD TIER!",
        )


# ==================== HALAMAN TESTING ARENA ====================
def render_testing_arena():
    render_html(
        f"""
        <div class="rpg-banner">
            <div class="rpg-banner-title">{SVG_SWORD} AI QUEST: MODEL TESTING ARENA {SVG_COIN}</div>
            <p class="rpg-banner-sub">
                Uji langsung ketiga model Transfer Learning dan kumpulkan EXP untuk membuka gelar Grandmaster!
            </p>
        </div>
        """
    )

    render_player_hud()

    # Selector 3 Stage bergaya RPG Command Buttons
    s1, s2, s3 = st.columns(3)
    stage = st.session_state.arena_stage
    with s1:
        st.button(
            ("▶ " if stage == "img" else "") + "⚔️ VISION ARENA (CITRA)",
            type="primary" if stage == "img" else "secondary",
            use_container_width=True,
            on_click=go_to_arena,
            args=("img",),
        )
    with s2:
        st.button(
            ("▶ " if stage == "txt" else "") + "📜 SENTIMENT ORACLE (TEKS)",
            type="primary" if stage == "txt" else "secondary",
            use_container_width=True,
            on_click=go_to_arena,
            args=("txt",),
        )
    with s3:
        st.button(
            ("▶ " if stage == "tab" else "") + "🪙 GOLD GUILD (TABULAR)",
            type="primary" if stage == "tab" else "secondary",
            use_container_width=True,
            on_click=go_to_arena,
            args=("tab",),
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    if stage == "img":
        render_stage_image()
    elif stage == "txt":
        render_stage_text()
    else:
        render_stage_tabular()

    # Battle Log (Riwayat Prediksi Sesi Ini)
    if st.session_state.battle_log:
        with st.expander("📜 BATTLE LOG — RIWAYAT PREDIKSI TERAKHIR", expanded=False):
            for entry in st.session_state.battle_log:
                render_html(
                    f"""
                    <div class="battle-log-row">
                        <span style="color:#94a3b8;">[{entry['time']}]</span>
                        <b style="color:#38bdf8;">{html.escape(entry['stage'])}</b> →
                        <b style="color:#ffd700;">{html.escape(entry['result'])}</b>
                        <span style="color:#38e54d;">({entry['conf']})</span>
                    </div>
                    """
                )


# ==================== MULAI RENDER APLIKASI ====================
init_session_state()
inject_rpg_css()

active_page = st.session_state.active_page

# --- Sidebar Interaktif (Touchable Command Menu) ---
with st.sidebar:
    render_html(
        f"""
        <div style="text-align:center;margin-bottom:10px;padding:8px;border:3px solid #ffd700;background:#0b1026;box-shadow:4px 4px 0 #000;">
            <div style="font-family:'Press Start 2P',monospace;font-size:0.75rem;color:#ffd700;">
                {SVG_SWORD} COMMAND MENU
            </div>
            <div style="font-size:1.1rem;color:#94a3b8;margin-top:4px;">
                MODUL 6 • TRANSFER LEARNING
            </div>
        </div>
        """
    )

    # Panel Utama (Pengganti Party Status -> Tempat Testing Model)
    st.button(
        ("▶ " if active_page == "arena" else "") + "🎮 TESTING MODEL\nArena Uji 3 Model AI",
        key="nav_arena",
        type="primary" if active_page == "arena" else "secondary",
        use_container_width=True,
        on_click=go_to_page,
        args=("arena",),
    )

    render_html(
        """
        <div style="font-family:'Press Start 2P',monospace;font-size:0.56rem;color:#94a3b8;margin:14px 0 8px 2px;">
            ▼ HERO CODEX (KLIK INFO MODEL)
        </div>
        """
    )

    # 3 Kartu Model yang Bisa Diklik -> Penjelasan Masing-Masing Model
    st.button(
        ("▶ " if active_page == "info_img" else "") + "⚔️ KNIGHT: EFFICIENTNET\nInfo Model Citra (224x224)",
        key="nav_img",
        type="primary" if active_page == "info_img" else "secondary",
        use_container_width=True,
        on_click=go_to_page,
        args=("info_img",),
    )
    st.button(
        ("▶ " if active_page == "info_txt" else "") + "📜 MAGE: DISTILBERT\nInfo Model Teks (PyTorch)",
        key="nav_txt",
        type="primary" if active_page == "info_txt" else "secondary",
        use_container_width=True,
        on_click=go_to_page,
        args=("info_txt",),
    )
    st.button(
        ("▶ " if active_page == "info_tab" else "") + "🪙 MERCHANT: TABNET\nInfo Model Tabular (14 Fitur)",
        key="nav_tab",
        type="primary" if active_page == "info_tab" else "secondary",
        use_container_width=True,
        on_click=go_to_page,
        args=("info_tab",),
    )

    # Kotak Dialog GUIDE yang Dinamis di Sidebar
    guide_messages = {
        "arena": "Klik 3 stage di layar utama untuk menguji model, atau klik kartu Hero di atas untuk membaca penjelasan arsitekturnya!",
        "info_img": "Sedang membuka Codex Knight (EfficientNetB0). Tekan tombol emas di layar utama jika ingin langsung duel citra!",
        "info_txt": "Sedang membuka Codex Mage (DistilBERT). Pelajari konversi TF → PyTorch lalu coba mantra di Sentiment Oracle!",
        "info_tab": "Sedang membuka Codex Merchant (TabNet). Lihat alur 14 fitur & StandardScaler lalu uji di Gold Guild!",
    }
    render_rpg_dialog("GUIDE", guide_messages.get(active_page, guide_messages["arena"]))

# --- Routing Konten Utama ---
if active_page == "arena":
    render_testing_arena()
else:
    render_hero_codex(active_page)