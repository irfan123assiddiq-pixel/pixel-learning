import base64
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
    page_title="Neo-City AI Quest - Modul 6",
    page_icon="🌃",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR = Path("models")
ASSETS_DIR = Path("assets")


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
    progress = (exp % 50) * 2
    ranks = [
        "STREET DRIFTER",
        "NEON SCOUT",
        "CIPHER TACTICIAN",
        "NIGHT RUNNER",
        "NEO-CITY ORACLE",
    ]
    rank_name = ranks[min(level - 1, len(ranks) - 1)]
    return level, progress, rank_name


# ==================== BACKGROUND KOTA MALAM (GAMBAR ASLI / FALLBACK SVG) ====================
FALLBACK_CITY_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 90" preserveAspectRatio="xMidYMax slice" shape-rendering="crispEdges">
  <rect width="160" height="90" fill="#060410"/>
  <rect x="12" y="14" width="1" height="3" fill="#6a2f6e"/><rect x="11" y="15" width="3" height="1" fill="#6a2f6e"/>
  <rect x="148" y="11" width="1" height="3" fill="#6a2f6e"/><rect x="147" y="12" width="3" height="1" fill="#6a2f6e"/>
  <rect x="74" y="8" width="1" height="1" fill="#8a3566"/>
  <rect x="0" y="28" width="34" height="62" fill="#0d0f29"/>
  <rect x="34" y="12" width="32" height="78" fill="#18173c"/>
  <rect x="66" y="0" width="44" height="90" fill="#121432"/>
  <rect x="110" y="0" width="50" height="90" fill="#0f2531"/>
  <rect x="26" y="34" width="30" height="56" fill="#2b1332"/>
  <rect x="40" y="34" width="20" height="56" fill="#4f2247"/>
  <rect x="40" y="26" width="16" height="8" fill="#3b1838"/>
  <rect x="30" y="24" width="22" height="8" fill="#1d4e4f"/>
  <rect x="31" y="25" width="20" height="6" fill="#3e9c8c"/>
  <rect x="33" y="26" width="6" height="4" fill="#1d4e4f"/>
  <rect x="43" y="26" width="6" height="4" fill="#1d4e4f"/>
  <rect x="34" y="27" width="4" height="2" fill="#7be0c3"/>
  <rect x="44" y="27" width="4" height="2" fill="#7be0c3"/>
  <rect x="62" y="26" width="32" height="64" fill="#2a2052"/>
  <rect x="68" y="26" width="22" height="64" fill="#3e2d6e"/>
  <rect x="65" y="42" width="2" height="3" fill="#9d91d4"/>
  <rect x="64" y="45" width="4" height="5" fill="#9d91d4"/>
  <rect x="64" y="50" width="1" height="4" fill="#7d6fb8"/>
  <rect x="67" y="50" width="1" height="4" fill="#7d6fb8"/>
  <rect x="104" y="36" width="42" height="54" fill="#11333d"/>
  <rect x="116" y="36" width="30" height="54" fill="#1b4d54"/>
  <g opacity="0.45">
    <rect x="122" y="38" width="2" height="3" fill="#58b89f"/>
    <rect x="136" y="38" width="2" height="3" fill="#58b89f"/>
    <rect x="120" y="41" width="20" height="12" fill="#2d7e85"/>
    <rect x="122" y="53" width="16" height="3" fill="#2d7e85"/>
    <rect x="124" y="44" width="4" height="2" fill="#0d2630"/>
    <rect x="132" y="44" width="4" height="2" fill="#0d2630"/>
    <rect x="124" y="49" width="12" height="2" fill="#0d2630"/>
  </g>
  <g fill="#c98f49" opacity="0.85">
    <rect x="6" y="38" width="2" height="2"/><rect x="10" y="38" width="2" height="2"/><rect x="14" y="38" width="2" height="2"/>
    <rect x="42" y="42" width="2" height="2"/><rect x="46" y="42" width="2" height="2"/><rect x="52" y="42" width="2" height="2"/>
    <rect x="42" y="52" width="2" height="2"/><rect x="48" y="52" width="2" height="2"/><rect x="54" y="52" width="2" height="2"/>
    <rect x="70" y="36" width="2" height="2"/><rect x="76" y="36" width="2" height="2"/><rect x="82" y="36" width="2" height="2"/>
    <rect x="72" y="46" width="2" height="2"/><rect x="80" y="46" width="2" height="2"/><rect x="86" y="46" width="2" height="2"/>
    <rect x="114" y="62" width="2" height="2"/><rect x="120" y="62" width="2" height="2"/><rect x="128" y="62" width="2" height="2"/>
    <rect x="136" y="62" width="2" height="2"/><rect x="142" y="62" width="2" height="2"/>
    <rect x="12" y="60" width="2" height="2"/><rect x="18" y="60" width="2" height="2"/><rect x="28" y="60" width="2" height="2"/>
    <rect x="44" y="64" width="2" height="2"/><rect x="50" y="64" width="2" height="2"/><rect x="74" y="62" width="2" height="2"/>
    <rect x="82" y="62" width="2" height="2"/><rect x="90" y="62" width="2" height="2"/>
  </g>
  <rect x="65" y="64" width="6" height="16" fill="#8a3566"/>
  <rect x="66" y="66" width="4" height="12" fill="#d96ca3"/>
  <rect x="108" y="64" width="8" height="16" fill="#2b6b6b"/>
  <rect x="118" y="64" width="6" height="16" fill="#8fa844" opacity="0.75"/>
  <g fill="#c45d95">
    <rect x="150" y="34" width="4" height="4"/>
    <rect x="150" y="40" width="4" height="4"/>
    <rect x="150" y="46" width="4" height="4"/>
    <rect x="150" y="52" width="4" height="4"/>
  </g>
  <g fill="#f0a8cf">
    <rect x="151" y="35" width="2" height="2"/>
    <rect x="151" y="41" width="2" height="2"/>
    <rect x="151" y="47" width="2" height="2"/>
    <rect x="151" y="53" width="2" height="2"/>
  </g>
  <rect x="0" y="80" width="160" height="10" fill="#181224"/>
  <rect x="0" y="82" width="160" height="2" fill="#4f3328"/>
  <g fill="#f2c166">
    <rect x="14" y="77" width="4" height="2"/><rect x="46" y="77" width="4" height="2"/>
    <rect x="78" y="77" width="4" height="2"/><rect x="110" y="77" width="4" height="2"/>
    <rect x="142" y="77" width="4" height="2"/>
  </g>
  <g fill="#78512c">
    <rect x="15" y="79" width="2" height="11"/><rect x="47" y="79" width="2" height="11"/>
    <rect x="79" y="79" width="2" height="11"/><rect x="111" y="79" width="2" height="11"/>
    <rect x="143" y="79" width="2" height="11"/>
  </g>
</svg>
"""


def get_city_background_url() -> tuple[str, bool]:
    mime_map = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
    }
    for ext, mime in mime_map.items():
        candidate = ASSETS_DIR / f"bg_city.{ext}"
        if candidate.exists():
            encoded = base64.b64encode(candidate.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{encoded}", True

    encoded_svg = base64.b64encode(FALLBACK_CITY_SVG.strip().encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded_svg}", False


# ==================== UTILITAS HTML & PIXEL ART SVG ====================
def render_html(raw_html: str):
    lines = [line.strip() for line in raw_html.splitlines() if line.strip()]
    st.markdown("\n".join(lines), unsafe_allow_html=True)


SVG_COIN = """
<svg width="22" height="22" viewBox="0 0 12 12" shape-rendering="crispEdges" style="vertical-align:middle;">
  <rect x="3" y="1" width="6" height="10" fill="#5c3618"/>
  <rect x="1" y="3" width="10" height="6" fill="#5c3618"/>
  <rect x="2" y="2" width="8" height="8" fill="#5c3618"/>
  <rect x="3" y="2" width="6" height="8" fill="#f2c166"/>
  <rect x="2" y="3" width="8" height="6" fill="#f2c166"/>
  <rect x="3" y="3" width="2" height="2" fill="#fff0c4"/>
  <rect x="5" y="4" width="2" height="4" fill="#c98f49"/>
</svg>
"""

SVG_HEART = """
<svg width="22" height="22" viewBox="0 0 11 10" shape-rendering="crispEdges" style="vertical-align:middle;">
  <rect x="2" y="0" width="3" height="1" fill="#1a0918"/>
  <rect x="6" y="0" width="3" height="1" fill="#1a0918"/>
  <rect x="1" y="1" width="4" height="1" fill="#d96ca3"/>
  <rect x="6" y="1" width="4" height="1" fill="#d96ca3"/>
  <rect x="0" y="2" width="11" height="3" fill="#d96ca3"/>
  <rect x="1" y="5" width="9" height="1" fill="#b84b86"/>
  <rect x="2" y="6" width="7" height="1" fill="#9e3972"/>
  <rect x="3" y="7" width="5" height="1" fill="#7e2d5a"/>
  <rect x="4" y="8" width="3" height="1" fill="#5a2042"/>
  <rect x="5" y="9" width="1" height="1" fill="#1a0918"/>
  <rect x="2" y="2" width="2" height="1" fill="#f8c8e2"/>
</svg>
"""

SVG_HEART_EMPTY = """
<svg width="22" height="22" viewBox="0 0 11 10" shape-rendering="crispEdges" style="vertical-align:middle;opacity:0.32;">
  <rect x="1" y="1" width="4" height="1" fill="#524570"/>
  <rect x="6" y="1" width="4" height="1" fill="#524570"/>
  <rect x="0" y="2" width="11" height="3" fill="#3b3054"/>
  <rect x="1" y="5" width="9" height="1" fill="#2d2342"/>
  <rect x="2" y="6" width="7" height="1" fill="#221936"/>
  <rect x="3" y="7" width="5" height="1" fill="#181229"/>
</svg>
"""

SVG_SWORD = """
<svg width="22" height="22" viewBox="0 0 12 12" shape-rendering="crispEdges" style="vertical-align:middle;">
  <rect x="9" y="1" width="2" height="2" fill="#9ae8d2"/>
  <rect x="8" y="2" width="2" height="2" fill="#58b89f"/>
  <rect x="7" y="3" width="2" height="2" fill="#9ae8d2"/>
  <rect x="6" y="4" width="2" height="2" fill="#3e9c8c"/>
  <rect x="5" y="5" width="2" height="2" fill="#2d7e85"/>
  <rect x="3" y="5" width="2" height="2" fill="#f2c166"/>
  <rect x="5" y="7" width="2" height="2" fill="#f2c166"/>
  <rect x="4" y="6" width="2" height="2" fill="#c98f49"/>
  <rect x="2" y="8" width="2" height="2" fill="#5a244f"/>
  <rect x="1" y="9" width="2" height="2" fill="#d96ca3"/>
</svg>
"""

SVG_SCROLL = """
<svg width="22" height="22" viewBox="0 0 12 12" shape-rendering="crispEdges" style="vertical-align:middle;">
  <rect x="2" y="1" width="8" height="2" fill="#b84b86"/>
  <rect x="3" y="3" width="6" height="6" fill="#261a3b"/>
  <rect x="4" y="4" width="4" height="1" fill="#7be0c3"/>
  <rect x="4" y="6" width="3" height="1" fill="#d96ca3"/>
  <rect x="2" y="9" width="8" height="2" fill="#b84b86"/>
</svg>
"""

SVG_TROPHY = """
<svg width="22" height="22" viewBox="0 0 12 12" shape-rendering="crispEdges" style="vertical-align:middle;">
  <rect x="3" y="1" width="6" height="5" fill="#f2c166"/>
  <rect x="1" y="2" width="2" height="3" fill="#c98f49"/>
  <rect x="9" y="2" width="2" height="3" fill="#c98f49"/>
  <rect x="4" y="2" width="2" height="2" fill="#fff0c4"/>
  <rect x="4" y="6" width="4" height="1" fill="#a86d32"/>
  <rect x="5" y="7" width="2" height="2" fill="#f2c166"/>
  <rect x="3" y="9" width="6" height="2" fill="#78512c"/>
</svg>
"""

SVG_LANTERN = """
<svg width="16" height="22" viewBox="0 0 8 12" shape-rendering="crispEdges" style="vertical-align:middle;">
  <rect x="3" y="0" width="2" height="2" fill="#5c3618"/>
  <rect x="2" y="2" width="4" height="1" fill="#7e2d5a"/>
  <rect x="1" y="3" width="6" height="6" fill="#c45d95"/>
  <rect x="2" y="4" width="4" height="4" fill="#f0a8cf"/>
  <rect x="2" y="9" width="4" height="1" fill="#7e2d5a"/>
  <rect x="3" y="10" width="2" height="2" fill="#f2c166"/>
</svg>
"""

SVG_PIXEL_STAR = """
<svg width="12" height="12" viewBox="0 0 7 7" shape-rendering="crispEdges" style="vertical-align:middle;">
  <rect x="3" y="0" width="1" height="7" fill="#f2c166"/>
  <rect x="0" y="3" width="7" height="1" fill="#f2c166"/>
  <rect x="2" y="2" width="3" height="3" fill="#fff0c4"/>
  <rect x="3" y="3" width="1" height="1" fill="#d96ca3"/>
</svg>
"""

SVG_ORACLE_AVATAR = """
<svg width="58" height="58" viewBox="0 0 16 16" shape-rendering="crispEdges" style="display:block;">
  <rect x="0" y="0" width="16" height="16" fill="#09151d"/>
  <rect x="3" y="2" width="2" height="3" fill="#7c5fa8"/>
  <rect x="11" y="2" width="2" height="3" fill="#7c5fa8"/>
  <rect x="4" y="4" width="1" height="2" fill="#58b89f"/>
  <rect x="11" y="4" width="1" height="2" fill="#58b89f"/>
  <rect x="3" y="5" width="10" height="7" fill="#2d7e85"/>
  <rect x="4" y="6" width="8" height="6" fill="#3e9c8c"/>
  <rect x="5" y="12" width="6" height="1" fill="#276a6e"/>
  <rect x="5" y="7" width="2" height="2" fill="#09151d"/>
  <rect x="9" y="7" width="2" height="2" fill="#09151d"/>
  <rect x="5" y="7" width="1" height="1" fill="#7be0c3"/>
  <rect x="9" y="7" width="1" height="1" fill="#7be0c3"/>
  <rect x="5" y="10" width="6" height="1" fill="#09151d"/>
  <rect x="4" y="9" width="1" height="1" fill="#09151d"/>
  <rect x="11" y="9" width="1" height="1" fill="#09151d"/>
  <rect x="2" y="14" width="12" height="1" fill="#184752"/>
</svg>
"""

SVG_HERO_KNIGHT = """
<svg width="128" height="128" viewBox="0 0 16 16" shape-rendering="crispEdges" style="display:block;margin:0 auto;">
  <rect x="0" y="0" width="16" height="16" fill="#091721"/>
  <rect x="6" y="1" width="4" height="1" fill="#7be0c3"/>
  <rect x="5" y="2" width="6" height="1" fill="#3e9c8c"/>
  <rect x="4" y="3" width="8" height="6" fill="#4f5878"/>
  <rect x="5" y="4" width="6" height="4" fill="#363e5c"/>
  <rect x="5" y="5" width="6" height="2" fill="#09151d"/>
  <rect x="6" y="5" width="1" height="2" fill="#7be0c3"/>
  <rect x="9" y="5" width="1" height="2" fill="#7be0c3"/>
  <rect x="3" y="9" width="10" height="6" fill="#1b4d54"/>
  <rect x="5" y="10" width="6" height="4" fill="#3e9c8c"/>
  <rect x="7" y="10" width="2" height="4" fill="#f2c166"/>
  <rect x="13" y="3" width="1" height="9" fill="#9ae8d2"/>
  <rect x="12" y="10" width="3" height="1" fill="#f2c166"/>
  <rect x="13" y="11" width="1" height="2" fill="#78512c"/>
</svg>
"""

SVG_HERO_MAGE = """
<svg width="128" height="128" viewBox="0 0 16 16" shape-rendering="crispEdges" style="display:block;margin:0 auto;">
  <rect x="0" y="0" width="16" height="16" fill="#140b24"/>
  <rect x="7" y="1" width="2" height="1" fill="#d96ca3"/>
  <rect x="6" y="2" width="4" height="2" fill="#5a244f"/>
  <rect x="4" y="4" width="8" height="2" fill="#73335a"/>
  <rect x="2" y="6" width="12" height="1" fill="#f2c166"/>
  <rect x="4" y="7" width="8" height="4" fill="#0d091a"/>
  <rect x="5" y="8" width="2" height="2" fill="#d96ca3"/>
  <rect x="9" y="8" width="2" height="2" fill="#d96ca3"/>
  <rect x="3" y="11" width="10" height="5" fill="#3a193b"/>
  <rect x="6" y="11" width="4" height="5" fill="#b84b86"/>
  <rect x="7" y="12" width="2" height="2" fill="#7be0c3"/>
  <rect x="13" y="3" width="2" height="2" fill="#f0a8cf"/>
  <rect x="13" y="5" width="1" height="10" fill="#78512c"/>
</svg>
"""

SVG_HERO_MERCHANT = """
<svg width="128" height="128" viewBox="0 0 16 16" shape-rendering="crispEdges" style="display:block;margin:0 auto;">
  <rect x="0" y="0" width="16" height="16" fill="#1a0f1f"/>
  <rect x="4" y="2" width="8" height="2" fill="#78512c"/>
  <rect x="3" y="4" width="10" height="2" fill="#f2c166"/>
  <rect x="7" y="3" width="2" height="2" fill="#d96ca3"/>
  <rect x="4" y="6" width="8" height="5" fill="#e6cfa3"/>
  <rect x="5" y="7" width="2" height="2" fill="#1b163d"/>
  <rect x="9" y="7" width="2" height="2" fill="#1b163d"/>
  <rect x="6" y="9" width="4" height="1" fill="#78512c"/>
  <rect x="3" y="11" width="10" height="5" fill="#4f2247"/>
  <rect x="5" y="11" width="6" height="5" fill="#c98f49"/>
  <rect x="7" y="12" width="2" height="3" fill="#fff0c4"/>
  <rect x="1" y="10" width="3" height="4" fill="#f2c166"/>
  <rect x="2" y="11" width="1" height="2" fill="#78512c"/>
</svg>
"""


def inject_rpg_css():
    bg_url, _ = get_city_background_url()
    css_template = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap');

    /* Latar kota malam cyberpunk + pixel texture */
    .stApp {
        background-color: #060410;
        background-image:
            linear-gradient(180deg, rgba(6, 4, 16, 0.72) 0%, rgba(16, 12, 34, 0.76) 55%, rgba(8, 8, 22, 0.84) 100%),
            url("__BG_URL__");
        background-size: cover;
        background-position: center bottom;
        background-attachment: fixed;
        background-repeat: no-repeat;
        image-rendering: pixelated;
        color: #ebe6f5;
        font-family: 'VT323', 'Courier New', monospace;
    }

    /* Overlay scanline piksel halus */
    .stApp::after {
        content: "";
        position: fixed;
        inset: 0;
        background: repeating-linear-gradient(
            0deg,
            rgba(0, 0, 0, 0.14) 0px,
            rgba(0, 0, 0, 0.14) 1px,
            transparent 1px,
            transparent 3px
        );
        pointer-events: none;
        z-index: 999;
    }

    header[data-testid="stHeader"] {
        background: rgba(6, 4, 16, 0.7) !important;
        border-bottom: 3px solid #2b1f47;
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

    /* Semua sudut tajam piksel */
    * {
        border-radius: 0px !important;
    }

    /* ========== SIDEBAR ========== */
    section[data-testid="stSidebar"] {
        background-color: rgba(11, 10, 30, 0.96) !important;
        background-image:
            radial-gradient(rgba(157, 145, 212, 0.08) 1px, transparent 1px) !important;
        background-size: 8px 8px !important;
        border-right: 4px solid #58b89f !important;
        box-shadow: 4px 0 0 #04030a, 8px 0 18px rgba(88, 184, 159, 0.16);
    }

    /* ===== NIGHT MENU: PLAKAT JUDUL 8-BIT KHUSUS (NON-KLIK / STEPPED PIXEL BORDER) ===== */
    .night-menu-crest {
        position: relative;
        text-align: center;
        padding: 14px 10px 12px 10px;
        margin: 8px 8px 18px 8px;
        background-color: #130b24;
        background-image:
            repeating-conic-gradient(rgba(217, 108, 163, 0.09) 0% 25%, transparent 0% 50%);
        background-size: 8px 8px;
        user-select: none;
        cursor: default;
        /* True 8-bit stepped pixel staircase border (sudut patah bertingkat) */
        box-shadow:
            /* Lapisan dalam amber tipis */
            inset 0 4px 0 0 #f2c166,
            inset 0 -4px 0 0 #a86d32,
            inset 4px 0 0 0 #f2c166,
            inset -4px 0 0 0 #a86d32,
            /* Batas hitam pemisah piksel */
            0 -4px 0 0 #04030a,
            0 4px 0 0 #04030a,
            -4px 0 0 0 #04030a,
            4px 0 0 0 #04030a,
            /* Frame luar magenta-teal berundak (stepped) */
            0 -8px 0 -4px #d96ca3,
            0 8px 0 -4px #58b89f,
            -8px 0 0 -4px #d96ca3,
            8px 0 0 -4px #58b89f,
            /* Outline luar gelap */
            -4px -4px 0 0 #d96ca3,
            4px -4px 0 0 #d96ca3,
            -4px 4px 0 0 #58b89f,
            4px 4px 0 0 #58b89f,
            /* Glow neon halus */
            0 0 16px rgba(217, 108, 163, 0.28);
    }
    .night-menu-badge {
        display: inline-block;
        font-family: 'Press Start 2P', monospace;
        font-size: 0.46rem;
        letter-spacing: 1.5px;
        color: #7be0c3;
        background: #090614;
        padding: 3px 7px;
        margin-bottom: 8px;
        border: 2px solid #58b89f;
    }
    .night-menu-title {
        font-family: 'Press Start 2P', monospace;
        font-size: 0.78rem;
        color: #f2c166;
        text-shadow: 2px 2px 0 #04030a, 0 0 8px rgba(242, 193, 102, 0.45);
        letter-spacing: 1px;
        line-height: 1.4;
    }
    .night-menu-sub {
        font-family: 'VT323', monospace;
        font-size: 1.15rem;
        color: #c8bfe3;
        margin-top: 6px;
        letter-spacing: 1.5px;
    }
    .night-menu-divider {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 6px;
        margin: 4px 0 14px 0;
        color: #5c3a6e;
        font-family: 'Press Start 2P', monospace;
        font-size: 0.5rem;
        user-select: none;
    }
    .night-menu-divider::before,
    .night-menu-divider::after {
        content: "";
        flex: 1;
        height: 4px;
        background: repeating-linear-gradient(90deg, #5c3a6e 0px, #5c3a6e 6px, transparent 6px, transparent 10px);
    }

    /* ========== TOMBOL NAVIGASI SIDEBAR (BERUNNDK PIKSEL) ========== */
    section[data-testid="stSidebar"] div.stButton > button {
        text-align: left !important;
        justify-content: flex-start !important;
        padding: 11px 14px !important;
        margin-bottom: 8px !important;
        line-height: 1.45 !important;
        white-space: pre-line !important;
        border: none !important;
        transition: transform 0.06s steps(2), box-shadow 0.06s steps(2);
    }
    section[data-testid="stSidebar"] div.stButton > button p {
        font-family: 'Press Start 2P', monospace !important;
        font-size: 0.6rem !important;
        line-height: 1.55 !important;
        margin: 0 !important;
    }
    section[data-testid="stSidebar"] button[kind="secondary"],
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
        background-color: #151233 !important;
        color: #c8bfe3 !important;
        box-shadow:
            inset 0 3px 0 0 #2e2559,
            inset 0 -3px 0 0 #0b091c,
            0 -3px 0 0 #4d3363,
            0 3px 0 0 #4d3363,
            -3px 0 0 0 #4d3363,
            3px 0 0 0 #4d3363,
            3px 6px 0 0 #04030a !important;
    }
    section[data-testid="stSidebar"] button[kind="secondary"]:hover,
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
        background-color: #361738 !important;
        color: #f8d4e8 !important;
        transform: translate(-2px, -2px);
        box-shadow:
            inset 0 3px 0 0 #5e2961,
            inset 0 -3px 0 0 #1f0c21,
            0 -3px 0 0 #d96ca3,
            0 3px 0 0 #d96ca3,
            -3px 0 0 0 #d96ca3,
            3px 0 0 0 #d96ca3,
            5px 8px 0 0 #04030a !important;
    }
    section[data-testid="stSidebar"] button[kind="primary"],
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
        background-color: #163d45 !important;
        color: #f2c166 !important;
        transform: translate(-1px, -1px);
        box-shadow:
            inset 0 3px 0 0 #2d7e85,
            inset 0 -3px 0 0 #0b2229,
            0 -3px 0 0 #58b89f,
            0 3px 0 0 #58b89f,
            -3px 0 0 0 #58b89f,
            3px 0 0 0 #58b89f,
            4px 7px 0 0 #04030a,
            0 0 12px rgba(88, 184, 159, 0.25) !important;
    }

    /* ========== TOMBOL UTAMA DI CANVAS (8-BIT CHUNKY) ========== */
    section[data-testid="stMain"] div.stButton > button,
    section[data-testid="stMain"] div.stFormSubmitButton > button,
    .main div.stButton > button,
    .main div.stFormSubmitButton > button {
        border: none !important;
        margin: 4px 0 !important;
        transition: transform 0.06s steps(2);
    }
    section[data-testid="stMain"] div.stButton > button[kind="primary"],
    section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-primary"],
    section[data-testid="stMain"] div.stFormSubmitButton > button,
    .main div.stButton > button[kind="primary"],
    .main div.stFormSubmitButton > button {
        font-family: 'Press Start 2P', monospace !important;
        font-size: 0.7rem !important;
        background-color: #f2c166 !important;
        color: #140b18 !important;
        padding: 12px 18px !important;
        text-transform: uppercase;
        box-shadow:
            inset 4px 4px 0 0 #fff0c4,
            inset -4px -4px 0 0 #a86d32,
            0 -3px 0 0 #04030a,
            0 3px 0 0 #04030a,
            -3px 0 0 0 #04030a,
            3px 0 0 0 #04030a,
            4px 7px 0 0 #04030a !important;
    }
    section[data-testid="stMain"] div.stButton > button[kind="primary"]:active,
    section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-primary"]:active {
        transform: translate(3px, 3px);
    }
    section[data-testid="stMain"] div.stButton > button[kind="primary"] p,
    section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-primary"] p,
    section[data-testid="stMain"] div.stFormSubmitButton > button p,
    .main div.stButton > button[kind="primary"] p,
    .main div.stFormSubmitButton > button p {
        font-family: 'Press Start 2P', monospace !important;
        font-size: 0.68rem !important;
        color: #140b18 !important;
    }
    section[data-testid="stMain"] div.stButton > button[kind="secondary"],
    section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-secondary"],
    .main div.stButton > button[kind="secondary"] {
        background-color: rgba(18, 20, 50, 0.92) !important;
        color: #c8bfe3 !important;
        padding: 10px 14px !important;
        box-shadow:
            inset 0 3px 0 0 #2e295c,
            inset 0 -3px 0 0 #0c0d24,
            0 -3px 0 0 #5c3a6e,
            0 3px 0 0 #5c3a6e,
            -3px 0 0 0 #5c3a6e,
            3px 0 0 0 #5c3a6e,
            4px 6px 0 0 #04030a !important;
    }
    section[data-testid="stMain"] div.stButton > button[kind="secondary"] p,
    section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-secondary"] p,
    .main div.stButton > button[kind="secondary"] p {
        font-family: 'Press Start 2P', monospace !important;
        font-size: 0.62rem !important;
    }
    section[data-testid="stMain"] div.stButton > button[kind="secondary"]:hover,
    section[data-testid="stMain"] div.stButton > button[data-testid="stBaseButton-secondary"]:hover,
    .main div.stButton > button[kind="secondary"]:hover {
        color: #f8d4e8 !important;
        background-color: rgba(58, 25, 59, 0.95) !important;
        transform: translate(-2px, -2px);
        box-shadow:
            inset 0 3px 0 0 #7a367d,
            inset 0 -3px 0 0 #240d26,
            0 -3px 0 0 #d96ca3,
            0 3px 0 0 #d96ca3,
            -3px 0 0 0 #d96ca3,
            3px 0 0 0 #d96ca3,
            6px 8px 0 0 #04030a !important;
    }

    /* ========== PANEL & BANNER BERUNNDK PIKSEL (NOTCHED CORNERS) ========== */
    .rpg-banner {
        background: linear-gradient(90deg, rgba(24, 16, 48, 0.92) 0%, rgba(58, 25, 59, 0.88) 52%, rgba(16, 45, 56, 0.9) 100%);
        padding: 18px 22px;
        margin: 6px 4px 22px 4px;
        box-shadow:
            inset 0 4px 0 0 rgba(123, 224, 195, 0.25),
            inset 0 -4px 0 0 #78512c,
            0 -4px 0 0 #58b89f,
            0 4px 0 0 #58b89f,
            -4px 0 0 0 #58b89f,
            4px 0 0 0 #58b89f,
            0 -8px 0 -4px #04030a,
            0 8px 0 -4px #04030a,
            -8px 0 0 -4px #04030a,
            8px 0 0 -4px #04030a,
            6px 10px 0 0 #04030a;
    }
    .rpg-banner-title {
        font-family: 'Press Start 2P', monospace;
        font-size: 1.15rem;
        color: #f2c166;
        text-shadow: 3px 3px 0 #060410, 0 0 10px rgba(242, 193, 102, 0.4);
        margin: 0 0 8px 0;
        line-height: 1.5;
    }
    .rpg-banner-sub {
        font-family: 'VT323', monospace;
        font-size: 1.35rem;
        color: #c2b8e0;
        margin: 0;
    }

    .rpg-box {
        background-color: rgba(14, 13, 36, 0.9);
        background-image: radial-gradient(rgba(157, 145, 212, 0.06) 1px, transparent 1px);
        background-size: 8px 8px;
        padding: 16px 18px;
        margin: 6px 4px 20px 4px;
        box-shadow:
            inset 0 3px 0 0 #2a2457,
            inset 0 -3px 0 0 #080717,
            0 -3px 0 0 #5c3a6e,
            0 3px 0 0 #5c3a6e,
            -3px 0 0 0 #5c3a6e,
            3px 0 0 0 #5c3a6e,
            5px 8px 0 0 #04030a;
    }
    .rpg-box-title {
        font-family: 'Press Start 2P', monospace;
        font-size: 0.72rem;
        color: #7be0c3;
        text-shadow: 2px 2px 0 #04030a;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 3px dashed #5a244f;
    }

    /* ========== INPUT, SELECT, NUMBER INPUT (+/-), DAN SLIDER 8-BIT ========== */
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div,
    div[data-baseweb="select"] > div,
    section[data-testid="stFileUploaderDropzone"] {
        background-color: rgba(9, 8, 24, 0.92) !important;
        border: 3px solid #5c3a6e !important;
        box-shadow: 3px 3px 0 #04030a !important;
        color: #ebe6f5 !important;
    }
    div[data-baseweb="input"] > div:focus-within,
    div[data-baseweb="textarea"] > div:focus-within,
    div[data-baseweb="select"] > div:focus-within {
        border-color: #58b89f !important;
        box-shadow: 3px 3px 0 #04030a, 0 0 8px rgba(88, 184, 159, 0.35) !important;
    }
    /* Tombol - dan + pada number_input dibuat bergaya piksel */
    div[data-testid="stNumberInput"] button {
        background-color: #211942 !important;
        color: #f2c166 !important;
        border-left: 2px solid #5c3a6e !important;
    }
    div[data-testid="stNumberInput"] button:hover {
        background-color: #5a244f !important;
        color: #fff0c4 !important;
    }
    label[data-testid="stWidgetLabel"] p {
        font-size: 1.25rem !important;
        color: #d4cbe8 !important;
    }

    /* Label fitur tabular bergaya piksel */
    .pixel-field-label {
        font-family: 'Press Start 2P', monospace;
        font-size: 0.56rem;
        color: #f2c166;
        margin: 10px 0 4px 0;
        text-shadow: 2px 2px 0 #04030a;
    }

    /* SLIDER PIKSEL 8-BIT */
    div[data-testid="stSlider"] {
        padding-top: 6px !important;
        padding-bottom: 4px !important;
    }
    div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div {
        height: 12px !important;
        background-color: #070614 !important;
        border: 2px solid #5c3a6e !important;
        box-shadow: 2px 2px 0 #04030a !important;
    }
    div[data-testid="stSlider"] div[role="slider"] {
        width: 20px !important;
        height: 20px !important;
        background-color: #f2c166 !important;
        border: 3px solid #04030a !important;
        box-shadow:
            inset 3px 3px 0 #fff0c4,
            inset -3px -3px 0 #a86d32,
            2px 2px 0 #04030a !important;
    }
    div[data-testid="stSlider"] div[data-testid="stSliderThumbValue"],
    div[data-testid="stSlider"] div[data-testid="stSliderTickBarMin"],
    div[data-testid="stSlider"] div[data-testid="stSliderTickBarMax"] {
        font-family: 'Press Start 2P', monospace !important;
        font-size: 0.52rem !important;
        color: #7be0c3 !important;
    }

    /* ========== HP / EXP BAR PIKSEL BERSEGMEN ========== */
    .rpg-stat-row {
        margin-bottom: 12px;
    }
    .rpg-stat-header {
        display: flex;
        justify-content: space-between;
        font-family: 'Press Start 2P', monospace;
        font-size: 0.62rem;
        margin-bottom: 6px;
        color: #ebe6f5;
    }
    .rpg-bar-outer {
        width: 100%;
        height: 22px;
        background-color: #070614;
        box-shadow:
            0 -3px 0 0 #5a4b7a,
            0 3px 0 0 #5a4b7a,
            -3px 0 0 0 #5a4b7a,
            3px 0 0 0 #5a4b7a,
            4px 6px 0 0 #04030a;
        overflow: hidden;
    }
    .rpg-bar-fill {
        height: 100%;
        background-image:
            linear-gradient(180deg, rgba(255,255,255,0.28) 0%, rgba(255,255,255,0.28) 25%, transparent 25%, transparent 78%, rgba(0,0,0,0.3) 78%),
            repeating-linear-gradient(90deg, transparent 0px, transparent 10px, rgba(6,4,16,0.55) 10px, rgba(6,4,16,0.55) 13px);
        transition: width 0.35s steps(10);
    }

    /* ========== BADGE HASIL PREDIKSI ========== */
    .rpg-result-badge {
        background: linear-gradient(180deg, rgba(16, 45, 56, 0.92) 0%, rgba(12, 12, 34, 0.94) 100%);
        padding: 16px;
        text-align: center;
        margin: 6px 4px 18px 4px;
        box-shadow:
            inset 0 3px 0 0 rgba(255, 240, 196, 0.25),
            0 -4px 0 0 #f2c166,
            0 4px 0 0 #f2c166,
            -4px 0 0 0 #f2c166,
            4px 0 0 0 #f2c166,
            5px 8px 0 0 #04030a;
    }
    .rpg-result-label {
        font-family: 'Press Start 2P', monospace;
        font-size: 0.62rem;
        color: #9d91d4;
        margin-bottom: 8px;
    }
    .rpg-result-value {
        font-family: 'Press Start 2P', monospace;
        font-size: 1.12rem;
        color: #f2c166;
        text-shadow: 3px 3px 0 #04030a, 0 0 10px rgba(242, 193, 102, 0.4);
        margin-bottom: 8px;
        word-break: break-word;
    }

    /* ========== KOTAK DIALOG KARAKTER RPG ========== */
    .rpg-dialog-box {
        display: flex;
        gap: 14px;
        align-items: flex-start;
        background: linear-gradient(180deg, rgba(17, 51, 61, 0.94) 0%, rgba(17, 14, 38, 0.96) 100%);
        padding: 14px 16px;
        margin: 16px 4px 8px 4px;
        position: relative;
        box-shadow:
            inset 0 3px 0 0 #2d7e85,
            inset 0 -3px 0 0 #0a1b24,
            0 -4px 0 0 #58b89f,
            0 4px 0 0 #58b89f,
            -4px 0 0 0 #58b89f,
            4px 0 0 0 #58b89f,
            6px 9px 0 0 #04030a;
    }
    .rpg-dialog-portrait {
        border: 3px solid #d96ca3;
        box-shadow: 3px 3px 0 #04030a;
        flex-shrink: 0;
        background: #09151d;
    }
    .rpg-dialog-speaker {
        display: inline-block;
        background: #d96ca3;
        color: #14081c;
        font-family: 'Press Start 2P', monospace;
        font-size: 0.56rem;
        padding: 4px 8px;
        border: 2px solid #04030a;
        margin-bottom: 8px;
    }
    .rpg-dialog-text {
        font-family: 'VT323', monospace;
        font-size: 1.3rem;
        line-height: 1.3;
        color: #f0ecf8;
        text-shadow: 2px 2px 0 #04030a;
        margin: 0;
    }
    .rpg-blink {
        color: #f2c166;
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

    /* ========== HUD, SKILL CHIPS, QUEST PILLS, BATTLE LOG ========== */
    .skill-chip {
        background: rgba(11, 12, 32, 0.9);
        padding: 10px 12px;
        margin: 4px 2px 12px 2px;
        box-shadow:
            0 -3px 0 0 #452852,
            0 3px 0 0 #452852,
            -3px 0 0 0 #452852,
            3px 0 0 0 #452852,
            4px 6px 0 0 #04030a;
    }
    .skill-title {
        font-family: 'Press Start 2P', monospace;
        font-size: 0.6rem;
        color: #7be0c3;
        margin-bottom: 6px;
    }
    .skill-desc {
        font-size: 1.2rem;
        color: #dcd5eb;
        line-height: 1.3;
    }
    .quest-pill {
        display: inline-block;
        padding: 4px 10px;
        border: 2px solid #04030a;
        font-family: 'Press Start 2P', monospace;
        font-size: 0.52rem;
        margin-right: 6px;
        margin-bottom: 6px;
        box-shadow: 2px 2px 0 #04030a;
    }
    .hud-bar {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        background: rgba(14, 13, 36, 0.9);
        padding: 12px 16px;
        margin: 4px 4px 18px 4px;
        box-shadow:
            inset 0 3px 0 0 #381b3b,
            0 -3px 0 0 #b84b86,
            0 3px 0 0 #b84b86,
            -3px 0 0 0 #b84b86,
            3px 0 0 0 #b84b86,
            5px 8px 0 0 #04030a;
    }
    .battle-log-row {
        background: rgba(12, 12, 32, 0.92);
        border-left: 4px solid #f2c166;
        padding: 6px 10px;
        margin-bottom: 6px;
        font-size: 1.15rem;
        color: #ebe6f5;
    }
    </style>
    """
    render_html(css_template.replace("__BG_URL__", bg_url))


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
            <div style="font-size:1.2rem; color:#7be0c3;">SIGNAL STRENGTH: {confidence:.2f}%</div>
        </div>
        """
    )


def render_player_hud():
    level, progress, rank_name = get_player_rank(st.session_state.player_exp)
    tested = st.session_state.tested_models

    def pill(label: str, done: bool) -> str:
        bg = "#58b89f" if done else "#1e1a3b"
        fg = "#060410" if done else "#8e82ad"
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
                <div style="font-family:'Press Start 2P',monospace;font-size:0.64rem;color:#f2c166;margin-bottom:6px;">
                    {SVG_TROPHY} LV.{level} {rank_name} &nbsp;|&nbsp; EXP: {st.session_state.player_exp}
                </div>
                <div style="width:240px;height:14px;background:#0a091a;border:2px solid #58b89f;">
                    <div style="width:{progress}%;height:100%;background-color:#58b89f;background-image:repeating-linear-gradient(90deg,transparent 0px,transparent 10px,rgba(6,4,16,0.5) 10px,rgba(6,4,16,0.5) 13px);"></div>
                </div>
            </div>
            <div>
                <div style="font-family:'Press Start 2P',monospace;font-size:0.54rem;color:#9d91d4;margin-bottom:6px;">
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
            <div class="rpg-box" style="background:rgba(58,25,59,0.92);">
                <div style="font-family:'Press Start 2P',monospace;font-size:0.74rem;color:#f2c166;">
                    {SVG_TROPHY} ACHIEVEMENT UNLOCKED: NEO-CITY GRANDMASTER!
                </div>
                <div style="font-size:1.25rem;color:#ebe6f5;margin-top:6px;">
                    Ketiga model Transfer Learning (EfficientNetB0, DistilBERT, dan TabNet) berhasil diuji di sektor malam ini!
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
        tone = "CRITICAL SCAN! Sinyal optik sangat jernih di bawah lampu neon."
    elif confidence >= 60:
        tone = "Scan berhasil, meski ada sedikit distorsi pencahayaan atau sudut tangan."
    else:
        tone = "Sinyal agak kabur! Coba latar yang kontras agar sensor membaca lebih tajam."
    return (
        f"{tone} Target terdeteksi sebagai <b>{html.escape(label.upper())}</b> ({confidence:.1f}%). "
        f"Saran taktik: balas dengan <b>{counter_move}</b> untuk menang!"
    )


def get_text_insight(label: str, confidence: float) -> str:
    lbl = label.lower()
    if lbl == "positive":
        mood = "Sinyal ulasan POSITIF (+HP)! Aura pesan ini terang seperti lentera kota."
    elif lbl == "negative":
        mood = "Peringatan! Terdeteksi aura NEGATIF (-HP). Ada keluhan penting yang perlu diperhatikan."
    else:
        mood = "Sinyal ulasan cenderung NETRAL (Balanced). Pesan bersifat informatif atau datar."
    return f"{mood} DistilBERT mencatat tingkat keyakinan sebesar <b>{confidence:.1f}%</b>."


def get_tabular_insight(label: str, confidence: float, raw_inputs: dict) -> str:
    age = raw_inputs.get("age", "-")
    hrs = raw_inputs.get("hours-per-week", "-")
    cap = raw_inputs.get("capital-gain", 0)
    if ">50K" in label:
        rank = "SYNDICATE GOLD TIER (&gt;50K)! Profil ini diprediksi punya potensi pendapatan tinggi."
    else:
        rank = "STREET TIER (&lt;=50K). Profil ini berada pada kategori pendapatan standar."
    return (
        f"{rank} TabNet menilai kombinasi atribut usia ({age}), jam kerja ({hrs}/minggu), "
        f"dan capital gain ({cap}) dengan keyakinan <b>{confidence:.1f}%</b>."
    )


# ==================== HALAMAN PENJELASAN MODEL (HERO CODEX) ====================
HERO_CODEX = {
    "info_img": {
        "stage_key": "img",
        "title": "KNIGHT: EFFICIENTNET-B0",
        "subtitle": "SECTOR 01: VISION GUARDIAN • TASK 1 (KLASIFIKASI CITRA)",
        "accent": "#58b89f",
        "avatar_svg": SVG_HERO_KNIGHT,
        "icon_svg": SVG_SWORD,
        "file_check": lambda: (MODELS_DIR / "image_model.keras").exists()
        or (MODELS_DIR / "image_model.h5").exists(),
        "overview": (
            "EfficientNetB0 adalah arsitektur Convolutional Neural Network (CNN) yang menerapkan "
            "<b>Compound Scaling</b>—menyeimbangkan kedalaman, lebar, dan resolusi gambar secara proporsional. "
            "Pada proyek ini, bobot <i>pretrained</i> ImageNet dipakai sebagai fondasi <i>transfer learning</i> "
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
            ("SKILL 4: SOFTMAX STRIKE", "Menghasilkan probabilitas 3 kelas yang divisualisasikan ke EXP Bar & counter move."),
        ],
        "oracle_tip": "Sensor Knight paling akurat di foto tangan berlatar terang dan kontras jelas. Klik tombol di kiri untuk langsung duel!",
    },
    "info_txt": {
        "stage_key": "txt",
        "title": "MAGE: DISTILBERT",
        "subtitle": "SECTOR 02: SENTIMENT ORACLE • TASK 2 (KLASIFIKASI TEKS)",
        "accent": "#d96ca3",
        "avatar_svg": SVG_HERO_MAGE,
        "icon_svg": SVG_SCROLL,
        "file_check": lambda: (MODELS_DIR / "bert_text_model" / "config.json").exists()
        or (MODELS_DIR / "bert_text_model" / "bert_text_model" / "config.json").exists(),
        "overview": (
            "DistilBERT adalah versi ramping BERT hasil <b>Knowledge Distillation</b> yang tetap mempertahankan "
            "pemahaman konteks dua arah (<i>bidirectional self-attention</i>). Di proyek ini, model dilatih sebagai "
            "<code>TFDistilBertForSequenceClassification</code> pada 17.337 ulasan lalu bobotnya dikonversi ke "
            "<b>PyTorch</b> agar berjalan mulus berdampingan dengan Keras 3 tanpa bentrok."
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
        "oracle_tip": "Karena dilatih pada ulasan Bahasa Inggris, gunakan kalimat Bahasa Inggris saat menguji Mage agar pembacaan sinyalnya akurat!",
    },
    "info_tab": {
        "stage_key": "tab",
        "title": "MERCHANT: TABNET",
        "subtitle": "SECTOR 03: GOLD APPRAISER • TASK 3 (KLASIFIKASI TABULAR)",
        "accent": "#f2c166",
        "avatar_svg": SVG_HERO_MERCHANT,
        "icon_svg": SVG_COIN,
        "file_check": lambda: (MODELS_DIR / "tabnet_model.zip").exists()
        and (MODELS_DIR / "tabular_scaler.pkl").exists()
        and (MODELS_DIR / "tabular_features.json").exists(),
        "overview": (
            "TabNet adalah arsitektur <i>deep learning</i> khusus data tabular yang memakai mekanisme "
            "<b>Sequential Attention</b> untuk memilih fitur paling penting di tiap langkah keputusan, dilatih melalui "
            "<i>self-supervised pretraining</i> (<code>TabNetPretrainer</code> → <code>TabNetClassifier</code>). "
            "Model memprediksi kategori penghasilan <b>&lt;=50K</b> atau <b>&gt;50K</b>."
        ),
        "specs": [
            ("Arsitektur Dasar", "TabNetClassifier (PyTorch TabNet • Transfer Learning)"),
            ("File Aset", "tabnet_model.zip + tabular_scaler.pkl + tabular_features.json"),
            ("Dataset Latih", "tabular.csv (43.957 baris, 14 fitur + 1 target)"),
            ("Komposisi Fitur", "6 fitur numerik & 8 fitur kategorikal"),
            ("Preprocessing", "LabelEncoder per kategori + StandardScaler (CPU mode)"),
        ],
        "skills": [
            ("SKILL 1: CATEGORY ENCODE", "Menerjemahkan 8 pilihan dropdown (education, occupation, dll.) ke kode numerik persis seperti training."),
            ("SKILL 2: STANDARD SCALER", "Menormalkan 14 fitur menggunakan mean & standar deviasi dari tabular_scaler.pkl."),
            ("SKILL 3: SPARSEMAX ATTENTION", "Memfokuskan bobot pada fitur kunci seperti capital-gain, education-num, dan hours-per-week."),
            ("SKILL 4: GOLD VERDICT", "Menentukan tier pendapatan (<=50K vs >50K) lengkap dengan probabilitas GP Bar."),
        ],
        "oracle_tip": "File tabnet_model.zip tidak boleh diekstrak karena pytorch-tabnet membacanya langsung sebagai arsip!",
    },
}


def render_hero_codex(page_key: str):
    hero = HERO_CODEX[page_key]
    ready = hero["file_check"]()
    status_color = "#58b89f" if ready else "#e06c65"
    status_text = "ONLINE & READY IN MODELS/" if ready else "MISSING FILE IN MODELS/"

    render_html(
        f"""
        <div class="rpg-banner">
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
            <div class="rpg-box" style="text-align:center;">
                <div class="rpg-box-title">HERO SPRITE</div>
                <div style="border:4px solid {hero['accent']};display:inline-block;box-shadow:4px 4px 0 #04030a;margin-bottom:12px;">
                    {hero['avatar_svg']}
                </div>
                <div style="font-family:'Press Start 2P',monospace;font-size:0.58rem;color:{status_color};">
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
                <p style="font-size:1.28rem;line-height:1.4;color:#ebe6f5;margin:0;">{hero['overview']}</p>
            </div>
            """
        )

        rows_html = "".join(
            f"""
            <div style="display:flex;justify-content:space-between;gap:12px;padding:7px 0;border-bottom:2px dashed #452852;font-size:1.18rem;">
                <span style="color:#9d91d4;">{html.escape(k)}</span>
                <span style="color:#f2c166;text-align:right;">{html.escape(v)}</span>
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
                <div class="rpg-box-title">{SVG_SWORD} SECTOR 01: ROCK / PAPER / SCISSORS SCANNER</div>
                <div style="font-size:1.22rem; color:#7be0c3;">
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

    image_source = (
        st.file_uploader(
            "Upload gambar tangan (JPG / JPEG / PNG) untuk memulai scan:",
            type=["jpg", "jpeg", "png"],
        )
        if input_mode == "📁 Upload File Gambar"
        else st.camera_input("Arahkan tangan (Rock / Paper / Scissors) lalu ambil foto:")
    )

    if image_source is not None:
        image = Image.open(image_source)

        col_kiri, col_kanan = st.columns([1, 1.3])
        with col_kiri:
            render_html('<div class="rpg-box-title">TARGET SPRITE</div>')
            st.image(image, caption="Input Citra", use_container_width=True)

        with col_kanan:
            with st.spinner("Memindai gestur di bawah lampu neon..."):
                probs = predict_image(img_model, image, img_size)

            pred_idx = int(np.argmax(probs))
            pred_label = class_names[pred_idx]
            confidence = float(probs[pred_idx]) * 100

            sig = f"img:{getattr(image_source, 'name', 'cam')}:{getattr(image_source, 'size', 0)}"
            if st.session_state.get("last_img_sig") != sig:
                st.session_state["last_img_sig"] = sig
                record_prediction("img", "VISION ARENA", pred_label.upper(), confidence)

            render_result_card("DETECTED MOVE", pred_label.upper(), confidence, SVG_SWORD)

            render_html('<div class="rpg-box-title">PROBABILITY EXP BARS</div>')
            bar_colors = ["#58b89f", "#f2c166", "#d96ca3"]
            for idx, cls in enumerate(class_names):
                pct = float(probs[idx]) * 100
                color = "#58b89f" if idx == pred_idx else bar_colors[idx % len(bar_colors)]
                render_rpg_bar(cls, pct, color, tag="EXP")

        render_rpg_dialog("AI ORACLE", get_image_insight(pred_label, confidence))
    else:
        render_rpg_dialog(
            "AI ORACLE",
            "Selamat datang di Sector 01! Unggah foto tangan atau nyalakan kamera (Rock, Paper, Scissors) untuk memulai scan (+25 EXP).",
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
                <div class="rpg-box-title">{SVG_SCROLL} SECTOR 02: DISTILBERT SENTIMENT ORACLE</div>
                <div style="font-size:1.22rem; color:#f0a8cf;">
                    [READY] Model: <b>bert_text_model/</b> &nbsp;|&nbsp; Max Tokens: <b>{txt_max_len}</b> &nbsp;|&nbsp; Kelas: <b>{html.escape(', '.join(txt_classes).upper())}</b>
                </div>
            </div>
            """
        )
    except Exception as e:
        st.error(f"Gagal memuat model teks: {e}")
        return

    st.caption("Coba cepat dengan contoh transmisi teks:")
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
        "Tulis pesan / ulasan (Bahasa Inggris):",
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
            with st.spinner("Membaca sinyal kalimat..."):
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
                    "negative": "#c45d95",
                    "neutral": "#f2c166",
                    "positive": "#58b89f",
                }
                for idx, cls in enumerate(txt_classes):
                    pct = float(probs[idx]) * 100
                    color = sentiment_colors.get(cls.lower(), "#9d91d4")
                    render_rpg_bar(cls, pct, color, tag="HP")

            render_rpg_dialog("AI ORACLE", get_text_insight(pred_label, confidence))
    else:
        render_rpg_dialog(
            "AI ORACLE",
            "Pilih tombol contoh di atas atau ketik ulasan Bahasa Inggris sendiri, lalu tekan ANALISIS SENTIMEN!",
        )


# ==================== STAGE ARENA: TABULAR (SLIDER + NUMBER INPUT SINKRON) ====================
def sync_num_from_slider(col: str):
    st.session_state[f"tab_num_{col}"] = st.session_state[f"tab_sld_{col}"]


def sync_slider_from_num(col: str):
    st.session_state[f"tab_sld_{col}"] = st.session_state[f"tab_num_{col}"]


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
        final_val = int(round(clamped)) if is_int else float(clamped)
        st.session_state[f"tab_num_{col}"] = final_val
        st.session_state[f"tab_sld_{col}"] = final_val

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
                <div class="rpg-box-title">{SVG_COIN} SECTOR 03: TABNET GOLD GUILD PREDICTOR</div>
                <div style="font-size:1.22rem; color:#f2c166;">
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

    # Inisialisasi state awal agar slider & number_input selalu sinkron
    for col in num_cols:
        stats = num_stats[col]
        mn, mx, med = stats["min"], stats["max"], stats["median"]
        is_int = all(float(v).is_integer() for v in (mn, mx, med))
        clamped = min(max(med, mn), mx)
        default_val = int(round(clamped)) if is_int else float(clamped)
        if f"tab_num_{col}" not in st.session_state:
            st.session_state[f"tab_num_{col}"] = default_val
        if f"tab_sld_{col}" not in st.session_state:
            st.session_state[f"tab_sld_{col}"] = st.session_state[f"tab_num_{col}"]

    for col in cat_cols:
        key = f"tab_cat_{col}"
        options = list(cat_mappings[col].keys())
        if key not in st.session_state or st.session_state[key] not in options:
            st.session_state[key] = options[0]

    st.caption("Isi cepat profil karakter contoh:")
    pr1, pr2 = st.columns(2)
    with pr1:
        st.button(
            "🪙 PRESET: STREET TIER (<=50K)",
            use_container_width=True,
            on_click=apply_tabular_preset,
            args=("low", num_cols, num_stats, cat_cols, cat_mappings),
        )
    with pr2:
        st.button(
            "👑 PRESET: SYNDICATE (>50K)",
            use_container_width=True,
            on_click=apply_tabular_preset,
            args=("high", num_cols, num_stats, cat_cols, cat_mappings),
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # Panel Input (tanpa st.form agar slider <-> number_input sinkron instan)
    col_num, col_cat = st.columns([1.25, 1.0], gap="large")
    raw_inputs = {}

    with col_num:
        render_html('<div class="rpg-box-title">ATRIBUT NUMERIK (SLIDER &amp; KETIK / + -)</div>')
        for col in num_cols:
            stats = num_stats[col]
            mn, mx, med = stats["min"], stats["max"], stats["median"]
            is_int = all(float(v).is_integer() for v in (mn, mx, med))

            if is_int:
                min_v, max_v, step_v = int(mn), int(mx), 1
                range_text = f"{min_v:,} – {max_v:,}"
            else:
                min_v, max_v = float(mn), float(mx)
                step_v = round((max_v - min_v) / 100.0, 4) or 0.1
                range_text = f"{min_v:.2f} – {max_v:.2f}"

            render_html(
                f'<div class="pixel-field-label">▸ {html.escape(col.upper())} '
                f'<span style="color:#9d91d4;font-family:VT323,monospace;font-size:1.1rem;">[{range_text}]</span></div>'
            )

            c_sld, c_num = st.columns([1.45, 1.0], gap="small")
            with c_sld:
                if min_v < max_v:
                    st.slider(
                        col,
                        min_value=min_v,
                        max_value=max_v,
                        step=step_v,
                        key=f"tab_sld_{col}",
                        on_change=sync_num_from_slider,
                        args=(col,),
                        label_visibility="collapsed",
                    )
            with c_num:
                st.number_input(
                    col,
                    min_value=min_v,
                    max_value=max_v,
                    step=step_v,
                    key=f"tab_num_{col}",
                    on_change=sync_slider_from_num,
                    args=(col,),
                    label_visibility="collapsed",
                )

            raw_inputs[col] = st.session_state[f"tab_num_{col}"]

    with col_cat:
        render_html('<div class="rpg-box-title">ATRIBUT KATEGORIKAL (CLASS)</div>')
        for col in cat_cols:
            options = list(cat_mappings[col].keys())
            selected = st.selectbox(col, options=options, key=f"tab_cat_{col}")
            raw_inputs[col] = cat_mappings[col][selected]

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    submitted = st.button("🪙 HITUNG GOLD TIER (+25 EXP)", type="primary", use_container_width=True)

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
                color = "#f2c166" if ">50K" in cls else "#58b89f"
                render_rpg_bar(cls, pct, color, tag="GP")

        render_rpg_dialog("AI ORACLE", get_tabular_insight(pred_label, confidence, raw_inputs))
    else:
        render_rpg_dialog(
            "AI ORACLE",
            "Geser slider piksel atau ketik langsung angkanya (bisa juga pakai + / - atau Preset), lalu klik HITUNG GOLD TIER!",
        )


# ==================== HALAMAN TESTING ARENA ====================
def render_testing_arena():
    render_html(
        f"""
        <div class="rpg-banner">
            <div class="rpg-banner-title">{SVG_LANTERN} NEO-CITY AI TERMINAL {SVG_LANTERN}</div>
            <p class="rpg-banner-sub">
                Uji ketiga model Transfer Learning di balik lampu neon kota malam dan kumpulkan EXP!
            </p>
        </div>
        """
    )

    render_player_hud()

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

    if st.session_state.battle_log:
        with st.expander("📜 BATTLE LOG — RIWAYAT PREDIKSI TERAKHIR", expanded=False):
            for entry in st.session_state.battle_log:
                render_html(
                    f"""
                    <div class="battle-log-row">
                        <span style="color:#9d91d4;">[{entry['time']}]</span>
                        <b style="color:#7be0c3;">{html.escape(entry['stage'])}</b> →
                        <b style="color:#f2c166;">{html.escape(entry['result'])}</b>
                        <span style="color:#d96ca3;">({entry['conf']})</span>
                    </div>
                    """
                )


# ==================== MULAI RENDER APLIKASI ====================
init_session_state()
inject_rpg_css()

active_page = st.session_state.active_page

with st.sidebar:
    # Plakat Judul NIGHT MENU dengan border berundak piksel (bukan tombol)
    render_html(
        f"""
        <div class="night-menu-crest">
            <div class="night-menu-badge">★ SYSTEM TITLE ★</div>
            <div class="night-menu-title">
                {SVG_LANTERN} NIGHT MENU {SVG_LANTERN}
            </div>
            <div class="night-menu-sub">
                {SVG_PIXEL_STAR} MODUL 6 • NEO-CITY AI {SVG_PIXEL_STAR}
            </div>
        </div>
        <div class="night-menu-divider">COMMAND</div>
        """
    )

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
        <div class="night-menu-divider" style="margin-top:14px;">HERO CODEX</div>
        """
    )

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

    guide_messages = {
        "arena": "Pilih salah satu sektor di layar utama untuk menguji model, atau klik kartu Hero di atas untuk membaca detail arsitekturnya!",
        "info_img": "Membuka arsip Knight (EfficientNetB0). Tekan tombol amber di layar utama untuk kembali duel citra!",
        "info_txt": "Membuka arsip Mage (DistilBERT). Pelajari konversi TF → PyTorch lalu coba transmisi teks!",
        "info_tab": "Membuka arsip Merchant (TabNet). Lihat alur 14 fitur & StandardScaler lalu uji di Gold Guild!",
    }
    render_rpg_dialog("GUIDE", guide_messages.get(active_page, guide_messages["arena"]))

if active_page == "arena":
    render_testing_arena()
else:
    render_hero_codex(active_page)