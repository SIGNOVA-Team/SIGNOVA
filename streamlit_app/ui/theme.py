from __future__ import annotations

from pathlib import Path

import streamlit as st

_CSS = Path(__file__).with_name("theme.css")

# Light appearance overrides the tokens, then the few dark-specific surfaces.
_LIGHT = """
:root{--night:#f6f4ff;--deep:#ffffff;--raise:#eeeaff;--violet:#5b45d6;--cyan:#006f7a;--lav:#4b35b8;--paper:#14173a;--soft:#454866;--line:rgba(48,40,120,.18);--warn:#7a4b00}
[data-testid="stSidebar"]{background:#ece9fb}
[data-testid="stSidebar"] label p,[data-testid="stWidgetLabel"] p{color:#14173a!important}
.panel,.model{background:#fff}
.stage{background:#fff}
div[data-baseweb="select"]>div,[data-testid="stTextInput"] input,[data-testid="stFileUploaderDropzone"],div[data-testid="stButton"] button,div[data-testid="stDownloadButton"] button{background-color:#fff;color:#14173a}
.stApp button[kind="primary"],.stApp [data-testid="stBaseButton-primary"]{background:linear-gradient(100deg,#cfc4ff,#8ff3ee)}
"""

_RTL = """
.block-container,[data-testid="stSidebar"]{direction:rtl;text-align:right}
.stApp h1,.stApp h2,.stApp h3{letter-spacing:0}
.stApp p,.stApp li,.stApp h3,.footer div,[data-testid="stCaptionContainer"]{unicode-bidi:plaintext}
.stage,[data-testid="stCode"],[data-testid="stDataFrame"],[data-testid="stVegaLiteChart"]{direction:ltr}
"""


def apply_theme(light: bool, rtl: bool) -> None:
    css = _CSS.read_text(encoding="utf-8")
    css += (_LIGHT if light else "") + (_RTL if rtl else "")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
