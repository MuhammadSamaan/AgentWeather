PALETTES = {
    "Dark": {
        "bg": "#0C1117", "surface": "#151C25", "surface2": "#1C2531", "border": "#263241",
        "text": "#E6EDF3", "muted": "#93A0B2", "accent": "#2DD4BF", "accent_soft": "rgba(45,212,191,.14)",
        "good": "#34D399", "warn": "#FBBF24", "bad": "#F87171", "info": "#60A5FA",
        "line": "#38BDF8", "line2": "#FB923C", "shadow": "0 1px 2px rgba(0,0,0,.35)",
        "hero_a": "#10312E", "hero_b": "#12263F",
    },
    "Light": {
        "bg": "#F4F6F9", "surface": "#FFFFFF", "surface2": "#EDF1F5", "border": "#D8DFE8",
        "text": "#101828", "muted": "#566274", "accent": "#0F766E", "accent_soft": "rgba(15,118,110,.10)",
        "good": "#15803D", "warn": "#B45309", "bad": "#B91C1C", "info": "#1D4ED8",
        "line": "#0284C7", "line2": "#EA580C", "shadow": "0 1px 2px rgba(16,24,40,.08)",
        "hero_a": "#E3F4F1", "hero_b": "#E4EDF8",
    },
}

ACTIVE = {"name": "Dark"}


def palette():
    return PALETTES[ACTIVE["name"]]


def set_theme(name):
    ACTIVE["name"] = name if name in PALETTES else "Dark"
    return palette()


def css():
    p = palette()
    variables = ";".join(f"--{key.replace('_', '-')}:{value}" for key, value in p.items())
    return f"""
:root{{{variables}}}
.stApp{{background:var(--bg);color:var(--text)}}
.stApp,.stApp p,.stApp li,.stApp label,.stApp span,.stApp div,.stApp h1,.stApp h2,.stApp h3,.stApp h4{{color:var(--text)}}
[data-testid="stHeader"]{{background:transparent}}
[data-testid="stHeader"] svg,[data-testid="stSidebarCollapseButton"] svg,[data-testid="stExpandSidebarButton"] svg{{color:var(--text);fill:var(--text)}}
[data-testid="stMainMenuButton"],[data-testid="stAppDeployButton"],[data-testid="stToolbarActions"],[data-testid="stDecoration"],#MainMenu,footer{{display:none!important}}
[data-testid="stExpandSidebarButton"]{{background:var(--surface);border:1px solid var(--border);border-radius:10px}}
.block-container{{max-width:1240px;padding:1.6rem 1.6rem 3rem}}
.stApp a{{color:var(--accent)}}

[data-testid="stSidebar"]{{background:var(--surface);border-right:1px solid var(--border)}}
[data-testid="stSidebar"] .block-container,[data-testid="stSidebarUserContent"]{{padding-top:1.2rem}}
[data-testid="stSidebar"] hr{{border-color:var(--border)}}
.aw-brand{{display:flex;align-items:center;gap:12px;margin:.2rem 0 1.1rem}}
.aw-logo{{width:40px;height:40px;border-radius:12px;background:var(--accent);display:flex;align-items:center;
justify-content:center;font-weight:800;letter-spacing:-.02em;font-size:1rem;color:#fff!important}}
.aw-brand-name{{font-weight:700;font-size:1.1rem;line-height:1.1}}
.aw-brand-sub{{font-size:.78rem;color:var(--muted)!important}}
.aw-side-label{{font-size:.7rem;letter-spacing:.09em;text-transform:uppercase;color:var(--muted)!important;
margin:1.1rem 0 .35rem;font-weight:600}}
.aw-side-card{{background:var(--surface2);border:1px solid var(--border);border-radius:12px;padding:10px 12px;
font-size:.82rem;line-height:1.5;margin-top:.9rem}}
.aw-side-card b{{font-weight:650}}

[data-testid="stSidebar"] [role="radiogroup"]{{gap:2px}}
[data-testid="stSidebar"] [role="radiogroup"] label{{width:100%;padding:9px 14px;border-radius:8px;cursor:pointer;
border:0;margin:0;background:transparent}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{{background:var(--surface2)}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){{background:var(--accent-soft);
box-shadow:inset 3px 0 0 var(--accent);border-radius:4px 8px 8px 4px}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p{{font-weight:650;color:var(--accent)}}
[data-testid="stSidebar"] [role="radiogroup"] label>div>div:first-child{{display:none}}
[data-testid="stSidebar"] [role="radiogroup"] p{{font-size:.95rem}}
.st-key-theme [role="radiogroup"]{{flex-direction:row;gap:6px}}
.st-key-theme label{{width:auto!important;flex:1;justify-content:center}}
.st-key-theme label:has(input:checked){{box-shadow:inset 0 -3px 0 var(--accent)!important;border-radius:8px 8px 4px 4px!important}}

.stApp [data-baseweb="select"]>div{{background:var(--surface2);border-color:var(--border);border-radius:10px}}
.stApp [data-baseweb="select"] *{{color:var(--text)}}
[data-baseweb="popover"] ul,[data-baseweb="popover"] li,[data-baseweb="menu"]{{background:var(--surface);color:var(--text)}}
[data-baseweb="popover"] li:hover{{background:var(--surface2)}}
.stButton>button{{background:var(--surface);color:var(--text);border:1px solid var(--border);border-radius:10px;
box-shadow:var(--shadow)}}
.stButton>button:hover{{border-color:var(--accent);color:var(--accent)}}
.stButton>button p{{color:inherit}}
[data-testid="stExpander"]{{border:1px solid var(--border);border-radius:12px;background:var(--surface)}}
[data-testid="stExpander"] summary:hover{{color:var(--accent)}}

[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"]{{flex-direction:row;flex-wrap:wrap;gap:8px}}
[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"]{{border-bottom:1px solid var(--border);gap:4px}}
[data-testid="stMain"] [data-testid="stRadio"] label{{background:transparent;border:0;border-radius:0;
padding:8px 14px;margin:0 0 -1px;cursor:pointer;border-bottom:2px solid transparent}}
[data-testid="stMain"] [data-testid="stRadio"] label:hover{{background:var(--surface2)}}
[data-testid="stMain"] [data-testid="stRadio"] label>div>div:first-child{{display:none}}
[data-testid="stMain"] [data-testid="stRadio"] label:has(input:checked){{border-bottom-color:var(--accent)}}
[data-testid="stMain"] [data-testid="stRadio"] label:has(input:checked) p{{color:var(--accent);font-weight:650}}
[data-testid="stMain"] [data-testid="stRadio"] p{{font-size:.88rem}}

.aw-page-head{{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:12px;
margin-bottom:1.1rem}}
.aw-eyebrow{{font-size:.76rem;letter-spacing:.1em;text-transform:uppercase;color:var(--accent)!important;font-weight:700}}
.aw-title{{font-size:1.85rem;font-weight:750;line-height:1.15;margin:.25rem 0 .3rem;letter-spacing:-.01em}}
.aw-sub{{font-size:.95rem;color:var(--muted)!important;max-width:60ch}}
.aw-badge{{display:inline-flex;align-items:center;gap:8px;border-radius:999px;padding:6px 14px;font-size:.84rem;
font-weight:600;background:var(--surface);border:1px solid var(--border);white-space:nowrap}}
.aw-dot{{width:9px;height:9px;border-radius:50%;display:inline-block}}
.aw-card{{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:16px 18px;
box-shadow:var(--shadow);box-sizing:border-box;height:100%}}
.aw-card.top{{border-top:3px solid var(--accent)}}
.aw-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px}}
.aw-grid.wide{{grid-template-columns:repeat(auto-fit,minmax(250px,1fr))}}
.aw-label{{font-size:.8rem;color:var(--muted)!important;margin-bottom:.25rem;font-weight:600}}
.aw-value{{font-size:1.75rem;font-weight:750;line-height:1.15}}
.aw-value small{{font-size:.95rem;font-weight:600;color:var(--muted)!important}}
.aw-note{{font-size:.82rem;color:var(--muted)!important;margin-top:.3rem}}
.aw-h{{font-size:1.1rem;font-weight:700;margin:1.7rem 0 .7rem}}
.aw-center{{text-align:center}}
.aw-gauge{{display:block;margin:0 auto;width:100%;max-width:290px;height:auto;color:var(--text)}}
.aw-pill{{display:inline-block;border-radius:999px;padding:3px 14px;font-weight:650;font-size:.88rem}}
.aw-pill,.aw-pill *{{color:#fff!important}}
.aw-alert{{display:flex;gap:12px;border:1px solid var(--border);border-left:5px solid var(--info);
background:var(--surface);border-radius:12px;padding:12px 16px;margin-bottom:10px}}
.aw-alert.warning{{border-left-color:var(--warn)}}
.aw-alert.critical{{border-left-color:var(--bad)}}
.aw-alert-title{{font-size:.74rem;letter-spacing:.08em;text-transform:uppercase;font-weight:700;color:var(--muted)!important}}
.aw-alert-msg{{font-weight:650;margin:.1rem 0 .15rem}}
.aw-alert-adv{{font-size:.9rem;color:var(--muted)!important;line-height:1.45}}
.aw-calm{{border:1px dashed var(--border);border-radius:12px;padding:12px 16px;color:var(--muted)!important;margin-bottom:10px}}
.aw-advice-t{{font-weight:700;margin-bottom:.25rem}}
.aw-advice-x{{font-size:.92rem;line-height:1.5;color:var(--muted)!important}}
.aw-report{{font-size:1.02rem;line-height:1.7;white-space:pre-line}}
.aw-scroll{{overflow-x:auto;border:1px solid var(--border);border-radius:12px;background:var(--surface)}}
.aw-table{{border-collapse:collapse;width:100%;font-size:.88rem;margin:0!important}}
.aw-scroll{{margin-bottom:.4rem}}
.aw-table th,.aw-table td{{border-left:0;border-right:0;border-top:0}}
.aw-table th{{text-align:left;font-weight:650;color:var(--muted)!important;font-size:.78rem;letter-spacing:.03em;
padding:10px 14px;border-bottom:1px solid var(--border);white-space:nowrap;background:var(--surface2)}}
.aw-table td{{padding:9px 14px;border-bottom:1px solid var(--border);vertical-align:top}}
.aw-table tr:last-child td{{border-bottom:none}}
.aw-table td.num,.aw-table th.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
.aw-table td.pos{{color:var(--good)!important;font-weight:650}}
.aw-table td.neg{{color:var(--bad)!important;font-weight:650}}
.aw-img{{background:#fff;border:1px solid var(--border);border-radius:14px;padding:8px}}
.aw-footer{{margin-top:2.4rem;padding-top:1rem;border-top:1px solid var(--border);font-size:.8rem;color:var(--muted)!important}}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] *{{color:var(--muted)}}

@media (max-width:760px){{
.block-container{{padding:3.4rem .9rem 2.5rem}}
.aw-title{{font-size:1.4rem}}
.aw-value{{font-size:1.45rem}}
.aw-grid{{grid-template-columns:repeat(2,1fr);gap:10px}}
.aw-grid.wide{{grid-template-columns:1fr}}
.aw-card{{padding:13px 14px}}
.aw-table{{font-size:.82rem}}
.aw-table td,.aw-table th{{padding:8px 10px}}
}}
"""


def style_chart(chart):
    p = palette()
    return (chart.configure(background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=p["muted"], titleColor=p["muted"], gridColor=p["border"],
                            domainColor=p["border"], tickColor=p["border"], labelFontSize=11,
                            titleFontSize=11)
            .configure_legend(labelColor=p["text"], titleColor=p["text"], orient="bottom",
                              labelFontSize=12))


def line_colors():
    p = palette()
    return [p["line"], p["line2"]]