"""Tactical Command Centre theme: CSS, HTML helpers, Plotly template and map markers.

Presentation only. Nothing in this module reads data, trains models or changes results;
pages pass already-computed values in and get styled HTML / figures out.

Design rules kept here in one place:
  * all colours are CSS variables in :root (see _CSS) and mirrored in the Python constants below;
  * status colours are always paired with a shape icon and a text label (colour-blind safe);
  * bright status reds/greens are used for fills and edges only; text uses lighter tints that
    pass WCAG AA (>= 4.5:1) on every surface colour;
  * every animation is switched off under prefers-reduced-motion.
"""
from __future__ import annotations

import base64
import html as _h
from datetime import datetime, timedelta, timezone
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"

# ---------------------------------------------------------------- palette (mirrors :root)
BG, SURFACE, CARD = "#0F1410", "#1A2119", "#232C21"
LINE, LINE_SOFT = "#3A4632", "#2E3829"
OLIVE, KHAKI, SAND = "#4B5320", "#C3B091", "#D8CBA8"
SAFFRON, WHITE, INDIA_GREEN, NAVY = "#FF9933", "#FFFFFF", "#138808", "#000080"
TEXT, MUTED = "#E8E4D8", "#9BA38F"
FONT_HEAD = "'Black Ops One', 'Stardos Stencil', Impact, sans-serif"
FONT_UI = "Rajdhani, Saira, system-ui, sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, Menlo, monospace"

# status -> fill/edge colour, AA-safe text tint, display label, shape
STATUS = {
    "Red":   {"color": "#E5484D", "text": "#FF8B8E", "label": "RED",   "shape": "triangle"},
    "Amber": {"color": "#F5A524", "text": "#FFC453", "label": "AMBER", "shape": "diamond"},
    "Green": {"color": "#46A758", "text": "#7BD88A", "label": "GREEN", "shape": "circle"},
    "info":  {"color": KHAKI,     "text": SAND,      "label": "INFO",  "shape": "square"},
}
RISK_TO_STATUS = {"High": "Red", "Medium": "Amber", "Low": "Green"}
# categorical series colours for non-status charts (deliberately avoid status red/green)
CATEGORICAL = ["#D8B86A", "#7FA7C9", "#FF9933", "#9CC069", "#C792EA", "#4FC1B0", "#E8E4D8", "#B0A48A"]

# ---------------------------------------------------------------- navigation (display names only)
# key, script path (relative to Home.py), display label, icon asset, sector code
PAGES = [
    ("home",      "Home.py",                     "Command Overview",    "icon_command", "CMD-00"),
    ("demand",    "pages/1_Demand_Forecast.py",  "Demand Intel",        "icon_intel",   "INT-01"),
    ("inventory", "pages/2_Inventory_Alerts.py", "Depot Stock Status",  "icon_depot",   "STK-02"),
    ("routes",    "pages/3_Routes_and_ETA.py",   "Convoy Routes & ETA", "icon_convoy",  "RTE-03"),
    ("models",    "pages/4_Model_Evaluation.py", "Model Debrief",       "icon_debrief", "DBF-04"),
    ("upload",    "pages/5_Upload_Data.py",      "Data Intake",         "icon_intake",  "DAT-05"),
]
PAGE_BY_KEY = {p[0]: p for p in PAGES}


# ---------------------------------------------------------------- small utilities
def _svg(name: str) -> str:
    return (ASSETS / f"{name}.svg").read_text(encoding="utf-8").strip()


def _data_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def _flat(markup: str) -> str:
    """Strip indentation and blank lines so Streamlit's Markdown parser treats the
    string as one raw-HTML block (indented lines would otherwise become code blocks)."""
    return " ".join(line.strip() for line in markup.splitlines() if line.strip())


def render(markup: str, target=None) -> None:
    (target or st).markdown(_flat(markup), unsafe_allow_html=True)


def esc(x) -> str:
    return _h.escape(str(x))


def _inline_icon(name: str, size: int = 18) -> str:
    svg = _svg(name).replace('stroke="#000"', 'stroke="currentColor"')
    return svg.replace("<svg ", f'<svg width="{size}" height="{size}" aria-hidden="true" ', 1)


def chakra_svg(size: int = 28, spin: bool = False) -> str:
    """24-spoke wheel drawn from primitives (decorative; not the State Emblem)."""
    spokes = "".join(
        f'<line x1="0" y1="0" x2="0" y2="-9.6" transform="rotate({i * 15})"/>' for i in range(24))
    cls = ' class="tc-spin"' if spin else ""
    return (f'<svg{cls} width="{size}" height="{size}" viewBox="-12 -12 24 24" aria-hidden="true">'
            f'<circle r="11.6" fill="#F4F1E8"/><circle r="10.4" fill="none" stroke="{NAVY}" stroke-width="1.3"/>'
            f'<g stroke="{NAVY}" stroke-width=".7">{spokes}</g><circle r="1.9" fill="{NAVY}"/></svg>')


def _status_icon(status: str, size: int = 12) -> str:
    s = STATUS.get(status, STATUS["info"])
    shape = {
        "triangle": '<path d="M6 .8 11.4 10.6H.6Z" fill="currentColor"/>'
                    f'<path d="M6 4.2v3.3" stroke="{BG}" stroke-width="1.5"/><circle cx="6" cy="9" r=".8" fill="{BG}"/>',
        "diamond":  f'<path d="M6 .6 11.4 6 6 11.4.6 6Z" fill="currentColor"/><path d="M3.8 6h4.4" stroke="{BG}" stroke-width="1.5"/>',
        "circle":   f'<circle cx="6" cy="6" r="5.4" fill="currentColor"/><path d="m3.4 6.1 1.8 1.8 3.5-3.6" fill="none" stroke="{BG}" stroke-width="1.5"/>',
        "square":   '<rect x="1" y="1" width="10" height="10" rx="1" fill="currentColor"/>',
    }[s["shape"]]
    return f'<svg width="{size}" height="{size}" viewBox="0 0 12 12" aria-hidden="true">{shape}</svg>'


def _norm_status(status: str) -> str:
    status = RISK_TO_STATUS.get(status, status)
    return status if status in STATUS else "info"


# ---------------------------------------------------------------- public HTML helpers
def status_badge(status: str, text: str | None = None) -> str:
    """Pill with shape icon + text. Accepts Red/Amber/Green, High/Medium/Low or 'info'."""
    label = text or (status.upper() if status in RISK_TO_STATUS else STATUS[_norm_status(status)]["label"])
    key = _norm_status(status).lower()
    return f'<span class="tc-badge tc-badge--{key}">{_status_icon(_norm_status(status))}{esc(label)}</span>'


def kpi_card(label: str, value, delta: str | None = None, status: str = "info",
             badge: str | None = None, pulse: bool | None = None) -> str:
    """Dog-tag / ammo-crate style KPI. Returns HTML; place several with kpi_row()."""
    key = _norm_status(status)
    pulse = (key == "Red") if pulse is None else pulse
    dot = '<span class="tc-pulse" aria-hidden="true"></span>' if pulse else ""
    badge_html = status_badge(key, badge) if badge is not None or key != "info" else ""
    delta_html = f'<span class="tc-kpi__delta">{esc(delta)}</span>' if delta else ""
    return f"""
    <div class="tc-kpi tc-kpi--{key.lower()}">
      <div class="tc-kpi__label">{dot}<span>{esc(label)}</span></div>
      <div class="tc-kpi__value">{esc(value)}</div>
      <div class="tc-kpi__foot">{badge_html}{delta_html}</div>
    </div>"""


def kpi_row(*cards: str, target=None) -> None:
    render(f'<div class="tc-kpi-row">{"".join(cards)}</div>', target)


def section_header(text: str, sub: str | None = None, radar: bool = False, target=None) -> None:
    """Briefing-label header: '// TEXT' + chevron rule, optional plain-language subtitle."""
    radar_html = ('<div class="tc-radar" aria-hidden="true"><span class="tc-radar__sweep"></span>'
                  '<span class="tc-radar__blip" style="top:30%;left:62%"></span>'
                  '<span class="tc-radar__blip" style="top:64%;left:34%;animation-delay:1.4s"></span></div>'
                  if radar else "")
    sub_html = f'<div class="tc-section__sub">{esc(sub)}</div>' if sub else ""
    render(f"""
    <div class="tc-section{' tc-section--radar' if radar else ''}">
      {radar_html}
      <div class="tc-section__row"><h3 class="tc-section__tag"><span aria-hidden="true">//&nbsp;</span>{esc(text.upper())}</h3>
      <span class="tc-section__rule" aria-hidden="true"></span></div>
      {sub_html}
    </div>""", target)


def chevron_divider(target=None) -> None:
    render('<div class="tc-divider" role="separator"><span></span></div>', target)


def page_header(page: str, title: str) -> None:
    key, _, label, icon, code = PAGE_BY_KEY.get(page, PAGE_BY_KEY["home"])
    render(f"""
    <div class="tc-pagehead">
      <div class="tc-pagehead__icon">{_inline_icon(icon, 26)}</div>
      <div><div class="tc-kicker">{code} &nbsp;//&nbsp; SECTOR BRIEF</div>
      <h1 class="tc-h1">{esc(title)}</h1></div>
    </div>""")


def ops_topbar(page: str) -> None:
    _, _, label, _, code = PAGE_BY_KEY.get(page, PAGE_BY_KEY["home"])
    ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    now = ist.strftime("%d %b %Y · %H:%M:%S").upper()
    render(f"""
    <div class="tc-topbar">
      <div class="tc-topbar__left"><span class="tc-topbar__unit">FWD SUPPLY CMD</span>
      <span class="tc-topbar__sep">/</span><span class="tc-topbar__page">{code} · {esc(label.upper())}</span></div>
      <div class="tc-topbar__right">
        <span class="tc-tag" title="All figures are synthetic">SYNTHETIC DATA</span>
        <span class="tc-clock"><span class="tc-clock__lbl">OPS CLOCK</span>
        <span id="tc-ops-clock" class="tc-mono">{now} IST</span></span>
        <span class="tc-pill"><span class="tc-pill__dot" aria-hidden="true"></span>SYSTEM STATUS: OPERATIONAL</span>
      </div>
    </div>""")
    # Tiny same-origin iframe that ticks the clock above once a second (falls back to the
    # server-rendered time if scripts are blocked). Its container is hidden by CSS.
    import streamlit.components.v1 as components
    with st.container(key="tcclock"):
        _clock_script(components)


def _clock_script(components) -> None:
    components.html("""<script>
    const f=new Intl.DateTimeFormat('en-GB',{timeZone:'Asia/Kolkata',day:'2-digit',month:'short',
      year:'numeric',hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23'});
    function t(){try{const el=window.parent.document.getElementById('tc-ops-clock');if(!el)return;
      const p=Object.fromEntries(f.formatToParts(new Date()).map(x=>[x.type,x.value]));
      el.textContent=`${p.day} ${p.month.toUpperCase()} ${p.year} · ${p.hour}:${p.minute}:${p.second} IST`;}catch(e){}}
    t();setInterval(t,1000);</script>""", height=0)


def jai_hind_badge() -> str:
    return f"""
    <div class="tc-jh">
      <div class="tc-jh__wheel">{chakra_svg(38, spin=True)}</div>
      <div class="tc-jh__body"><div class="tc-jh__text">JAI HIND</div>
      <div class="tc-jh__bar" aria-hidden="true"></div>
      <div class="tc-jh__sub">Forward Supply Command</div></div>
    </div>"""


def sidebar_nav(active: str) -> None:
    sb = st.sidebar
    render(jai_hind_badge(), sb)
    render('<div class="tc-nav-label">// NAVIGATION</div>', sb)
    for key, path, label, _, _ in PAGES:
        with sb.container(key=f"tcnav_{key}"):
            st.page_link(path, label=label)
    render('<div class="tc-nav-gap"></div>', sb)


def hero_banner(meta: list[str] | None = None) -> None:
    """Home-page hero: waving tricolour, convoy on a mountain road, helicopter overhead."""
    truck = _svg("truck")
    truck_inner = truck[truck.index(">") + 1: truck.rindex("</svg>")]
    heli = _svg("helicopter")
    heli_inner = heli[heli.index(">") + 1: heli.rindex("</svg>")]

    # flag: 12 vertical slices that bob with a phase offset -> waving cloth
    slices = []
    for i in range(12):
        x, amp = 44 + i * 6, round(0.4 + i * 0.28, 2)
        slices.append(
            f'<g class="tc-flag-s" style="--a:{amp};animation-delay:-{i * 0.13:.2f}s">'
            f'<rect x="{x}" y="26" width="6.4" height="16" fill="{SAFFRON}"/>'
            f'<rect x="{x}" y="42" width="6.4" height="16" fill="{WHITE}"/>'
            f'<rect x="{x}" y="58" width="6.4" height="16" fill="{INDIA_GREEN}"/></g>')
    spokes = "".join(f'<line x2="0" y2="-6.2" transform="rotate({i * 15})"/>' for i in range(24))
    chakra = (f'<g class="tc-flag-s" style="--a:2.08;animation-delay:-0.78s">'
              f'<g transform="translate(80 50)"><circle r="6.6" fill="none" stroke="{NAVY}" stroke-width=".9"/>'
              f'<g stroke="{NAVY}" stroke-width=".45">{spokes}</g><circle r="1.2" fill="{NAVY}"/></g></g>')
    trucks = "".join(
        f'<g transform="translate({1000 + i * 92} 111)"><g class="tc-bob" style="animation-delay:-{i * .17:.2f}s">'
        f'{truck_inner}</g></g>' for i in range(4))
    chips = "".join(f'<span class="tc-chip">{esc(m)}</span>' for m in (meta or []))

    render(f"""
    <section class="tc-hero" aria-label="Forward Supply Command">
      <svg class="tc-hero__art" viewBox="0 0 1800 160" preserveAspectRatio="xMinYMid slice" aria-hidden="true">
        <defs><linearGradient id="tcSky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="#1D2619"/><stop offset="1" stop-color="#0F1410"/></linearGradient></defs>
        <rect width="1800" height="160" fill="url(#tcSky)"/>
        <g fill="none" stroke="{KHAKI}" stroke-opacity=".07">
          <path d="M0 40 Q300 10 600 38 T1200 30 T1800 36"/><path d="M0 62 Q320 34 640 60 T1240 52 T1800 58"/>
          <path d="M0 84 Q340 60 680 82 T1280 76 T1800 80"/></g>
        <path d="M0 120 L120 86 L210 104 L330 58 L430 96 L560 50 L690 92 L800 64 L930 98 L1060 44 L1180 90 L1300 60 L1420 96 L1540 52 L1660 88 L1800 70 V160 H0Z" fill="#1A2317"/>
        <path d="M560 50 L540 61 L578 60Z M1060 44 L1040 56 L1080 55Z M1540 52 L1522 63 L1558 62Z M330 58 L314 68 L346 67Z" fill="{SAND}" fill-opacity=".18"/>
        <path d="M0 134 L160 112 L300 124 L470 100 L640 122 L820 104 L980 124 L1150 98 L1330 120 L1510 102 L1680 122 L1800 110 V160 H0Z" fill="#141B12"/>
        <path d="M1330 120 L1380 112 L1350 106 L1400 98" fill="none" stroke="{KHAKI}" stroke-opacity=".25" stroke-dasharray="3 3"/>
        <rect y="140" width="1800" height="6" fill="#2A3224"/>
        <path d="M0 143 H1800" stroke="{KHAKI}" stroke-opacity=".35" stroke-dasharray="14 12"/>
        <rect y="146" width="1800" height="14" fill="#0D110C"/>
        <g class="tc-heli"><g transform="translate(1680 10) scale(.6)">{heli_inner}
          <path class="tc-rotor" d="M6 4H74" stroke="{SAND}" stroke-width="2"/></g></g>
        <g class="tc-convoy">{trucks}</g>
        <path d="M40 18 V150" stroke="{KHAKI}" stroke-width="2.4"/><circle cx="40" cy="17" r="2.6" fill="{SAND}"/>
        <rect x="33" y="148" width="14" height="4" fill="{KHAKI}"/>
        <g class="tc-flag">{''.join(slices)}{chakra}</g>
      </svg>
      <div class="tc-hero__scrim"></div>
      <div class="tc-hero__text">
        <div class="tc-kicker">CMD-00 &nbsp;//&nbsp; COMMAND OVERVIEW</div>
        <h1 class="tc-hero__title">FORWARD SUPPLY COMMAND</h1>
        <div class="tc-hero__sub">Predictive Logistics • Indian Army (Academic Prototype)</div>
        <div class="tc-hero__chips">{chips}</div>
      </div>
    </section>""")


def footer_html(disclaimer: str) -> str:
    return f"""
    <footer class="tc-footer">
      <div class="tc-footer__row">{status_badge('info', 'ACADEMIC PROTOTYPE · SYNTHETIC DATA')}
      <span class="tc-footer__text">{esc(disclaimer)}</span></div>
      <div class="tc-footer__meta">Indian Army Predictive Logistics &amp; Forward Supply Chain Management System ·
      B.Tech CSE (Data Science) minor project · not an official Indian Army product</div>
    </footer>"""


# ---------------------------------------------------------------- dataframe styling
def style_status(df, col: str, palette: dict, alpha: str = "26"):
    """Row tint by status (low alpha) + bold, AA-safe text tint on the status cell itself."""
    def _row(r):
        c = palette.get(r[col])
        return [f"background-color: {c}{alpha}" if c else ""] * len(r)

    def _cell(v):
        t = STATUS[_norm_status(v)]["text"] if v in palette else None
        return f"color: {t}; font-weight: 700" if t else ""

    sty = df.style.apply(_row, axis=1)
    cell_map = getattr(sty, "map", None) or sty.applymap  # pandas < 2.1 fallback
    return cell_map(_cell, subset=[col])


# ---------------------------------------------------------------- folium markers
_MAP_CSS = """<style>
@keyframes tcPing{0%{transform:scale(.6);opacity:.9}100%{transform:scale(1.9);opacity:0}}
.tc-mk-ping{position:absolute;inset:0;border-radius:50%;border:2px solid #E5484D;animation:tcPing 1.6s ease-out infinite}
@media (prefers-reduced-motion: reduce){.tc-mk-ping{animation:none;display:none}}
.leaflet-tooltip{background:#232C21;color:#E8E4D8;border:1px solid #C3B091;font-family:Rajdhani,sans-serif;font-weight:600}
.leaflet-popup-content-wrapper,.leaflet-popup-tip{background:#232C21;color:#E8E4D8;border:1px solid #C3B091}
.leaflet-popup-content{font-family:Rajdhani,sans-serif;font-size:14px}
.leaflet-container{background:#0F1410}
.leaflet-tile-pane{filter:invert(100%) hue-rotate(180deg) brightness(92%) contrast(88%) saturate(35%) sepia(18%)}
.leaflet-control-attribution{background:rgba(15,20,16,.8)!important;color:#9BA38F!important}
.leaflet-control-attribution a{color:#D8CBA8!important}
.leaflet-bar a{background:#232C21!important;color:#E8E4D8!important;border-color:#3A4632!important}
</style>"""


def style_folium_map(m) -> None:
    """Dark ops-room look for the Leaflet map. CARTO's dark_matter tiles now need an API key,
    so the existing OpenStreetMap tiles are kept and darkened with a CSS filter instead."""
    import folium
    m.get_root().header.add_child(folium.Element(_MAP_CSS))


def depot_marker(level: str):
    """DivIcon whose shape AND letter encode risk (triangle H / diamond M / circle L)."""
    import folium
    c = STATUS[_norm_status(level)]["color"]
    letter = {"High": "H", "Medium": "M", "Low": "L"}.get(level, "?")
    shape = {
        "High":   f'<path d="M13 2 24.5 23H1.5Z" fill="{c}" stroke="{BG}" stroke-width="1.6"/>',
        "Medium": f'<path d="M13 1.5 24.5 13 13 24.5 1.5 13Z" fill="{c}" stroke="{BG}" stroke-width="1.6"/>',
    }.get(level, f'<circle cx="13" cy="13" r="10.5" fill="{c}" stroke="{BG}" stroke-width="1.6"/>')
    ty = 19 if level == "High" else 17
    ping = '<span class="tc-mk-ping"></span>' if level == "High" else ""
    html = (f'<div style="position:relative;width:26px;height:26px">{ping}'
            f'<svg width="26" height="26" viewBox="0 0 26 26" style="position:relative">{shape}'
            f'<text x="13" y="{ty}" text-anchor="middle" font-family="JetBrains Mono,monospace" '
            f'font-size="10" font-weight="700" fill="{BG}">{letter}</text></svg></div>')
    return folium.DivIcon(html=html, icon_size=(26, 26), icon_anchor=(13, 13), class_name="tc-divicon")


def hub_marker():
    import folium
    html = (f'<svg width="24" height="24" viewBox="0 0 24 24">'
            f'<rect x="2" y="2" width="20" height="20" rx="2" fill="{CARD}" stroke="{KHAKI}" stroke-width="1.6"/>'
            f'<path d="M6 8h12v9H6zM6 11h12M12 8v9" fill="none" stroke="{SAND}" stroke-width="1.4"/></svg>')
    return folium.DivIcon(html=html, icon_size=(24, 24), icon_anchor=(12, 12), class_name="tc-divicon")


def route_line_style(level: str) -> dict:
    """Line weight + dash pattern also encode risk, not just colour."""
    return {"High": {"weight": 5, "dash_array": None},
            "Medium": {"weight": 4, "dash_array": "9 7"},
            "Low": {"weight": 3, "dash_array": "2 7"}}.get(level, {"weight": 3, "dash_array": None})


def map_legend() -> str:
    return (f'<div class="tc-legend">{status_badge("High", "HIGH ▲ solid")}'
            f'{status_badge("Medium", "MEDIUM ◆ dashed")}{status_badge("Low", "LOW ● dotted")}'
            f'<span class="tc-legend__hub"><span class="tc-legend__sq"></span>Supply hub</span></div>')


# ---------------------------------------------------------------- plotly template
def _register_plotly_template() -> None:
    grid, axis = "rgba(195,176,145,0.13)", "rgba(195,176,145,0.38)"
    ax = dict(gridcolor=grid, linecolor=axis, zerolinecolor=axis, showline=True,
              ticks="outside", tickcolor=axis, ticklen=4, automargin=True,
              tickfont=dict(family=FONT_MONO, size=11, color=MUTED),
              title=dict(font=dict(family=FONT_UI, size=13, color=MUTED)))
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(26,33,25,0.55)",
        font=dict(family=FONT_UI, size=14, color=TEXT), colorway=CATEGORICAL,
        xaxis=ax, yaxis=ax,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT, size=13),
                    title=dict(font=dict(color=MUTED, size=12))),
        hoverlabel=dict(bgcolor=CARD, bordercolor=KHAKI,
                        font=dict(family=FONT_MONO, size=12, color=TEXT)),
        bargap=0.22, margin=dict(l=10, r=10, t=30, b=10),
    )
    t.layout.annotationdefaults = dict(font=dict(family=FONT_UI, size=13, color=SAND))
    t.data.bar = [go.Bar(marker=dict(line=dict(width=0)))]
    t.data.histogram = [go.Histogram(marker=dict(color=KHAKI, line=dict(width=0)))]
    pio.templates["army_dark"] = t
    pio.templates.default = "plotly_dark+army_dark"


_register_plotly_template()
PLOTLY_CONFIG = {"displaylogo": False}


def chart(fig) -> None:
    """st.plotly_chart with the army_dark template kept (theme=None), full width, no
    deprecation banner: Streamlit < 1.51 has no `width`/`config` params, newer ones do."""
    import inspect
    params = inspect.signature(st.plotly_chart).parameters
    if "width" in params and "config" in params:
        st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)
    else:
        st.plotly_chart(fig, use_container_width=True, theme=None)


# ---------------------------------------------------------------- CSS
def _nav_icon_css(active: str) -> str:
    rules = []
    for key, _, _, icon, _ in PAGES:
        uri = _data_uri(_svg(icon))
        rules.append(f'.st-key-tcnav_{key} a::before{{-webkit-mask-image:url("{uri}");mask-image:url("{uri}")}}')
    rules.append(f""".st-key-tcnav_{active} a{{background:rgba(255,153,51,.10)!important;
      box-shadow:inset 3px 0 0 var(--tc-saffron);}}
      .st-key-tcnav_{active} a span, .st-key-tcnav_{active} a p{{color:var(--tc-text)!important;font-weight:700!important}}
      .st-key-tcnav_{active} a::before{{background:var(--tc-saffron)!important}}""")
    return "\n".join(rules)


_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Black+Ops+One&family=Stardos+Stencil:wght@400;700&family=Rajdhani:wght@500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');
:root{
--tc-bg:#0F1410;--tc-surface:#1A2119;--tc-card:#232C21;--tc-line:#3A4632;--tc-line-soft:#2E3829;
--tc-olive:#4B5320;--tc-khaki:#C3B091;--tc-sand:#D8CBA8;
--tc-saffron:#FF9933;--tc-white:#FFFFFF;--tc-igreen:#138808;--tc-navy:#000080;
--tc-red:#E5484D;--tc-amber:#F5A524;--tc-green:#46A758;
--tc-red-t:#FF8B8E;--tc-amber-t:#FFC453;--tc-green-t:#7BD88A;
--tc-text:#E8E4D8;--tc-muted:#9BA38F;
--tc-f-head:'Black Ops One','Stardos Stencil',Impact,sans-serif;
--tc-f-stencil:'Stardos Stencil','Black Ops One',Impact,sans-serif;
--tc-f-ui:'Rajdhani','Saira',system-ui,sans-serif;
--tc-f-mono:'JetBrains Mono',ui-monospace,Menlo,monospace;
--tc-tri:linear-gradient(90deg,var(--tc-saffron) 0 33.34%,var(--tc-white) 33.34% 66.67%,var(--tc-igreen) 66.67% 100%);
}
/* ---------- app shell ---------- */
[data-testid="stApp"]{background-color:var(--tc-bg);
 background-image:radial-gradient(ellipse 80% 50% at 50% -10%,rgba(75,83,32,.22),transparent 70%),url("__CAMO__");
 background-attachment:fixed;color:var(--tc-text)}
[data-testid="stApp"]::before{content:"";position:fixed;inset:0 0 auto 0;height:4px;background:var(--tc-tri);z-index:1000002;pointer-events:none}
[data-testid="stHeader"]{background:rgba(15,20,16,.82);backdrop-filter:blur(6px);border-bottom:1px solid var(--tc-line-soft);height:3rem}
[data-testid="stMainBlockContainer"]{padding-top:3.6rem;padding-bottom:1.5rem;padding-left:clamp(1rem,2.6vw,3rem);padding-right:clamp(1rem,2.6vw,3rem);max-width:1760px}
[data-testid="stSidebarNav"],[data-testid="stHeaderActionElements"]{display:none!important}
.st-key-tcclock{display:none!important}
.stMarkdown p,.stMarkdown li{font-weight:500;line-height:1.5}
[data-testid="stCaptionContainer"]{color:var(--tc-muted)}
.tc-mono{font-family:var(--tc-f-mono);font-variant-numeric:tabular-nums}
h1,h2,h3{letter-spacing:.04em}
[data-testid="stMarkdownContainer"] h3,[data-testid="stHeading"] h3{font-family:var(--tc-f-head);font-weight:400;color:var(--tc-sand);font-size:1.15rem}
/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{border-right:1px solid var(--tc-line-soft)}
[data-testid="stSidebarHeader"]{height:2.6rem;padding-bottom:0}
[data-testid="stSidebarUserContent"]{padding-top:.25rem}
[data-testid="stSidebar"] [data-testid="stHeading"] h2{font-family:var(--tc-f-ui);font-weight:700;font-size:.8rem;
 letter-spacing:.16em;text-transform:uppercase;color:var(--tc-khaki);padding:.6rem 0 .2rem;border-top:1px solid var(--tc-line-soft);margin-top:.4rem}
[data-testid="stSidebar"] [data-testid="stHeading"] h2::before{content:"// ";color:var(--tc-saffron)}
.tc-jh{display:flex;gap:.75rem;align-items:center;padding:.7rem .75rem;margin:0 0 .4rem;background:var(--tc-card);
 border:1px solid rgba(195,176,145,.28);border-left:3px solid var(--tc-saffron);border-radius:3px}
.tc-jh__wheel{flex:none;display:flex}
.tc-jh__text{font-family:var(--tc-f-stencil);font-weight:700;font-size:1.45rem;letter-spacing:.18em;color:var(--tc-text);line-height:1}
.tc-jh__bar{height:3px;margin:.35rem 0 .3rem;background:var(--tc-tri);width:100%}
.tc-jh__sub{font-family:var(--tc-f-ui);font-weight:700;font-size:.7rem;letter-spacing:.14em;text-transform:uppercase;color:var(--tc-muted)}
.tc-nav-label{font-family:var(--tc-f-ui);font-weight:700;font-size:.72rem;letter-spacing:.18em;color:var(--tc-muted);margin:.6rem 0 .1rem}
.tc-nav-gap{height:.2rem}
[class*="st-key-tcnav_"]{gap:0}
[class*="st-key-tcnav_"] a{display:flex;align-items:center;gap:.6rem;border-radius:2px;padding:.32rem .6rem;transition:background .15s}
[class*="st-key-tcnav_"] a:hover{background:rgba(195,176,145,.08)}
[class*="st-key-tcnav_"] a::before{content:"";flex:none;width:18px;height:18px;background:var(--tc-khaki);
 -webkit-mask-size:contain;mask-size:contain;-webkit-mask-repeat:no-repeat;mask-repeat:no-repeat;-webkit-mask-position:center;mask-position:center}
[class*="st-key-tcnav_"] a span,[class*="st-key-tcnav_"] a p{font-family:var(--tc-f-ui);font-weight:600;font-size:.98rem;letter-spacing:.05em;color:var(--tc-sand)}
.tc-spin{animation:tcSpin 40s linear infinite}
/* ---------- widgets ---------- */
[data-testid="stWidgetLabel"] p{font-family:var(--tc-f-ui);font-weight:700;font-size:.8rem;letter-spacing:.1em;text-transform:uppercase;color:var(--tc-muted)}
[data-testid^="stBaseButton-"],[data-testid="stDownloadButton"] button,[data-testid="stFormSubmitButton"] button{
 font-family:var(--tc-f-ui)!important;font-weight:700!important;letter-spacing:.12em;text-transform:uppercase;border-radius:2px!important}
[data-testid^="stBaseButton-"] p{font-weight:700!important}
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--tc-khaki)!important;color:var(--tc-bg)!important;border:1px solid var(--tc-sand)!important}
[data-testid="stBaseButton-primary"]:hover,[data-testid="stBaseButton-primaryFormSubmit"]:hover{background:var(--tc-sand)!important}
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-secondaryFormSubmit"],[data-testid="stDownloadButton"] button{
 background:transparent!important;border:1px solid var(--tc-khaki)!important;color:var(--tc-sand)!important}
[data-testid="stBaseButton-secondary"]:hover,[data-testid="stDownloadButton"] button:hover{background:rgba(195,176,145,.1)!important}
[data-testid="stForm"]{background:var(--tc-surface);border:1px solid var(--tc-line);border-left:3px solid var(--tc-olive);border-radius:3px}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--tc-line-soft);border-radius:3px}
[data-testid="stExpander"] details{background:var(--tc-surface);border:1px solid var(--tc-line-soft);border-radius:3px}
[data-testid="stExpander"] summary p{font-family:var(--tc-f-ui);font-weight:700;letter-spacing:.1em;text-transform:uppercase;font-size:.85rem;color:var(--tc-khaki)}
[data-testid="stAlertContainer"]{border-radius:2px;border-left:3px solid currentColor}
[data-testid="stTabs"] [role="tab"]{font-family:var(--tc-f-ui);font-weight:700;letter-spacing:.1em;text-transform:uppercase}
[data-testid="stTabs"] [role="tab"][aria-selected="true"]{color:var(--tc-text);box-shadow:inset 0 -2px 0 var(--tc-saffron)}
[data-testid="stFileUploaderDropzone"]{background:var(--tc-surface);border:1px dashed var(--tc-khaki);border-radius:3px}
[data-testid="stCode"] pre,[data-testid="stJson"]{border:1px solid var(--tc-line-soft);border-radius:3px}
[data-testid="stPlotlyChart"]{background:rgba(26,33,25,.35);border:1px solid var(--tc-line-soft);border-radius:3px;padding:.35rem .35rem 0}
[data-testid="stMetric"]{background:var(--tc-card);border:1px solid rgba(195,176,145,.25);border-left:4px solid var(--tc-khaki);padding:.7rem .9rem;border-radius:2px}
[data-testid="stMetricValue"]{font-family:var(--tc-f-mono);font-variant-numeric:tabular-nums}
iframe[title="streamlit_folium.st_folium"]{border:1px solid var(--tc-line);border-radius:3px}
/* ---------- top bar ---------- */
.tc-topbar{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:.5rem 1rem;
 padding:.45rem .8rem;background:var(--tc-surface);border:1px solid var(--tc-line-soft);border-radius:3px;
 font-family:var(--tc-f-ui);font-weight:700;font-size:.8rem;letter-spacing:.12em;text-transform:uppercase}
.tc-topbar__left,.tc-topbar__right{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem .8rem}
.tc-topbar__unit{color:var(--tc-khaki)}.tc-topbar__sep{color:var(--tc-line)}.tc-topbar__page{color:var(--tc-text)}
.tc-tag{border:1px dashed var(--tc-amber);color:var(--tc-amber-t);padding:.08rem .45rem;border-radius:2px;font-size:.72rem}
.tc-clock{display:inline-flex;gap:.45rem;align-items:baseline;color:var(--tc-text)}
.tc-clock__lbl{color:var(--tc-muted);font-size:.72rem}
.tc-clock .tc-mono{font-size:.8rem;letter-spacing:.02em;font-weight:600;min-width:20ch}
.tc-pill{display:inline-flex;align-items:center;gap:.4rem;padding:.12rem .6rem;border-radius:999px;
 background:rgba(70,167,88,.14);border:1px solid rgba(70,167,88,.6);color:var(--tc-green-t);font-size:.72rem}
.tc-pill__dot{width:7px;height:7px;border-radius:50%;background:var(--tc-green);box-shadow:0 0 0 0 rgba(70,167,88,.6);animation:tcBlink 2.4s ease-in-out infinite}
/* ---------- page header / hero ---------- */
.tc-pagehead{display:flex;align-items:center;gap:.9rem;margin:.9rem 0 .2rem}
.tc-pagehead__icon{flex:none;display:grid;place-items:center;width:46px;height:46px;color:var(--tc-saffron);
 background:var(--tc-card);border:1px solid rgba(195,176,145,.3);border-radius:3px}
.tc-kicker{font-family:var(--tc-f-mono);font-size:.72rem;letter-spacing:.14em;color:var(--tc-muted)}
.tc-h1{font-family:var(--tc-f-head)!important;font-weight:400!important;font-size:clamp(1.5rem,2.3vw,2.1rem)!important;
 letter-spacing:.06em;color:var(--tc-text);margin:0!important;padding:0!important;line-height:1.15!important}
.tc-hero{position:relative;height:160px;margin:.7rem 0 .2rem;border:1px solid var(--tc-line);border-radius:3px;overflow:hidden;background:var(--tc-bg)}
.tc-hero::after{content:"";position:absolute;left:0;right:0;bottom:0;height:3px;background:var(--tc-tri);opacity:.85}
.tc-hero__art{position:absolute;inset:0;width:100%;height:100%;display:block}
.tc-hero__scrim{position:absolute;inset:0 0 0 110px;background:linear-gradient(90deg,rgba(15,20,16,.9) 0,rgba(15,20,16,.55) 40%,rgba(15,20,16,0) 70%)}
.tc-hero__text{position:absolute;left:128px;right:1rem;top:14px}
.tc-hero__title{font-family:var(--tc-f-head)!important;font-weight:400!important;font-size:clamp(1.45rem,2.7vw,2.5rem)!important;
 letter-spacing:.07em;line-height:1.05!important;margin:.15rem 0 .2rem!important;padding:0!important;color:var(--tc-text);text-shadow:0 2px 0 rgba(0,0,0,.5)}
.tc-hero__sub{font-family:var(--tc-f-ui);font-weight:600;font-size:clamp(.9rem,1.1vw,1.05rem);letter-spacing:.08em;color:var(--tc-sand)}
.tc-hero__chips{display:flex;flex-wrap:wrap;gap:.35rem;margin-top:.45rem}
.tc-chip{font-family:var(--tc-f-mono);font-size:.72rem;color:var(--tc-text);background:rgba(15,20,16,.75);border:1px solid rgba(195,176,145,.35);padding:.05rem .45rem;border-radius:2px}
.tc-flag-s{animation:tcWave 1.7s ease-in-out infinite}
.tc-convoy{animation:tcDrive 34s linear infinite}
.tc-bob{animation:tcBob .45s ease-in-out infinite alternate}
.tc-heli{animation:tcFly 30s linear infinite}
.tc-rotor{transform-box:fill-box;transform-origin:center;animation:tcRotor .18s linear infinite}
/* ---------- section headers / dividers ---------- */
.tc-section{position:relative;margin:1.15rem 0 .45rem}
.tc-section__row{display:flex;align-items:center;gap:.8rem}
.tc-section__tag{font-family:var(--tc-f-head)!important;font-weight:400!important;font-size:1.02rem!important;letter-spacing:.12em;
 color:var(--tc-khaki)!important;margin:0!important;padding:0!important;white-space:nowrap;line-height:1.3!important}
.tc-section__tag span{color:var(--tc-saffron)}
.tc-section__rule{flex:1;height:8px;min-width:2rem;background:url("__CHEV__") repeat-x left center/14px 8px;opacity:.9}
.tc-section__sub{font-family:var(--tc-f-ui);font-weight:600;color:var(--tc-muted);font-size:.95rem;margin-top:.1rem}
.tc-section--radar{padding:.55rem .8rem .55rem 4.6rem;min-height:3.6rem;background:linear-gradient(90deg,rgba(70,167,88,.07),transparent 60%);
 border:1px solid var(--tc-line-soft);border-radius:3px;overflow:hidden}
.tc-radar{position:absolute;left:.7rem;top:50%;width:46px;height:46px;margin-top:-23px;border-radius:50%;border:1px solid rgba(70,167,88,.6);
 background:repeating-radial-gradient(circle,transparent 0 7px,rgba(70,167,88,.25) 7px 8px),radial-gradient(circle,rgba(70,167,88,.12),transparent 70%)}
.tc-radar::before,.tc-radar::after{content:"";position:absolute;background:rgba(70,167,88,.25)}
.tc-radar::before{left:50%;top:0;bottom:0;width:1px}.tc-radar::after{top:50%;left:0;right:0;height:1px}
.tc-radar__sweep{position:absolute;inset:0;border-radius:50%;background:conic-gradient(from 0deg,rgba(70,167,88,0) 0deg,rgba(70,167,88,0) 290deg,rgba(123,216,138,.55) 360deg);animation:tcSpin 3.2s linear infinite}
.tc-radar__blip{position:absolute;width:5px;height:5px;margin:-2.5px;border-radius:50%;background:var(--tc-green-t);animation:tcBlink 3.2s ease-in-out infinite}
.tc-divider{margin:1.2rem 0 .4rem;height:10px;display:flex;align-items:center;gap:.6rem}
.tc-divider::before,.tc-divider::after{content:"";flex:1;height:8px;background:url("__CHEV__") repeat-x center/14px 8px;opacity:.6}
.tc-divider span{width:42px;height:3px;background:var(--tc-tri)}
/* ---------- KPI cards (dog tag / ammo crate) ---------- */
.tc-kpi-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:.8rem;margin:.35rem 0 .4rem}
.tc-kpi{--edge:var(--tc-khaki);position:relative;background:var(--tc-card);border:1px solid rgba(195,176,145,.24);border-left:4px solid var(--edge);
 border-radius:2px;padding:.75rem .95rem .7rem 1rem;min-height:112px;display:flex;flex-direction:column;gap:.25rem;animation:tcFade .45s ease-out both;
 background-image:
  linear-gradient(var(--tc-khaki),var(--tc-khaki)),linear-gradient(var(--tc-khaki),var(--tc-khaki)),
  linear-gradient(var(--tc-khaki),var(--tc-khaki)),linear-gradient(var(--tc-khaki),var(--tc-khaki)),
  linear-gradient(var(--tc-khaki),var(--tc-khaki)),linear-gradient(var(--tc-khaki),var(--tc-khaki));
 background-repeat:no-repeat;
 background-size:12px 1.5px,1.5px 12px,12px 1.5px,1.5px 12px,12px 1.5px,12px 1.5px;
 background-position:right 5px top 5px,right 5px top 5px,right 5px bottom 5px,right 5px bottom 5px,left 5px top 5px,left 5px bottom 5px}
.tc-kpi-row .tc-kpi:nth-child(2){animation-delay:.06s}.tc-kpi-row .tc-kpi:nth-child(3){animation-delay:.12s}.tc-kpi-row .tc-kpi:nth-child(4){animation-delay:.18s}
.tc-kpi--red{--edge:var(--tc-red)}.tc-kpi--amber{--edge:var(--tc-amber)}.tc-kpi--green{--edge:var(--tc-green)}
.tc-kpi__label{display:flex;align-items:center;gap:.45rem;font-family:var(--tc-f-stencil);font-weight:700;font-size:.86rem;
 letter-spacing:.1em;text-transform:uppercase;color:var(--tc-sand);line-height:1.2}
.tc-kpi__value{font-family:var(--tc-f-mono);font-variant-numeric:tabular-nums;font-weight:700;font-size:clamp(1.55rem,2.2vw,2.1rem);
 color:var(--tc-text);line-height:1.1;letter-spacing:-.01em}
.tc-kpi__foot{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem .55rem;margin-top:auto}
.tc-kpi__delta{font-family:var(--tc-f-ui);font-weight:600;font-size:.88rem;color:var(--tc-muted)}
.tc-pulse{position:relative;flex:none;width:9px;height:9px;border-radius:50%;background:var(--tc-red)}
.tc-pulse::after{content:"";position:absolute;inset:-4px;border-radius:50%;border:2px solid var(--tc-red);animation:tcPing 1.6s ease-out infinite}
/* ---------- badges / legend ---------- */
.tc-badge{display:inline-flex;align-items:center;gap:.32rem;padding:.08rem .45rem .08rem .38rem;border-radius:2px;
 font-family:var(--tc-f-ui);font-weight:700;font-size:.74rem;letter-spacing:.1em;line-height:1.5;border:1px solid}
.tc-badge--red{color:var(--tc-red-t);background:rgba(229,72,77,.14);border-color:rgba(229,72,77,.55)}
.tc-badge--amber{color:var(--tc-amber-t);background:rgba(245,165,36,.12);border-color:rgba(245,165,36,.5)}
.tc-badge--green{color:var(--tc-green-t);background:rgba(70,167,88,.13);border-color:rgba(70,167,88,.5)}
.tc-badge--info{color:var(--tc-sand);background:rgba(195,176,145,.1);border-color:rgba(195,176,145,.4)}
.tc-legend{display:flex;flex-wrap:wrap;gap:.45rem .6rem;align-items:center;margin:.1rem 0 .5rem}
.tc-legend__hub{display:inline-flex;align-items:center;gap:.35rem;font-family:var(--tc-f-ui);font-weight:700;font-size:.74rem;letter-spacing:.1em;color:var(--tc-sand);text-transform:uppercase}
.tc-legend__sq{width:11px;height:11px;border:1.5px solid var(--tc-khaki);background:var(--tc-card)}
/* ---------- footer ---------- */
.tc-footer{margin-top:1.6rem;padding:.75rem .9rem;background:var(--tc-surface);border:1px solid var(--tc-line-soft);border-radius:3px;position:relative}
.tc-footer::before{content:"";position:absolute;left:0;right:0;top:0;height:2px;background:var(--tc-tri);opacity:.8}
.tc-footer__row{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem .8rem}
.tc-footer__text{font-family:var(--tc-f-ui);font-weight:600;color:var(--tc-text);font-size:.92rem}
.tc-footer__meta{margin-top:.3rem;font-family:var(--tc-f-ui);font-weight:500;color:var(--tc-muted);font-size:.8rem;letter-spacing:.03em}
/* ---------- motion ---------- */
@keyframes tcSpin{to{transform:rotate(360deg)}}
@keyframes tcBlink{0%,100%{opacity:1}50%{opacity:.35}}
@keyframes tcPing{0%{transform:scale(.6);opacity:.9}100%{transform:scale(1.9);opacity:0}}
@keyframes tcFade{from{opacity:.35;transform:translateY(4px)}to{opacity:1;transform:none}}
@keyframes tcWave{0%,100%{transform:translateY(calc(var(--a) * -1px))}50%{transform:translateY(calc(var(--a) * 1px))}}
@keyframes tcDrive{from{transform:translateX(-1500px)}to{transform:translateX(900px)}}
@keyframes tcBob{to{transform:translateY(-.8px)}}
@keyframes tcFly{0%{transform:translateX(0);opacity:0}8%{opacity:.7}80%{opacity:.7}100%{transform:translateX(-900px);opacity:0}}
@keyframes tcRotor{50%{transform:scaleX(.25)}}
@media (prefers-reduced-motion: reduce){
 [class*="tc-"],[class*="tc-"]::before,[class*="tc-"]::after{animation:none!important;transition:none!important}
 .tc-heli{opacity:.6}
}
/* ---------- small / projector widths ---------- */
@media (max-width:1100px){.tc-hero__chips{display:none}}
@media (max-width:640px){.tc-hero__text{left:110px}.tc-clock{display:none}}
"""


def inject_css(active: str = "home") -> None:
    camo = _svg("camo").replace('fill-opacity="1"', 'fill-opacity="1" opacity="0.045"')
    css = (_CSS.replace("__CAMO__", _data_uri(camo))
               .replace("__CHEV__", _data_uri(_svg("chevron")))
           + _nav_icon_css(active))
    render(f"<style>{css}</style>")
