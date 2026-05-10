"""
Generate a publication-quality system architecture diagram for the
BTC Agentic Trading System. Produces both PDF (vector, for LaTeX/research)
and high-DPI PNG.

Run:  python docs/system_design.py
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

# ── Academic style ───────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "serif",
    "font.size":         9,
    "axes.linewidth":    0.6,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.15,
})

# ── Color palette (academic, color-blind safe) ───────────────────────────────
C_DATA   = "#E8E8E8"   # data sources — light grey
C_AGENT  = "#D4E4F7"   # agents — soft blue
C_META   = "#F7E4D4"   # meta-manager — soft orange
C_MGR    = "#D4F0DA"   # trading manager — soft green
C_OUT    = "#F0E0E8"   # outputs — soft pink
C_UI     = "#E8E0F0"   # interface — soft lavender
EDGE     = "#333333"


def box(ax, x, y, w, h, text, fc=C_DATA, fontsize=9, weight="normal", italic=False):
    """Draw a labeled rounded box."""
    style = "italic" if italic else "normal"
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=0.8, edgecolor=EDGE, facecolor=fc,
    ))
    ax.text(x + w/2, y + h/2, text,
            ha="center", va="center",
            fontsize=fontsize, fontweight=weight, fontstyle=style,
            wrap=True)


def arrow(ax, x1, y1, x2, y2, style="->", lw=0.7, color=EDGE, ls="-"):
    """Draw a directed arrow."""
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=12,
        linewidth=lw, color=color, linestyle=ls,
        shrinkA=2, shrinkB=2,
    ))


def title(ax, x, y, text, fontsize=8):
    ax.text(x, y, text, ha="center", va="center",
            fontsize=fontsize, fontstyle="italic", color="#555555")


# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 9))
ax.set_xlim(0, 14)
ax.set_ylim(0, 12)
ax.axis("off")

# ─── LAYER 1: Data Sources ───
title(ax, 7, 11.6, "Layer 1 — External Data Sources")
box(ax,  1.0, 10.6, 3.0, 0.8, "Binance API\n(BTCUSDT OHLCV)",       fc=C_DATA)
box(ax,  5.5, 10.6, 3.0, 0.8, "CryptoNews API\n(BTC news + sentiment)", fc=C_DATA)
box(ax, 10.0, 10.6, 3.0, 0.8, "FRED API\n(CPI, FedFunds, M2, 10Y)",  fc=C_DATA)

# ─── LAYER 2: Data Access ───
title(ax, 7, 9.9, "Layer 2 — Data Access (with 5-min cache)")
box(ax,  1.0, 9.0, 3.0, 0.6, "market.py\nfetch_market_window()", fc="#FFFFFF", fontsize=8)
box(ax,  5.5, 9.0, 3.0, 0.6, "news.py\nfetch_btc_news()",         fc="#FFFFFF", fontsize=8)
box(ax, 10.0, 9.0, 3.0, 0.6, "economic.py\nfetch_macro_indicators()", fc="#FFFFFF", fontsize=8)

for x in [2.5, 7.0, 11.5]:
    arrow(ax, x, 10.6, x, 9.6)
    arrow(ax, x, 9.0,  x, 8.4)

# ─── LAYER 3: Agent Nodes (LangGraph parallel fan-out) ───
title(ax, 7, 8.5, "Layer 3 — Agent Layer (LangGraph parallel execution)")

# 3 LLM analyst agents
box(ax, 0.5, 7.0, 3.2, 1.4,
    "MARKET AGENT\n(LLM)\n\nTechnical indicators:\nRSI, MACD, SMA, ATR\n→ bull/bear + conf",
    fc=C_AGENT, fontsize=8)
box(ax, 4.4, 7.0, 3.2, 1.4,
    "NEWS AGENT\n(LLM)\n\nSentiment + ranking\nETF / Fed / hacks\n→ bull/bear + conf",
    fc=C_AGENT, fontsize=8)
box(ax, 8.3, 7.0, 3.2, 1.4,
    "ECONOMIC AGENT\n(LLM)\n\nMacro indicators:\nCPI, M2, 10Y, indices\n→ bull/bear + conf",
    fc=C_AGENT, fontsize=8)

# Meta-Manager
box(ax, 12.0, 7.0, 1.8, 1.4,
    "META-\nMANAGER\n(LLM + Rules)\n\nWeights\nPosition size\nVolatility",
    fc=C_META, fontsize=7, weight="bold")

# ─── LAYER 4: Trading Manager (fan-in) ───
title(ax, 7, 6.5, "Layer 4 — Decision Layer (fan-in)")
box(ax, 3.5, 4.8, 7.0, 1.5,
    "TRADING MANAGER\n\n"
    "(1) Drawdown guard  →  (2) Conflict detection  →  (3) Weighted score\n"
    "(4) Threshold:  ≥ 0.65 BUY  |  ≤ 0.35 SELL  |  else HOLD\n"
    "(5) Execute on Binance with Meta-Manager position size",
    fc=C_MGR, fontsize=8.5, weight="bold")

# Arrows from agents → trading manager
for x in [2.1, 6.0, 9.9]:
    arrow(ax, x, 7.0, 7.0, 6.3, lw=0.8)
arrow(ax, 12.9, 7.0, 8.5, 6.3, lw=0.8, color="#C46A00")

# ─── LAYER 5: Outputs ───
title(ax, 7, 4.4, "Layer 5 — Outputs & Persistence")

box(ax, 0.5, 2.8, 3.2, 1.3,
    "WALLET EXECUTOR\n(Binance Testnet)\n\n• get_balances()\n• place_market_order()",
    fc=C_OUT, fontsize=8)
box(ax, 4.4, 2.8, 5.2, 1.3,
    "MEMORY (SQLite — trading.db)\n\n"
    "• trades table  (operation_number, signals, P&L, weights)\n"
    "• meta_reviews table  (LLM review on rolling 7-day cadence, full logs)",
    fc=C_OUT, fontsize=8)
box(ax, 10.3, 2.8, 3.2, 1.3,
    "EMAIL NOTIFIER\n(SMTP / Gmail)\n\nBUY / SELL / ERROR\n→ alanoud7m@gmail.com",
    fc=C_OUT, fontsize=8)

# Arrows from trading manager → outputs
arrow(ax, 5.0, 4.8, 2.1, 4.1, lw=0.8)
arrow(ax, 7.0, 4.8, 7.0, 4.1, lw=0.8)
arrow(ax, 9.0, 4.8, 11.9, 4.1, lw=0.8)

# Feedback loop: Memory → Meta-Manager (dashed)
arrow(ax, 7.0, 2.8, 12.9, 7.0, lw=0.7, ls="--", color="#C46A00")
ax.text(11.0, 4.9, "feedback loop\n(history → weights\n+ position sizing)",
        ha="center", va="center", fontsize=7, fontstyle="italic", color="#C46A00")

# ─── LAYER 6: Interface (sidebar) ───
title(ax, 7, 2.4, "Layer 6 — Interface & Automation")
box(ax, 0.5, 0.6, 6.5, 1.5,
    "FASTAPI BACKEND  +  Server-Sent Events\n\n"
    "/dashboard  •  /execute  •  /meta\n"
    "/api/run (SSE stream)  •  /api/meta/reviews\n"
    "/api/wallet  •  /api/btc_chart  •  /api/scheduler/*",
    fc=C_UI, fontsize=8)
box(ax, 7.5, 0.6, 6.0, 1.5,
    "SCHEDULER  (scheduler.py)\n\n"
    "Daily cron at user-configured ET time\n"
    "→ run_trading_graph()\n"
    "→ Auto-execute, persist, notify",
    fc=C_UI, fontsize=8)

# Arrows from interface to graph
arrow(ax, 3.5, 2.1, 3.5, 4.7, lw=0.6, ls=":", color="#666666")
arrow(ax, 10.5, 2.1, 7.0, 4.7, lw=0.6, ls=":", color="#666666")

# ─── Title ───
fig.suptitle("BTC Agentic Trading System — Architecture Overview",
             fontsize=13, fontweight="bold", y=0.98)
fig.text(0.5, 0.94,
         "Multi-agent LangGraph pipeline with LLM-supervised dynamic weighting and rule-based position sizing",
         ha="center", fontsize=9, style="italic", color="#555555")

# ─── Legend ───
legend_handles = [
    Line2D([0], [0], color=EDGE, lw=0.8, label="Data flow"),
    Line2D([0], [0], color="#C46A00", lw=0.7, ls="--", label="Feedback loop"),
    Line2D([0], [0], color="#666666", lw=0.6, ls=":", label="Trigger / control"),
]
ax.legend(handles=legend_handles, loc="lower right",
          fontsize=8, frameon=True, edgecolor="#cccccc",
          bbox_to_anchor=(0.99, -0.02))

# ─── Save ───
out_pdf = "docs/system_architecture.pdf"
out_png = "docs/system_architecture.png"
plt.savefig(out_pdf)
plt.savefig(out_png, dpi=300)
print(f"Saved: {out_pdf}")
print(f"Saved: {out_png}")
