# AURUM — Complete UI & Design System Audit

A full inventory of every visual token, layout component, and unnecessary developer detail currently in the app (`aurum/`), prepared for a consumer-grade redesign.

---

## 1. Typography Audit

| Role | Current Font | Weights Loaded | Current Usage & Issues |
| :--- | :--- | :--- | :--- |
| **Primary UI (Sans)** | `Inter` (`index.html`, `index.css`) | `400, 500, 600, 700` | Overused at tiny sizes (`10px`, `11px`, `12px`); weak visual hierarchy between page titles (`20px`) and card titles (`14px`). |
| **Numbers / Data (Mono)** | `JetBrains Mono` | `400, 500, 600` | Overused on non-numeric strings (`"LEAN BULL"`, `"HIGH CONV"`, pair badges, system IDs), giving the whole app a raw terminal / developer look. |
| **Numeric Rendering** | `.tabular-nums` | `font-variant-numeric: tabular-nums` | Applied inconsistently (used in header clock, missing on several price/balance cards). |

---

## 2. Color & Surface Palette Audit

### Background & Card Surfaces *(Too many competing dark navies)*
| Hex / Value | Where Used | Audit Note |
| :--- | :--- | :--- |
| `#0B0E14` | `index.html` `<body>` | Immediately overridden by `#090D16` in `index.css` (dead duplicate). |
| `#090D16` | Main app canvas, header (`85%` opacity) | Deep obsidian navy. |
| `#0C101B` | Left desktop sidebar (`Layout.tsx`) | Barely distinguishable from canvas. |
| `#0D121F` | `--color-surface` token (`index.css`) | Defined in `@theme` but rarely used. |
| `#0F1422` | Most cards on `RuleEnginePage.tsx` | Hardcoded hex instead of theme token. |
| `#111622` | `--color-card`, header pills (`Layout.tsx`) | Slightly different navy from `#0F1422`. |
| `#111625` | Ticker pills & ML tiles (`RuleEnginePage.tsx`) | Yet another hardcoded navy (`6` dark grays total!). |
| `rgba(255,255,255,0.06–0.07)` | Card & section borders | Fine, but repetitive when every tiny pill also has a border. |

### Text Colors
| Hex | Role |
| :--- | :--- |
| `#FFFFFF` / `#F8FAFC` | Primary headings & numbers |
| `#CBD5E1` | Table body text / secondary buttons |
| `#94A3B8` / `#8B95A5` | Body descriptions & muted labels *(two nearly identical grays)* |
| `#64748B` | Micro-labels (`10px` uppercase), timestamps, empty states |

### Accent Colors *(6 competing colors — "rainbow dev console" effect)*
| Color | Hex / Tailwind | Currently Used For | Problem |
| :--- | :--- | :--- | :--- |
| **Emerald** | `#10B981` / `#059669` | Brand `Au` icon, active nav, Armed button, BUY badges, profits | Main accent — clean, works well. |
| **Rose / Red** | `#F43F5E` / `rose-300/400/500` | SELL badges, losses, Close All, NAS100 ticker | Fine for semantic Bearish/Loss, shouldn't also be a pair color. |
| **Gold** | `#D4AF37` | `--color-gold` & text selection only | Unused in the actual UI despite the app being named **Aurum**! |
| **Amber** | `amber-300/400/500` | XAU/USD ticker, Read-Only badge, Pending Limits, High Conv | Clashes with Emerald & Gold. |
| **Sky Blue** | `sky-300/400/500` | EUR/USD ticker, Scan Now button | Unnecessary extra color. |
| **Violet** | `violet-300/400/500` | GBP/JPY ticker | Unnecessary extra color. |

---

## 3. Component & Page-by-Page Inventory (What's Cluttering the App)

### A. Global Shell (`Layout.tsx` & `index.html`)
- **Left Sidebar (`240px`)**: `Au` badge + `"Aurum"`, 3 nav items (`Rule Engine`, `Trade Alerts`, `Settings`), footer with **stale** `"XAU · EUR · GBPJPY"` + `"v0.1.0"`.
- **Sticky Top Header (`64px`)**:
  - **Stale** breadcrumb `"XAU/USD · EUR/USD · GBP/JPY Rule Engine"` (missing `USD/JPY` & `NAS100`)
  - **Dual UTC + Local clock pill** (unnecessary developer clutter)
  - **`OANDA` provider pill** (technical plumbing, not consumer info)
  - **`DataStatusPill`** (often shows scary `NOT_CONFIGURED` / `STALE` when Supabase is off)
- **Footer**: Long legal/disclaimer banner.

### B. Main Screen — `RuleEnginePage.tsx` (`861` lines — Overcrowded!)
1. **Header + 5 Ticker Pills**: Title `"15-System Rule Engine"` + `"5 MARKETS · ZERO ML"` badge + 2-line dev subtitle + 5 color-coded mini price pills.
2. **Account & Control Bar**: Demo Balance, Equity (NAV), Open P&L, `1% / 2% / 3% / 5%` Risk buttons, `Auto-Trade ARMED` button, `Scan Now` button, `Close Open Trade` button.
3. **Gold 4-TF ML Outlook Card**: 4 tiles (`15M`, `30M`, `1H`, `4H`) with `BUY Prob`, `SELL Prob`, `Bias`, `RSI`, `Conviction`, `Context Tags`, `Consensus` badge, `READ-ONLY · HUMAN DECISION AID` badge, `Refresh ML` button.
4. **Active Demo Position Card** *(conditional)*: Shows open trades & pending limits with raw system IDs (`GOLD_SELL_4SIG`), Entry/SL/TP, P&L.
5. **15 Giant Rule Cards Grid (THE BIGGEST EYESORE)**:
   - Dumps **15 dense cards** directly onto the home screen!
   - Contains **stale header** (`"Audited 71.7% WR · PF 2.13"`), raw internal jargon (`"SL 0.25% (~27p) · 50% @ +1.0R + BE · TP 2.5R · Max 72h"`, `"A1: Solid 1H BE @ 1H Support (35% Pullback Limit)"`), and 45+ badges.
6. **Recent OANDA Demo Trades Table**: 6-column log with raw system reason strings and stale empty-state text (`"Waiting for the next clean XAU/USD or EUR/USD rule signal"`).

### C. `TradeAlertsPage.tsx` (`309` lines)
- Actually one of the cleaner pages, but exposes raw `ntfy.sh` server URLs, Telegram Bot Token / Chat ID, and raw Webhook JSON fields all expanded at once instead of clean toggleable notification channels.

### D. `SettingsPage.tsx` (`1,223` lines — Pure Developer Console!)
Unfit for consumer usage — exposes **8 internal engineering panels**:
1. Gateway API Base URL input (`http://localhost:3000`)
2. Session Admin Token (`X-Admin-Token`)
3. Service Config Table showing raw `.env` variable names (`OANDA_API_TOKEN`, `SUPABASE_URL`, `TWELVEDATA_API_KEY`)
4. Market Data Operations (`Backfill`, `Poll`, `Gaps` — **broken/disabled in Zero-Supabase mode**)
5. Data Quality Events log (`MISSING_CANDLE`, `REJECTED_CANDLE`, `SUSPECT_MOVE`)
6. Diagnostics Self-Test (`POST /api/diagnostics/selftest`)
7. Data Integrity & Soak Report (`Step 4`)
8. Provider Credit Budget table

---

## 4. Consumer-Grade Overhaul Blueprint (Proposed Direction)

1. **Unify to a Clean, Calm Palette (3 Core Colors Only)**:
   - **Canvas**: `#090B10` · **Surface**: `#11141C` · **Elevated**: `#181C27` · **Hairline Border**: `rgba(255,255,255,0.06)`
   - **Primary Accent**: Warm Gold (`#D4AF37`) OR crisp Emerald (`#10B981`) — pick **one** brand accent, reserve Green/Red **strictly** for Buy/Profit vs Sell/Loss! No more Sky/Violet/Amber rainbow.
2. **Clean Typography**:
   - Crisp `Plus Jakarta Sans` or `Inter` for UI with strong size hierarchy (`28px` hero balance, `15px` card titles, `13px` clean body), `JetBrains Mono` strictly for live prices & numbers only.
3. **Strip the Shell**:
   - Minimal top bar (just **Page Title**, clean **Live dot**, and **Auto-Trade toggle**). Remove UTC clock pill, OANDA pill, stale pair subtitles, and `v0.1.0`.
4. **Clean 3-Tab Consumer Structure**:
   - **Overview (Home)**:
     1. **Hero Portfolio Card**: Balance, Today/Open P&L, Risk Selector (`1–5%`), On/Off Switch.
     2. **Live Markets Strip**: Clean 5-market watchlist (`XAU/USD`, `EUR/USD`, `GBP/JPY`, `USD/JPY`, `NAS100`) with neutral styling.
     3. **Open Positions & Recent Trades** (clean, human-readable rows — no raw `GOLD_SELL_4SIG` strings!).
     4. **Gold AI Outlook** (sleek 4-tile `15m / 30m / 1H / 4H` bias strip).
     5. **Active Strategies**: Collapsed into a clean **"15 Active Strategies →"** drawer/modal instead of 15 walls of text on the home page!
   - **Alerts**: Clean 1-click notification cards (`Phone Push`, `Telegram`, `Webhook`) with fields hidden unless enabled.
   - **Settings**: Consumer-only (**Broker Connection status**, **Default Risk %**, **Trading Hours / Late-NY Short Filter status**). Hide all 1,100 lines of legacy Supabase/dev diagnostics!
