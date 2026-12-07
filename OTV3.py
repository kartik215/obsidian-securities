import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import pandas_ta as ta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from scipy import stats
from scipy.special import kl_div
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
try:
    from hmmlearn import hmm as hmmlearn_hmm
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
from datetime import datetime, timedelta
import warnings, time, requests, re, os
from xml.etree import ElementTree as ET
from dotenv import load_dotenv
warnings.filterwarnings('ignore')

# Load environment variables from .env file
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

# Set Alpaca credentials in session state if available
if not st.session_state.get("ALPACA_KEY"):
    st.session_state["ALPACA_KEY"] = os.getenv("ALPACA_API_KEY", "")
if not st.session_state.get("ALPACA_SECRET"):
    st.session_state["ALPACA_SECRET"] = os.getenv("ALPACA_API_SECRET", "")
if not st.session_state.get("ALPACA_URL"):
    st.session_state["ALPACA_URL"] = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets/v2")


try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest, StopOrderRequest
    from alpaca.trading.enums import OrderSide, OrderType, TimeInForce
    from alpaca.data.live.stock import StockDataStream
    from alpaca.data.requests import StockLatestQuoteRequest
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False

st.set_page_config(page_title="Obsidian Securities", page_icon="🖤", layout="wide", initial_sidebar_state="expanded")

# ══════════════════════════════════════════════════════════════════════════════
# STYLES
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }
.stApp { background-color: #06060e; color: #e2e2f0; }
.block-container { padding: 1rem 1.8rem; max-width: 1500px; }
::-webkit-scrollbar{width:5px}::-webkit-scrollbar-track{background:#0c0c1a}::-webkit-scrollbar-thumb{background:#2a2a5a;border-radius:3px}

/* Header */
.obs-header{background:linear-gradient(135deg,#0a0a18,#121228,#0a0a18);border:1px solid #22225a;border-radius:20px;padding:28px 36px;margin-bottom:20px;text-align:center;position:relative;overflow:hidden}
.obs-header::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,transparent,#6c5fff,#a78bfa,#6c5fff,transparent)}

/* Cards */
.obs-card{background:#0c0c1c;border:1px solid #1a1a38;border-radius:14px;padding:16px 20px;margin-bottom:12px;transition:border-color 0.2s}
.obs-card:hover{border-color:#32327a}
.obs-card-accent{background:linear-gradient(135deg,#0d0d20,#080814);border:1px solid #252550;border-radius:14px;padding:18px 20px;margin-bottom:12px}
.obs-card-decision{background:linear-gradient(135deg,#080818,#0d0d28);border:1px solid #4040a0;border-radius:16px;padding:20px 24px;margin-bottom:14px}

/* Metric tiles */
.metric-tile{background:#0c0c1c;border:1px solid #1a1a38;border-radius:12px;padding:14px 12px;text-align:center;transition:all 0.2s}
.metric-tile:hover{border-color:#32327a;transform:translateY(-1px)}
.mt-label{font-size:0.68em;color:#6060a0;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px}
.mt-value{font-size:1.3em;font-weight:700;color:#e2e2f0;line-height:1.1}
.mt-change{font-size:0.78em;margin-top:3px;font-weight:600}

/* Index tiles - larger */
.index-tile{background:#0c0c1c;border:1px solid #1a1a38;border-radius:14px;padding:18px 16px;text-align:center;transition:all 0.2s;position:relative;overflow:hidden}
.index-tile::before{content:'';position:absolute;bottom:0;left:0;right:0;height:2px}
.index-tile-up::before{background:linear-gradient(90deg,transparent,#00e676,transparent)}
.index-tile-down::before{background:linear-gradient(90deg,transparent,#ff5252,transparent)}
.index-name{font-size:0.7em;color:#6060a0;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:6px}
.index-val{font-size:1.5em;font-weight:800;color:#e2e2f0;letter-spacing:-0.01em}
.index-chg{font-size:0.85em;font-weight:700;margin-top:4px}
.index-abs{font-size:0.72em;color:#5050a0;margin-top:2px}

/* Signal banners */
.sig-strong-buy{background:linear-gradient(135deg,#081e10,#0d2a18);border:2px solid #00e676;border-radius:12px;padding:14px 20px;color:#00e676;font-size:1.05em;font-weight:700;text-align:center;margin:8px 0}
.sig-buy{background:linear-gradient(135deg,#081a10,#0a2214);border:2px solid #69f0ae;border-radius:12px;padding:14px 20px;color:#69f0ae;font-size:1.05em;font-weight:700;text-align:center;margin:8px 0}
.sig-hold{background:linear-gradient(135deg,#1a1608,#22200a);border:2px solid #ffd740;border-radius:12px;padding:14px 20px;color:#ffd740;font-size:1.05em;font-weight:700;text-align:center;margin:8px 0}
.sig-avoid{background:linear-gradient(135deg,#1c0808,#280a0a);border:2px solid #ff5252;border-radius:12px;padding:14px 20px;color:#ff5252;font-size:1.05em;font-weight:700;text-align:center;margin:8px 0}

/* Score bars */
.score-bar-bg{background:#181828;border-radius:8px;height:8px;margin:4px 0 10px 0;overflow:hidden}
.score-bar-fill{height:100%;border-radius:8px;transition:width 0.4s ease}

/* Indicator chips */
.ind-chip{display:inline-flex;flex-direction:column;align-items:center;background:#0c0c1c;border:1px solid #1a1a38;border-radius:10px;padding:9px 13px;min-width:88px;margin:3px}
.ic-label{font-size:0.63em;color:#5050a0;text-transform:uppercase;letter-spacing:0.05em}
.ic-value{font-size:0.98em;font-weight:600;color:#c8c8f0;margin-top:2px}

/* Options specific */
.opt-decision-call{background:linear-gradient(135deg,#041a0a,#062410);border:2px solid #00e676;border-radius:16px;padding:22px;margin:10px 0}
.opt-decision-put{background:linear-gradient(135deg,#1a0404,#240606);border:2px solid #ff5252;border-radius:16px;padding:22px;margin:10px 0}
.opt-decision-wait{background:linear-gradient(135deg,#141008,#1c160a);border:2px solid #ffd740;border-radius:16px;padding:22px;margin:10px 0}
.opt-row{background:#0c0c1c;border:1px solid #1a1a38;border-radius:10px;padding:11px 15px;margin:3px 0;transition:all 0.15s}
.opt-row:hover{border-color:#3a3a7a;background:#101024}
.opt-row-top{background:linear-gradient(135deg,#0c0c24,#0e0e2a);border:1px solid #4040a0;border-radius:10px;padding:12px 16px;margin:4px 0}
.opt-row-best{background:linear-gradient(135deg,#061a0c,#082212);border:2px solid #00e676;border-radius:12px;padding:14px 18px;margin:6px 0}
.greek-badge{display:inline-block;background:#141428;border:1px solid #2a2a50;border-radius:18px;padding:3px 10px;font-size:0.75em;font-weight:600;margin:2px}
.confidence-ring{display:inline-flex;align-items:center;justify-content:center;width:60px;height:60px;border-radius:50%;font-size:1.1em;font-weight:800;border:3px solid}

/* Portfolio */
.port-row{background:#0c0c1c;border:1px solid #1a1a38;border-radius:11px;padding:13px 17px;margin:4px 0;transition:border-color 0.2s}
.port-row:hover{border-color:#32327a}
.risk-badge{display:inline-block;padding:3px 12px;border-radius:18px;font-size:0.75em;font-weight:700;letter-spacing:0.04em}

/* News */
.news-hero{background:linear-gradient(135deg,#0c0c22,#0a0a1c);border:1px solid #1e1e3a;border-left:3px solid #7c6fff;border-radius:12px;padding:16px 20px;margin-bottom:8px}
.news-card{background:#0c0c1c;border:1px solid #1a1a38;border-radius:11px;padding:13px 16px;margin:5px 0;transition:all 0.2s;cursor:pointer}
.news-card:hover{border-color:#3a3a7a;background:#101024}
.news-source-badge{display:inline-block;padding:2px 9px;border-radius:14px;font-size:0.68em;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:5px}
.news-title{font-size:0.88em;color:#d0d0e8;font-weight:500;line-height:1.45;margin:3px 0}
.news-desc{font-size:0.78em;color:#6060a0;line-height:1.4;margin-top:4px}
.news-meta{font-size:0.7em;color:#3a3a5a;margin-top:5px;display:flex;gap:12px;align-items:center}
.sentiment-bull{color:#00e676;font-weight:600}
.sentiment-bear{color:#ff5252;font-weight:600}
.sentiment-neut{color:#ffd740;font-weight:600}

/* Chat */
.chat-msg-user{background:#10102a;border:1px solid #22224a;border-radius:14px 14px 4px 14px;padding:11px 15px;margin:7px 0;color:#c8c8f0;line-height:1.6;max-width:86%;margin-left:auto;font-size:0.88em}
.msg-label{font-size:0.68em;color:#5050a0;margin-bottom:4px;font-weight:600;letter-spacing:0.05em}
.chat-msg-ai{background:#0a1820;border:1px solid #1a3040;border-left:3px solid #7c6fff;border-radius:4px 14px 14px 14px;padding:14px 18px;margin:7px 0;color:#d0dce8;line-height:1.85;max-width:92%;font-size:0.88em;white-space:pre-wrap;word-wrap:break-word}
.chat-msg-ai .msg-label{color:#7c6fff}

/* Scan rows */
.scan-row{background:#0c0c1c;border:1px solid #1a1a38;border-radius:10px;padding:11px 16px;margin:4px 0;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:7px;transition:border-color 0.15s}
.scan-row:hover{border-color:#32327a}

/* Misc */
.section-title{font-size:0.68em;font-weight:700;text-transform:uppercase;letter-spacing:0.12em;color:#5050a0;margin-bottom:10px;padding-bottom:6px;border-bottom:1px solid #1a1a38}
.kv-row{display:flex;justify-content:space-between;align-items:center;padding:6px 0;border-bottom:1px solid #101026}
.kv-row:last-child{border-bottom:none}
.kv-key{font-size:0.79em;color:#5050a0}
.kv-val{font-size:0.84em;font-weight:600;color:#c8c8f0}
.live-badge{display:inline-flex;align-items:center;gap:4px;background:#03150a;border:1px solid #00e676;border-radius:16px;padding:2px 9px;font-size:0.68em;color:#00e676;font-weight:700;letter-spacing:0.05em}
.live-dot{width:5px;height:5px;background:#00e676;border-radius:50%;animation:pulse 1.2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.3}}
.obs-divider{height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:16px 0}

/* Tabs */
.stTabs [data-baseweb="tab-list"]{background:#0c0c1c;border-radius:11px;padding:3px;border:1px solid #1a1a38;gap:2px}
.stTabs [data-baseweb="tab"]{background:transparent;border-radius:9px;color:#5050a0;font-size:0.82em;font-weight:500;padding:7px 14px;border:none}
.stTabs [aria-selected="true"]{background:#1a1a38 !important;color:#a78bfa !important;font-weight:700}

/* Sidebar */
section[data-testid="stSidebar"]{background:#08080e;border-right:1px solid #141428}

/* Buttons */
.stButton>button{background:linear-gradient(135deg,#181838,#22225a);color:#c8c8f0;border:1px solid #32327a;border-radius:9px;font-weight:500;font-size:0.84em;padding:7px 14px;width:100%;transition:all 0.15s}
.stButton>button:hover{background:linear-gradient(135deg,#22225a,#32327a);border-color:#7c6fff;color:#fff}

/* Inputs */
.stTextInput>div>div>input,.stTextArea>div>div>textarea,.stSelectbox>div>div{background:#0c0c1c !important;border:1px solid #22224a !important;border-radius:9px !important;color:#e2e2f0 !important;font-size:0.85em !important}
.stNumberInput>div>div>input{background:#0c0c1c !important;border:1px solid #22224a !important;border-radius:9px !important;color:#e2e2f0 !important}
.stMultiSelect>div>div{background:#0c0c1c !important;border:1px solid #22224a !important;border-radius:9px !important}
.stDataFrame{border-radius:11px;overflow:hidden}
#MainMenu,footer,header{visibility:hidden}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="obs-header">
  <div style="font-size:0.68em;letter-spacing:0.28em;color:#5050a0;text-transform:uppercase;margin-bottom:7px">Advanced Trading Intelligence</div>
  <div style="font-size:2.4em;font-weight:800;background:linear-gradient(135deg,#a78bfa,#c4b5fd,#6c5fff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;letter-spacing:-0.02em">OBSIDIAN SECURITIES</div>
  <div style="font-size:0.78em;color:#4040a0;margin-top:7px">Live Analysis · ML Signals · Options Intelligence · Portfolio Analytics · Live News</div>
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
# Top 20 Tech Stocks for Auto-Trading
TOP_20_TECH = ["AAPL","MSFT","NVDA","GOOGL","META","AMZN","TSLA","AMD","AVGO","CRM","ORCL","ADBE","NOW","SNOW","PLTR","DDOG","ZS","CRWD","NFLX","UBER"]

STOCK_UNIVERSE = {
    # ========== TECH SECTOR ==========
    "Tech ETFs":["QQQ","XLK","SOXX","IGV","ARKK","SMH","VGT","FTEC","TECL","SOXL"],
    "Mega Cap Tech":["AAPL","MSFT","NVDA","GOOGL","GOOG","META","AMZN","TSLA"],
    "Semiconductors":["AMD","INTC","QCOM","AVGO","MU","AMAT","LRCX","MRVL","KLAC","ASML","TSM","ARM","NXPI","MCHP","SWKS","QRVO","WOLF","MPWR","ALGM","CRUS"],
    "Software & Cloud":["CRM","ORCL","ADBE","NOW","SNOW","PLTR","DDOG","ZS","CRWD","HUBS","TEAM","WDAY","PANW","FTNT","ZM","VEEV","ANSS","CDNS","SNPS","ADSK","ROP","GDDY","ANET","DELL","HPE","NTAP","STX","WDC"],
    "AI & Machine Learning":["NVDA","PLTR","AI","BBAI","SOUN","CIEN","PATH","SMCI","DELL","HPE"],
    "Consumer Tech":["AAPL","SONO","GPRO","HEAR","KOSS","VUZI"],
    "Growth Tech":["NFLX","UBER","SHOP","MELI","NET","COIN","RBLX","DKNG","ABNB","SPOT","PINS","SNAP","TWLO","ZG","YELP","GRUB"],

    # ========== HEALTHCARE SECTOR ==========
    "Healthcare ETFs":["XLV","IBB","XBI","IHI","IYT","VHT","FHLC"],
    "Pharmaceuticals":["JNJ","PFE","MRNA","ABBV","LLY","GILD","BIIB","REGN","VRTX","MRK","BMY","NVO","AZN","SNY","TEVA","ZTS","ELAN","JAZZ","ALKS","HALO"],
    "Biotechnology":["MRNA","GILD","BIIB","REGN","VRTX","ALNY","BMRN","SRPT","RARE","FOLD","ARWR","BLUE","EDIT","CRSP","NTLA","BEAM","VERV","KYMR","SGMO","SGEN"],
    "MedTech & Devices":["UNH","ABT","MDT","ISRG","TMO","DHR","SYK","BSX","EW","HOLX","A","ALGN","DXCM","PODD","NVST","ICUI","MMSI","NARI","OMCL","IRTC"],
    "Healthcare Services":["UNH","CI","CVS","HUM","ELV","CNC","MOH","HCA","UHS","THC","CYH","LPNT","ACHC","ENSG"],

    # ========== FINANCIAL SECTOR ==========
    "Finance ETFs":["XLF","KRE","IAI","VFH","FNCL","IYF","KBE","KBWB"],
    "Big Banks":["JPM","BAC","GS","MS","WFC","C","BLK","SCHW","USB","PNC","TFC","COF","MTB","FITB","HBAN","RF","CFG","KEY","NTRS","STT"],
    "Regional Banks":["USB","PNC","TFC","MTB","FITB","HBAN","RF","CFG","KEY","NTRS","STT","ZION","CMA","WAL","FNB","UMBF","ONB","FIBK","PB","WTFC"],
    "Fintech":["V","MA","PYPL","SQ","AFRM","SOFI","NU","GPN","FIS","FISV","ADP","PAYX","INTU","ADSK","ANET","BILL","FOUR","VIRT","IMUX","MARA"],
    "Insurance":["BRK.B","PGR","TRV","ALL","AIG","MET","PRU","AFL","AJG","MMC","AON","WTW","BRO","CINF","L","GL","RNR","EG","RE","ACGL"],
    "Asset Management":["BLK","SCHW","TROW","BEN","IVZ","AMG","NTRS","STT","SEIC","APAM","VIRT","LAZ","MC","PIPR","MORN","VCTR","BN","KKR","APO","CG"],

    # ========== ENERGY SECTOR ==========
    "Energy ETFs":["XLE","VDE","OIH","XOP","IEO","IEZ","FENY","DRLL"],
    "Oil & Gas Exploration":["XOM","CVX","COP","SLB","EOG","OXY","HAL","DVN","MRO","APA","FANG","HES","VLO","MPC","PSX","HES","CTRA","PXD","OVV","MTDR"],
    "Oil & Gas Services":["SLB","HAL","BKR","NOV","FTI","HP","RIG","VAL","WHD","LBRT","PUMP","NINE","CHX","VTOL","AROC","PTEN","CLB","NBR","WFRD"],
    "Clean Energy":["ENPH","FSLR","NEE","PLUG","BE","SEDG","RUN","NOVA","CSIQ","JKS","SPWR","MAXN","ARRY","SHLS","VWDRY","ORSTED"],
    "Renewable Energy ETFs":["ICLN","QCLN","PBW","ACES","SMOG","RAYS","CTEC","GRNR"],

    # ========== CONSUMER DISCRETIONARY ==========
    "Consumer Discretionary ETFs":["XLY","VCR","FDIS","IYC","RTH","PEJ","ONLN","IBUY"],
    "Auto Manufacturers":["TSLA","F","GM","RIVN","LCID","NIO","XPEV","LI","STLA","TM","HMC","RACE","VWAGY","BMWYY","GEELY","LI","NIO","XPEV","RIVN","LCID"],
    "Auto Parts":["APTV","BWA","LEA","VC","ALV","GT","TPR","MOD","ADNT","XPEL","FOXF","LKQ","CVGI","DAN","SUP","MPAA","PHIN","SMP","MTOR","CPS"],
    "Retail - Apparel":["NKE","LULU","GPS","ANF","AEO","URBN","EXPR","ZUMZ","PLCE","TLYS","HIBB","SCVL","BGFV","BOOT","LE","VSCO","GIII","TLRD","DSGN","CENT"],
    "Retail - General":["AMZN","WMT","COST","TGT","HD","LOW","DG","DLTR","ROST","TJX","BBY","BBBY","M","KSS","JWN","DDS","ELAN","BURL","FIVE","OLLI","PSMT"],
    "Restaurants":["MCD","SBUX","CMG","YUM","DPZ","QSR","WEN","JACK","DENN","CAKE","TXRH","BLMN","EAT","CBRL","CROX","SHAK","WING","PZZA","DOMO","CAVA"],
    "Hotels & Leisure":["BKNG","ABNB","MAR","HLT","H","WH","IHG","RCL","CCL","NCLH","EXPE","TRIP","BKNG","MMYT","DESP","PLNT","SEAS","SIX","FUN","CNK","MSG"],
    "Luxury Goods":["TIF","LVMUY","MC","RACE","TPR","RL","PVH","VFC","GOOS","CPRI","REAL","EL","ESTC","SIG","LE","KIRK","CONN","HIBB","SCVL","BGFV"],

    # ========== CONSUMER STAPLES ==========
    "Consumer Staples ETFs":["XLP","VDC","FSTA","IYK","KXI","PBJ","FTXG","SIXH"],
    "Food & Beverage":["PG","KO","PEP","COST","WMT","CL","MDLZ","KHC","GIS","K","CAG","SJM","CPB","HRL","MKC","HSY","TSN","TYSON","CALM","SAFM"],
    "Household Products":["PG","CL","KMB","CHD","CLX","EPC","ELF","IPAR","NUS","HELE","SPB","HAIN","JBSS","LANC","LWAY","JJSF","SENEA","SENEB","CVGW","FARM"],
    "Tobacco":["MO","PM","BTI","IMBBY","UVV","TPG","VGR","XXII","TPCO","MGXIF","GVSI","TRUL","TCNNF","GTBIF","CURLF","HRVSF","AYRWF","MSOS","YOLO","POTX"],
    "Personal Care":["EL","REV","COTY","IPGP","USNA","EPC","NOV","HAIN","LANC","LWAY","JJSF","SENEA","SENEB","CVGW","FARM","CALM","SAFM","VITL","INGR","SENS"],

    # ========== INDUSTRIALS SECTOR ==========
    "Industrial ETFs":["XLI","VIS","FIDU","IYJ","ITA","AIRR","PPA","JETS"],
    "Aerospace & Defense":["BA","LMT","RTX","GD","NOC","LHX","TXT","HII","RTX","LMT","GD","NOC","HII","TXT","LHX","CW","AIR","SPR","MOG.A","MOG.B"],
    "Machinery & Equipment":["CAT","DE","MMM","HON","GE","EMR","ETN","PH","ROK","DOV","XYL","FTV","IEX","GNRC","PWR","FLS","GTES","NPO","MIDD","AIT"],
    "Transportation":["UPS","FDX","UNP","CSX","NSC","CP","CNI","KSU","JBHT","CHRW","KNX","ODFL","SAIA","ARCB","WERN","LSTR","MATX","HUBG","SNDR","MRTN"],
    "Construction & Engineering":["CAT","DE","FLR","JEC","EMCOR","PWR","STRL","MTZ","PRIM","ROAD","GLDD","HEES","HAYN","TRN","WAB","GBX","RAIL","AZRE","PRIM","ROAD"],

    # ========== MATERIALS SECTOR ==========
    "Materials ETFs":["XLB","VAW","FMAT","IYM","CCX","MXI","PICK","COPX"],
    "Chemicals":["LIN","APD","SHW","ECL","DD","DOW","PPG","NEM","FCX","ALB","CE","FMC","IFF","EMN","RPM","AXTA","NEU","OLN","CC","HWKN"],
    "Metals & Mining":["NEM","FCX","GOLD","AEM","KGC","AU","EGO","HL","CDE","PAAS","WPM","FNV","RGLD","SAND","OR","BTG","IAG","AG","EXK","FSM"],
    "Steel & Aluminum":["NUE","STLD","RS","X","CLF","MT","PKX","CMC","ZEUS","ROCK","HAYN","TMST","KALU","CENX","ACH","AA","UUUU","LIT","LTHM","ALB"],
    "Paper & Packaging":["IP","PKG","WRK","SEE","SON","SLVM","GPK","KWR","HWKN","NP","PTVE","BERY","GEF","GEF.B","SLGN","IOSP","DNOW","WIRE","TISI","MTRN"],

    # ========== REAL ESTATE SECTOR ==========
    "Real Estate ETFs":["VNQ","IYR","XLRE","RWR","SCHH","USRT","FREL","HOMZ"],
    "REIT - Diversified":["AMT","PLD","EQIX","SPG","O","VICI","PSA","WELL","DLR","CBRE","EXR","AVB","EQR","VTR","ESS","MAA","UDR","CPT","ELS","SUI"],
    "REIT - Residential":["AVB","EQR","MAA","UDR","CPT","ELS","SUI","ACC","AIV","BRT","NXRT","IRET","ELME","CSR","CLPR","APLE","ROIC","SAFE","GOOD","INN"],
    "REIT - Healthcare":["WELL","VTR","PEAK","OHI","LTC","DOC","SBRA","HR","CTRE","DHC","OHI","LTC","DOC","SBRA","HR","CTRE","DHC","MPW","DEI"],
    "REIT - Retail":["SPG","O","REG","FRT","KIM","BRX","ROIC","RPT","MAC","WPG","CBL","PEI","SKT","AKR","SITC","ADC","EPRT","NNN","STOR","FCPT"],

    # ========== UTILITIES SECTOR ==========
    "Utilities ETFs":["XLU","VPU","FUTY","IDU","UTSL","UPW","PUI","RYU"],
    "Electric Utilities":["NEE","DUK","SO","AEP","EXC","D","PEG","ED","EIX","XEL","WEC","ES","AWK","CMS","DTE","NI","LNT","EVRG","PNW","ATO"],
    "Water Utilities":["AWK","WTR","CWT","MSEX","YORW","ARTNA","CWCO","SJW","CDZI","GWRS","CTWS","PICO","ERII","HOUS","AQMS","WTS","TNC","FLS","XYL","GNRC"],
    "Gas Utilities":["SRE","ATO","NJR","SWX","SR","NWN","OGS","NFG","LNT","NWE","MDU","BKH","AVA","POR","UTL","CPK","UGI","NWPX","AMID","GLP"],
    "Renewable Utilities":["NEE","BEP","BEPC","AQN","CWEN","CWEN.A","RNW","TPIC","CLNE","WPRT","HYLN","NGVT","FCEL","BLDP","PLUG","BE","HYLN","NKLA","QS","RIDE"],

    # ========== COMMUNICATION SERVICES ==========
    "Communication ETFs":["XLC","VOX","FCOM","IYZ","COMM","TLT","TLH","IEF"],
    "Telecom Services":["VZ","T","TMUS","LUMN","FYBR","SHEN","CABO","GOGO","IRDM","GSAT","ORBC","VSAT","GILT","IDT","NTCT","LITE","VIAV","COMM","CALX","UI"],
    "Media & Entertainment":["DIS","CMCSA","NFLX","PARA","WBD","FOX","FOXA","NYT","MSGS","MSG","LGF.A","LGF.B","IMAX","CNK","AMC","RGC","QNST","SSTK","PINS","SNAP"],
    "Interactive Media":["GOOGL","GOOG","META","PINS","SNAP","TWTR","MTCH","BMBL","IAC","ANGI","YELP","TRIP","CARS","QNST","SSTK","PERI","ZM","ZG","Z","RDFN"],

    # ========== S&P 500 CORE HOLDINGS ==========
    "S&P 500 Core":["AAPL","MSFT","NVDA","GOOGL","AMZN","META","BRK.B","TSLA","BRK.A","UNH","JNJ","XOM","V","PG","JPM","HD","CVX","MA","PFE","ABBV","MRK","KO","PEP","COST","WMT","DIS","MCD","CSCO","ACN","VZ","ADBE","CRM","NKE","TMO","ABT","DHR","TXN","NEE","PM","BMY","QCOM","HON","UPS","RTX","LOW","AMGN","SBUX","INTC","BA","CAT","GS","DE","SPGI","BLK","GILD","AXP","MMM","ISRG","SYK","TJX","BKNG","ADI","LMT","VRTX","MU","C","ADP","TMUS","CB","REGN","PLD","CI","ZTS","SCHW","BDX","MDT","DUK","SO","TGT","CVS","FIS","LRCX","AMAT","CL","ITW","EOG","PNC","SHW","HCA","CME","USB","WM","NSC","GD","APD","EQIX","TFC","FISV","BSX","AON","KLAC","CSX","D","MCO","EMR","FCX","PYPL","PSA","WFC","JCI","ORLY","NXPI","HUM","MCHP","ROP","ADSK","SNPS","CDNS","MPC","VLO","PSX","PGR","TRV","ALL","AIG","MET","PRU","AFL","AJG","MMC","AON","WTW","BRO","CINF","L","GL","RNR","EG","RE","ACGL","NOC","HII","TXT","LHX","CW","AIR","SPR","MOG.A","MOG.B","CAT","DE","MMM","HON","GE","EMR","ETN","PH","ROK","DOV","XYL","FTV","IEX","GNRC","PWR","FLS","GTES","NPO","MIDD","AIT","LIN","APD","SHW","ECL","DD","DOW","PPG","NEM","FCX","ALB","CE","FMC","IFF","EMN","RPM","AXTA","NEU","OLN","CC","HWKN","NUE","STLD","RS","X","CLF","MT","PKX","CMC","ZEUS","ROCK","HAYN","TMST","KALU","CENX","ACH","AA","UUUU","LIT","LTHM","ALB","IP","PKG","WRK","SEE","SON","SLVM","GPK","KWR","HWKN","NP","PTVE","BERY","GEF","GEF.B","SLGN","IOSP","DNOW","WIRE","TISI","MTRN","AMT","PLD","EQIX","SPG","O","VICI","PSA","WELL","DLR","CBRE","EXR","AVB","EQR","VTR","ESS","MAA","UDR","CPT","ELS","SUI","NEE","DUK","SO","AEP","EXC","D","PEG","ED","EIX","XEL","WEC","ES","AWK","CMS","DTE","NI","LNT","EVRG","PNW","ATO","VZ","T","TMUS","LUMN","FYBR","SHEN","CABO","GOGO","IRDM","GSAT","ORBC","VSAT","GILT","IDT","NTCT","LITE","VIAV","COMM","CALX","UI","DIS","CMCSA","NFLX","PARA","WBD","FOX","FOXA","NYT","MSGS","MSG","LGF.A","LGF.B","IMAX","CNK","AMC","RGC","QNST","SSTK","PINS","SNAP","GOOGL","GOOG","META","PINS","SNAP","TWTR","MTCH","BMBL","IAC","ANGI","YELP","TRIP","CARS","QNST","SSTK","PERI","ZM","ZG","Z","RDFN"],

    # ========== HIGH RISK / HIGH GROWTH (100 stocks) ==========
    "High Risk / High Growth":["COIN","ARKK","PLUG","BE","SEDG","BIIB","AFRM","SOFI","MRVL","SNOW","PLTR","NET","DDOG","SHOP","MU","XBI","ENPH","AMD","FSLR","UBER","RBLX","DKNG","ABNB","SPOT","PINS","SNAP","TWLO","ZG","GRUB","RIVN","LCID","NIO","XPEV","LI","STLA","UPST","HOOD","PATH","SMCI","OPEN","WISH","CLOV","SPCE","NKLA","RIDE","QS","HYLN","WKHS","GOEV","CANOO","CHPT","BLNK","EVGO","VLTA","STEM","RUN","NOVA","CSIQ","JKS","SPWR","MAXN","ARRY","SHLS","CLNE","WPRT","FCEL","BLDP","NKLA","RIDE","QS","HYLN","WKHS","GOEV","CANOO","CHPT","BLNK","EVGO","VLTA","STEM","MARA","RIOT","HUT","BITF","ARBK","CAN","BTBT","EBON","GREE","SOS","NCTY","ANY","SPRT","MMAT","CARV","PROG","ATER","BBIG","KOSS","GME","AMC","BBBY","OST","MARK","GNUS","IMPP","TELL","GEVO","REGI","AMTX","ALTO","LITM","NAKD","TOPS","SHIP","GLBS","SBLK","EGLE","GOGL","INSW","SB","NMM","HMLP","DLNG","GMLP","SUN","USAC","NGL","NBLX","CAPL","CEQP","EQM","ET","EPD","MMP","PAA","WES","ENLC","DCP","AM","USAC","SUN","NGL"]
}

RISK_PROFILES = {
    "🔴 High Risk / High Growth":{"tickers":["COIN","ARKK","PLUG","BE","SEDG","BIIB","AFRM","SOFI","MRVL","SNOW","PLTR","NET","DDOG","SHOP","MU","XBI","ENPH","AMD","FSLR","UBER","RBLX"],"description":"High-beta volatile names. Large swings. For active traders comfortable with 15–25% drawdowns.","border":"#ff5252","bg":"#150505","text":"#ff5252","risk_pct":3},
    "🟡 Medium Risk / Medium Growth":{"tickers":["MSFT","GOOGL","META","NVDA","CRM","ADBE","NOW","ORCL","AVGO","QCOM","V","MA","JPM","UNH","ABT","HD","NKE","XLK","QQQ","SOXX","CRWD"],"description":"Quality compounders. Balanced growth and stability for swing trading.","border":"#ffd740","bg":"#141005","text":"#ffd740","risk_pct":5},
    "🔵 Low Risk / Steady Growth":{"tickers":["AAPL","MSFT","JNJ","PG","KO","PEP","COST","WMT","XOM","CVX","NEE","GS","BLK","TMO","DHR","ISRG","XLV","XLE","XLF","XLP","VZ"],"description":"Blue chips and defensives. Capital preservation with steady compounding.","border":"#7c6fff","bg":"#08081a","text":"#a78bfa","risk_pct":8},
}

SECTOR_MAP = {
    "AAPL":"Tech","MSFT":"Tech","NVDA":"Semi","GOOGL":"Tech","META":"Tech","AMZN":"Tech","TSLA":"EV",
    "AMD":"Semi","INTC":"Semi","QCOM":"Semi","AVGO":"Semi","MU":"Semi","AMAT":"Semi","LRCX":"Semi","MRVL":"Semi","KLAC":"Semi","ASML":"Semi","TSM":"Semi","ARM":"Semi",
    "CRM":"Software","ORCL":"Software","ADBE":"Software","NOW":"Software","SNOW":"Software","PLTR":"Software","DDOG":"Software","ZS":"Software","CRWD":"Software","HUBS":"Software","TEAM":"Software",
    "NFLX":"Growth","UBER":"Growth","SHOP":"Growth","MELI":"Growth","NET":"Growth","COIN":"Crypto","RBLX":"Growth","DKNG":"Growth","ABNB":"Growth",
    "XOM":"Energy","CVX":"Energy","COP":"Energy","SLB":"Energy","EOG":"Energy","OXY":"Energy","HAL":"Energy",
    "ENPH":"CleanE","FSLR":"CleanE","NEE":"CleanE","PLUG":"CleanE","BE":"CleanE","SEDG":"CleanE",
    "JNJ":"Health","PFE":"Health","MRNA":"Biotech","ABBV":"Health","LLY":"Health","GILD":"Biotech","BIIB":"Biotech","REGN":"Biotech","VRTX":"Biotech",
    "UNH":"Health","ABT":"MedTech","MDT":"MedTech","ISRG":"MedTech","TMO":"MedTech","DHR":"MedTech",
    "HD":"Consumer","MCD":"Consumer","NKE":"Consumer","SBUX":"Consumer","TGT":"Consumer","BKNG":"Consumer","LULU":"Consumer","CMG":"Consumer",
    "PG":"Staples","KO":"Staples","PEP":"Staples","COST":"Staples","WMT":"Staples","CL":"Staples",
    "JPM":"Finance","BAC":"Finance","GS":"Finance","MS":"Finance","WFC":"Finance","C":"Finance","BLK":"Finance","SCHW":"Finance",
    "V":"Fintech","MA":"Fintech","PYPL":"Fintech","SQ":"Fintech","AFRM":"Fintech","SOFI":"Fintech","NU":"Fintech",
}

LIVE_INDEXES = [
    ("S&P 500","^GSPC"),("NASDAQ","^NDX"),("DOW","^DJI"),("RUSSELL 2K","^RUT"),
    ("VIX","^VIX"),("10Y YIELD","^TNX"),("GOLD","GC=F"),("OIL","CL=F"),
]

NEWS_COLORS = {
    "MarketWatch":"#ff9800","Reuters":"#e53935","CNBC":"#1976d2",
    "Benzinga":"#7c4dff","Seeking Alpha":"#00897b","Yahoo Finance":"#6001d2",
    "Investing.com":"#e91e63","Bloomberg":"#ff5722","Default":"#546e7a",
}

SYSTEM_PROMPT = """You are Obsidian AI, an elite options and equity trader at a top hedge fund. You have access to live market data, options chains, and breaking news provided in each query.

Specialties:
- Options trading on Robinhood (calls, puts, spreads)
- Greeks interpretation (delta, gamma, theta, vega)
- IV rank, IV crush risk, earnings proximity
- Technical analysis and momentum
- Portfolio construction and risk management

Rules:
- Always give a DEFINITIVE trade recommendation — CALL, PUT, or WAIT. Never be vague.
- Reference exact strikes, expiries, mid prices, and max risk per contract
- Account for the user's portfolio size in all sizing recommendations
- Use the live news and data provided — never rely on stale information
- Think like a professional, not a retail trader"""

# ══════════════════════════════════════════════════════════════════════════════
# UTILITY
# ══════════════════════════════════════════════════════════════════════════════
def safe_float(val, default=0.0):
    try:
        v = float(val)
        return default if (v != v or abs(v) == float('inf')) else v
    except:
        return default

def score_color(s):
    s = safe_float(s)
    if s >= 70: return "#00e676"
    if s >= 55: return "#69f0ae"
    if s >= 40: return "#ffd740"
    return "#ff5252"

def signal_css(overall):
    if "STRONG BUY" in str(overall): return "sig-strong-buy"
    if "BUY" in str(overall): return "sig-buy"
    if "AVOID" in str(overall) or "WEAK" in str(overall): return "sig-avoid"
    return "sig-hold"

def render_score_bar(label, value, max_val=100):
    value = safe_float(value)
    color = score_color(value)
    pct = int(min(value / max(max_val, 1), 1) * 100)
    st.markdown(f"""<div style='margin:5px 0'>
    <div style='display:flex;justify-content:space-between;margin-bottom:3px'>
    <span style='font-size:0.75em;color:#6060a0'>{label}</span>
    <span style='font-size:0.75em;font-weight:600;color:{color}'>{value}</span></div>
    <div class='score-bar-bg'><div class='score-bar-fill' style='width:{pct}%;background:{color}'></div></div></div>""",
    unsafe_allow_html=True)

def render_kv(key, value, color="#c8c8f0"):
    st.markdown(f"""<div class='kv-row'>
    <span class='kv-key'>{key}</span>
    <span class='kv-val' style='color:{color}'>{value}</span></div>""", unsafe_allow_html=True)

def render_ai_box(title, result):
    st.markdown(f"""<div class='obs-card-accent'>
    <div style='font-size:0.66em;color:#7c6fff;font-weight:700;letter-spacing:0.1em;margin-bottom:10px;text-transform:uppercase'>🤖 {title}</div>
    <div style='color:#c8dce8;line-height:1.9;font-size:0.87em;white-space:pre-wrap'>{result}</div></div>""",
    unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# GROQ
# ══════════════════════════════════════════════════════════════════════════════
# Single source of truth for the Groq model. Groq decommissioned
# llama-3.3-70b-versatile for free/dev tiers on 2026-06-17; if this model is ever
# retired, changing this one line updates validation and all AI calls at once.
# Current model list: https://console.groq.com/docs/models
GROQ_MODEL = "openai/gpt-oss-120b"

def init_groq(api_key):
    if not GROQ_AVAILABLE:
        return None, "Groq library not installed. Run: pip install groq"
    api_key = (api_key or "").strip()
    if not api_key:
        return None, "No API key entered."
    try:
        client = Groq(api_key=api_key)
        client.chat.completions.create(messages=[{"role":"user","content":"hi"}], model=GROQ_MODEL, max_tokens=3)
        return client, None
    except Exception as e:
        return None, str(e)

def groq_ask(client, prompt, max_tokens=1800):
    if not client: return "⚠️ Groq AI not connected. Enter key in sidebar."
    try:
        r = client.chat.completions.create(
            messages=[{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":prompt}],
            model=GROQ_MODEL, max_tokens=max_tokens, temperature=0.25)
        return r.choices[0].message.content
    except Exception as e:
        err = str(e)
        if "401" in err: return "⚠️ Invalid API key."
        if "429" in err: return "⚠️ Rate limit hit. Wait 10 seconds."
        return f"⚠️ Error: {err}"

def groq_chat(client, messages, max_tokens=1200):
    if not client: return "⚠️ Groq AI not connected."
    try:
        r = client.chat.completions.create(
            messages=[{"role":"system","content":SYSTEM_PROMPT}]+messages,
            model=GROQ_MODEL, max_tokens=max_tokens, temperature=0.35)
        return r.choices[0].message.content
    except Exception as e:
        if "429" in str(e): return "⚠️ Rate limit. Wait a moment."
        return f"⚠️ Error: {str(e)}"

# ══════════════════════════════════════════════════════════════════════════════
# ALPACA TRADING
# ══════════════════════════════════════════════════════════════════════════════
def init_alpaca(api_key, api_secret, base_url):
    """Initialize Alpaca Trading client"""
    if not ALPACA_AVAILABLE:
        return None, "Alpaca SDK not installed. Run: pip install alpaca-py"
    api_key = (api_key or "").strip()
    api_secret = (api_secret or "").strip()
    if not api_key or not api_secret:
        return None, "API key and secret are required."
    try:
        client = TradingClient(api_key=api_key, secret_key=api_secret, paper=True)
        account = client.get_account()
        return client, account
    except Exception as e:
        return None, str(e)

def get_alpaca_positions(client):
    """Get current open positions"""
    try:
        if not client:
            print("get_alpaca_positions: client is None")
            return []
        positions = client.get_all_positions()
        print(f"get_alpaca_positions: fetched {len(positions)} positions")
        result = [{
            "symbol": p.symbol,
            "ticker": p.symbol,
            "qty": float(p.qty),
            "avg_entry_price": float(p.avg_entry_price),
            "avg_entry": float(p.avg_entry_price),
            "current_price": float(p.current_price),
            "market_value": float(p.market_value),
            "cost_basis": float(p.cost_basis),
            "unrealized_plc": float(p.unrealized_plc),
            "unrealized_plpc": float(p.unrealized_plpc),
            "side": p.side
        } for p in positions]
        return result
    except Exception as e:
        print(f"Error fetching positions: {e}")
        import traceback
        traceback.print_exc()
        return []

def get_alpaca_orders(client, status="all"):
    """Get order history"""
    try:
        from datetime import datetime, timedelta
        since = datetime.now() - timedelta(days=30)
        orders = client.get_orders(status=status, until=since, limit=50)
        return [{
            "id": o.id,
            "symbol": o.symbol,
            "side": o.side,
            "type": o.type,
            "qty": float(o.qty),
            "filled_qty": float(o.filled_qty) if o.filled_qty else 0,
            "filled_avg_price": float(o.filled_avg_price) if o.filled_avg_price else 0,
            "status": o.status,
            "created_at": o.created_at,
            "filled_at": o.filled_at
        } for o in orders]
    except Exception as e:
        return []

def get_alpaca_account(client):
    """Get account info"""
    try:
        acc = client.get_account()
        return {
            "cash": float(acc.cash),
            "portfolio_value": float(acc.portfolio_value),
            "buying_power": float(acc.buying_power),
            "equity": float(acc.equity),
            "last_equity": float(acc.last_equity),
            "day_trading_buying_power": float(acc.daytrading_buying_power),
            "pattern_day_trader": acc.pattern_day_trader,
            "trading_blocked": acc.trading_blocked,
            "transfers_blocked": acc.transfers_blocked,
            "account_blocked": acc.account_blocked,
            "crypto_status": acc.crypto_status,
            "max_margin_multiplier": acc.max_margin_multiplier
        }
    except:
        return {}

def place_alpaca_order(client, symbol, qty, side, order_type="market", limit_price=None, stop_price=None, time_in_force="day"):
    """Place an order"""
    try:
        if order_type == "market":
            order_data = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide(side),
                time_in_force=TimeInForce.DAY if time_in_force == "day" else TimeInForce.GTC
            )
        elif order_type == "limit":
            order_data = LimitOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide(side),
                time_in_force=TimeInForce.DAY if time_in_force == "day" else TimeInForce.GTC,
                limit_price=limit_price
            )
        elif order_type == "stop":
            order_data = StopOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide(side),
                time_in_force=TimeInForce.DAY if time_in_force == "day" else TimeInForce.GTC,
                stop_price=stop_price
            )
        else:
            return False, f"Unknown order type: {order_type}"

        order = client.submit_order(order_data)
        return True, order
    except Exception as e:
        return False, str(e)

def cancel_alpaca_order(client, order_id):
    """Cancel an order"""
    try:
        client.cancel_order_by_id(order_id)
        return True, "Order cancelled"
    except Exception as e:
        return False, str(e)

def close_alpaca_position(client, symbol):
    """Close a position"""
    try:
        client.close_position(symbol)
        return True, "Position closed"
    except Exception as e:
        return False, str(e)

# ══════════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=15)
def fetch_live_price(ticker):
    try:
        t = yf.Ticker(ticker)
        info = t.fast_info
        price = getattr(info,"last_price",None) or getattr(info,"regularMarketPrice",None)
        prev = getattr(info,"previous_close",None)
        if price and prev and float(prev) != 0:
            p, pr = float(price), float(prev)
            return {"price":round(p,2),"change_pct":round((p-pr)/pr*100,2),"prev_close":round(pr,2),"change_abs":round(p-pr,2)}
    except: pass
    return None

@st.cache_data(ttl=15)
def fetch_all_indexes():
    result = {}
    for name, ticker in LIVE_INDEXES:
        try:
            t = yf.Ticker(ticker)
            info = t.fast_info
            price = getattr(info,"last_price",None) or getattr(info,"regularMarketPrice",None)
            prev = getattr(info,"previous_close",None)
            if price and prev and float(prev) != 0:
                p, pr = float(price), float(prev)
                result[name] = {"value":round(p,2),"change_pct":round((p-pr)/pr*100,2),"change_abs":round(p-pr,2)}
        except: pass
    return result

@st.cache_data(ttl=60)
def fetch_data(ticker, period="2y"):
    try:
        df = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=True)
        if df.empty: return pd.DataFrame()
        df.columns = [c[0] if isinstance(c,tuple) else c for c in df.columns]
        df.dropna(inplace=True)
        return df
    except: return pd.DataFrame()

@st.cache_data(ttl=20)
def fetch_intraday(ticker, interval="5m"):
    period_map = {"1m":"1d","2m":"1d","5m":"5d","15m":"5d","1h":"1mo","4h":"3mo"}
    try:
        df = yf.download(ticker, period=period_map.get(interval,"5d"), interval=interval, progress=False, auto_adjust=True)
        if df.empty: return pd.DataFrame()
        df.columns = [c[0] if isinstance(c,tuple) else c for c in df.columns]
        df.dropna(inplace=True)
        return df
    except: return pd.DataFrame()

@st.cache_data(ttl=12)
def fetch_options_chain(ticker, expiry=None):
    try:
        t = yf.Ticker(ticker)
        exps = t.options
        if not exps: return None, None, []
        if expiry is None or expiry not in exps: expiry = exps[0]
        chain = t.option_chain(expiry)
        return chain.calls, chain.puts, list(exps)
    except: return None, None, []

@st.cache_data(ttl=120)
def fetch_ticker_news(ticker, max_items=15):
    try:
        t = yf.Ticker(ticker)
        news = t.news
        if not news: return []
        result = []
        for n in news[:max_items]:
            ts = n.get("providerPublishTime", 0)
            dt = datetime.fromtimestamp(ts).strftime("%b %d, %H:%M") if ts else ""
            result.append({"source":n.get("publisher","Yahoo Finance"),"title":n.get("title",""),"link":n.get("link",""),"time":dt,"desc":""})
        return result
    except: return []

@st.cache_data(ttl=120)
def fetch_rss(url, source_name, max_items=8):
    try:
        headers = {"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        r = requests.get(url, headers=headers, timeout=7)
        if r.status_code != 200: return []
        root = ET.fromstring(r.content)
        items = root.findall(".//item")
        result = []
        for item in items[:max_items]:
            title = item.findtext("title","").strip()
            link = item.findtext("link","").strip()
            pub = item.findtext("pubDate","")[:22].strip()
            desc = re.sub("<[^>]+>","",item.findtext("description","")).strip()[:220]
            if title: result.append({"source":source_name,"title":title,"link":link,"time":pub,"desc":desc})
        return result
    except: return []

@st.cache_data(ttl=120)
def fetch_all_market_news():
    all_news = []
    sources = [
        ("MarketWatch","https://feeds.marketwatch.com/marketwatch/topstories/"),
        ("Reuters","https://feeds.reuters.com/reuters/businessNews"),
        ("CNBC","https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
        ("Benzinga","https://www.benzinga.com/feed"),
        ("Seeking Alpha","https://seekingalpha.com/market_currents.xml"),
        ("Investing.com","https://www.investing.com/rss/news.rss"),
    ]
    for name, url in sources:
        items = fetch_rss(url, name, 7)
        all_news.extend(items)
        if len(all_news) >= 42: break
    yf_news = fetch_ticker_news("^GSPC", 8)
    all_news.extend(yf_news)
    return all_news[:50]

def news_to_context(news_list, max_items=8):
    if not news_list: return "No recent news available."
    return "\n".join([f"[{n['source']}] {n['title']}" for n in news_list[:max_items]])

def guess_sentiment(title):
    title_l = title.lower()
    bull = ["surge","rally","jump","gain","beat","record","strong","bullish","soar","rise","up","positive","boost","breakout"]
    bear = ["crash","fall","drop","decline","miss","weak","bearish","plunge","loss","down","negative","cut","risk","fear","sell"]
    b = sum(1 for w in bull if w in title_l)
    br = sum(1 for w in bear if w in title_l)
    if b > br: return "bull"
    if br > b: return "bear"
    return "neutral"

# ══════════════════════════════════════════════════════════════════════════════
# INDICATORS
# ══════════════════════════════════════════════════════════════════════════════
def compute_indicators(df):
    if df.empty or len(df) < 50: return df
    try:
        c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
        for p in [5,9,10,20,21,50,100,200]:
            try: df[f"EMA_{p}"] = ta.ema(c, p)
            except: pass
        for p in [20, 50, 200]:
            try: df[f"SMA_{p}"] = ta.sma(c, p)
            except: pass
        try: df["RSI_14"] = ta.rsi(c, 14)
        except: pass
        try: df["RSI_7"] = ta.rsi(c, 7)
        except: pass
        try:
            macd = ta.macd(c, 12, 26, 9)
            if macd is not None and not macd.empty:
                df["MACD"] = macd.iloc[:,0]; df["MACD_Signal"] = macd.iloc[:,1]; df["MACD_Hist"] = macd.iloc[:,2]
        except: pass
        try:
            stoch = ta.stoch(h, l, c)
            if stoch is not None and not stoch.empty:
                df["Stoch_K"] = stoch.iloc[:,0]; df["Stoch_D"] = stoch.iloc[:,1]
        except: pass
        try: df["MOM_10"] = ta.mom(c, 10)
        except: pass
        try: df["ROC_10"] = ta.roc(c, 10)
        except: pass
        try: df["Williams_R"] = ta.willr(h, l, c, 14)
        except: pass
        try:
            bb = ta.bbands(c, 20, 2)
            if bb is not None and not bb.empty:
                df["BB_Upper"] = bb.iloc[:,0]; df["BB_Mid"] = bb.iloc[:,1]; df["BB_Lower"] = bb.iloc[:,2]
                rng = (df["BB_Upper"] - df["BB_Lower"]).replace(0, np.nan)
                df["BB_Width"] = rng / df["BB_Mid"].replace(0, np.nan)
                df["BB_Pct"] = (c - df["BB_Lower"]) / rng
        except: pass
        try:
            df["ATR_14"] = ta.atr(h, l, c, 14)
            df["ATR_Pct"] = df["ATR_14"] / c.replace(0, np.nan) * 100
        except: pass
        try:
            df["OBV"] = ta.obv(c, v)
            df["Vol_SMA"] = ta.sma(v, 20)
            df["Vol_Ratio"] = v / df["Vol_SMA"].replace(0, np.nan)
        except: pass
        try:
            cum_v = v.cumsum()
            df["VWAP"] = ((h+l+c)/3*v).cumsum() / cum_v.replace(0, np.nan)
        except: pass
        try:
            df["Returns"] = c.pct_change()
            df["Log_Returns"] = np.log(c / c.shift(1).replace(0, np.nan))
            df["Volatility_20"] = df["Log_Returns"].rolling(20).std() * np.sqrt(252)
            df["Volatility_5"] = df["Log_Returns"].rolling(5).std() * np.sqrt(252)
            df["Z_Score"] = (c - c.rolling(20).mean()) / c.rolling(20).std().replace(0, np.nan)
            df["HV_Ratio"] = df["Volatility_5"] / df["Volatility_20"].replace(0, np.nan)
            df["Skewness_20"] = df["Returns"].rolling(20).skew()
            df["Kurtosis_20"] = df["Returns"].rolling(20).kurt()
        except: pass
        try:
            adx_r = ta.adx(h, l, c, 14)
            if adx_r is not None and not adx_r.empty: df["ADX"] = adx_r.iloc[:,0]
        except: pass
        try:
            df["Above_200EMA"] = (c > df["EMA_200"]).astype(int)
            df["Golden_Cross"] = ((df["EMA_50"]>df["EMA_200"])&(df["EMA_50"].shift(1)<=df["EMA_200"].shift(1))).astype(int)
            df["Death_Cross"] = ((df["EMA_50"]<df["EMA_200"])&(df["EMA_50"].shift(1)>=df["EMA_200"].shift(1))).astype(int)
            df["Resistance_20"] = h.rolling(20).max()
            df["Support_20"] = l.rolling(20).min()
            df["Near_Resistance"] = ((df["Resistance_20"]-c)/c.replace(0,np.nan)<0.02).astype(int)
            df["Near_Support"] = ((c-df["Support_20"])/c.replace(0,np.nan)<0.02).astype(int)
            df["Engulfing"] = ((df["Close"]>df["Open"])&(df["Close"].shift(1)<df["Open"].shift(1))&
                               (df["Close"]>df["Open"].shift(1))&(df["Open"]<df["Close"].shift(1))).astype(int)
        except: pass
    except: pass
    return df

# ══════════════════════════════════════════════════════════════════════════════
# ML + SCORING
# ══════════════════════════════════════════════════════════════════════════════
def build_ml_signal(df):
    """
    Institutional-grade ML inference pipeline.

    Architecture:
    - Strict temporal split: train 0→70%, calibration 70→90%, live inference on last row.
    - Calibration layer: IsotonicRegression fitted on the calibration fold converts
      raw ensemble probabilities into empirically valid probabilities.
    - Brier Score: computed on the calibration fold; measures calibration quality
      (lower = better; 0 = perfect, 0.25 = uninformative baseline).
    - Ensemble Disagreement: |P(RF) - P(GB)| on the latest bar, used as an
      uncertainty proxy. High disagreement → shrink position size.
    - KL Divergence: KL(P_RF || P_GB) — directional divergence between the two
      model distributions on the calibration fold.
    """
    features = ["RSI_14","RSI_7","MACD_Hist","Stoch_K","Stoch_D","BB_Pct","BB_Width","MOM_10",
                "ROC_10","Williams_R","Vol_Ratio","ATR_Pct","Z_Score","HV_Ratio","Skewness_20",
                "Kurtosis_20","ADX","Above_200EMA","Near_Support","Near_Resistance","Engulfing",
                "Volatility_20","Volatility_5"]
    empty = {
        "signal": "N/A", "confidence": 0, "proba": 0.5, "raw_proba": 0.5,
        "rf_proba": 0, "gb_proba": 0, "top_features": {},
        "calibrated": False, "brier_score": None, "brier_raw": None,
        "disagreement": 0.0, "uncertainty_level": "N/A",
        "uncertainty_penalty": 1.0, "ci_low": 0.5, "ci_high": 0.5,
        "calibration_curve": None, "kl_divergence": 0.0,
    }
    avail = [f for f in features if f in df.columns]
    if len(avail) < 8: return empty
    df2 = df.dropna(subset=avail).copy()
    if len(df2) < 100: return empty
    try:
        # ── Target: 5-day forward return > +2% (strict: computed before live row)
        df2["Future_Return"] = df2["Close"].shift(-5) / df2["Close"].replace(0, np.nan) - 1
        df2["Label"] = (df2["Future_Return"] > 0.02).astype(int)
        df2.dropna(subset=["Label"], inplace=True)

        X_all = df2[avail].values
        y_all = df2["Label"].values
        if len(X_all) < 80 or y_all.sum() < 8 or (len(y_all) - y_all.sum()) < 8:
            return empty

        n = len(X_all)
        train_end  = int(n * 0.70)   # 70% training
        calib_end  = int(n * 0.90)   # 20% calibration

        X_tr, y_tr   = X_all[:train_end],  y_all[:train_end]
        X_cal, y_cal = X_all[train_end:calib_end], y_all[train_end:calib_end]

        if len(X_tr) < 40 or len(X_cal) < 10: return empty
        if y_tr.sum() < 4 or (len(y_tr) - y_tr.sum()) < 4: return empty

        # ── Scale (fit ONLY on training fold — no leakage into calibration/live)
        scaler = StandardScaler()
        X_tr_s  = scaler.fit_transform(X_tr)
        X_cal_s = scaler.transform(X_cal)
        X_live  = scaler.transform(X_all[-1].reshape(1, -1))

        # ── Train base models
        rf = RandomForestClassifier(n_estimators=150, max_depth=5, min_samples_leaf=4, random_state=42, n_jobs=-1)
        gb = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)
        rf.fit(X_tr_s, y_tr)
        gb.fit(X_tr_s, y_tr)

        # ── Calibration fold: raw ensemble probabilities
        rf_cal_p  = rf.predict_proba(X_cal_s)[:, 1]
        gb_cal_p  = gb.predict_proba(X_cal_s)[:, 1]
        ens_cal_p = 0.5 * rf_cal_p + 0.5 * gb_cal_p

        # ── Brier score BEFORE calibration (raw ensemble on calibration fold)
        brier_raw = round(float(brier_score_loss(y_cal, ens_cal_p)), 4)

        # ── Isotonic calibration: fit on calibration fold, apply to live point
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(ens_cal_p, y_cal)
        cal_cal_p = iso.predict(ens_cal_p)
        brier_cal = round(float(brier_score_loss(y_cal, cal_cal_p)), 4)

        # ── KL Divergence between RF and GB distributions on calibration fold
        eps = 1e-9
        rf_p_safe  = np.clip(rf_cal_p,  eps, 1 - eps)
        gb_p_safe  = np.clip(gb_cal_p,  eps, 1 - eps)
        kl_div_val = round(float(np.mean(kl_div(rf_p_safe, gb_p_safe))), 4)

        # ── Calibration curve data (for UI diagnostics, 5 bins)
        try:
            frac_pos, mean_pred = calibration_curve(y_cal, ens_cal_p, n_bins=5, strategy="quantile")
            cal_curve_data = {"predicted": mean_pred.tolist(), "actual": frac_pos.tolist()}
        except Exception:
            cal_curve_data = None

        # ── Live inference: raw and calibrated probabilities
        rfp_live  = float(rf.predict_proba(X_live)[0][1])
        gbp_live  = float(gb.predict_proba(X_live)[0][1])
        ens_live  = 0.5 * rfp_live + 0.5 * gbp_live
        cal_live  = float(np.clip(iso.predict([ens_live])[0], 0.0, 1.0))

        # ── Ensemble disagreement: absolute difference between RF and GB on live bar
        disagreement = round(abs(rfp_live - gbp_live), 4)

        # ── Uncertainty level and position-size penalty
        if disagreement < 0.10:
            uncertainty_level = "LOW"
            uncertainty_penalty = 1.00
        elif disagreement < 0.20:
            uncertainty_level = "MEDIUM"
            uncertainty_penalty = 0.75
        elif disagreement < 0.30:
            uncertainty_level = "HIGH"
            uncertainty_penalty = 0.50
        else:
            uncertainty_level = "VERY HIGH"
            uncertainty_penalty = 0.30

        # ── 80% confidence interval (calibrated ± 1 sigma of ensemble spread on cal fold)
        spread_std = float(np.std(rf_cal_p - gb_cal_p))
        ci_low  = round(max(0.0, cal_live - spread_std), 3)
        ci_high = round(min(1.0, cal_live + spread_std), 3)

        # ── Signal thresholds applied to calibrated probability
        if cal_live >= 0.65:   sig = "STRONG BUY"
        elif cal_live >= 0.55: sig = "BUY"
        elif cal_live <= 0.35: sig = "AVOID"
        elif cal_live <= 0.45: sig = "WEAK"
        else:                  sig = "NEUTRAL"

        # ── Feature importances (RF global)
        imp = pd.Series(rf.feature_importances_, index=avail).sort_values(ascending=False).head(5)

        return {
            "signal":             sig,
            "confidence":         round(cal_live * 100, 1),
            "proba":              cal_live,
            "raw_proba":          round(ens_live * 100, 1),
            "rf_proba":           round(rfp_live * 100, 1),
            "gb_proba":           round(gbp_live * 100, 1),
            "top_features":       imp.to_dict(),
            "calibrated":         True,
            "brier_score":        brier_cal,
            "brier_raw":          brier_raw,
            "disagreement":       round(disagreement * 100, 1),
            "uncertainty_level":  uncertainty_level,
            "uncertainty_penalty": uncertainty_penalty,
            "ci_low":             round(ci_low * 100, 1),
            "ci_high":            round(ci_high * 100, 1),
            "calibration_curve":  cal_curve_data,
            "kl_divergence":      kl_div_val,
        }
    except Exception:
        return empty

def compute_score(df, ml):
    if df.empty or len(df) < 2: return {}
    row = df.iloc[-1]
    def g(k):
        v = row.get(k, np.nan)
        fv = safe_float(v)
        return None if (fv != fv) else fv
    m = 0
    rsi = g("RSI_14")
    if rsi is not None:
        if 30<=rsi<40: m+=35
        elif 40<=rsi<=60: m+=20
        elif rsi<30: m+=25
        elif 60<rsi<=70: m+=15
        else: m+=5
    mh = g("MACD_Hist")
    if mh is not None and mh > 0: m+=20
    sk, sd = g("Stoch_K"), g("Stoch_D")
    if sk is not None and sd is not None and sk>sd and sk<80: m+=20
    mom = g("MOM_10")
    if mom is not None and mom > 0: m+=20
    wr = g("Williams_R")
    if wr is not None and wr > -50: m+=20
    t = 0
    e9,e21,e50 = g("EMA_9"),g("EMA_21"),g("EMA_50")
    if e9 and e21 and e9>e21: t+=25
    if e21 and e50 and e21>e50: t+=25
    a200 = g("Above_200EMA")
    if a200==1: t+=30
    adx = g("ADX")
    if adx and adx>25: t+=20
    r = 0
    z = g("Z_Score")
    if z is not None:
        if z<-1.5: r+=40
        elif z<-1: r+=25
    if g("Near_Support")==1: r+=30
    bbp = g("BB_Pct")
    if bbp is not None and bbp<0.2: r+=30
    comp = min(m,100)*0.38 + min(t,100)*0.38 + min(r,100)*0.24
    ml_score = safe_float(ml.get("proba",0.5)) * 100
    final = min(comp*0.6 + ml_score*0.4, 100)
    if final>=70: overall="STRONG BUY"
    elif final>=58: overall="BUY"
    elif final>=45: overall="HOLD / WATCH"
    elif final>=32: overall="WEAK — WAIT"
    else: overall="AVOID"
    return {"overall":overall,"final_score":round(final,1),"momentum_score":round(min(m,100),1),"trend_score":round(min(t,100),1),"mean_reversion_score":round(min(r,100),1)}

def calc_entry(df, score, ml=None):
    """
    ATR-based trade plan with uncertainty-adjusted position sizing.

    Position size formula:
        base_size = final_score / 10   (max 10% of portfolio)
        adjusted  = base_size × uncertainty_penalty   (shrinks when RF/GB disagree)

    The uncertainty_penalty comes from ensemble disagreement in build_ml_signal().
    High disagreement (>30%) cuts size to 30% of the base — the model is saying
    'I don't know' and we respect that signal.
    """
    if df.empty or not score: return {}
    try:
        row = df.iloc[-1]
        price = safe_float(row["Close"])
        atr = safe_float(row.get("ATR_14", price * 0.02))
        if atr == 0: atr = price * 0.02
        if price == 0: return {}
        sl = round(price - 2 * atr, 2)
        t1 = round(price + 2 * atr, 2)
        t2 = round(price + 3.5 * atr, 2)
        t3 = round(price + 5 * atr, 2)
        rr = round((t2 - price) / (price - sl), 2) if (price - sl) != 0 else 0
        base_size = min(round(score.get("final_score", 50) / 10, 1), 10)
        penalty   = ml.get("uncertainty_penalty", 1.0) if ml else 1.0
        adj_size  = round(base_size * penalty, 1)
        return {
            "price":               round(price, 2),
            "stop_loss":           sl,
            "target_1":            t1,
            "target_2":            t2,
            "target_3":            t3,
            "risk_reward":         rr,
            "position_size_pct":   adj_size,
            "position_size_base":  base_size,
            "uncertainty_penalty": penalty,
            "atr":                 round(atr, 2),
        }
    except: return {}

def compute_vwap_zones(df):
    if df.empty or len(df) < 20: return {}
    try:
        last = df.tail(30).copy()
        c,h,l,v = last["Close"],last["High"],last["Low"],last["Volume"]
        tp = (h+l+c)/3
        cv = v.cumsum().replace(0, np.nan)
        vwap = (tp*v).cumsum() / cv
        dev = np.sqrt(((tp-vwap)**2*v).cumsum() / cv)
        vv = safe_float(vwap.iloc[-1]); dd = safe_float(dev.iloc[-1])
        return {"vwap":round(vv,2),"upper1":round(vv+dd,2),"upper2":round(vv+2*dd,2),"lower1":round(vv-dd,2),"lower2":round(vv-2*dd,2)}
    except: return {}

# ══════════════════════════════════════════════════════════════════════════════
# STOCK SUGGESTIONS ENGINE — Daily/Weekly/Monthly Picks
# ══════════════════════════════════════════════════════════════════════════════
def scan_stock_universe(universe_tickers, max_workers=4):
    """Scan entire stock universe and return scored stocks with metrics."""
    results = []
    for ticker in universe_tickers:
        try:
            df = fetch_data(ticker, period="2y")
            if df.empty or len(df) < 100:
                continue
            df = compute_indicators(df)
            ml = build_ml_signal(df)
            score_data = compute_score(df, ml)
            if not score_data or "final_score" not in score_data:
                continue
            row = df.iloc[-1]
            price = safe_float(row.get("Close", 0))
            if price <= 0 or price > 5000:  # Filter penny stocks and ultra expensive
                continue
            vol_ratio = safe_float(row.get("Vol_Ratio", 1))
            atr_pct = safe_float(row.get("ATR_Pct", 5))
            rsi = safe_float(row.get("RSI_14", 50))
            macd_hist = safe_float(row.get("MACD_Hist", 0))
            above_200 = safe_float(row.get("Above_200EMA", 0))

            # Calculate additional metrics
            df_weekly = fetch_data(ticker, period="2y")
            if len(df_weekly) >= 20:
                try:
                    weekly_ret = (df_weekly["Close"].iloc[-1] / df_weekly["Close"].iloc[-20] - 1) * 100
                except:
                    weekly_ret = 0
            else:
                weekly_ret = 0

            results.append({
                "ticker": ticker,
                "price": round(price, 2),
                "final_score": score_data.get("final_score", 0),
                "momentum_score": score_data.get("momentum_score", 0),
                "trend_score": score_data.get("trend_score", 0),
                "mean_reversion_score": score_data.get("mean_reversion_score", 0),
                "overall_signal": score_data.get("overall", "N/A"),
                "ml_signal": ml.get("signal", "N/A"),
                "ml_confidence": ml.get("confidence", 0),
                "vol_ratio": round(vol_ratio, 2),
                "atr_pct": round(atr_pct, 2),
                "rsi": round(rsi, 1),
                "macd_hist": round(macd_hist, 4),
                "above_200ema": bool(above_200),
                "monthly_return": round(weekly_ret, 2),
                "df": df,
                "ml": ml
            })
        except Exception as e:
            continue

    results.sort(key=lambda x: x["final_score"], reverse=True)
    return results

def get_timeframe_specific_score(df, ticker):
    """Calculate scores specific to daily, weekly, monthly timeframes."""
    if df.empty or len(df) < 50:
        return {"daily": None, "weekly": None, "monthly": None}

    try:
        row = df.iloc[-1]
        price = safe_float(row.get("Close", 0))

        # Daily score (using existing indicators)
        daily_rsi = safe_float(row.get("RSI_14", 50))
        daily_macd = safe_float(row.get("MACD_Hist", 0))
        daily_above_200 = safe_float(row.get("Above_200EMA", 0))
        daily_vol = safe_float(row.get("Vol_Ratio", 1))

        daily_score = 50
        if 35 <= daily_rsi <= 65: daily_score += 15
        elif daily_rsi < 35: daily_score += 25
        elif daily_rsi > 65: daily_score -= 10
        if daily_macd > 0: daily_score += 15
        if daily_above_200: daily_score += 20
        if daily_vol > 1.5: daily_score += 10
        daily_score = min(100, max(0, daily_score))

        # Weekly score (trend following)
        if len(df) >= 35:
            weekly_close = df["Close"].iloc[-5] if len(df) >= 5 else price
            weekly_close_prev = df["Close"].iloc[-40] if len(df) >= 40 else df["Close"].iloc[0]
            weekly_trend = (weekly_close - weekly_close_prev) / weekly_close_prev if weekly_close_prev > 0 else 0

            ema_20 = safe_float(row.get("EMA_20", 0))
            ema_50 = safe_float(row.get("EMA_50", 0))

            weekly_score = 50
            if weekly_trend > 0.05: weekly_score += 20
            elif weekly_trend > 0.02: weekly_score += 10
            if ema_20 > ema_50 and ema_50 > 0: weekly_score += 25
            if daily_above_200: weekly_score += 15
            if safe_float(row.get("ADX", 0)) > 25: weekly_score += 10
            weekly_score = min(100, max(0, weekly_score))
        else:
            weekly_score = 50

        # Monthly score (momentum + mean reversion)
        if len(df) >= 60:
            monthly_close = df["Close"].iloc[-20] if len(df) >= 20 else price
            monthly_close_prev = df["Close"].iloc[-60] if len(df) >= 60 else df["Close"].iloc[0]
            monthly_trend = (monthly_close - monthly_close_prev) / monthly_close_prev if monthly_close_prev > 0 else 0

            bb_pct = safe_float(row.get("BB_Pct", 0.5))
            z_score = safe_float(row.get("Z_Score", 0))

            monthly_score = 50
            if monthly_trend > 0.1: monthly_score += 20
            elif monthly_trend > 0.05: monthly_score += 10
            if bb_pct < 0.3: monthly_score += 20  # Near lower band = potential bounce
            elif bb_pct > 0.7: monthly_score -= 15  # Near upper band = overextended
            if z_score < -1: monthly_score += 15
            elif z_score > 1: monthly_score -= 10
            monthly_score = min(100, max(0, monthly_score))
        else:
            monthly_score = 50

        return {
            "daily": round(daily_score, 1),
            "weekly": round(weekly_score, 1),
            "monthly": round(monthly_score, 1)
        }
    except:
        return {"daily": None, "weekly": None, "monthly": None}

def generate_stock_picks(universe_tickers, timeframe="daily", top_n=10):
    """Generate top stock picks for a specific timeframe."""
    all_results = scan_stock_universe(universe_tickers)

    if not all_results:
        return []

    # Filter and score based on timeframe
    picks = []
    for stock in all_results:
        tf_scores = get_timeframe_specific_score(stock["df"], stock["ticker"])
        tf_score = tf_scores.get(timeframe, stock["final_score"])

        if tf_score is None:
            continue

        # Apply timeframe-specific filters
        if timeframe == "daily":
            # Day trading: high volume, good momentum
            if stock["vol_ratio"] < 1.2 and stock["final_score"] < 60:
                continue
        elif timeframe == "weekly":
            # Swing trading: trend alignment
            if not stock["above_200ema"] and stock["trend_score"] < 50:
                continue
        elif timeframe == "monthly":
            # Position trading: mean reversion + long-term trend
            if stock["monthly_return"] < -20 and stock["mean_reversion_score"] < 40:
                continue

        stock["timeframe_score"] = tf_score
        picks.append(stock)

    # Sort by timeframe-specific score
    picks.sort(key=lambda x: x["timeframe_score"], reverse=True)

    return picks[:top_n]

def generate_pick_reasoning(stock, timeframe):
    """Generate human-readable reasoning for a stock pick."""
    ticker = stock["ticker"]
    price = stock["price"]
    score = stock.get("timeframe_score", stock["final_score"])
    rsi = stock["rsi"]
    macd = stock["macd_hist"]
    above_200 = stock["above_200ema"]
    vol_ratio = stock["vol_ratio"]
    ml_signal = stock.get("ml_signal", "N/A")

    reasons = []

    if timeframe == "daily":
        if rsi < 35:
            reasons.append(f"RSI at {rsi:.1f} indicates oversold conditions — potential bounce candidate")
        elif 40 <= rsi <= 60:
            reasons.append(f"RSI at {rsi:.1f} shows healthy neutral momentum")
        if macd > 0:
            reasons.append("MACD histogram positive — bullish momentum building")
        if vol_ratio > 2:
            reasons.append(f"Volume {vol_ratio:.1f}x average — strong institutional interest")
        if above_200:
            reasons.append("Price above 200 EMA — long-term trend supportive")
        reasons.append(f"ML Model signal: {ml_signal} ({stock.get('ml_confidence', 0)}% confidence)")

    elif timeframe == "weekly":
        if above_200:
            reasons.append("Trading above 200-day EMA — strong weekly trend")
        if stock["trend_score"] > 70:
            reasons.append(f"Trend score of {stock['trend_score']:.0f}/100 indicates strong directional bias")
        if stock["monthly_return"] > 5:
            reasons.append(f"Up {stock['monthly_return']:.1f}% over 4 weeks — momentum building")
        reasons.append(f"Overall signal: {stock['overall_signal']}")

    elif timeframe == "monthly":
        if stock["mean_reversion_score"] > 60:
            reasons.append(f"Mean reversion score of {stock['mean_reversion_score']:.0f}/100 — attractive entry after pullback")
        if rsi < 40:
            reasons.append("Monthly RSI showing oversold conditions — accumulation zone")
        if stock["monthly_return"] < -10:
            reasons.append(f"Down {stock['monthly_return']:.1f}% this month — potential reversal candidate")
        reasons.append(f"Final composite score: {score:.0f}/100")

    return reasons

def render_stock_pick_card(pick, idx, timeframe):
    """Render a single stock pick card with HTML."""
    import streamlit as st
    tf_score = pick.get("timeframe_score", pick["final_score"])
    score_color = "#00e676" if tf_score >= 70 else ("#69f0ae" if tf_score >= 55 else ("#ffd740" if tf_score >= 40 else "#ff5252"))
    vol_color = "#00e676" if pick.get("vol_ratio", 1) > 1.5 else "#5050a0"
    reasons = generate_pick_reasoning(pick, timeframe)
    reasons_html = "".join("<li>"+r+"</li>" for r in reasons)
    momentum_val = pick.get("momentum_score", 0)
    trend_val = pick.get("trend_score", 0)
    mean_rev_val = pick.get("mean_reversion_score", 0)
    vol_ratio_val = pick.get("vol_ratio", 1)

    html = "<div class='obs-card' style='display:flex;gap:16px;align-items:flex-start;padding:16px 18px'>"
    html += "<div style='min-width:60px;text-align:center'>"
    html += "<div style='font-size:0.68em;color:#4040a0;text-transform:uppercase;letter-spacing:0.05em'>Rank</div>"
    html += "<div style='font-size:1.8em;font-weight:800;color:#a78bfa'>#"+str(idx+1)+"</div>"
    html += "</div>"
    html += "<div style='flex:1'>"
    html += "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:8px'>"
    html += "<div>"
    html += "<div style='font-size:1.2em;font-weight:700;color:#e2e2f0'>"+pick["ticker"]+" <span style='font-size:0.85em;color:#5050a0'>@ $"+str(pick["price"])+"</span></div>"
    html += "<div style='font-size:0.75em;color:#4040a0;margin-top:2px'>"+str(pick.get("overall_signal", "N/A"))+" · ML: "+str(pick.get("ml_signal", "N/A"))+" ("+str(pick.get("ml_confidence", 0))+"%)</div>"
    html += "</div>"
    html += "<div style='text-align:right'>"
    html += "<div style='font-size:1.4em;font-weight:800;color:"+score_color+"'>"+str(round(tf_score))+"<span style='font-size:0.5em;color:#5050a0'>/100</span></div>"
    html += "<div style='font-size:0.72em;color:#4040a0'>"+timeframe.title()+" Score</div>"
    html += "</div>"
    html += "</div>"
    html += "<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:10px;font-size:0.82em'>"
    html += "<div style='background:#0c0c1c;padding:8px;border-radius:8px'><div style='color:#4040a0;font-size:0.85em'>Momentum</div><div style='color:#e2e2f0;font-weight:600'>"+str(round(momentum_val))+"</div></div>"
    html += "<div style='background:#0c0c1c;padding:8px;border-radius:8px'><div style='color:#4040a0;font-size:0.85em'>Trend</div><div style='color:#e2e2f0;font-weight:600'>"+str(round(trend_val))+"</div></div>"
    html += "<div style='background:#0c0c1c;padding:8px;border-radius:8px'><div style='color:#4040a0;font-size:0.85em'>M.Reversion</div><div style='color:#e2e2f0;font-weight:600'>"+str(round(mean_rev_val))+"</div></div>"
    html += "<div style='background:#0c0c1c;padding:8px;border-radius:8px'><div style='color:#4040a0;font-size:0.85em'>Vol Ratio</div><div style='color:"+vol_color+";font-weight:600'>"+str(round(vol_ratio_val,1))+"x</div></div>"
    html += "</div>"
    html += "<div style='background:#0a1018;border:1px solid #1a2030;border-radius:8px;padding:10px 12px;margin-top:8px'>"
    html += "<div style='font-size:0.75em;color:#5050a0;text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px'>Why This Pick</div>"
    html += "<ul style='margin:0;padding-left:18px;font-size:0.85em;color:#c8c8f0;line-height:1.8'>"+reasons_html+"</ul>"
    html += "</div>"
    html += "</div>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

def backtest_suggestion_strategy(universe_tickers, timeframe="daily", lookback_days=30):
    """Simple backtest of the suggestion strategy."""
    results = {"wins": 0, "losses": 0, "total_return": 0, "trades": []}

    # Get top picks
    picks = generate_stock_picks(universe_tickers, timeframe, top_n=10)

    for pick in picks:
        ticker = pick["ticker"]
        try:
            df = pick["df"]
            if len(df) < lookback_days + 5:
                continue

            # Simulate entry at close of signal day
            entry_price = df["Close"].iloc[-1]

            # Check forward return (next 5 days)
            if len(df) >= lookback_days + 5:
                future_price = df["Close"].iloc[-lookback_days] if lookback_days > 0 else entry_price
                forward_return = (future_price - entry_price) / entry_price * 100

                if forward_return > 0:
                    results["wins"] += 1
                else:
                    results["losses"] += 1

                results["total_return"] += forward_return
                results["trades"].append({
                    "ticker": ticker,
                    "entry": entry_price,
                    "exit": future_price,
                    "return": forward_return
                })
        except:
            continue

    results["win_rate"] = results["wins"] / (results["wins"] + results["losses"]) * 100 if (results["wins"] + results["losses"]) > 0 else 0
    results["avg_return"] = results["total_return"] / len(results["trades"]) if results["trades"] else 0

    return results

# ══════════════════════════════════════════════════════════════════════════════
# OPTIONS DECISION ENGINE
# ══════════════════════════════════════════════════════════════════════════════
def score_option_deep(row, otype, current_price, df_daily, ml_signal, tech_score):
    """Comprehensive option scoring 0-100 combining greeks, liquidity, and directional bias."""
    score = 0
    try:
        strike = safe_float(row.get("strike", 0))
        bid = safe_float(row.get("bid", 0))
        ask = safe_float(row.get("ask", 0))
        volume = safe_float(row.get("volume", 0))
        oi = safe_float(row.get("openInterest", 0))
        iv = safe_float(row.get("impliedVolatility", 0))
        delta = safe_float(row.get("delta", 0))
        gamma = safe_float(row.get("gamma", 0))
        theta = safe_float(row.get("theta", 0))
        vega = safe_float(row.get("vega", 0))
        mid = (bid+ask)/2 if (bid+ask)>0 else 0
        if bid <= 0 or ask <= 0 or mid <= 0: return 0, {}

        details = {}

        # 1. Liquidity score (25 pts)
        spread_pct = (ask-bid)/mid if mid > 0 else 1
        if spread_pct < 0.05: liq = 25
        elif spread_pct < 0.10: liq = 18
        elif spread_pct < 0.15: liq = 12
        elif spread_pct < 0.25: liq = 6
        else: liq = 0
        score += liq; details["liquidity"] = liq

        # 2. Volume/OI (20 pts)
        vol_score = min(int(volume/50), 10) + min(int(oi/500), 10)
        score += vol_score; details["volume_oi"] = vol_score

        # 3. Delta sweet spot (20 pts)
        if otype == "call":
            if 0.35 <= delta <= 0.55: ds = 20
            elif 0.25 <= delta < 0.35 or 0.55 < delta <= 0.65: ds = 14
            elif 0.15 <= delta < 0.25: ds = 7
            else: ds = 2
        else:
            adelta = abs(delta)
            if 0.35 <= adelta <= 0.55: ds = 20
            elif 0.25 <= adelta < 0.35 or 0.55 < adelta <= 0.65: ds = 14
            elif 0.15 <= adelta < 0.25: ds = 7
            else: ds = 2
        score += ds; details["delta_quality"] = ds

        # 4. Theta decay risk (15 pts — penalise high theta)
        theta_ratio = abs(theta)/mid if mid > 0 else 0
        if theta_ratio < 0.01: ts = 15
        elif theta_ratio < 0.02: ts = 10
        elif theta_ratio < 0.04: ts = 5
        else: ts = 0
        score += ts; details["theta_ok"] = ts

        # 5. Directional alignment (20 pts)
        tech_aligned = tech_score.get("final_score", 50)
        if otype == "call" and tech_aligned >= 60: dir_score = 20
        elif otype == "call" and tech_aligned >= 50: dir_score = 12
        elif otype == "call" and tech_aligned >= 40: dir_score = 5
        elif otype == "put" and tech_aligned <= 40: dir_score = 20
        elif otype == "put" and tech_aligned <= 50: dir_score = 12
        elif otype == "put" and tech_aligned <= 60: dir_score = 5
        else: dir_score = 2
        score += dir_score; details["directional"] = dir_score

        details["total"] = min(int(score), 100)
        details["mid"] = round(mid, 2)
        details["spread_pct"] = round(spread_pct*100, 1)
        details["iv_pct"] = round(iv*100, 1)
        return min(int(score), 100), details
    except: return 0, {}

def find_best_options(calls_df, puts_df, current_price, df_daily, ml_signal, tech_score, expiry, portfolio_size, max_risk_pct=5):
    """Find the single best call and put recommendation."""
    max_contract_cost = portfolio_size * (max_risk_pct / 100) * 100  # in dollars (1 contract = 100 shares)
    results = {"best_call": None, "best_put": None, "all_calls": [], "all_puts": []}

    for df_opt, otype, key in [(calls_df, "call", "all_calls"), (puts_df, "put", "all_puts")]:
        if df_opt is None or df_opt.empty: continue
        df2 = df_opt.copy()
        df2.columns = [c.lower().replace(" ","_") for c in df2.columns]
        df2["strike"] = df2["strike"].apply(lambda x: safe_float(x))

        # Filter to affordable + near the money
        nearby = df2[(df2["strike"] >= current_price*0.88) & (df2["strike"] <= current_price*1.12)].copy()

        scored = []
        for _, row in nearby.iterrows():
            mid = (safe_float(row.get("bid",0)) + safe_float(row.get("ask",0)))/2
            contract_cost = mid * 100
            if contract_cost <= 0 or contract_cost > max_contract_cost: continue
            s, det = score_option_deep(row, otype, current_price, df_daily, ml_signal, tech_score)
            if s > 0:
                scored.append({
                    "strike": row["strike"],
                    "bid": safe_float(row.get("bid",0)),
                    "ask": safe_float(row.get("ask",0)),
                    "mid": mid,
                    "volume": safe_float(row.get("volume",0)),
                    "openInterest": safe_float(row.get("openinterest",row.get("openInterest",0))),
                    "iv": safe_float(row.get("impliedvolatility",row.get("impliedVolatility",0)))*100,
                    "delta": safe_float(row.get("delta",0)),
                    "gamma": safe_float(row.get("gamma",0)),
                    "theta": safe_float(row.get("theta",0)),
                    "vega": safe_float(row.get("vega",0)),
                    "score": s,
                    "details": det,
                    "contract_cost": round(contract_cost, 2),
                    "expiry": expiry,
                    "type": otype,
                })

        scored.sort(key=lambda x: x["score"], reverse=True)
        results[key] = scored[:8]
        if scored: results[f"best_{otype}"] = scored[0]

    return results

def build_options_decision_prompt(ticker, current_price, best_call, best_put, tech_score, ml_signal, expiry, portfolio_size, news_ctx, df_daily):
    row = df_daily.iloc[-1] if not df_daily.empty else {}
    def g(k): return round(safe_float(row.get(k, np.nan)), 2) if pd.notna(row.get(k, np.nan)) else "N/A"

    call_str = "None found in budget" if not best_call else f"Strike ${best_call['strike']:.0f} | Mid ${best_call['mid']:.2f} | Cost/contract ${best_call['contract_cost']:.0f} | Delta {best_call['delta']:.2f} | Gamma {best_call['gamma']:.3f} | Theta {best_call['theta']:.3f} | IV {best_call['iv']:.0f}% | Score {best_call['score']}/100"
    put_str = "None found in budget" if not best_put else f"Strike ${best_put['strike']:.0f} | Mid ${best_put['mid']:.2f} | Cost/contract ${best_put['contract_cost']:.0f} | Delta {best_put['delta']:.2f} | Gamma {best_put['gamma']:.3f} | Theta {best_put['theta']:.3f} | IV {best_put['iv']:.0f}% | Score {best_put['score']}/100"

    return f"""OPTIONS DECISION — {ticker} | {datetime.now().strftime('%Y-%m-%d %H:%M')}
UNDERLYING: ${current_price} | EXPIRY: {expiry}
PORTFOLIO SIZE: ${portfolio_size:,.0f} | MAX RISK PER TRADE: ${portfolio_size*0.05:,.0f}

TECHNICAL SIGNAL: {tech_score.get('overall','N/A')} | Score: {tech_score.get('final_score',0)}/100
ML Probability: {ml_signal.get('confidence',0)}% bullish (RF:{ml_signal.get('rf_proba',0)}% | GB:{ml_signal.get('gb_proba',0)}%)
RSI(14): {g('RSI_14')} | MACD_Hist: {g('MACD_Hist')} | ADX: {g('ADX')} | BB%: {g('BB_Pct')}
Stoch K/D: {g('Stoch_K')}/{g('Stoch_D')} | Williams%R: {g('Williams_R')} | Z-Score: {g('Z_Score')}
EMA9: {g('EMA_9')} | EMA21: {g('EMA_21')} | EMA50: {g('EMA_50')} | EMA200: {g('EMA_200')}
Above 200EMA: {'YES' if g('Above_200EMA')==1 else 'NO'} | Vol Ratio: {g('Vol_Ratio')} | ATR%: {g('ATR_Pct')}
20-day Volatility: {g('Volatility_20')} | Near Support: {'YES' if g('Near_Support')==1 else 'NO'}

BEST CALL CANDIDATE: {call_str}
BEST PUT CANDIDATE: {put_str}

LIVE MARKET NEWS:
{news_ctx}

You are an expert options trader. Make a DEFINITIVE decision:

**DECISION: CALL / PUT / WAIT** — State this clearly in the first line with HIGH/MEDIUM/LOW confidence.

**WHY** — 2-3 sentences on the exact technical reason for your directional bias right now.

**EXACT TRADE** — If CALL or PUT:
- Exact strike and expiry
- Enter at: $X (limit order at mid or better)
- Max risk: $X per contract (1 contract = 100 shares)
- Contracts to buy given ${portfolio_size:,.0f} portfolio: X contracts
- Break-even price at expiry: $X

**GREEKS ANALYSIS**
- Delta: what it means for this trade
- Theta: how much you lose per day — is the timing right?
- IV: is it high/low relative to recent history — risk of IV crush?
- Gamma: acceleration risk near expiry

**EXIT PLAN**
- Profit target: Exit at $X (option price doubles at stock price $X)
- Stop loss: Exit if option loses 40-50% ($X per contract)
- Time stop: Exit X days before expiry regardless

**ROBINHOOD STEPS** — Exact steps to place this order

**RISK WARNING** — One sentence on the main risk to this trade"""

# ══════════════════════════════════════════════════════════════════════════════
# PORTFOLIO ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
def compute_portfolio_analytics(portfolio):
    if not portfolio: return {}
    tickers = [p["ticker"] for p in portfolio]
    vals = [safe_float(p.get("value",0)) for p in portfolio]
    total_val = sum(vals)
    if total_val == 0: return {}
    weights = [v/total_val for v in vals]
    returns_dict = {}; betas = {}
    try:
        spy_df = fetch_data("SPY")
        spy_ret = spy_df["Close"].pct_change().dropna() if not spy_df.empty else pd.Series(dtype=float)
    except: spy_ret = pd.Series(dtype=float)
    for ticker in tickers:
        try:
            df = fetch_data(ticker)
            if not df.empty:
                ret = df["Close"].pct_change().dropna()
                returns_dict[ticker] = ret
                if len(spy_ret)>60 and len(ret)>60:
                    aligned = pd.concat([ret,spy_ret],axis=1).dropna()
                    if len(aligned)>30:
                        cov = safe_float(aligned.cov().iloc[0,1])
                        var_spy = safe_float(aligned.iloc[:,1].var())
                        betas[ticker] = round(cov/var_spy,2) if var_spy!=0 else 1.0
        except: pass
    if not returns_dict: return {}
    try:
        ret_df = pd.DataFrame(returns_dict).dropna()
        wts = weights[:len(ret_df.columns)]
        if sum(wts)>0: wts=[w/sum(wts) for w in wts]
        portfolio_returns = ret_df.dot(wts) if len(wts)==len(ret_df.columns) else ret_df.iloc[:,0]
    except: return {}
    corr_matrix = pd.DataFrame()
    if len(returns_dict)>1:
        try: corr_matrix = pd.DataFrame(returns_dict).dropna().corr()
        except: pass
    portfolio_beta = sum(betas.get(t,1.0)*w for t,w in zip(tickers,weights))
    try:
        mu = safe_float(portfolio_returns.mean()); sigma = safe_float(portfolio_returns.std())
        z = stats.norm.ppf(0.05)
        var_1d = -(mu+z*sigma)*total_val if sigma>0 else 0
        var_10d = var_1d*np.sqrt(10)
    except: var_1d = var_10d = 0
    sector_exp = {}
    for ticker,w in zip(tickers,weights):
        sec = SECTOR_MAP.get(ticker,"Other")
        sector_exp[sec] = sector_exp.get(sec,0)+w*100
    try:
        ann_ret = safe_float(portfolio_returns.mean())*252
        ann_vol = safe_float(portfolio_returns.std())*np.sqrt(252)
        sharpe = round(ann_ret/ann_vol,2) if ann_vol!=0 else 0
        cum = (1+portfolio_returns).cumprod()
        dd = (cum-cum.cummax())/cum.cummax().replace(0,np.nan)
        max_dd = round(safe_float(dd.min())*100,1)
    except: ann_ret=ann_vol=sharpe=max_dd=0
    return {"portfolio_beta":round(portfolio_beta,2),"individual_betas":betas,"corr_matrix":corr_matrix,
            "var_1d":round(var_1d,2),"var_10d":round(var_10d,2),"sector_exposure":sector_exp,
            "annual_return":round(ann_ret*100,2),"annual_vol":round(ann_vol*100,2),
            "sharpe":sharpe,"max_drawdown":max_dd,"total_value":round(total_val,2)}

# ══════════════════════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════════════════════
CT = {"bg":"#06060e","paper":"#0c0c1c","grid":"#141430","text":"#5050a0","up":"#00e676","down":"#ff5252","ma1":"#7c6fff","ma2":"#a78bfa","vwap":"#ffd740"}

def build_chart(df, ticker, interval_label="Daily", show_emas=True, show_bb=True, show_vwap=True, show_ichi=False):
    if df.empty or len(df)<20: return go.Figure()
    df2 = df.tail(200).copy() if len(df)>200 else df.copy()
    fig = make_subplots(rows=3,cols=1,shared_xaxes=True,row_heights=[0.58,0.22,0.20],vertical_spacing=0.02)
    fig.add_trace(go.Candlestick(x=df2.index,open=df2["Open"],high=df2["High"],low=df2["Low"],close=df2["Close"],
        increasing_line_color=CT["up"],decreasing_line_color=CT["down"],increasing_fillcolor=CT["up"],
        decreasing_fillcolor=CT["down"],name="Price",line_width=1),row=1,col=1)
    if show_emas:
        for ema,col,w in [("EMA_9","#ff9800",1),("EMA_21",CT["ma1"],1.5),("EMA_50",CT["ma2"],1.8),("EMA_200","#ff5252",2)]:
            if ema in df2.columns:
                fig.add_trace(go.Scatter(x=df2.index,y=df2[ema],name=ema.replace("_"," "),line=dict(color=col,width=w),opacity=0.9),row=1,col=1)
    if show_bb and "BB_Upper" in df2.columns:
        fig.add_trace(go.Scatter(x=df2.index,y=df2["BB_Upper"],line=dict(color="#202050",width=1),showlegend=False),row=1,col=1)
        fig.add_trace(go.Scatter(x=df2.index,y=df2["BB_Lower"],line=dict(color="#202050",width=1),fill="tonexty",fillcolor="rgba(32,32,80,0.06)",showlegend=False),row=1,col=1)
    if show_vwap and "VWAP" in df2.columns:
        fig.add_trace(go.Scatter(x=df2.index,y=df2["VWAP"],name="VWAP",line=dict(color=CT["vwap"],width=1.5,dash="dot")),row=1,col=1)
    vc = [CT["up"] if safe_float(df2["Close"].iloc[i])>=safe_float(df2["Open"].iloc[i]) else CT["down"] for i in range(len(df2))]
    fig.add_trace(go.Bar(x=df2.index,y=df2["Volume"],marker_color=vc,opacity=0.6,showlegend=False),row=2,col=1)
    if "Vol_SMA" in df2.columns:
        fig.add_trace(go.Scatter(x=df2.index,y=df2["Vol_SMA"],line=dict(color=CT["ma1"],width=1.2),showlegend=False),row=2,col=1)
    if "RSI_14" in df2.columns:
        fig.add_trace(go.Scatter(x=df2.index,y=df2["RSI_14"],line=dict(color=CT["ma2"],width=1.5),showlegend=False),row=3,col=1)
        fig.add_hline(y=70,line_dash="dash",line_color=CT["down"],line_width=1,opacity=0.5,row=3,col=1)
        fig.add_hline(y=30,line_dash="dash",line_color=CT["up"],line_width=1,opacity=0.5,row=3,col=1)
        fig.add_hrect(y0=30,y1=70,fillcolor="rgba(124,111,255,0.03)",layer="below",line_width=0,row=3,col=1)
    fig.update_layout(title=dict(text=f"<b>{ticker}</b> — {interval_label}",font=dict(color=CT["ma2"],size=14),x=0.01),
        plot_bgcolor=CT["bg"],paper_bgcolor=CT["paper"],font=dict(color=CT["text"],size=10),
        xaxis_rangeslider_visible=False,height=560,
        legend=dict(orientation="h",y=1.02,x=1,xanchor="right",font=dict(size=9),bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=0,r=0,t=38,b=0))
    for i in range(1,4):
        fig.update_xaxes(showgrid=True,gridcolor=CT["grid"],gridwidth=0.5,zeroline=False,row=i,col=1)
        fig.update_yaxes(showgrid=True,gridcolor=CT["grid"],gridwidth=0.5,zeroline=False,row=i,col=1)
    return fig

def build_sector_pie(sector_exp):
    if not sector_exp: return go.Figure()
    colors = ["#7c6fff","#a78bfa","#00e676","#69f0ae","#ffd740","#ffab40","#ff5252","#ff8a80","#40c4ff","#80d8ff","#ce93d8","#f48fb1"]
    fig = go.Figure(go.Pie(labels=list(sector_exp.keys()),values=[round(v,1) for v in sector_exp.values()],
        marker=dict(colors=colors[:len(sector_exp)],line=dict(color="#06060e",width=2)),
        textinfo="label+percent",textfont=dict(size=10,color="#e2e2f0"),hole=0.42))
    fig.update_layout(plot_bgcolor=CT["paper"],paper_bgcolor=CT["paper"],showlegend=False,margin=dict(l=0,r=0,t=0,b=0),height=260)
    return fig

def build_corr_heatmap(corr):
    if corr.empty: return go.Figure()
    fig = go.Figure(go.Heatmap(z=corr.values,x=corr.columns,y=corr.index,
        colorscale=[[0,"#ff5252"],[0.5,"#141430"],[1,"#00e676"]],zmid=0,zmin=-1,zmax=1,
        text=corr.round(2).values,texttemplate="%{text}",textfont=dict(size=10),showscale=True))
    fig.update_layout(plot_bgcolor=CT["paper"],paper_bgcolor=CT["paper"],font=dict(color=CT["text"],size=10),margin=dict(l=0,r=0,t=0,b=0),height=280)
    return fig

def compute_rebalance_plan(pa_results, total_val, rc):
    """
    Turns each position's Conviction Score + verdict into a concrete target
    portfolio weight, then derives the $ and share delta needed to get there.
    Verdict sets the shape of the target (exit/trim/hold/build), Conviction
    Score sets how far within that shape, capped by the account's risk config.
    """
    max_pos_pct = rc["max_single_pos"] * 100
    plan = []
    for r in pa_results:
        conv = safe_float(r.get("conviction", {}).get("conviction", 50))
        verdict = r.get("conviction", {}).get("verdict", "HOLD")
        cur_pct = safe_float(r.get("pct_port", 0))
        cur_val = safe_float(r.get("cur_val", 0))
        price = safe_float(r.get("lp", {}).get("price", 0)) or safe_float(r.get("cur_val", 0)) / max(safe_float(r.get("shares", 0)), 1e-9)

        conv_target_pct = (conv / 100) * max_pos_pct
        if verdict == "STRONG SELL":
            target_pct = 0.0
        elif verdict == "SELL":
            target_pct = min(cur_pct, max_pos_pct * 0.25)
        elif verdict == "HOLD":
            target_pct = min(cur_pct, max_pos_pct)
        elif verdict == "BUY":
            target_pct = max(cur_pct, min(conv_target_pct, max_pos_pct))
        else:  # STRONG BUY
            target_pct = max(cur_pct, max_pos_pct)

        target_val = target_pct / 100 * total_val
        delta_val = target_val - cur_val
        delta_shares = delta_val / price if price > 0 else 0
        dead_zone = max(total_val * 0.0025, 25)
        if abs(delta_val) < dead_zone:
            action = "HOLD"
        elif delta_val > 0:
            action = "INCREASE"
        elif target_pct <= 0:
            action = "EXIT"
        else:
            action = "DECREASE"

        plan.append({
            "ticker": r["ticker"], "conviction": conv, "verdict": verdict,
            "cur_pct": round(cur_pct, 1), "target_pct": round(target_pct, 1),
            "cur_val": cur_val, "target_val": target_val,
            "delta_val": delta_val, "delta_shares": delta_shares,
            "action": action, "price": price,
        })
    return plan


def score_new_candidate_conviction(tkr):
    """Runs a ticker not currently held through the same Conviction Score
    pipeline used for existing positions, so new-holding suggestions are
    graded on the same scale as the portfolio being analyzed."""
    df_c = fetch_data(tkr, period="6mo")
    if df_c is None or df_c.empty: raise ValueError("no data")
    df_c = compute_indicators(df_c)
    tech_sc = 50
    try:
        row_c = df_c.iloc[-1]; ec, tc = 0, 0
        for cond, pts in [(row_c.get("Close",0)>row_c.get("EMA_20",0),10),(row_c.get("EMA_20",0)>row_c.get("EMA_50",0),8),(50<row_c.get("RSI_14",50)<75,8),(row_c.get("MACD_Hist",0)>0,8),(row_c.get("ADX",0)>25,7),(row_c.get("Close",0)>row_c.get("BB_Middle",0),6),(row_c.get("Vol_Ratio",1)>1.2,5),(row_c.get("Stoch_K",50)>40,5)]:
            if cond: ec += pts
            tc += pts
        tech_sc = int((ec/tc)*100) if tc>0 else 50
    except: pass
    ml_c = {}
    try: ml_c = build_ml_signal(df_c)
    except: ml_c = {"confidence":50,"proba":0.5,"disagreement":20,"uncertainty_level":"Medium"}
    t_obj_c = yf.Ticker(tkr); info_c = t_obj_c.info or {}
    fs_c = 50
    for cond, pts in [(0<safe_float(info_c.get("forwardPE",0))<25,8),(safe_float(info_c.get("forwardPE",0))>50,-8),(safe_float(info_c.get("grossMargins",0))>0.40,8),(safe_float(info_c.get("grossMargins",0))<0.15,-6),(safe_float(info_c.get("profitMargins",0))>0.10,6),(safe_float(info_c.get("profitMargins",0))<0,-8),(safe_float(info_c.get("debtToEquity",0))<50,5),(safe_float(info_c.get("debtToEquity",0))>200,-8),(safe_float(info_c.get("returnOnEquity",0))>0.15,7),(safe_float(info_c.get("returnOnEquity",0))<0,-6),(safe_float(info_c.get("revenueGrowth",0))>0.15,8),(safe_float(info_c.get("revenueGrowth",0))<0,-5)]:
        if cond: fs_c += pts
    fund_sc = int(np.clip(fs_c, 0, 100))
    fwd_c = compute_forward_indicators({"info":info_c,"income_stmt":getattr(t_obj_c,'financials',pd.DataFrame()),"cash_flow":getattr(t_obj_c,'cashflow',pd.DataFrame()),"eps_trend":getattr(t_obj_c,'eps_trend',None),"calendar":getattr(t_obj_c,'calendar',None)})
    news_c_r = []
    try:
        for n in (t_obj_c.news or [])[:12]:
            news_c_r.append({"title":n.get("content",{}).get("title","") if isinstance(n.get("content"),dict) else n.get("title",""),"summary":""})
    except: pass
    news_c = compute_news_conviction_score(news_c_r)
    cv_c = compute_conviction(tech_sc, ml_c, fund_sc, fwd_c, news_c)
    lp_c = fetch_live_price(tkr) or {"price": 0, "change_pct": 0}
    return {"ticker":tkr, "conviction":cv_c, "tech_score":tech_sc, "fund_score":fund_sc, "forward":fwd_c, "news":news_c,
            "ml":ml_c, "lp":lp_c, "name":info_c.get("longName",tkr), "sector":info_c.get("sector","N/A")}


def run_scan(tickers, min_score=0):
    results = []; prog = st.progress(0); stat = st.empty(); total = len(tickers)
    for i, ticker in enumerate(tickers):
        try:
            stat.markdown(f"<small style='color:#5050a0'>Scanning {ticker}… {i+1}/{total}</small>",unsafe_allow_html=True)
            df_t = fetch_data(ticker)
            if df_t.empty: prog.progress((i+1)/total); continue
            df_t = compute_indicators(df_t)
            ml_t = build_ml_signal(df_t); sc_t = compute_score(df_t,ml_t); en_t = calc_entry(df_t,sc_t)
            if sc_t and en_t and sc_t.get("final_score",0) >= min_score:
                results.append({"Ticker":ticker,"Signal":sc_t["overall"],"Score":sc_t["final_score"],"ML %":ml_t["confidence"],"Price":en_t["price"],"Stop":en_t["stop_loss"],"Target 2":en_t["target_2"],"R/R":en_t["risk_reward"]})
        except: pass
        prog.progress((i+1)/total)
    stat.empty(); prog.empty()
    if not results: return pd.DataFrame()
    return pd.DataFrame(results).sort_values("Score",ascending=False).reset_index(drop=True)

# ══════════════════════════════════════════════════════════════════════════════
# FUNDAMENTALS ENGINE
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=3600)
def fetch_financials_deep(ticker):
    try:
        t = yf.Ticker(ticker)
        result = {"info": {}, "income_stmt": None, "balance_sheet": None,
                  "cash_flow": None, "quarterly_income": None,
                  "earnings_dates": None, "recommendations": None,
                  "analyst_price_targets": None, "calendar": None, "eps_trend": None}
        try: result["info"] = t.info or {}
        except: pass
        try: result["income_stmt"] = t.income_stmt
        except: pass
        try: result["balance_sheet"] = t.balance_sheet
        except: pass
        try: result["cash_flow"] = t.cash_flow
        except: pass
        try: result["quarterly_income"] = t.quarterly_income_stmt
        except: pass
        try: result["earnings_dates"] = t.earnings_dates
        except: pass
        try: result["recommendations"] = t.recommendations
        except: pass
        try: result["analyst_price_targets"] = t.analyst_price_targets
        except: pass
        try: result["calendar"] = t.calendar
        except: pass
        try: result["eps_trend"] = t.eps_trend
        except: pass
        return result
    except:
        return {}

@st.cache_data(ttl=7200)
def fetch_sec_filings(ticker):
    hdrs = {"User-Agent": "ObsidianSecurities research@obsidian.com", "Accept-Encoding": "gzip, deflate"}
    out = {"company_name": ticker, "cik": "", "10k_text": "", "10k_date": "", "8k_text": "", "8k_date": "", "error": ""}
    try:
        r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=hdrs, timeout=12)
        cik_str = None
        for item in r.json().values():
            if item["ticker"].upper() == ticker.upper():
                cik_str = str(item["cik_str"]).zfill(10)
                out["company_name"] = item["title"]
                out["cik"] = cik_str
                break
        if not cik_str:
            out["error"] = "Ticker not found in SEC EDGAR"
            return out

        r2 = requests.get(f"https://data.sec.gov/submissions/CIK{cik_str}.json", headers=hdrs, timeout=12)
        data = r2.json()
        filings = data.get("filings", {}).get("recent", {})
        forms = filings.get("form", [])
        accessions = filings.get("accessionNumber", [])
        dates = filings.get("filingDate", [])
        primary_docs = filings.get("primaryDocument", [])
        cik_int = str(int(cik_str))

        for i, form in enumerate(forms):
            if form in ("10-K", "10-K/A") and not out["10k_text"]:
                acc = accessions[i].replace("-", "")
                url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc}/{primary_docs[i]}"
                try:
                    r3 = requests.get(url, headers=hdrs, timeout=20)
                    if r3.status_code == 200:
                        text = re.sub(r'<[^>]+>', ' ', r3.text)
                        text = re.sub(r'\s+', ' ', text).strip()
                        mda = text.lower().find("management")
                        text = text[mda:mda+12000] if mda > 0 else text[:12000]
                        out["10k_text"] = text
                        out["10k_date"] = dates[i]
                except: pass

            if form == "8-K" and not out["8k_text"]:
                acc = accessions[i].replace("-", "")
                url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc}/{primary_docs[i]}"
                try:
                    r4 = requests.get(url, headers=hdrs, timeout=15)
                    if r4.status_code == 200:
                        text = re.sub(r'<[^>]+>', ' ', r4.text)
                        text = re.sub(r'\s+', ' ', text).strip()
                        out["8k_text"] = text[:6000]
                        out["8k_date"] = dates[i]
                except: pass

            if out["10k_text"] and out["8k_text"]:
                break
    except Exception as e:
        out["error"] = str(e)
    return out

def compute_fundamental_score(fin_data):
    score = 50
    info = fin_data.get("info", {})
    try:
        inc = fin_data.get("income_stmt")
        if inc is not None and not inc.empty and inc.shape[1] >= 2:
            rev_rows = [r for r in inc.index if "revenue" in str(r).lower()]
            if rev_rows:
                r1 = safe_float(inc.loc[rev_rows[0]].iloc[0])
                r2 = safe_float(inc.loc[rev_rows[0]].iloc[1])
                if r2 > 0:
                    g = (r1 - r2) / r2
                    if g > 0.20: score += 15
                    elif g > 0.10: score += 10
                    elif g > 0.03: score += 5
                    elif g < -0.05: score -= 10

        margin = safe_float(info.get("profitMargins", 0))
        if margin > 0.25: score += 15
        elif margin > 0.15: score += 10
        elif margin > 0.05: score += 5
        elif margin < 0: score -= 15

        fwd_pe = safe_float(info.get("forwardPE", 0))
        if 0 < fwd_pe < 18: score += 10
        elif 0 < fwd_pe < 30: score += 5
        elif fwd_pe > 70: score -= 5

        de = safe_float(info.get("debtToEquity", 0))
        if de < 30: score += 10
        elif de < 80: score += 5
        elif de > 200: score -= 10

        roe = safe_float(info.get("returnOnEquity", 0))
        if roe > 0.25: score += 10
        elif roe > 0.12: score += 5
        elif roe < 0: score -= 10

        cf = fin_data.get("cash_flow")
        if cf is not None and not cf.empty:
            fcf_rows = [r for r in cf.index if "free cash flow" in str(r).lower()]
            if fcf_rows and safe_float(cf.loc[fcf_rows[0]].iloc[0]) > 0:
                score += 10
    except: pass
    return min(max(round(score), 0), 100)

def fmt_num(n, pct=False, dollar=True):
    n = safe_float(n)
    if pct: return f"{n*100:.1f}%"
    if n == 0: return "N/A"
    prefix = "$" if dollar else ""
    if abs(n) >= 1e12: return f"{prefix}{n/1e12:.2f}T"
    if abs(n) >= 1e9:  return f"{prefix}{n/1e9:.2f}B"
    if abs(n) >= 1e6:  return f"{prefix}{n/1e6:.2f}M"
    return f"{prefix}{n:,.0f}"

def build_fundamentals_prompt(ticker, fin_data, sec_data, tech_score, ml_signal, fundamental_score, lp):
    info = fin_data.get("info", {})
    inc = fin_data.get("income_stmt")
    rev_growth_str = "N/A"
    try:
        rev_rows = [r for r in inc.index if "revenue" in str(r).lower()]
        if rev_rows and inc.shape[1] >= 2:
            r1 = safe_float(inc.loc[rev_rows[0]].iloc[0])
            r2 = safe_float(inc.loc[rev_rows[0]].iloc[1])
            if r2 > 0: rev_growth_str = f"{((r1-r2)/r2*100):.1f}% YoY"
    except: pass

    targets = fin_data.get("analyst_price_targets")
    target_str = "N/A"
    try:
        if targets is not None:
            if isinstance(targets, dict):
                mean_t = safe_float(targets.get('mean', 0))
                high_t = safe_float(targets.get('high', 0))
                low_t  = safe_float(targets.get('low', 0))
            else:
                mean_t = safe_float(targets['mean'].iloc[0])
                high_t = safe_float(targets['high'].iloc[0])
                low_t  = safe_float(targets['low'].iloc[0])
            if mean_t: target_str = f"Mean ${mean_t:.2f} | High ${high_t:.2f} | Low ${low_t:.2f}"
    except: pass

    rec = fin_data.get("recommendations")
    latest_rec = "N/A"
    try:
        if rec is not None and not rec.empty:
            row = rec.iloc[0]
            latest_rec = f"{row.get('To Grade', row.get('toGrade', 'N/A'))} from {row.get('Firm', row.get('firm', 'N/A'))}"
    except: pass

    mda = (sec_data.get("10k_text", "") or "")[:3000]
    earnings_8k = (sec_data.get("8k_text", "") or "")[:2000]

    combined = round(fundamental_score * 0.4 + safe_float(tech_score.get("final_score", 50)) * 0.6)

    return f"""COMPREHENSIVE FUNDAMENTAL + TECHNICAL ANALYSIS — {ticker} — {datetime.now().strftime('%Y-%m-%d')}

COMPANY: {info.get('longName', ticker)}
SECTOR: {info.get('sector', 'N/A')} | INDUSTRY: {info.get('industry', 'N/A')}
LIVE: ${lp.get('price','N/A')} ({lp.get('change_pct','N/A')}% today)
MARKET CAP: {fmt_num(info.get('marketCap',0))} | EV: {fmt_num(info.get('enterpriseValue',0))}

FINANCIAL METRICS:
Revenue Growth: {rev_growth_str}
Profit Margin: {fmt_num(info.get('profitMargins',0), pct=True, dollar=False)}
Operating Margin: {fmt_num(info.get('operatingMargins',0), pct=True, dollar=False)}
Gross Margin: {fmt_num(info.get('grossMargins',0), pct=True, dollar=False)}
ROE: {fmt_num(info.get('returnOnEquity',0), pct=True, dollar=False)} | ROA: {fmt_num(info.get('returnOnAssets',0), pct=True, dollar=False)}
Trailing P/E: {safe_float(info.get('trailingPE',0)):.1f}x | Forward P/E: {safe_float(info.get('forwardPE',0)):.1f}x
EV/EBITDA: {safe_float(info.get('enterpriseToEbitda',0)):.1f}x | P/S: {safe_float(info.get('priceToSalesTrailing12Months',0)):.1f}x
Debt/Equity: {safe_float(info.get('debtToEquity',0)):.1f}% | Current Ratio: {safe_float(info.get('currentRatio',0)):.2f}
EPS (TTM): ${safe_float(info.get('trailingEps',0)):.2f} | Forward EPS: ${safe_float(info.get('forwardEps',0)):.2f}
Dividend Yield: {fmt_num(info.get('dividendYield',0), pct=True, dollar=False)}

SCORES:
Technical Signal: {tech_score.get('overall','N/A')} | Technical Score: {tech_score.get('final_score',0)}/100
ML Bullish Probability: {ml_signal.get('confidence',0)}%
Fundamental Score: {fundamental_score}/100
COMBINED SCORE: {combined}/100

ANALYST CONSENSUS:
Price Targets: {target_str}
Latest Upgrade/Downgrade: {latest_rec}
Wall St Consensus: {info.get('recommendationKey','N/A').upper()} ({info.get('numberOfAnalystOpinions','N/A')} analysts)

FROM 10-K ANNUAL REPORT — MD&A SECTION ({sec_data.get('10k_date','N/A')}):
{mda if mda else '[Not retrieved — use yfinance data above]'}

FROM LATEST EARNINGS PRESS RELEASE — 8-K ({sec_data.get('8k_date','N/A')}):
{earnings_8k if earnings_8k else '[Not retrieved]'}

You are a senior buy-side analyst at a top-tier hedge fund. Provide a thorough analysis:

**EXECUTIVE SUMMARY**
2-3 sentences: what is this company, what is the investment thesis right now.

**FINANCIAL HEALTH ANALYSIS**
- Revenue: trend, quality, acceleration/deceleration
- Profitability: margin trajectory, operating leverage
- Balance sheet: debt levels, cash position, FCF generation
- Red flags or standout strengths

**EARNINGS CALL KEY TAKEAWAYS**
Based on the 8-K earnings release above:
- What management highlighted most
- EPS/Revenue beat or miss vs expectations
- Tone: confident, cautious, or mixed

**SHAREHOLDER LETTER / ANNUAL REPORT HIGHLIGHTS**
Based on the 10-K MD&A above:
- CEO's strategic priorities
- Key risks management disclosed
- Long-term growth drivers called out

**VALUATION ASSESSMENT**
- Cheap, fair, or expensive vs sector peers?
- What growth rate is priced into the stock at current levels?
- Bull case price target and bear case floor

**FORWARD GUIDANCE & CONSENSUS EXPECTATIONS**
- What does the company guide for next quarter/year?
- What are analysts expecting (EPS, revenue, margins)?
- Any revision trends (estimates going up or down)?

**WHAT TO WATCH — OUTPERFORMANCE CATALYSTS**
- The 2-3 specific metrics the market is most focused on
- What a positive surprise looks like and what it would be worth
- Key upcoming events (earnings date, product launches, macro events)
- What would cause the stock to significantly underperform

**FINAL VERDICT**
Combined Score: {combined}/100
Rating: [STRONG BUY / BUY / HOLD / SELL / STRONG SELL]
Conviction: [HIGH / MEDIUM / LOW]
One paragraph bottom line."""

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — WALK-FORWARD ENGINE + MARKET REGIME CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════

def classify_market_regime(df: pd.DataFrame) -> pd.Series:
    """
    Classify each bar into a market regime using a 3-state volatility clustering
    approach based on rolling ATR z-score and trend direction.

    States:
        0 = Low-Vol Trending  (ADX high, ATR z-score low)
        1 = High-Vol Trending (ATR z-score high, price above 50EMA)
        2 = Choppy/Mean-Rev   (ADX low, price oscillating near EMA)

    Returns a pd.Series of regime labels aligned to df.index.
    """
    if df.empty or len(df) < 60:
        return pd.Series(index=df.index, dtype=int).fillna(2)

    out = pd.Series(2, index=df.index)
    try:
        atr = df.get("ATR_14", pd.Series(dtype=float))
        adx = df.get("ADX",    pd.Series(dtype=float))
        close = df["Close"]
        ema50 = df.get("EMA_50", close.ewm(span=50).mean())

        if atr is None or len(atr.dropna()) < 30:
            atr = close.pct_change().abs().rolling(14).mean()

        atr_mean = atr.rolling(60).mean()
        atr_std  = atr.rolling(60).std().replace(0, np.nan)
        atr_z    = (atr - atr_mean) / atr_std

        above_ema = (close > ema50).astype(int)

        if HMM_AVAILABLE:
            feat_arr = np.column_stack([
                atr_z.fillna(0).values,
                above_ema.fillna(0).values,
            ])
            valid_mask = ~np.isnan(feat_arr).any(axis=1)
            if valid_mask.sum() > 60:
                model = hmmlearn_hmm.GaussianHMM(n_components=3, covariance_type="diag",
                                                  n_iter=100, random_state=42)
                model.fit(feat_arr[valid_mask])
                labels = np.full(len(df), 2, dtype=int)
                labels[valid_mask] = model.predict(feat_arr[valid_mask])
                means = model.means_[:, 0]
                sorted_states = np.argsort(means)
                remap = {sorted_states[0]: 0, sorted_states[1]: 2, sorted_states[2]: 1}
                out = pd.Series([remap.get(l, l) for l in labels], index=df.index)
                return out

        # Fallback: rule-based regime without HMM
        for i in range(len(df)):
            az = atr_z.iloc[i] if not pd.isna(atr_z.iloc[i]) else 0
            ax = adx.iloc[i]   if (adx is not None and not pd.isna(adx.iloc[i])) else 15
            ab = above_ema.iloc[i]
            if ax > 25 and az < 0.5:
                out.iloc[i] = 0   # Low-vol trending
            elif az > 1.0:
                out.iloc[i] = 1   # High-vol trending
            else:
                out.iloc[i] = 2   # Choppy
    except Exception:
        pass
    return out


REGIME_NAMES  = {0: "Low-Vol Trend", 1: "High-Vol Trend", 2: "Choppy/Mean-Rev"}
REGIME_COLORS = {0: "#00e676",       1: "#ff9800",        2: "#a78bfa"}


def walk_forward_engine(df: pd.DataFrame, n_splits: int = 5) -> dict:
    """
    Strict non-overlapping Walk-Forward Optimization (WFO).

    Methodology:
    - Splits the time series into n_splits folds.
    - Each fold: train on first 70% of fold, test (OOS) on last 30%.
    - No overlap between train and test windows — zero lookahead.
    - Fits RF + GB + Isotonic calibration independently per fold.
    - Tags each OOS bar with its market regime (via classify_market_regime).
    - Computes per-fold and per-regime performance metrics.

    Returns dict with:
        folds:           list of per-fold result dicts
        regime_stats:    dict keyed by regime name with Sharpe, max_dd, win_rate
        overall_sharpe:  float
        overall_max_dd:  float
        overall_win_rate: float
        oos_predictions: list of (date, actual, predicted_proba, regime)
        brier_wfo:       Brier score across all OOS predictions
    """
    features = ["RSI_14","RSI_7","MACD_Hist","Stoch_K","Stoch_D","BB_Pct","BB_Width","MOM_10",
                "ROC_10","Williams_R","Vol_Ratio","ATR_Pct","Z_Score","HV_Ratio","Skewness_20",
                "Kurtosis_20","ADX","Above_200EMA","Near_Support","Near_Resistance","Engulfing",
                "Volatility_20","Volatility_5"]
    empty = {
        "folds": [], "regime_stats": {}, "overall_sharpe": None,
        "overall_max_dd": None, "overall_win_rate": None,
        "oos_predictions": [], "brier_wfo": None, "error": "Insufficient data",
    }
    avail = [f for f in features if f in df.columns]
    if len(avail) < 8 or len(df) < 200:
        return empty

    try:
        df2 = df.dropna(subset=avail).copy()
        df2["Future_Return"] = df2["Close"].shift(-5) / df2["Close"].replace(0, np.nan) - 1
        df2["Label"] = (df2["Future_Return"] > 0.02).astype(int)
        df2.dropna(subset=["Label"], inplace=True)

        if len(df2) < 150:
            return {**empty, "error": "Need 150+ clean bars"}

        regimes = classify_market_regime(df2)
        df2["Regime"] = regimes.reindex(df2.index).fillna(2).astype(int)

        n = len(df2)
        fold_size = n // n_splits

        all_oos_preds = []
        fold_results  = []

        for fold_idx in range(n_splits):
            fold_start = fold_idx * fold_size
            fold_end   = fold_start + fold_size if fold_idx < n_splits - 1 else n

            fold_df = df2.iloc[fold_start:fold_end]
            split   = int(len(fold_df) * 0.70)

            if split < 30 or len(fold_df) - split < 10:
                continue

            train_df = fold_df.iloc[:split]
            oos_df   = fold_df.iloc[split:]

            X_tr, y_tr   = train_df[avail].values, train_df["Label"].values
            X_oos, y_oos = oos_df[avail].values,   oos_df["Label"].values

            if y_tr.sum() < 3 or (len(y_tr) - y_tr.sum()) < 3:
                continue

            scaler = StandardScaler()
            X_tr_s  = scaler.fit_transform(X_tr)
            X_oos_s = scaler.transform(X_oos)

            rf = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=4,
                                         random_state=42 + fold_idx, n_jobs=-1)
            gb = GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=0.05,
                                             random_state=42 + fold_idx)
            rf.fit(X_tr_s, y_tr)
            gb.fit(X_tr_s, y_tr)

            ens_tr_p = 0.5 * rf.predict_proba(X_tr_s)[:, 1] + 0.5 * gb.predict_proba(X_tr_s)[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(ens_tr_p, y_tr)

            rf_oos  = rf.predict_proba(X_oos_s)[:, 1]
            gb_oos  = gb.predict_proba(X_oos_s)[:, 1]
            ens_oos = 0.5 * rf_oos + 0.5 * gb_oos
            cal_oos = iso.predict(ens_oos)

            # OOS forward returns (actual 5d returns on OOS bars)
            actual_returns = oos_df["Future_Return"].values
            signals        = (cal_oos >= 0.55).astype(int)
            strategy_rets  = np.where(signals == 1, actual_returns, 0.0)

            # Per-fold metrics
            wins     = np.sum((signals == 1) & (actual_returns > 0))
            trades   = np.sum(signals == 1)
            win_rate = wins / trades if trades > 0 else 0
            avg_ret  = float(np.mean(strategy_rets)) if len(strategy_rets) > 0 else 0
            std_ret  = float(np.std(strategy_rets))   if len(strategy_rets) > 0 else 1
            sharpe   = round(avg_ret / std_ret * np.sqrt(252 / 5), 2) if std_ret > 0 else 0
            cum      = (1 + pd.Series(strategy_rets)).cumprod()
            roll_max = cum.cummax()
            max_dd   = round(float(((cum - roll_max) / roll_max).min()), 4)
            brier_f  = round(float(brier_score_loss(y_oos, cal_oos)), 4)

            fold_results.append({
                "fold":     fold_idx + 1,
                "bars_oos": len(oos_df),
                "trades":   int(trades),
                "win_rate": round(win_rate * 100, 1),
                "avg_ret":  round(avg_ret * 100, 2),
                "sharpe":   sharpe,
                "max_dd":   round(max_dd * 100, 2),
                "brier":    brier_f,
                "date_start": str(oos_df.index[0])[:10],
                "date_end":   str(oos_df.index[-1])[:10],
            })

            for i in range(len(oos_df)):
                all_oos_preds.append({
                    "date":    str(oos_df.index[i])[:10],
                    "actual":  int(y_oos[i]),
                    "proba":   round(float(cal_oos[i]), 4),
                    "ret":     float(actual_returns[i]),
                    "signal":  int(signals[i]),
                    "regime":  int(oos_df["Regime"].iloc[i]),
                    "fold":    fold_idx + 1,
                })

        if not all_oos_preds:
            return {**empty, "error": "No OOS predictions generated"}

        # ── Overall metrics across all OOS periods
        all_y    = np.array([p["actual"] for p in all_oos_preds])
        all_p    = np.array([p["proba"]  for p in all_oos_preds])
        all_rets = np.array([p["ret"] * p["signal"] for p in all_oos_preds])
        brier_wfo = round(float(brier_score_loss(all_y, all_p)), 4)

        def _metrics(rets, labels, probas):
            trades  = np.sum(np.array(rets) != 0)
            wins    = np.sum((np.array(rets) > 0))
            wr      = wins / trades if trades > 0 else 0
            avg_r   = float(np.mean(rets)) if len(rets) > 0 else 0
            std_r   = float(np.std(rets))  if len(rets) > 0 else 1
            sh      = round(avg_r / std_r * np.sqrt(252 / 5), 2) if std_r > 0 else 0
            cum     = (1 + pd.Series(rets)).cumprod()
            roll_mx = cum.cummax()
            mdd     = round(float(((cum - roll_mx) / roll_mx).min()) * 100, 2)
            br      = round(float(brier_score_loss(labels, probas)), 4) if len(set(labels)) > 1 else None
            return {"trades": int(trades), "win_rate": round(wr * 100, 1),
                    "sharpe": sh, "max_dd": mdd, "brier": br, "n": len(rets)}

        overall_rets = [p["ret"] * p["signal"] for p in all_oos_preds]
        overall_m = _metrics(overall_rets, all_y, all_p)

        # ── Per-regime metrics
        regime_stats = {}
        for reg_id, reg_name in REGIME_NAMES.items():
            r_preds = [p for p in all_oos_preds if p["regime"] == reg_id]
            if len(r_preds) < 5:
                continue
            r_rets   = np.array([p["ret"] * p["signal"] for p in r_preds])
            r_labels = np.array([p["actual"] for p in r_preds])
            r_probas = np.array([p["proba"]  for p in r_preds])
            regime_stats[reg_name] = _metrics(r_rets, r_labels, r_probas)
            regime_stats[reg_name]["color"] = REGIME_COLORS[reg_id]

        return {
            "folds":            fold_results,
            "regime_stats":     regime_stats,
            "overall_sharpe":   overall_m["sharpe"],
            "overall_max_dd":   overall_m["max_dd"],
            "overall_win_rate": overall_m["win_rate"],
            "overall_trades":   overall_m["trades"],
            "oos_predictions":  all_oos_preds,
            "brier_wfo":        brier_wfo,
            "error":            None,
        }
    except Exception as exc:
        return {**empty, "error": str(exc)}


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3A — PER-PREDICTION SHAP ATTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════

def compute_shap_attribution(df: pd.DataFrame) -> dict:
    """
    Compute per-prediction SHAP values for the latest bar using TreeExplainer.

    SHAP (SHapley Additive exPlanations) decomposes the model output into exact
    additive feature contributions for each individual prediction:
        output = base_value + sum(shap_values)

    Returns dict with:
        shap_values:  list of (feature_name, shap_value) sorted by |shap_value|
        base_value:   model base value (expected prediction)
        prediction:   model output on latest bar
        available:    bool
    """
    empty = {"shap_values": [], "base_value": None, "prediction": None, "available": False}
    if not SHAP_AVAILABLE:
        return {**empty, "error": "shap not installed"}

    features = ["RSI_14","RSI_7","MACD_Hist","Stoch_K","Stoch_D","BB_Pct","BB_Width","MOM_10",
                "ROC_10","Williams_R","Vol_Ratio","ATR_Pct","Z_Score","HV_Ratio","Skewness_20",
                "Kurtosis_20","ADX","Above_200EMA","Near_Support","Near_Resistance","Engulfing",
                "Volatility_20","Volatility_5"]
    avail = [f for f in features if f in df.columns]
    if len(avail) < 8 or len(df) < 100:
        return {**empty, "error": "Insufficient data"}

    try:
        df2 = df.dropna(subset=avail).copy()
        df2["Future_Return"] = df2["Close"].shift(-5) / df2["Close"].replace(0, np.nan) - 1
        df2["Label"] = (df2["Future_Return"] > 0.02).astype(int)
        df2.dropna(subset=["Label"], inplace=True)

        X, y = df2[avail].values, df2["Label"].values
        if len(X) < 60:
            return {**empty, "error": "Need 60+ bars"}

        split = int(len(X) * 0.80)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[:split])
        X_all_s = scaler.transform(X)

        rf = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=4,
                                     random_state=42, n_jobs=-1)
        rf.fit(X_tr, y[:split])

        explainer = shap.TreeExplainer(rf)
        X_latest  = X_all_s[-1:].astype(float)

        shap_vals = explainer.shap_values(X_latest)

        # Handle all SHAP return formats across versions:
        # v1 old:  list of [class0_arr, class1_arr], each shape (1, n_features)
        # v2 new:  Explanation object with .values of shape (1, n_features, n_classes)
        #          or (1, n_features) for single output
        if hasattr(shap_vals, 'values'):
            # New Explanation object
            sv_data = np.array(shap_vals.values)
            if sv_data.ndim == 3:
                sv = sv_data[0, :, 1]          # (samples, features, classes) → class 1
            elif sv_data.ndim == 2:
                sv = sv_data[0, :]             # (samples, features)
            else:
                sv = sv_data.flatten()
        elif isinstance(shap_vals, list):
            # Old list format [class0, class1]
            sv = np.array(shap_vals[1]).flatten()
        else:
            sv = np.array(shap_vals).flatten()

        sv = np.array(sv, dtype=float).flatten()

        base_ev = explainer.expected_value
        if hasattr(base_ev, '__len__'):
            base_val = float(np.array(base_ev).flatten()[1]) if len(base_ev) > 1 else float(np.array(base_ev).flatten()[0])
        else:
            base_val = float(base_ev)
        pred_val = float(rf.predict_proba(X_latest)[0][1])

        feat_labels = {
            "RSI_14":"RSI (14d)","RSI_7":"RSI (7d)","MACD_Hist":"MACD Histogram",
            "Stoch_K":"Stoch K","Stoch_D":"Stoch D","BB_Pct":"Bollinger %B",
            "BB_Width":"Bollinger Width","MOM_10":"Momentum (10d)","ROC_10":"Rate of Change",
            "Williams_R":"Williams %R","Vol_Ratio":"Volume Ratio","ATR_Pct":"ATR %",
            "Z_Score":"Z-Score","HV_Ratio":"HV Ratio","Skewness_20":"Skewness",
            "Kurtosis_20":"Kurtosis","ADX":"ADX","Above_200EMA":"Above 200 EMA",
            "Near_Support":"Near Support","Near_Resistance":"Near Resistance",
            "Engulfing":"Engulfing Pattern","Volatility_20":"20d Volatility","Volatility_5":"5d Volatility",
        }

        pairs = sorted(zip(avail, sv.tolist()), key=lambda x: abs(x[1]), reverse=True)
        shap_list = [(feat_labels.get(f, f), round(v, 4)) for f, v in pairs]

        return {
            "shap_values": shap_list,
            "base_value":  round(base_val, 4),
            "prediction":  round(pred_val, 4),
            "available":   True,
        }
    except Exception as exc:
        return {**empty, "error": str(exc)}


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3B — CONCEPT DRIFT & OOD DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def compute_drift_metrics(df: pd.DataFrame) -> dict:
    """
    Detect distribution drift between the historical training distribution and
    the most recent live window using two complementary statistics:

    1. Kolmogorov-Smirnov (KS) test: non-parametric test comparing the CDF of a
       feature in the reference window vs. the live window.
       KS p-value < 0.05 → statistically significant drift.

    2. Population Stability Index (PSI): quantifies how much a distribution has
       shifted. PSI < 0.1 = stable, 0.1–0.25 = some change, > 0.25 = major shift.

    Reference window: oldest 60% of data.
    Live window:      most recent 20 bars.
    """
    key_features = ["RSI_14","MACD_Hist","Volatility_20","ATR_Pct","Z_Score","ADX","Vol_Ratio"]
    empty = {
        "ks_results": {}, "psi_results": {}, "drift_alert": False,
        "drift_score": 0.0, "drifted_features": [], "recommendation": "OK",
    }
    if len(df) < 80:
        return empty

    try:
        avail_feats = [f for f in key_features if f in df.columns]
        if not avail_feats:
            return empty

        df2 = df.dropna(subset=avail_feats).copy()
        n   = len(df2)
        ref_end  = int(n * 0.60)
        live_start = max(n - 20, ref_end)

        ref_df  = df2.iloc[:ref_end]
        live_df = df2.iloc[live_start:]

        if len(ref_df) < 30 or len(live_df) < 5:
            return empty

        ks_results  = {}
        psi_results = {}
        drifted     = []

        for feat in avail_feats:
            ref_vals  = ref_df[feat].dropna().values
            live_vals = live_df[feat].dropna().values
            if len(ref_vals) < 10 or len(live_vals) < 3:
                continue

            # KS test
            ks_stat, ks_p = stats.ks_2samp(ref_vals, live_vals)
            ks_results[feat] = {"stat": round(float(ks_stat), 4), "p": round(float(ks_p), 4)}

            # PSI
            try:
                n_bins = 10
                bins = np.percentile(ref_vals, np.linspace(0, 100, n_bins + 1))
                bins[0]  -= 1e-6
                bins[-1] += 1e-6
                ref_counts  = np.histogram(ref_vals,  bins=bins)[0]
                live_counts = np.histogram(live_vals, bins=bins)[0]
                ref_pct  = (ref_counts  + 0.5) / (len(ref_vals)  + 0.5 * n_bins)
                live_pct = (live_counts + 0.5) / (len(live_vals) + 0.5 * n_bins)
                psi_val  = float(np.sum((live_pct - ref_pct) * np.log(live_pct / ref_pct)))
                psi_results[feat] = round(psi_val, 4)
                if psi_val > 0.25 or ks_p < 0.05:
                    drifted.append(feat)
            except Exception:
                psi_results[feat] = None

        drift_score = len(drifted) / len(avail_feats) if avail_feats else 0
        drift_alert = drift_score >= 0.40

        if drift_alert:
            recommendation = "⚠ RETRAIN RECOMMENDED — significant feature drift detected"
        elif drift_score >= 0.20:
            recommendation = "⚡ Monitor closely — moderate drift in some features"
        else:
            recommendation = "✅ Distribution stable — model conditions nominal"

        return {
            "ks_results":      ks_results,
            "psi_results":     psi_results,
            "drift_alert":     drift_alert,
            "drift_score":     round(drift_score * 100, 1),
            "drifted_features": drifted,
            "recommendation":  recommendation,
        }
    except Exception:
        return empty


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4A — INSTITUTIONAL BACKTEST WITH TRANSACTION COSTS
# ══════════════════════════════════════════════════════════════════════════════

def institutional_backtest(df: pd.DataFrame, ticker: str = "",
                            commission_pct: float = 0.001,
                            slippage_atr_mult: float = 0.10,
                            fixed_fee: float = 0.0) -> dict:
    """
    Rigorous backtester with realistic transaction cost modeling.

    Transaction cost model:
        commission = commission_pct × trade_value   (default 0.10% per side)
        slippage   = slippage_atr_mult × ATR        (fills at worse price)
        fixed_fee  = flat fee per trade (e.g. $1 per order)

    All returns are computed both gross (before costs) and net (after costs).
    The fee drag (gross - net) is isolated and reported explicitly.

    Signal rule: Enter long when calibrated ML probability ≥ 0.55.
                 Exit after 5 trading days.
    Lookahead prevention: features computed only up to bar t; target is bar t+5.
    """
    features = ["RSI_14","RSI_7","MACD_Hist","Stoch_K","Stoch_D","BB_Pct","BB_Width","MOM_10",
                "ROC_10","Williams_R","Vol_Ratio","ATR_Pct","Z_Score","HV_Ratio","Skewness_20",
                "Kurtosis_20","ADX","Above_200EMA","Near_Support","Near_Resistance","Engulfing",
                "Volatility_20","Volatility_5"]
    empty = {
        "trades": [], "gross_total_return": None, "net_total_return": None,
        "fee_drag": None, "gross_sharpe": None, "net_sharpe": None,
        "gross_max_dd": None, "net_max_dd": None,
        "win_rate_gross": None, "win_rate_net": None,
        "total_fees_pct": None, "n_trades": 0, "error": "Insufficient data",
    }
    avail = [f for f in features if f in df.columns]
    if len(avail) < 8 or len(df) < 150:
        return empty

    try:
        df2 = df.dropna(subset=avail).copy()
        df2["Future_Return"] = df2["Close"].shift(-5) / df2["Close"].replace(0, np.nan) - 1
        df2["Label"] = (df2["Future_Return"] > 0.02).astype(int)
        df2.dropna(subset=["Label"], inplace=True)

        n = len(df2)
        split = int(n * 0.70)

        if split < 40:
            return {**empty, "error": "Need 40+ training bars"}

        X_tr = df2[avail].values[:split]
        y_tr = df2["Label"].values[:split]

        if y_tr.sum() < 5 or (len(y_tr) - y_tr.sum()) < 5:
            return {**empty, "error": "Insufficient class balance"}

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_oos_s = scaler.transform(df2[avail].values[split:])

        rf = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=4, random_state=42, n_jobs=-1)
        gb = GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=0.05, random_state=42)
        rf.fit(X_tr_s, y_tr); gb.fit(X_tr_s, y_tr)

        ens_tr_p = 0.5 * rf.predict_proba(X_tr_s)[:, 1] + 0.5 * gb.predict_proba(X_tr_s)[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(ens_tr_p, y_tr)

        rf_oos  = rf.predict_proba(X_oos_s)[:, 1]
        gb_oos  = gb.predict_proba(X_oos_s)[:, 1]
        ens_oos = 0.5 * rf_oos + 0.5 * gb_oos
        cal_oos = iso.predict(ens_oos)

        oos_df = df2.iloc[split:].copy()
        trades = []

        for i, (idx, row) in enumerate(oos_df.iterrows()):
            if cal_oos[i] < 0.55:
                continue

            entry_price = float(row["Close"])
            atr_val     = float(row.get("ATR_14", entry_price * 0.01)) or entry_price * 0.01

            # Slippage: fill at worse price (entry worse than close)
            slippage_pts = slippage_atr_mult * atr_val
            fill_entry   = entry_price + slippage_pts

            fwd_ret  = float(row["Future_Return"])
            gross_exit = entry_price * (1 + fwd_ret)
            net_exit   = gross_exit - slippage_pts   # exit also has slippage

            gross_ret = fwd_ret
            cost_pct  = commission_pct * 2 + (slippage_pts * 2 / entry_price) + (fixed_fee / max(entry_price, 1))
            net_ret   = gross_ret - cost_pct

            trades.append({
                "date":       str(idx)[:10],
                "entry":      round(entry_price, 2),
                "gross_ret":  round(gross_ret * 100, 2),
                "net_ret":    round(net_ret * 100, 2),
                "cost_pct":   round(cost_pct * 100, 3),
                "proba":      round(float(cal_oos[i]), 3),
                "regime":     REGIME_NAMES.get(int(row.get("Regime", 2)), "Unknown") if "Regime" in row else "N/A",
            })

        if not trades:
            return {**empty, "error": "No trades triggered (threshold not met)"}

        gross_rets = np.array([t["gross_ret"] / 100 for t in trades])
        net_rets   = np.array([t["net_ret"]   / 100 for t in trades])

        def _perf(rets):
            total   = float((1 + pd.Series(rets)).prod() - 1)
            avg_r   = float(np.mean(rets))
            std_r   = float(np.std(rets)) or 1e-9
            sharpe  = round(avg_r / std_r * np.sqrt(252 / 5), 2)
            cum     = (1 + pd.Series(rets)).cumprod()
            mdd     = round(float(((cum - cum.cummax()) / cum.cummax()).min()) * 100, 2)
            win_r   = round(float(np.mean(rets > 0)) * 100, 1)
            return {"total": round(total * 100, 2), "sharpe": sharpe, "max_dd": mdd, "win_rate": win_r}

        gp = _perf(gross_rets)
        np_ = _perf(net_rets)
        total_fees = float(np.sum([t["cost_pct"] for t in trades]))

        return {
            "trades":             trades[-20:],  # last 20 for display
            "n_trades":           len(trades),
            "gross_total_return": gp["total"],
            "net_total_return":   np_["total"],
            "fee_drag":           round(gp["total"] - np_["total"], 2),
            "gross_sharpe":       gp["sharpe"],
            "net_sharpe":         np_["sharpe"],
            "gross_max_dd":       gp["max_dd"],
            "net_max_dd":         np_["max_dd"],
            "win_rate_gross":     gp["win_rate"],
            "win_rate_net":       np_["win_rate"],
            "total_fees_pct":     round(total_fees, 2),
            "commission_pct":     commission_pct * 100,
            "slippage_mult":      slippage_atr_mult,
            "error":              None,
        }
    except Exception as exc:
        return {**empty, "error": str(exc)}


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4B — LLM SENTIMENT AS ML FEATURE + PERMUTATION IMPORTANCE VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def validate_sentiment_feature(df: pd.DataFrame, sentiment_score: float) -> dict:
    """
    Treat LLM sentiment as a raw feature candidate and subject it to permutation
    importance testing. The sentiment feature must demonstrate measurable marginal
    predictive lift over pure quantitative features to be used in sizing.

    Method:
    1. Fit RF on pure-quant features (23 indicators) — compute OOS accuracy.
    2. Add sentiment_score as feature #24.
    3. Re-fit RF with sentiment included.
    4. Compute permutation importance of the sentiment feature.
    5. If permutation importance > 0 and OOS accuracy improves → sentiment earns weight.

    Returns:
        sentiment_lift:       accuracy improvement from adding sentiment (percentage points)
        permutation_importance: mean permutation importance of sentiment feature
        sentiment_earns_weight: bool — True if sentiment has measurable positive lift
        sentiment_weight:      suggested weight multiplier (0 = ignore, 1 = full)
    """
    features = ["RSI_14","RSI_7","MACD_Hist","Stoch_K","Stoch_D","BB_Pct","BB_Width","MOM_10",
                "ROC_10","Williams_R","Vol_Ratio","ATR_Pct","Z_Score","HV_Ratio","Skewness_20",
                "Kurtosis_20","ADX","Above_200EMA","Near_Support","Near_Resistance","Engulfing",
                "Volatility_20","Volatility_5"]
    empty = {
        "sentiment_lift": None, "permutation_importance": None,
        "sentiment_earns_weight": False, "sentiment_weight": 0.0,
        "quant_accuracy": None, "sentiment_accuracy": None, "error": "Insufficient data",
    }
    avail = [f for f in features if f in df.columns]
    if len(avail) < 8 or len(df) < 120:
        return empty

    try:
        df2 = df.dropna(subset=avail).copy()
        df2["Future_Return"] = df2["Close"].shift(-5) / df2["Close"].replace(0, np.nan) - 1
        df2["Label"] = (df2["Future_Return"] > 0.02).astype(int)
        df2.dropna(subset=["Label"], inplace=True)

        n     = len(df2)
        split = int(n * 0.75)
        if split < 30 or n - split < 10:
            return empty

        X_q = df2[avail].values
        y   = df2["Label"].values

        scaler = StandardScaler()
        X_q_tr_s  = scaler.fit_transform(X_q[:split])
        X_q_oos_s = scaler.transform(X_q[split:])

        # Baseline: pure quant
        rf_q = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=4,
                                       random_state=42, n_jobs=-1)
        rf_q.fit(X_q_tr_s, y[:split])
        quant_acc = float(np.mean(rf_q.predict(X_q_oos_s) == y[split:])) * 100

        # With sentiment: append constant sentiment score (simulated)
        sent_col    = np.full((n, 1), float(np.clip(sentiment_score, -1, 1)))
        X_s         = np.hstack([X_q, sent_col])
        scaler_s    = StandardScaler()
        X_s_tr_s    = scaler_s.fit_transform(X_s[:split])
        X_s_oos_s   = scaler_s.transform(X_s[split:])

        rf_s = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=4,
                                       random_state=42, n_jobs=-1)
        rf_s.fit(X_s_tr_s, y[:split])
        sent_acc = float(np.mean(rf_s.predict(X_s_oos_s) == y[split:])) * 100

        # Permutation importance of the sentiment feature on OOS set
        perm = permutation_importance(rf_s, X_s_oos_s, y[split:],
                                       n_repeats=10, random_state=42, n_jobs=-1)
        sent_perm_imp = float(perm.importances_mean[-1])   # last feature = sentiment

        lift = round(sent_acc - quant_acc, 2)
        earns = (sent_perm_imp > 0.001) and (lift > 0.5)

        if earns:
            weight = min(round(lift / 10, 2), 0.30)    # cap at 30% weight
        else:
            weight = 0.0

        return {
            "sentiment_lift":           lift,
            "permutation_importance":   round(sent_perm_imp, 4),
            "sentiment_earns_weight":   earns,
            "sentiment_weight":         weight,
            "quant_accuracy":           round(quant_acc, 1),
            "sentiment_accuracy":       round(sent_acc, 1),
            "error":                    None,
        }
    except Exception as exc:
        return {**empty, "error": str(exc)}


# ══════════════════════════════════════════════════════════════════════════════
# CONVICTION ENGINE — Technical + Fundamental + News → Forward-Looking Signal
# ══════════════════════════════════════════════════════════════════════════════

# Catalyst keywords for enhanced news scoring
_BULL_CATALYSTS = [
    "beat","beats","exceeded","raised guidance","guidance raise","upgrade","upgraded",
    "outperform","buy rating","price target raised","target raised","strong buy",
    "record revenue","record earnings","record quarter","accelerating","acceleration",
    "partnership","partnership deal","new contract","awarded","wins contract",
    "fda approved","fda approval","approved","cleared","authorized","breakthrough",
    "buyback","share repurchase","dividend increase","special dividend","insider buying",
    "beat estimates","beat expectations","topped estimates","better than expected",
    "raised forecast","raised outlook","positive outlook","strong demand","margin expansion",
    "market share","gaining share","new product","product launch","expansion","strategic",
]
_BEAR_CATALYSTS = [
    "missed","miss","disappoints","below estimates","below expectations","fell short",
    "lowered guidance","guidance cut","guidance reduced","downgrade","downgraded",
    "underperform","sell rating","price target cut","target lowered","reduce",
    "lawsuit","investigation","sec probe","doj","regulatory","fine","penalty",
    "recall","safety concern","data breach","cybersecurity","hack",
    "layoffs","job cuts","restructuring","write-down","impairment","goodwill impairment",
    "debt concern","credit downgrade","covenant breach","liquidity","going concern",
    "missed estimates","missed expectations","weaker than expected","slow demand",
    "margin compression","margin decline","market share loss","losing share",
    "insider selling","ceo departure","cfo departure","executive departure",
]

def compute_news_conviction_score(news_list: list) -> dict:
    """
    Enhanced news sentiment scoring with recency weighting and catalyst detection.

    Unlike keyword counting (bull words vs bear words), this:
    - Weights recent articles more heavily (exponential decay)
    - Detects specific high-signal catalysts (upgrades, earnings beats, FDA approvals)
    - Separates weak sentiment words from strong catalyst signals
    - Returns a 0-100 score and a list of detected catalysts

    Score interpretation:
        70–100 = Strong positive catalyst environment
        50–70  = Mildly positive
        40–50  = Neutral
        20–40  = Mildly negative
        0–20   = Strong negative catalyst environment
    """
    if not news_list:
        return {"score": 50, "catalysts": [], "bull_count": 0, "bear_count": 0,
                "top_headlines": [], "sentiment_label": "Neutral"}

    catalysts_found = []
    weighted_sum = 0.0
    weight_total = 0.0

    for i, item in enumerate(news_list[:20]):
        title = (item.get("title","") + " " + item.get("summary","")).lower()
        recency_weight = np.exp(-i * 0.15)   # most recent article = weight 1.0, decays

        bull_score = 0
        bear_score = 0

        for kw in _BULL_CATALYSTS:
            if kw in title:
                bull_score += 2 if any(strong in kw for strong in ["beat","upgrade","approved","buyback","record"]) else 1
                catalysts_found.append(("bull", kw, item.get("title","")[:80]))

        for kw in _BEAR_CATALYSTS:
            if kw in title:
                bear_score += 2 if any(strong in kw for strong in ["missed","downgrade","lawsuit","layoffs","recall"]) else 1
                catalysts_found.append(("bear", kw, item.get("title","")[:80]))

        net = bull_score - bear_score
        weighted_sum  += net * recency_weight
        weight_total  += recency_weight

    raw_score = weighted_sum / weight_total if weight_total > 0 else 0
    # Map raw score (roughly -4 to +4) to 0-100
    score = int(np.clip(50 + raw_score * 12, 0, 100))

    bull_cats = [(kw, hdl) for t, kw, hdl in catalysts_found if t == "bull"]
    bear_cats = [(kw, hdl) for t, kw, hdl in catalysts_found if t == "bear"]

    if score >= 70:   label = "Strong Positive"
    elif score >= 58: label = "Positive"
    elif score >= 42: label = "Neutral"
    elif score >= 28: label = "Negative"
    else:             label = "Strong Negative"

    top_headlines = [n.get("title","") for n in news_list[:5]]

    return {
        "score":          score,
        "catalysts_bull": bull_cats[:5],
        "catalysts_bear": bear_cats[:5],
        "bull_count":     len(bull_cats),
        "bear_count":     len(bear_cats),
        "top_headlines":  top_headlines,
        "sentiment_label": label,
    }


def compute_forward_indicators(fin_data: dict) -> dict:
    """
    Extract forward-looking fundamental signals — things that tend to PRECEDE
    price moves rather than confirm moves that already happened.

    Signals extracted:
    - EPS estimate revision trend (are analysts raising or cutting forecasts?)
    - Revenue growth acceleration (is growth speeding up?)
    - Analyst consensus strength (how many analysts, what's the consensus)
    - Upcoming earnings proximity (catalyst within 30 days?)
    - Insider activity (buying vs selling from recent SEC filings)
    - Gross margin trend (expanding = pricing power improving)
    - Free cash flow generation (is the business self-funding?)

    Returns a dict with a forward_score (0-100) and individual factor scores.
    """
    result = {
        "forward_score":       50,
        "eps_revision_trend":  "Neutral",
        "eps_revision_pts":    0,
        "revenue_accel":       False,
        "analyst_consensus":   "N/A",
        "analyst_count":       0,
        "earnings_days_away":  None,
        "earnings_soon":       False,
        "fcf_positive":        False,
        "gross_margin_trend":  "Neutral",
        "insider_trend":       "N/A",
        "factors":             [],
    }
    score = 50
    factors = []

    info = fin_data.get("info", {})

    # ── Analyst consensus & count
    rec_key = info.get("recommendationKey","").lower()
    n_analysts = safe_float(info.get("numberOfAnalystOpinions", 0))
    result["analyst_count"] = int(n_analysts)
    consensus_map = {"strong buy":"Strong Buy","buy":"Buy","hold":"Hold",
                     "underperform":"Underperform","sell":"Sell"}
    result["analyst_consensus"] = consensus_map.get(rec_key, rec_key.title() if rec_key else "N/A")
    if rec_key in ("strong buy","buy"):
        score += 10; factors.append(("bull", f"Analyst consensus: {result['analyst_consensus']} ({int(n_analysts)} analysts)"))
    elif rec_key in ("underperform","sell"):
        score -= 8; factors.append(("bear", f"Analyst consensus: {result['analyst_consensus']}"))

    # ── EPS trend (forward estimates vs current)
    eps_trend = fin_data.get("eps_trend")
    try:
        if eps_trend is not None and not eps_trend.empty:
            cols = [c for c in eps_trend.columns if "0q" in str(c) or "1q" in str(c) or "+1q" in str(c)]
            if len(eps_trend) >= 2:
                current_est = safe_float(eps_trend.iloc[0, 0]) if eps_trend.shape[1] > 0 else 0
                week_ago    = safe_float(eps_trend.iloc[-1, 0]) if eps_trend.shape[1] > 0 else 0
                if week_ago and week_ago != 0:
                    revision_pct = (current_est - week_ago) / abs(week_ago) * 100
                    result["eps_revision_pts"] = round(revision_pct, 1)
                    if revision_pct > 2:
                        result["eps_revision_trend"] = "Rising"
                        score += 12; factors.append(("bull", f"EPS estimates revised UP {revision_pct:.1f}% recently"))
                    elif revision_pct < -2:
                        result["eps_revision_trend"] = "Falling"
                        score -= 10; factors.append(("bear", f"EPS estimates revised DOWN {abs(revision_pct):.1f}% recently"))
    except Exception:
        pass

    # ── Upcoming earnings (catalyst proximity)
    cal = fin_data.get("calendar")
    try:
        if cal is not None:
            ed = None
            if isinstance(cal, dict):
                ed = cal.get("Earnings Date") or cal.get("earningsDate")
            elif hasattr(cal, 'T'):
                row = cal.T
                for col in ["Earnings Date","earningsDate"]:
                    if col in row.columns:
                        ed = row[col].iloc[0]; break
            if ed is not None:
                if hasattr(ed, '__iter__') and not isinstance(ed, str):
                    ed = list(ed)[0]
                from datetime import datetime
                ed_dt = pd.to_datetime(ed)
                days_away = (ed_dt - pd.Timestamp.now()).days
                result["earnings_days_away"] = int(days_away) if days_away >= 0 else None
                if 0 <= days_away <= 30:
                    result["earnings_soon"] = True
                    factors.append(("info", f"Earnings in {int(days_away)} days — catalyst window"))
    except Exception:
        pass

    # ── Free cash flow
    try:
        cf = fin_data.get("cash_flow")
        if cf is not None and not cf.empty:
            fcf_rows = [r for r in cf.index if "free" in str(r).lower() or "FreeCash" in str(r)]
            if fcf_rows:
                fcf_val = safe_float(cf.loc[fcf_rows[0]].iloc[0])
                result["fcf_positive"] = fcf_val > 0
                if fcf_val > 0:
                    score += 6; factors.append(("bull", f"Free cash flow positive: {fmt_num(fcf_val)}"))
                else:
                    score -= 4; factors.append(("bear", "Free cash flow negative"))
    except Exception:
        pass

    # ── Revenue acceleration (is growth speeding up?)
    try:
        inc = fin_data.get("income_stmt")
        if inc is not None and not inc.empty and inc.shape[1] >= 3:
            rev_rows = [r for r in inc.index if "revenue" in str(r).lower() or "Revenue" in str(r)]
            if rev_rows:
                r0 = safe_float(inc.loc[rev_rows[0]].iloc[0])
                r1 = safe_float(inc.loc[rev_rows[0]].iloc[1])
                r2 = safe_float(inc.loc[rev_rows[0]].iloc[2])
                if r1 > 0 and r2 > 0:
                    g1 = (r0 - r1) / r1   # most recent growth
                    g2 = (r1 - r2) / r2   # prior year growth
                    if g1 > g2 + 0.03:
                        result["revenue_accel"] = True
                        score += 8; factors.append(("bull", f"Revenue growth accelerating: {g1*100:.1f}% vs {g2*100:.1f}% prior year"))
                    elif g1 < g2 - 0.03:
                        factors.append(("bear", f"Revenue growth decelerating: {g1*100:.1f}% vs {g2*100:.1f}% prior year"))
                        score -= 6
    except Exception:
        pass

    # ── Gross margin trend
    try:
        gm = safe_float(info.get("grossMargins", 0))
        pm = safe_float(info.get("profitMargins", 0))
        if gm > 0.50:
            score += 5; factors.append(("bull", f"High gross margin: {gm*100:.1f}%"))
        elif gm < 0.20:
            score -= 3; factors.append(("bear", f"Low gross margin: {gm*100:.1f}%"))
        if pm > 0.15:
            score += 4; factors.append(("bull", f"Strong net margin: {pm*100:.1f}%"))
    except Exception:
        pass

    # ── Insider ownership / buying signal via info
    try:
        insider_pct = safe_float(info.get("heldPercentInsiders", 0))
        inst_pct    = safe_float(info.get("heldPercentInstitutions", 0))
        if insider_pct > 0.10:
            score += 4; factors.append(("bull", f"High insider ownership: {insider_pct*100:.1f}%"))
        if inst_pct > 0.70:
            score += 3; factors.append(("bull", f"Strong institutional ownership: {inst_pct*100:.1f}%"))
    except Exception:
        pass

    result["forward_score"] = int(np.clip(score, 0, 100))
    result["factors"] = factors
    return result


def compute_conviction(
    tech_score: float,
    ml_signal: dict,
    fund_score: float,
    forward: dict,
    news_score: dict,
) -> dict:
    """
    Combines technical, fundamental, and news signals into a unified
    forward-looking Conviction Score.

    Weighting philosophy:
        Technicals (20%) — confirmation only; deliberately de-weighted because
                           technical indicators are lagging by construction.
        Fundamentals (45%) — blended fundamental quality (40%) + forward
                             indicators: estimate revisions, FCF, margin trends (60%).
        News/Catalysts (35%) — real-time catalyst signal; recency-weighted
                               and catalyst-type-aware.

    This weighting means a stock with mediocre technicals but strong
    fundamentals and a fresh earnings beat will score highly — the
    intent is to surface setups BEFORE the technical signal fires.
    """
    tech_w    = 0.20
    fund_w    = 0.25
    forward_w = 0.20
    news_w    = 0.35

    raw = (
        tech_score    * tech_w +
        fund_score    * fund_w +
        safe_float(forward.get("forward_score", 50)) * forward_w +
        safe_float(news_score.get("score", 50))      * news_w
    )

    conviction = int(np.clip(raw, 0, 100))

    # ML probability boosts/damps conviction at the edges
    ml_proba = safe_float(ml_signal.get("proba", 0.5))
    if ml_proba >= 0.65 and conviction >= 60:
        conviction = min(conviction + 5, 100)
    elif ml_proba <= 0.35 and conviction <= 45:
        conviction = max(conviction - 5, 0)

    if conviction >= 75:  verdict = "STRONG BUY";  verdict_color = "#00e676"
    elif conviction >= 62: verdict = "BUY";         verdict_color = "#69f0ae"
    elif conviction >= 46: verdict = "HOLD";        verdict_color = "#ffd740"
    elif conviction >= 32: verdict = "SELL";        verdict_color = "#ff9800"
    else:                  verdict = "STRONG SELL"; verdict_color = "#ff5252"

    # Confidence band based on news catalyst count and model uncertainty
    disagreement = safe_float(ml_signal.get("disagreement", 20))
    band_width = int(5 + disagreement * 0.3 + (10 if news_score.get("bull_count",0) + news_score.get("bear_count",0) < 2 else 0))
    ci_low  = max(conviction - band_width, 0)
    ci_high = min(conviction + band_width, 100)

    return {
        "conviction":      conviction,
        "verdict":         verdict,
        "verdict_color":   verdict_color,
        "ci_low":          ci_low,
        "ci_high":         ci_high,
        "tech_score":      round(tech_score),
        "fund_score":      round(fund_score),
        "forward_score":   forward.get("forward_score", 50),
        "news_score":      news_score.get("score", 50),
        "tech_weight":     int(tech_w * 100),
        "fund_weight":     int(fund_w * 100),
        "forward_weight":  int(forward_w * 100),
        "news_weight":     int(news_w * 100),
    }


def build_conviction_prompt(
    ticker: str, lp: dict, conviction: dict, tech_score_dict: dict,
    ml: dict, fin_data: dict, forward: dict, news_score: dict,
    sec_data: dict, news_list: list
) -> str:
    """
    Build a comprehensive Groq prompt for the Conviction AI synthesis.
    Emphasises forward-looking factors and explicitly addresses the
    'technical lag' problem by requiring the AI to comment on whether
    the setup is pre-move or post-move.
    """
    info = fin_data.get("info", {})
    price = lp.get("price","N/A")
    chg   = lp.get("change_pct","N/A")

    bull_cats = "; ".join([f"{kw} ({hdl[:50]})" for kw,hdl in news_score.get("catalysts_bull",[])[:3]]) or "None detected"
    bear_cats = "; ".join([f"{kw} ({hdl[:50]})" for kw,hdl in news_score.get("catalysts_bear",[])[:3]]) or "None detected"
    top_news  = "\n".join([f"- {h}" for h in news_score.get("top_headlines",[])[:5]])
    fwd_factors = "\n".join([f"- [{t.upper()}] {msg}" for t,msg in forward.get("factors",[])])
    mda_excerpt = (sec_data.get("10k_text","") or "")[:1500]
    earnings_8k = (sec_data.get("8k_text","") or "")[:800]

    return f"""You are an institutional equity analyst. Analyze {ticker} across three dimensions: technical momentum, fundamental quality, and news catalysts. Your job is to explain whether this stock is worth buying NOW — before a potential move — not after it has already happened.

STOCK: {ticker} | Price: ${price} ({chg}% today)
Sector: {info.get('sector','N/A')} | Industry: {info.get('industry','N/A')}
Market Cap: {fmt_num(info.get('marketCap',0))} | Forward P/E: {safe_float(info.get('forwardPE',0)):.1f}x

CONVICTION SCORE: {conviction['conviction']}/100 → {conviction['verdict']}
  Technical (20% weight): {conviction['tech_score']}/100
  Fundamental quality (25%): {conviction['fund_score']}/100
  Forward indicators (20%): {conviction['forward_score']}/100
  News catalysts (35%): {conviction['news_score']}/100

ML SIGNAL: {ml.get('confidence',0)}% calibrated bullish probability | Uncertainty: {ml.get('uncertainty_level','N/A')}

FORWARD-LOOKING FACTORS (these precede price moves):
{fwd_factors or "No forward signals detected"}
Earnings in: {forward.get('earnings_days_away','Unknown')} days | EPS revision trend: {forward.get('eps_revision_trend','N/A')}
Analyst consensus: {forward.get('analyst_consensus','N/A')} ({forward.get('analyst_count',0)} analysts)
FCF positive: {forward.get('fcf_positive','N/A')} | Revenue accelerating: {forward.get('revenue_accel','N/A')}

NEWS SENTIMENT: {news_score.get('sentiment_label','N/A')} ({news_score.get('score',50)}/100)
Bullish catalysts detected: {bull_cats}
Bearish catalysts detected: {bear_cats}
Top headlines:
{top_news}

FUNDAMENTALS: Revenue growth: {info.get('revenueGrowth','N/A')} | Profit margin: {safe_float(info.get('profitMargins',0))*100:.1f}% | ROE: {safe_float(info.get('returnOnEquity',0))*100:.1f}%
Gross margin: {safe_float(info.get('grossMargins',0))*100:.1f}% | Debt/Equity: {safe_float(info.get('debtToEquity',0)):.0f}%

10-K MD&A (management's own words):
{mda_excerpt[:800] if mda_excerpt else 'Not available'}

Recent earnings press release (8-K):
{earnings_8k[:500] if earnings_8k else 'Not available'}

IMPORTANT CONTEXT: Technicals are intentionally weighted at only 20% because they are LAGGING indicators — RSI, MACD, and EMAs all improve AFTER a stock moves, not before. Your analysis must address whether this is a PRE-MOVE setup (fundamentals + catalysts pointing to an upcoming move that technicals haven't yet confirmed) or a POST-MOVE setup (technicals look great because the move already happened).

Write a structured analysis with these exact sections:
**VERDICT** — {conviction['verdict']} with conviction {conviction['conviction']}/100. One sentence on why.
**IS THIS PRE-MOVE OR POST-MOVE?** — Has the fundamental/news catalyst already been priced in, or is it still ahead? This is the most important question.
**BULL CASE** — Three specific reasons to buy, focusing on forward-looking factors (catalysts, estimate revisions, upcoming events).
**BEAR CASE** — Three specific risks or reasons the thesis could fail.
**KEY CATALYSTS TO WATCH** — What events or data points in the next 30–90 days will confirm or deny this thesis?
**SUGGESTED ACTION** — Specific, actionable: entry price zone, what to wait for if not entering now, and what would change your view.

Be direct. No filler. Institutional tone."""


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
for k,v in {
    "chat_history":[],"groq_client":None,"active_ticker":None,"active_score":None,
    "active_entry":None,"active_df":pd.DataFrame(),"active_ml":{},"last_key":"",
    "portfolio":[],"portfolio_analytics":{},"last_scan":pd.DataFrame(),"last_scan_sectors":[],
    "options_ticker":"","options_expiry":None,"opt_last_decision":None,"opt_portfolio_size":25000,
    "alpaca_client":None,"alpaca_connected":False,"alpaca_account":{},
    "alpaca_positions":[],"order_size":100,"order_type":"market",
    "pm_show_questions":True,"pm_portfolio_result":None,
    "trade_action":None,"trade_ticker":None,"trade_current_price":0,
    "pm_trade_ticker":None,"pm_trade_shares":1,"pm_trade_price":0,
    "show_liq_confirm":False,"liq_single_confirm":None,"active_trade":None,
    "mi_active_ticker":None,"mi_wfo":None,"mi_shap":None,"mi_drift":None,
    "mi_backtest":None,"mi_sentiment":None,"mi_df":pd.DataFrame(),
    "fund_active_ticker":None,"fund_data":None,"fund_sec":None,"fund_ai_result":None,
    "conv_active_ticker":None,"conv_result":None,"conv_ai":None,"conv_news":None,
}.items():
    if k not in st.session_state: st.session_state[k] = v

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("<div style='font-size:1em;font-weight:700;color:#a78bfa;margin-bottom:12px'>🖤 Obsidian</div>",unsafe_allow_html=True)

    # Alpaca Trading Connection
    st.markdown("<div class='section-title'>📈 Alpaca Trading</div>",unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.68em;color:#4040a0;margin-bottom:8px'>Paper trading with Alpaca Markets</div>",unsafe_allow_html=True)

    if not ALPACA_AVAILABLE:
        st.error("Install: `pip install alpaca-py`")
    else:
        # API Key Input Fields
        st.markdown("<div style='font-size:0.72em;color:#4040a0;margin-bottom:6px'>Enter your Alpaca credentials</div>",unsafe_allow_html=True)
        api_key_input = st.text_input("API Key",type="password",placeholder="pk_...",value=st.session_state.get("ALPACA_KEY",""),key="api_key_input")
        api_secret_input = st.text_input("API Secret",type="password",placeholder="sk_...",value=st.session_state.get("ALPACA_SECRET",""),key="api_secret_input")
        base_url_input = st.selectbox("Environment",options=["https://paper-api.alpaca.markets/v2","https://api.alpaca.markets/v2"],index=0 if st.session_state.get("ALPACA_URL","https://paper-api.alpaca.markets/v2")=="https://paper-api.alpaca.markets/v2" else 1,key="base_url_input")

        # Update session state from inputs
        st.session_state["ALPACA_KEY"] = api_key_input
        st.session_state["ALPACA_SECRET"] = api_secret_input
        st.session_state["ALPACA_URL"] = base_url_input

        alpaca_connect_btn = st.button("🔗 Connect to Alpaca", use_container_width=True, key="alpaca_conn")
        if alpaca_connect_btn:
            if not api_key_input or not api_secret_input:
                st.error("Please enter both API Key and Secret")
            else:
                with st.spinner("Connecting to Alpaca…"):
                    client, account = init_alpaca(api_key_input, api_secret_input, base_url_input)
                    if client:
                        st.session_state["alpaca_client"] = client
                        st.session_state["alpaca_connected"] = True
                        # Convert account object to dict for storage
                        st.session_state["alpaca_account"] = {
                            "cash": float(account.cash) if account.cash else 0,
                            "portfolio_value": float(account.portfolio_value) if account.portfolio_value else 0,
                            "buying_power": float(account.buying_power) if account.buying_power else 0,
                            "equity": float(account.equity) if account.equity else 0,
                            "last_equity": float(account.last_equity) if account.last_equity else 0,
                            "daytrading_buying_power": float(account.daytrading_buying_power) if account.daytrading_buying_power else 0,
                        }
                        st.success("✅ Connected to Alpaca")
                        st.rerun()
                    else:
                        st.error(f"Connection failed: {account}")

        # Debug: print connection state
        print(f"Sidebar: alpaca_connected = {st.session_state.get('alpaca_connected', False)}")
        print(f"Sidebar: alpaca_client = {st.session_state.get('alpaca_client')}")

        if st.session_state.get("alpaca_connected", False):
            acc = st.session_state.get("alpaca_account", {})
            if acc:
                st.markdown(f"""<div style='background:#081a10;border:1px solid #00e676;border-radius:10px;padding:10px;margin-top:8px'>
                <div style='font-size:0.66em;color:#00e676'>✅ CONNECTED</div>
                <div style='font-size:0.78em;color:#c8c8f0;margin-top:4px'>Equity: <b style='color:#00e676'>${acc.get('equity',0):,.2f}</b></div>
                <div style='font-size:0.78em;color:#c8c8f0'>Cash: <b style='color:#ffd740'>${acc.get('cash',0):,.2f}</b></div>
                <div style='font-size:0.78em;color:#c8c8f0'>Buying Power: <b style='color:#a78bfa'>${acc.get('buying_power',0):,.2f}</b></div>
                </div>""", unsafe_allow_html=True)
            st.markdown("<div style='font-size:0.68em;color:#00e676;margin-top:6px'>🟢 Alpaca active</div>",unsafe_allow_html=True)

    st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#1a1a38,transparent);margin:12px 0'></div>",unsafe_allow_html=True)

    # Groq AI Section
    st.markdown("<div class='section-title'>Groq AI — Free</div>",unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.72em;color:#4040a0;margin-bottom:5px'>Free key at console.groq.com</div>",unsafe_allow_html=True)
    groq_key_raw = st.text_input("API Key",type="password",placeholder="gsk_...",label_visibility="collapsed")
    groq_key = groq_key_raw.strip() if groq_key_raw else ""
    if groq_key and groq_key != st.session_state["last_key"]:
        with st.spinner("Connecting…"):
            c, groq_err = init_groq(groq_key)
        if c:
            st.session_state["groq_client"] = c; st.session_state["last_key"] = groq_key
            st.success("✅ Connected")
        else:
            st.error(f"Connection failed: {groq_err}")
    elif st.session_state["groq_client"]:
        st.markdown("<div style='font-size:0.74em;color:#00e676'>✅ Groq AI active</div>",unsafe_allow_html=True)

    st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#1a1a38,transparent);margin:12px 0'></div>",unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Scan Settings</div>",unsafe_allow_html=True)
    selected_sectors = st.multiselect("Sectors",list(STOCK_UNIVERSE.keys()),default=["S&P 500 Core","High Risk / High Growth","Mega Cap Tech","Semiconductors"],label_visibility="collapsed")
    custom_ticker_input = st.text_input("Custom ticker","",placeholder="e.g. NVDA",label_visibility="collapsed")
    custom_ticker = custom_ticker_input.upper().strip() if custom_ticker_input else ""
    min_score = st.slider("Min score",0,100,50)
    run_scan_btn = st.button("🚀 Run Scan",use_container_width=True)

    st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#1a1a38,transparent);margin:12px 0'></div>",unsafe_allow_html=True)

    if st.session_state.active_ticker:
        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#1a1a38,transparent);margin:12px 0'></div>",unsafe_allow_html=True)
        s = st.session_state.active_score
        sc2 = "#00e676" if s and "BUY" in s.get("overall","") else ("#ff5252" if s and ("AVOID" in s.get("overall","") or "WEAK" in s.get("overall","")) else "#ffd740")
        st.markdown(f"""<div style='background:#0c0c1c;border:1px solid #1a1a38;border-radius:10px;padding:10px'>
        <div style='font-size:0.66em;color:#4040a0'>ACTIVE</div>
        <div style='font-weight:700;color:#c8c8f0'>{st.session_state.active_ticker}</div>
        <div style='font-size:0.78em;color:{sc2};font-weight:600;margin-top:2px'>{s.get("overall","") if s else ""} · {s.get("final_score","") if s else ""}/100</div>
        </div>""",unsafe_allow_html=True)

ai = st.session_state["groq_client"]

# ══════════════════════════════════════════════════════════════════════════════
# LIVE INDEXES BAR (always visible at top)
# ══════════════════════════════════════════════════════════════════════════════
with st.container():
    st.markdown("<div class='section-title'>Live Markets</div>",unsafe_allow_html=True)
    idx_data = fetch_all_indexes()
    if idx_data:
        idx_cols = st.columns(len(LIVE_INDEXES))
        for i, (name, ticker_sym) in enumerate(LIVE_INDEXES):
            d = idx_data.get(name, {})
            if not d:
                with idx_cols[i]:
                    st.markdown(f"""<div class='index-tile'><div class='index-name'>{name}</div><div class='index-val' style='font-size:1em;color:#3a3a5a'>N/A</div></div>""",unsafe_allow_html=True)
                continue
            chg = d["change_pct"]; chg_abs = d["change_abs"]
            up = chg >= 0; cc = "#00e676" if up else "#ff5252"; arrow = "▲" if up else "▼"
            tile_class = "index-tile-up" if up else "index-tile-down"
            # Special formatting for VIX, Yield
            val_str = f"{d['value']:,.2f}" if d['value'] < 100 else f"{d['value']:,.1f}"
            with idx_cols[i]:
                st.markdown(f"""<div class='index-tile {tile_class}'>
                <div class='index-name'>{name}</div>
                <div class='index-val'>{val_str}</div>
                <div class='index-chg' style='color:{cc}'>{arrow} {abs(chg):.2f}%</div>
                <div class='index-abs' style='color:{cc}'>{'+' if up else ''}{chg_abs:.2f}</div>
                </div>""",unsafe_allow_html=True)

st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:14px 0 20px 0'></div>",unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1,tab2,tab3,tab4,tab5,tab6,tab7,tab8,tab9 = st.tabs([
    "🔬  Analyse","📡  Scan","⚡  Risk","💼  Portfolio","📰  News","📈  Trading","📊  Fundamentals","🧠  Model","🎯  Conviction"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — ANALYSE
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    all_tickers = list(dict.fromkeys([t for tks in STOCK_UNIVERSE.values() for t in tks]))
    if custom_ticker: all_tickers.insert(0, custom_ticker)
    c_sel, c_btn = st.columns([3,1])
    with c_sel: sel_ticker = st.selectbox("Stock",all_tickers,label_visibility="visible")
    with c_btn:
        st.markdown("<div style='height:28px'></div>",unsafe_allow_html=True)
        analyse_btn = st.button("🔬 Analyse",use_container_width=True)

    lp = fetch_live_price(sel_ticker)
    if lp:
        lc = "#00e676" if lp["change_pct"]>0 else "#ff5252"; arrow = "▲" if lp["change_pct"]>0 else "▼"
        st.markdown(f"""<div style='display:flex;align-items:center;gap:16px;background:#0c0c1c;border:1px solid #1a1a38;border-radius:11px;padding:11px 17px;margin-bottom:12px'>
        <div class='live-badge'><div class='live-dot'></div>LIVE</div>
        <div style='font-size:1.5em;font-weight:800;color:#e2e2f0'>${lp['price']}</div>
        <div style='font-size:0.95em;color:{lc};font-weight:700'>{arrow} {abs(lp['change_pct'])}%</div>
        <div style='font-size:0.78em;color:#4040a0'>prev ${lp['prev_close']}</div>
        <div style='font-size:0.7em;color:#2a2a4a;margin-left:auto'>{datetime.now().strftime("%H:%M:%S")}</div>
        </div>""",unsafe_allow_html=True)

    if analyse_btn:
        with st.spinner(f"Analysing {sel_ticker}…"):
            df_a = fetch_data(sel_ticker); df_a = compute_indicators(df_a)
            ml_a = build_ml_signal(df_a); sc_a = compute_score(df_a,ml_a); en_a = calc_entry(df_a,sc_a,ml_a)
            st.session_state.update({"active_ticker":sel_ticker,"active_score":sc_a,"active_entry":en_a,"active_df":df_a,"active_ml":ml_a})

    if st.session_state.active_ticker and st.session_state.active_score:
        sc=st.session_state.active_score; en=st.session_state.active_entry; ml=st.session_state.active_ml; df_d=st.session_state.active_df; ticker=st.session_state.active_ticker
        st.markdown(f"""<div class='{signal_css(sc["overall"])}'>{sc["overall"]} — <b>{ticker}</b> &nbsp;|&nbsp; Score: {sc["final_score"]}/100</div>""",unsafe_allow_html=True)

        ct1,ct2,ct3,ct4,ct5 = st.columns(5)
        chart_tf = ct1.selectbox("Timeframe",["Daily","4H","1H","15 Min","5 Min","1 Min"],key="chart_tf")
        show_emas = ct2.checkbox("EMAs",True,key="ce")
        show_bb = ct3.checkbox("BB",True,key="cb")
        show_vwap = ct4.checkbox("VWAP",True,key="cv")
        show_ichi = ct5.checkbox("Ichimoku",False,key="ci")
        tf_map = {"Daily":"1d","4H":"4h","1H":"1h","15 Min":"15m","5 Min":"5m","1 Min":"1m"}
        interval = tf_map[chart_tf]
        chart_df = df_d if interval=="1d" else compute_indicators(fetch_intraday(ticker,interval))
        fig = build_chart(chart_df if not chart_df.empty else df_d, ticker, chart_tf, show_emas,show_bb,show_vwap,show_ichi)
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})

        c1,c2,c3 = st.columns(3)
        with c1:
            st.markdown("<div class='obs-card'>",unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Scores</div>",unsafe_allow_html=True)
            render_score_bar("Overall",sc["final_score"]); render_score_bar("Momentum",sc["momentum_score"])
            render_score_bar("Trend",sc["trend_score"]); render_score_bar("Mean Reversion",sc["mean_reversion_score"])
            st.markdown("</div>",unsafe_allow_html=True)
        with c2:
            st.markdown("<div class='obs-card'>",unsafe_allow_html=True)
            st.markdown("<div class='section-title'>ML Model · Calibrated</div>",unsafe_allow_html=True)
            mlc = score_color(ml.get("confidence",0))
            cal_badge = "<span style='font-size:9px;background:#003320;color:#00e676;padding:2px 6px;border-radius:4px;font-weight:700;margin-left:6px'>ISO CAL</span>" if ml.get("calibrated") else ""
            st.markdown(f"""<div style='text-align:center;padding:6px 0'>
            <div style='font-size:2em;font-weight:800;color:{mlc}'>{ml.get("confidence",0)}%{cal_badge}</div>
            <div style='font-size:0.68em;color:#4040a0;margin-top:2px'>Calibrated Bullish Probability</div>
            <div style='font-size:0.68em;color:#5050a0'>CI [{ml.get("ci_low",0)}% – {ml.get("ci_high",0)}%]</div>
            </div>""",unsafe_allow_html=True)
            render_kv("Signal",ml.get("signal","N/A"),mlc)
            render_kv("RF",f"{ml.get('rf_proba',0)}%")
            render_kv("GB",f"{ml.get('gb_proba',0)}%")
            render_kv("Raw (uncalibrated)",f"{ml.get('raw_proba',0)}%","#4040a0")
            # ── Ensemble disagreement bar
            dis = ml.get("disagreement", 0)
            ul  = ml.get("uncertainty_level","N/A")
            uc  = {"LOW":"#00e676","MEDIUM":"#ffd740","HIGH":"#ff9800","VERY HIGH":"#ff5252"}.get(ul,"#c8c8f0")
            dis_pct = min(dis, 100)
            st.markdown(f"""<div style='margin-top:8px'>
            <div style='display:flex;justify-content:space-between;font-size:0.7em;margin-bottom:3px'>
              <span style='color:#4040a0'>Ensemble Disagreement</span>
              <span style='color:{uc};font-weight:700'>{dis}% · {ul}</span>
            </div>
            <div style='background:#0c0c22;border-radius:4px;height:5px'>
              <div style='width:{dis_pct}%;height:5px;border-radius:4px;background:{uc}'></div>
            </div></div>""",unsafe_allow_html=True)
            # ── Brier score
            bs  = ml.get("brier_score"); bsr = ml.get("brier_raw")
            if bs is not None:
                improvement = round((bsr - bs) * 100, 1) if bsr is not None else 0
                bs_c = "#00e676" if bs < 0.15 else ("#ffd740" if bs < 0.20 else "#ff5252")
                imp_str = f" ↓{improvement}pp vs raw" if improvement > 0 else ""
                st.markdown(f"""<div style='display:flex;justify-content:space-between;font-size:0.7em;margin-top:6px;padding-top:6px;border-top:1px solid #1a1a38'>
                <span style='color:#4040a0'>Brier Score (cal fold)</span>
                <span style='color:{bs_c};font-weight:700'>{bs}<span style='color:#4040a0;font-weight:400'>{imp_str}</span></span>
                </div>""",unsafe_allow_html=True)
                st.markdown(f"""<div style='font-size:0.65em;color:#2a2a4a;margin-top:3px'>0=perfect · 0.25=uninformative</div>""",unsafe_allow_html=True)
            # ── Position size impact
            pen = ml.get("uncertainty_penalty",1.0)
            if pen < 1.0:
                st.markdown(f"""<div style='font-size:0.7em;color:#ff9800;margin-top:6px;padding:5px 8px;background:#200800;border-radius:6px;border-left:2px solid #ff9800'>
                ⚠ Size penalised {round((1-pen)*100)}% — {ul} uncertainty</div>""",unsafe_allow_html=True)
            st.markdown("</div>",unsafe_allow_html=True)
        with c3:
            st.markdown("<div class='obs-card'>",unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Trade Plan</div>",unsafe_allow_html=True)
            if en:
                vwap_z = compute_vwap_zones(df_d)
                render_kv("Entry",f"${en['price']}")
                render_kv("Stop Loss",f"${en['stop_loss']}","#ff5252")
                if vwap_z: render_kv("VWAP Zone",f"${vwap_z.get('lower1','N/A')}","#ffd740")
                render_kv("Target 1",f"${en['target_1']}","#69f0ae")
                render_kv("Target 2",f"${en['target_2']}","#00e676")
                rrc = "#00e676" if en['risk_reward']>=2 else("#ffd740" if en['risk_reward']>=1.5 else"#ff5252")
                render_kv("R/R",f"{en['risk_reward']}x",rrc)
                size_str = f"{en['position_size_pct']}%"
                if en.get("uncertainty_penalty",1.0) < 1.0:
                    size_str += f" <span style='color:#4040a0;font-size:0.85em'>(base {en.get('position_size_base','?')}%)</span>"
                render_kv("Size",size_str,"#a78bfa")
            st.markdown("</div>",unsafe_allow_html=True)

        st.markdown("<div class='section-title' style='margin-top:14px'>Indicators</div>",unsafe_allow_html=True)
        st.markdown("<div class='obs-card'>",unsafe_allow_html=True)
        row = df_d.iloc[-1] if not df_d.empty else {}
        def g(k): v=row.get(k,np.nan); return round(safe_float(v),2) if pd.notna(v) else None
        inds = [("RSI 14",g("RSI_14"),lambda x:"#ff5252" if x>70 else("#00e676" if x<30 else"#c8c8f0")),
                ("MACD",g("MACD_Hist"),lambda x:"#00e676" if x>0 else"#ff5252"),
                ("Stoch K",g("Stoch_K"),lambda x:"#ff5252" if x>80 else("#00e676" if x<20 else"#c8c8f0")),
                ("BB %",g("BB_Pct"),lambda x:"#00e676" if x<0.2 else("#ff5252" if x>0.8 else"#c8c8f0")),
                ("Z-Score",g("Z_Score"),lambda x:"#00e676" if x<-1.5 else("#ff5252" if x>1.5 else"#c8c8f0")),
                ("ADX",g("ADX"),lambda x:"#a78bfa" if x>30 else("#ffd740" if x>20 else"#c8c8f0")),
                ("Vol Ratio",g("Vol_Ratio"),lambda x:"#a78bfa" if x>2 else("#ffd740" if x>1.3 else"#c8c8f0")),
                ("VWAP",g("VWAP"),lambda x:"#ffd740"),
                ("HV Ratio",g("HV_Ratio"),lambda x:"#ff5252" if x>1.3 else("#00e676" if x<0.7 else"#c8c8f0")),
                ("Williams",g("Williams_R"),lambda x:"#00e676" if x<-80 else("#ff5252" if x>-20 else"#c8c8f0")),
                ("Vol 20d",g("Volatility_20"),lambda x:"#c8c8f0"),("RSI 7",g("RSI_7"),lambda x:"#ff5252" if x>70 else("#00e676" if x<30 else"#c8c8f0"))]
        ic = st.columns(6)
        for i,(label,val,cfn) in enumerate(inds):
            if val is not None:
                with ic[i%6]: st.markdown(f"""<div class='ind-chip'><span class='ic-label'>{label}</span><span class='ic-value' style='color:{cfn(val)}'>{val}</span></div>""",unsafe_allow_html=True)
        st.markdown("</div>",unsafe_allow_html=True)

        # ── Signal Attribution + Model Diagnostics (Phase 1 upgrade)
        fa1, fa2 = st.columns(2)

        with fa1:
            st.markdown("<div class='obs-card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Signal Attribution — Top Drivers</div>", unsafe_allow_html=True)
            top_f = ml.get("top_features", {})
            if top_f:
                max_imp = max(top_f.values()) if top_f else 1
                feat_labels = {
                    "RSI_14":"RSI (14d)","RSI_7":"RSI (7d)","MACD_Hist":"MACD Histogram",
                    "Stoch_K":"Stoch K","Stoch_D":"Stoch D","BB_Pct":"Bollinger %B",
                    "BB_Width":"Bollinger Width","MOM_10":"Momentum (10d)","ROC_10":"Rate of Change",
                    "Williams_R":"Williams %R","Vol_Ratio":"Volume Ratio","ATR_Pct":"ATR %",
                    "Z_Score":"Z-Score","HV_Ratio":"HV Ratio","Skewness_20":"Skewness",
                    "Kurtosis_20":"Kurtosis","ADX":"ADX","Above_200EMA":"Above 200 EMA",
                    "Near_Support":"Near Support","Near_Resistance":"Near Resistance",
                    "Engulfing":"Engulfing Pattern","Volatility_20":"20d Volatility","Volatility_5":"5d Volatility",
                }
                for fname, fimp in top_f.items():
                    bar_w = round((fimp / max_imp) * 100) if max_imp > 0 else 0
                    label = feat_labels.get(fname, fname)
                    pct   = round(fimp * 100, 1)
                    bar_c = "#7c6fff" if bar_w > 60 else ("#a78bfa" if bar_w > 30 else "#4040a0")
                    st.markdown(f"""<div style='margin:5px 0'>
                    <div style='display:flex;justify-content:space-between;font-size:0.75em;margin-bottom:2px'>
                      <span style='color:#c8c8f0'>{label}</span>
                      <span style='color:{bar_c};font-weight:700'>{pct}%</span>
                    </div>
                    <div style='background:#0c0c22;border-radius:4px;height:6px'>
                      <div style='width:{bar_w}%;height:6px;border-radius:4px;background:linear-gradient(90deg,{bar_c},{bar_c}88)'></div>
                    </div></div>""", unsafe_allow_html=True)
                st.markdown(f"<div style='font-size:0.65em;color:#2a2a4a;margin-top:8px'>RF global importances · KL divergence RF‖GB: {ml.get('kl_divergence','N/A')}</div>", unsafe_allow_html=True)
            else:
                st.info("Feature data unavailable.")
            st.markdown("</div>", unsafe_allow_html=True)

        with fa2:
            st.markdown("<div class='obs-card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Model Calibration Diagnostics</div>", unsafe_allow_html=True)
            # Calibration curve mini-chart
            cal_curve = ml.get("calibration_curve")
            if cal_curve:
                pred_vals = cal_curve["predicted"]
                act_vals  = cal_curve["actual"]
                fig_cal = go.Figure()
                fig_cal.add_trace(go.Scatter(
                    x=pred_vals, y=act_vals, mode="lines+markers",
                    name="Model", line=dict(color="#7c6fff", width=2),
                    marker=dict(size=6, color="#a78bfa"),
                ))
                fig_cal.add_trace(go.Scatter(
                    x=[0,1], y=[0,1], mode="lines",
                    name="Perfect", line=dict(color="#2a2a5a", width=1, dash="dash"),
                ))
                fig_cal.update_layout(
                    height=160, margin=dict(l=0,r=0,t=6,b=0),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#5050a0", size=10),
                    xaxis=dict(title="Predicted P", gridcolor="#0e0e28", range=[0,1]),
                    yaxis=dict(title="Empirical P", gridcolor="#0e0e28", range=[0,1]),
                    showlegend=False,
                )
                st.plotly_chart(fig_cal, use_container_width=True, config={"displayModeBar":False})
                st.markdown("<div style='font-size:0.65em;color:#2a2a4a;text-align:center'>Calibration curve — closer to diagonal = better</div>", unsafe_allow_html=True)
            else:
                st.info("Calibration curve: insufficient data.")
            # Brier scores
            bs = ml.get("brier_score"); bsr = ml.get("brier_raw")
            if bs is not None and bsr is not None:
                improvement = round((bsr - bs) * 100, 1)
                st.markdown(f"""<div style='display:flex;gap:12px;margin-top:10px'>
                <div style='flex:1;background:#0c0c22;border-radius:8px;padding:8px;text-align:center'>
                  <div style='font-size:0.65em;color:#4040a0'>Raw Brier</div>
                  <div style='font-size:1.1em;font-weight:700;color:#ff9800'>{bsr}</div>
                </div>
                <div style='flex:1;background:#0c0c22;border-radius:8px;padding:8px;text-align:center'>
                  <div style='font-size:0.65em;color:#4040a0'>Calibrated</div>
                  <div style='font-size:1.1em;font-weight:700;color:#00e676'>{bs}</div>
                </div>
                <div style='flex:1;background:#0c0c22;border-radius:8px;padding:8px;text-align:center'>
                  <div style='font-size:0.65em;color:#4040a0'>Improvement</div>
                  <div style='font-size:1.1em;font-weight:700;color:#a78bfa'>↓{improvement}pp</div>
                </div>
                </div>""", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:14px 0'></div>",unsafe_allow_html=True)
        ar1,ar2 = st.columns([3,1])
        with ar1: st.markdown("<div style='font-size:0.92em;font-weight:600;color:#c8c8f0'>🤖 AI Analysis</div>",unsafe_allow_html=True)
        with ar2: run_ai = st.button("Generate",use_container_width=True,key="gen_ai_s")
        if run_ai:
            if ai:
                news = fetch_ticker_news(ticker,5); nc = news_to_context(news)
                macro = fetch_all_indexes()
                prompt = f"""STOCK: {ticker} | {datetime.now().strftime('%Y-%m-%d %H:%M')}
LIVE: ${lp['price'] if lp else en.get('price','N/A')} ({lp['change_pct'] if lp else 'N/A'}% today)
SIGNAL: {sc['overall']} | SCORE: {sc['final_score']}/100 | ML: {ml['confidence']}% bullish
Entry=${en.get('price','N/A')} Stop=${en.get('stop_loss','N/A')} T2=${en.get('target_2','N/A')} RR={en.get('risk_reward','N/A')}x
RSI={g('RSI_14')} MACD={g('MACD_Hist')} ADX={g('ADX')} BB%={g('BB_Pct')} Z={g('Z_Score')}
VIX:{macro.get('VIX',{}).get('value','N/A')} SPX:{macro.get('S&P 500',{}).get('change_pct','N/A')}%
News:\n{nc}
**VERDICT** **NEWS IMPACT** **TREND** **TRADE PLAN** **RISKS** **BOTTOM LINE**"""
                with st.spinner("…"): result = groq_ask(ai,prompt)
                render_ai_box(f"OBSIDIAN AI — {ticker}",result)
            else: st.info("Enter Groq key in sidebar.")

        q1,q2 = st.columns([4,1])
        with q1: sq = st.text_input("Ask",placeholder=f"Is {ticker} a good entry right now?",label_visibility="collapsed",key="sq")
        with q2: ask_q = st.button("Ask",use_container_width=True,key="ask_sq_btn")
        if ask_q and sq:
            if ai:
                news = fetch_ticker_news(ticker,5); nc = news_to_context(news)
                prompt = f"Stock:{ticker} Score:{sc['final_score']}/100 ML:{ml['confidence']}% Price:${en.get('price','N/A')} Stop:${en.get('stop_loss','N/A')}\nNews:\n{nc}\nQ:{sq}\nAnswer directly."
                with st.spinner("…"): result = groq_ask(ai,prompt)
                render_ai_box("OBSIDIAN AI",result)
            else: st.warning("Enter Groq key.")
    else:
        st.markdown("""<div class='obs-card' style='text-align:center;padding:44px'><div style='font-size:1.8em;margin-bottom:8px'>🔬</div><div style='color:#4040a0'>Select a stock and click Analyse.</div></div>""",unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SCAN
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    if run_scan_btn:
        scan_tickers = list(dict.fromkeys([t for sec in selected_sectors for t in STOCK_UNIVERSE.get(sec,[])]))
        if custom_ticker: scan_tickers.insert(0,custom_ticker)
        if scan_tickers:
            with st.spinner("Scanning…"):
                rdf = run_scan(scan_tickers,min_score)
            st.session_state["last_scan"]=rdf; st.session_state["last_scan_sectors"]=selected_sectors
    rdf = st.session_state.get("last_scan",pd.DataFrame())

    if not rdf.empty:
        buy_ct=int(rdf["Signal"].str.contains("BUY").sum()); avoid_ct=int(rdf["Signal"].str.contains("AVOID|WEAK").sum())
        sc_c = st.columns(4)
        for i,(lbl,val,col) in enumerate([("Stocks",len(rdf),"#a78bfa"),("Buy Signals",buy_ct,"#00e676"),("Avoid",avoid_ct,"#ff5252"),("Avg Score",round(safe_float(rdf["Score"].mean()),1),"#ffd740")]):
            with sc_c[i]: st.markdown(f"""<div class='metric-tile'><div class='mt-label'>{lbl}</div><div class='mt-value' style='color:{col}'>{val}</div></div>""",unsafe_allow_html=True)
        st.markdown("<div style='height:10px'></div>",unsafe_allow_html=True)
        for _,r in rdf.iterrows():
            sig=str(r["Signal"])
            if "BUY" in sig: sc2,sb="#00e676","#011008"
            elif "AVOID" in sig or "WEAK" in sig: sc2,sb="#ff5252","#100101"
            else: sc2,sb="#ffd740","#100e00"
            st.markdown(f"""<div class='scan-row' style='border-color:{sc2}33'>
            <span style='color:{sc2};font-weight:700;font-size:1em;min-width:62px'>{r['Ticker']}</span>
            <span style='background:{sb};border:1px solid {sc2}44;border-radius:16px;padding:2px 10px;font-size:0.74em;font-weight:600;color:{sc2}'>{sig}</span>
            <span style='font-size:0.79em'><span style='color:#4040a0'>Score </span><span style='color:{score_color(r["Score"])};font-weight:700'>{r['Score']}</span></span>
            <span style='font-size:0.79em'><span style='color:#4040a0'>ML </span><span style='color:#a78bfa;font-weight:600'>{r['ML %']}%</span></span>
            <span style='font-size:0.79em;color:#c8c8f0;font-weight:600'>${r['Price']}</span>
            <span style='font-size:0.79em'><span style='color:#4040a0'>Stop </span><span style='color:#ff5252'>${r['Stop']}</span></span>
            <span style='font-size:0.79em'><span style='color:#4040a0'>T2 </span><span style='color:#00e676'>${r['Target 2']}</span></span>
            <span style='font-size:0.79em'><span style='color:#4040a0'>R/R </span><span style='color:#a78bfa'>{r['R/R']}x</span></span>
            </div>""",unsafe_allow_html=True)
        with st.expander("📊 Full Table"): st.dataframe(rdf,use_container_width=True)
        scanned_secs = st.session_state.get("last_scan_sectors",selected_sectors)
        if scanned_secs and ai:
            st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:14px 0'></div>",unsafe_allow_html=True)
            bc1,bc2 = st.columns([2,1])
            with bc1: sec_sel = st.selectbox("AI Sector Brief:",scanned_secs,key="sec_brief_sel")
            with bc2:
                st.markdown("<div style='height:28px'></div>",unsafe_allow_html=True)
                if st.button("🤖 Generate",use_container_width=True,key="gen_sec_btn"):
                    sec_rdf = rdf[rdf["Ticker"].isin(STOCK_UNIVERSE.get(sec_sel,[]))]
                    if not sec_rdf.empty:
                        top5 = sec_rdf.head(5)[["Ticker","Signal","Score","ML %","Price","Stop","Target 2","R/R"]].to_string(index=False)
                        macro = fetch_all_indexes(); news = fetch_all_market_news()[:5]; nc = news_to_context(news)
                        prompt = f"Sector:{sec_sel}|Top5:\n{top5}\nVIX:{macro.get('VIX',{}).get('value','N/A')} SPX:{macro.get('S&P 500',{}).get('change_pct','N/A')}%\nNews:\n{nc}\n**SECTOR HEALTH**|**BEST SETUP**|**NEWS IMPACT**|**RISKS**|**SIZING**"
                        with st.spinner("…"): result = groq_ask(ai,prompt)
                        render_ai_box(f"{sec_sel.upper()} — BRIEF",result)
    else:
        st.markdown("""<div class='obs-card' style='text-align:center;padding:44px'><div style='font-size:1.8em;margin-bottom:8px'>📡</div><div style='color:#4040a0'>Select sectors in the sidebar and click 🚀 Run Scan.</div></div>""",unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — RISK PROFILES
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    for pname,profile in RISK_PROFILES.items():
        st.markdown(f"""<div style='background:{profile["bg"]};border:1px solid {profile["border"]}44;border-radius:12px;padding:14px 18px;margin:7px 0'>
        <div style='font-weight:700;color:{profile["text"]};font-size:0.95em'>{pname}</div>
        <div style='font-size:0.76em;color:#4040a0;margin-top:3px'>{profile["description"]}</div>
        </div>""",unsafe_allow_html=True)
        ca,cb,_ = st.columns([1,1,3])
        if ca.button("Scan",key=f"scan_{pname}",use_container_width=True):
            with st.spinner("…"): rdf_p = run_scan(profile["tickers"],min_score)
            st.session_state[f"rdf_{pname}"] = rdf_p
        if cb.button("🤖 Brief",key=f"ai_{pname}",use_container_width=True):
            rdf_p = st.session_state.get(f"rdf_{pname}",pd.DataFrame())
            if rdf_p.empty:
                with st.spinner("…"): rdf_p = run_scan(profile["tickers"],0)
                st.session_state[f"rdf_{pname}"] = rdf_p
            if not rdf_p.empty and ai:
                top5 = rdf_p.head(5)[["Ticker","Signal","Score","Price","Stop","Target 2","R/R"]].to_string(index=False)
                macro = fetch_all_indexes(); news = fetch_all_market_news()[:5]; nc = news_to_context(news)
                prompt = f"Risk:{pname}|VIX:{macro.get('VIX',{}).get('value','N/A')}|Top5:\n{top5}\nNews:\n{nc}\n**BEST PICK+entry/stop**|**RIGHT TIMING?**|**SIZING**|**STOP MANAGEMENT**|**EXIT PLAN**"
                with st.spinner("…"): result = groq_ask(ai,prompt)
                render_ai_box(f"{pname} — BRIEF",result)
            elif not ai: st.warning("Enter Groq key.")
        rdf_s = st.session_state.get(f"rdf_{pname}",pd.DataFrame())
        if not rdf_s.empty:
            for _,r in rdf_s.head(6).iterrows():
                sig=str(r["Signal"]); sc2="#00e676" if "BUY" in sig else("#ff5252" if "AVOID" in sig or "WEAK" in sig else"#ffd740")
                st.markdown(f"""<div style='background:#0c0c1c;border:1px solid #1a1a38;border-radius:9px;padding:8px 13px;margin:3px 0;display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;font-size:0.8em'>
                <span style='color:{sc2};font-weight:700'>{r['Ticker']}</span><span style='color:#5050a0'>{sig}</span>
                <span style='color:{score_color(r["Score"])}'>{r["Score"]}</span><span style='color:#c8c8f0'>${r['Price']}</span>
                <span style='color:#ff5252'>Stop${r['Stop']}</span><span style='color:#00e676'>T2${r['Target 2']}</span>
                <span style='color:#a78bfa'>{r['R/R']}x</span></div>""",unsafe_allow_html=True)
        st.markdown("<div style='height:5px'></div>",unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — PORTFOLIO (enhanced)
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div style='font-size:0.95em;font-weight:700;color:#c8c8f0;margin-bottom:3px'>My Portfolio</div>",unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.78em;color:#4040a0;margin-bottom:12px'>Track holdings · Get AI entry/exit decisions · Portfolio risk analytics · New position suggestions</div>",unsafe_allow_html=True)

    # Risk level selector
    port_risk_col1,port_risk_col2 = st.columns([2,2])
    with port_risk_col1:
        portfolio_risk_level = st.select_slider("Portfolio Risk Level",options=["Conservative","Moderate","Aggressive","Very Aggressive"],value="Moderate")
    with port_risk_col2:
        port_account_size = st.number_input("Account Size ($)",min_value=1000.0,value=25000.0,step=1000.0,key="port_acc_size")

    risk_config = {
        "Conservative":{"max_single_pos":0.05,"max_sector":0.20,"target_beta":0.7,"color":"#7c6fff","desc":"Max 5% per position, 20% per sector, target beta < 0.7"},
        "Moderate":{"max_single_pos":0.08,"max_sector":0.30,"target_beta":1.0,"color":"#ffd740","desc":"Max 8% per position, 30% per sector, target beta ~1.0"},
        "Aggressive":{"max_single_pos":0.12,"max_sector":0.40,"target_beta":1.3,"color":"#ff9800","desc":"Max 12% per position, 40% per sector, target beta ~1.3"},
        "Very Aggressive":{"max_single_pos":0.20,"max_sector":0.60,"target_beta":1.8,"color":"#ff5252","desc":"Max 20% per position, high concentration allowed"},
    }
    rc = risk_config[portfolio_risk_level]
    st.markdown(f"""<div style='background:#0c0c1c;border:1px solid {rc["color"]}44;border-radius:10px;padding:10px 14px;margin-bottom:12px;display:flex;align-items:center;gap:10px'>
    <span style='background:{rc["color"]}22;border:1px solid {rc["color"]}66;border-radius:14px;padding:2px 10px;font-size:0.75em;font-weight:700;color:{rc["color"]}'>{portfolio_risk_level}</span>
    <span style='font-size:0.78em;color:#5050a0'>{rc["desc"]}</span>
    </div>""",unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════════
    # PORTFOLIO MAKER — Conviction-Scored, Forward-Looking
    # ══════════════════════════════════════════════════════════════════════════════
    st.markdown("""<div style='background:linear-gradient(135deg,#0a0a1e,#12123a);border:1px solid #2a2a5a;border-radius:12px;padding:16px 22px;margin-bottom:16px'>
      <div style='font-size:1.15em;font-weight:800;color:#e0e0ff'>🛠️ Portfolio Builder</div>
      <div style='color:#5050a0;font-size:0.8em;margin-top:3px'>Tells us who you are and what you believe → AI picks a diverse universe → Conviction engine scores every stock with real data</div>
    </div>""", unsafe_allow_html=True)

    for k, v in {"pm_step":1,"pm_answers":{},"pm_tickers":[],"pm_conviction_results":[],"pm_ai_summary":""}.items():
        if k not in st.session_state: st.session_state[k] = v

    pm_step = st.session_state["pm_step"]

    # ────────────────────────────────────────────────────────────────────────────
    # STEP 1 — Questionnaire
    # ────────────────────────────────────────────────────────────────────────────
    if pm_step == 1:
        st.markdown("""<div style='background:#080818;border:1px solid #1a1a3a;border-radius:10px;padding:16px 20px;margin-bottom:10px'>
        <div style='font-size:0.85em;font-weight:700;color:#a78bfa;margin-bottom:12px'>Section 1 — Your Situation</div>""", unsafe_allow_html=True)
        s1c1, s1c2, s1c3 = st.columns(3)
        with s1c1:
            pm_age        = st.selectbox("Age group", ["18-25","26-35","36-45","46-55","56+"], index=1, key="pm_q_age")
            pm_horizon    = st.selectbox("Time horizon", ["< 6 months","6–18 months","1–3 years","3–10 years","10+ years"], index=3, key="pm_q_horizon")
        with s1c2:
            pm_acct       = st.number_input("Portfolio size ($)", min_value=1000.0, value=25000.0, step=5000.0, key="pm_q_acct")
            pm_monthly    = st.selectbox("Monthly new capital to deploy", ["None","< $500","$500–$2K","$2K–$5K","$5K+"], index=0, key="pm_q_monthly")
        with s1c3:
            pm_existing   = st.selectbox("Your biggest current exposure", ["No current positions","Heavy in US Tech","Heavy in Energy","Heavy in Financials","Balanced / Mixed","Mostly cash","International-heavy"], index=0, key="pm_q_existing")
            pm_drawdown   = st.selectbox("Max loss you could stomach", ["-5% (very conservative)","-15% (conservative)","-25% (moderate)","-40% (aggressive)","-60%+ (very aggressive)"], index=2, key="pm_q_drawdown")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("""<div style='background:#080818;border:1px solid #1a1a3a;border-radius:10px;padding:16px 20px;margin-bottom:10px'>
        <div style='font-size:0.85em;font-weight:700;color:#a78bfa;margin-bottom:12px'>Section 2 — What You Believe (this is what makes your portfolio unique)</div>""", unsafe_allow_html=True)
        s2c1, s2c2 = st.columns(2)
        with s2c1:
            pm_macro      = st.selectbox("What macro environment do you think we're heading into?",
                ["Soft landing — steady growth, rates normalizing",
                 "Risk-on bull run — economy accelerating",
                 "Mild recession — defensive rotation makes sense",
                 "Stagflation — inflation stays high, growth slows",
                 "Volatile / uncertain — I want resilience",
                 "Rate-cut driven rally — growth + rate-sensitive assets"], index=0, key="pm_q_macro")
            pm_theme      = st.selectbox("Which megatrend do you have the most conviction in?",
                ["AI & semiconductor infrastructure (NVDA, AVGO, TSM, ARM)",
                 "AI software & agents (CRM, NOW, MSFT, PLTR, SNOW)",
                 "Energy transition & cleantech (ENPH, FSLR, NEE, CEG, VST)",
                 "Healthcare innovation & GLP-1 (LLY, NVO, ISRG, DXCM)",
                 "Defense & geopolitics (LMT, RTX, NOC, PLTR, KTOS)",
                 "Deglobalization & US reshoring (CAT, URI, VMC, NEM, FCX)",
                 "Financial innovation & fintech (V, MA, NU, AFRM, SOFI, COIN)",
                 "Consumer resilience (AMZN, BKNG, COST, LULU, CELH)",
                 "International emerging markets (MELI, SE, GRAB, BABA, JD)",
                 "I don't have a strong theme — diversify broadly"], index=0, key="pm_q_theme")
        with s2c2:
            pm_avoid_theme = st.selectbox("Which area are you most skeptical of / want to avoid?",
                ["Speculative small-caps / meme stocks",
                 "Crypto-linked equities",
                 "China / Chinese ADRs",
                 "Highly leveraged companies",
                 "Unprofitable growth companies",
                 "Commodity-sensitive / cyclical stocks",
                 "Traditional banks and insurance",
                 "Nothing specific — open to everything"], index=0, key="pm_q_avoid")
            pm_catalyst    = st.selectbox("What near-term catalyst are you positioning for?",
                ["Fed rate cuts boosting growth stocks",
                 "AI earnings season — capex and adoption data",
                 "Geopolitical tensions — defense and energy",
                 "Consumer spending data — retail & discretionary",
                 "Drug approval pipeline — biotech & pharma",
                 "No specific catalyst — longer-term compounders only",
                 "Earnings revision upgrades — positive estimate momentum"], index=0, key="pm_q_catalyst")
        pm_risk_fear  = st.selectbox("What risk keeps you up at night?",
            ["Fed policy mistake — rates stay too high too long",
             "AI valuation bubble — multiples compress",
             "China conflict — supply chain and market shock",
             "Recession — earnings collapse across the board",
             "Inflation re-acceleration — rates go higher again",
             "Geopolitical black swan — energy shock",
             "I'm not particularly worried — risk-on"], index=0, key="pm_q_fear")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("""<div style='background:#080818;border:1px solid #1a1a3a;border-radius:10px;padding:16px 20px;margin-bottom:14px'>
        <div style='font-size:0.85em;font-weight:700;color:#a78bfa;margin-bottom:12px'>Section 3 — Style & Constraints</div>""", unsafe_allow_html=True)
        s3c1, s3c2, s3c3 = st.columns(3)
        with s3c1:
            pm_style      = st.selectbox("Investment style", ["Growth at any price","Quality growth (profitable, growing)","Value + dividend income","Momentum (recent breakouts)","Blend — mix of all"], index=1, key="pm_q_style")
        with s3c2:
            pm_cap        = st.selectbox("Market cap preference", ["Mega-cap only (>$100B)","Large cap ($10B–$100B)","Mix of large + mid cap","Mid & small cap (higher risk)","No preference"], index=2, key="pm_q_cap")
        with s3c3:
            pm_geo        = st.selectbox("Geographic exposure", ["US only","Mostly US (< 15% international)","US + some international (15–30%)","Truly global (30%+ international)"], index=1, key="pm_q_geo")
        pm_n_holdings = st.selectbox("Number of holdings", ["5–7 (high conviction, concentrated)","8–12 (focused)","12–18 (diversified)","18–25 (very diversified)"], index=1, key="pm_q_n")
        pm_exclude    = st.multiselect("Any tickers to explicitly exclude?", ["META","TSLA","NVDA","AMZN","AAPL","MSFT","GOOGL","XOM","COIN","PLTR"], key="pm_q_exclude")
        st.markdown("</div>", unsafe_allow_html=True)

        if st.button("🎯  Build My Conviction Portfolio", use_container_width=True, key="pm_build_btn", type="primary"):
            if not ai:
                st.info("Enter Groq API key in the sidebar first.")
            else:
                st.session_state["pm_answers"] = {
                    "age": pm_age, "horizon": pm_horizon, "acct": pm_acct,
                    "monthly": pm_monthly, "existing": pm_existing, "drawdown": pm_drawdown,
                    "macro": pm_macro, "theme": pm_theme, "avoid_theme": pm_avoid_theme,
                    "catalyst": pm_catalyst, "risk_fear": pm_risk_fear,
                    "style": pm_style, "cap": pm_cap, "geo": pm_geo,
                    "n_holdings": pm_n_holdings, "exclude": pm_exclude,
                    "risk_level": portfolio_risk_level, "acct_size": port_account_size,
                }
                st.session_state["pm_step"] = 2
                st.session_state["pm_tickers"] = []
                st.session_state["pm_conviction_results"] = []
                st.rerun()

    # ────────────────────────────────────────────────────────────────────────────
    # STEP 2 — AI picks tickers + Conviction engine scores them
    # ────────────────────────────────────────────────────────────────────────────
    elif pm_step == 2:
        ans = st.session_state["pm_answers"]
        n_map = {"5–7 (high conviction, concentrated)":(5,7),"8–12 (focused)":(8,12),"12–18 (diversified)":(12,18),"18–25 (very diversified)":(18,25)}
        min_h, max_h = n_map.get(ans.get("n_holdings","8–12 (focused)"), (8,12))
        exclude_str = ", ".join(ans.get("exclude",[])) if ans.get("exclude") else "none"
        macro_ctx = fetch_all_indexes()
        vix_val = macro_ctx.get("VIX",{}).get("value","N/A")
        sp_chg  = macro_ctx.get("S&P 500",{}).get("change_pct","N/A")

        ticker_prompt = f"""You are an institutional portfolio strategist. Based on this investor's profile, select {min_h}–{max_h} specific stock tickers that form a coherent, diversified portfolio. Avoid defaulting to the obvious mega-cap tech list — think carefully about the investor's specific beliefs, macro view, and theme conviction.

INVESTOR PROFILE:
Age: {ans['age']} | Time horizon: {ans['horizon']} | Portfolio size: ${ans['acct']:,.0f}
Max drawdown tolerance: {ans['drawdown']}
Existing biggest exposure (do NOT overweight this further): {ans['existing']}

BELIEFS & CONVICTIONS:
Macro outlook: {ans['macro']}
Highest-conviction megatrend: {ans['theme']}
Area to avoid/skeptical of: {ans['avoid_theme']}
Near-term catalyst positioning for: {ans['catalyst']}
Biggest fear / risk to hedge: {ans['risk_fear']}

STYLE & CONSTRAINTS:
Investment style: {ans['style']}
Market cap preference: {ans['cap']}
Geographic preference: {ans['geo']}
Risk level: {ans['risk_level']}
Explicitly excluded tickers: {exclude_str}

MARKET CONTEXT:
VIX: {vix_val} | S&P 500 today: {sp_chg}%

RULES:
1. Select {min_h}–{max_h} tickers that genuinely reflect THIS investor's specific macro view and theme — not just AAPL/MSFT/NVDA/GOOGL by default
2. Ensure sector diversification — no more than 35% in any one sector
3. If the investor said they're already heavy in a sector, underweight or avoid it
4. Include at least one defensive/hedge position given their stated risk fear
5. If international exposure is wanted, include at least 1-2 ADRs or ETFs
6. Explicitly excluded tickers must not appear
7. Each ticker must be a real, liquid US-listed stock or ETF (not OTC, not tiny micro-cap)

Respond with ONLY a comma-separated list of tickers, nothing else. Example: NVDA,MSFT,LLY,V,BKNG,VST,LMT,NVO,MELI,CEG"""

        with st.spinner("Step 1/3 — AI selecting your personalised ticker universe…"):
            try:
                raw_tickers = groq_ask(ai, ticker_prompt, max_tokens=200)
                import re as _re
                tickers_raw = [t.strip().upper() for t in _re.split(r"[,\s\n]+", raw_tickers) if _re.match(r'^[A-Z]{1,5}$', t.strip())]
                tickers_raw = list(dict.fromkeys(tickers_raw))[:max_h]  # dedupe, cap
                st.session_state["pm_tickers"] = tickers_raw
            except Exception as e:
                st.error(f"AI ticker selection failed: {e}")
                st.session_state["pm_step"] = 1
                st.rerun()

        tickers = st.session_state["pm_tickers"]
        if not tickers:
            st.error("No valid tickers returned. Please try again.")
            if st.button("← Back", key="pm_back_notickers"):
                st.session_state["pm_step"] = 1; st.rerun()
        else:
            results = []
            prog = st.progress(0, text="Step 2/3 — Running Conviction Engine on each stock…")
            for i, tkr in enumerate(tickers):
                prog.progress((i+1)/len(tickers), text=f"Analysing {tkr} ({i+1}/{len(tickers)})…")
                try:
                    df_t = fetch_data(tkr, period="6mo")
                    if df_t is None or df_t.empty: raise ValueError("no data")
                    df_t = compute_indicators(df_t)
                    lp_t = fetch_live_price(tkr) or {"price":0,"change_pct":0}

                    # Tech score
                    tech_s = 50
                    try:
                        row_t = df_t.iloc[-1]
                        earned, tot = 0, 0
                        for cond, pts in [
                            (row_t.get("Close",0)>row_t.get("EMA_20",0),10),(row_t.get("EMA_20",0)>row_t.get("EMA_50",0),8),
                            (50<row_t.get("RSI_14",50)<75,8),(row_t.get("MACD_Hist",0)>0,8),
                            (row_t.get("ADX",0)>25,7),(row_t.get("Close",0)>row_t.get("BB_Middle",0),6),
                            (row_t.get("Vol_Ratio",1)>1.2,5),(row_t.get("Stoch_K",50)>40,5),
                        ]:
                            if cond: earned += pts
                            tot += pts
                        tech_s = int((earned/tot)*100) if tot > 0 else 50
                    except: pass

                    ml_t = {}
                    try: ml_t = build_ml_signal(df_t)
                    except: ml_t = {"confidence":50,"proba":0.5,"disagreement":20,"uncertainty_level":"Medium"}

                    t_obj = yf.Ticker(tkr)
                    info_t = t_obj.info or {}
                    f_s = 50
                    for cond, pts in [
                        (0<safe_float(info_t.get("forwardPE",0))<25, 8),(safe_float(info_t.get("forwardPE",0))>50,-8),
                        (0<safe_float(info_t.get("priceToSalesTrailing12Months",0))<5, 6),
                        (safe_float(info_t.get("grossMargins",0))>0.40, 8),(safe_float(info_t.get("grossMargins",0))<0.15,-6),
                        (safe_float(info_t.get("profitMargins",0))>0.10, 6),(safe_float(info_t.get("profitMargins",0))<0,-8),
                        (safe_float(info_t.get("debtToEquity",0))<50, 5),(safe_float(info_t.get("debtToEquity",0))>200,-8),
                        (safe_float(info_t.get("returnOnEquity",0))>0.15, 7),(safe_float(info_t.get("returnOnEquity",0))<0,-6),
                        (safe_float(info_t.get("revenueGrowth",0))>0.15, 8),(safe_float(info_t.get("revenueGrowth",0))<0,-5),
                    ]:
                        if cond: f_s += pts
                    fund_s = int(np.clip(f_s, 0, 100))

                    fwd_t = compute_forward_indicators({"info": info_t, "income_stmt": pd.DataFrame(),
                                                        "cash_flow": pd.DataFrame(), "eps_trend": None, "calendar": None})
                    try:
                        fwd_t["income_stmt"] = getattr(t_obj, 'financials', pd.DataFrame())
                        fwd_t["cash_flow"]   = getattr(t_obj, 'cashflow', pd.DataFrame())
                        fwd_t = compute_forward_indicators({"info": info_t,
                                                            "income_stmt": getattr(t_obj,'financials',pd.DataFrame()),
                                                            "cash_flow": getattr(t_obj,'cashflow',pd.DataFrame()),
                                                            "eps_trend": getattr(t_obj,'eps_trend',None),
                                                            "calendar": getattr(t_obj,'calendar',None)})
                    except: pass

                    news_t_raw = []
                    try:
                        for n in (t_obj.news or [])[:15]:
                            news_t_raw.append({"title": n.get("content",{}).get("title","") if isinstance(n.get("content"),dict) else n.get("title",""), "summary":""})
                    except: pass
                    news_t = compute_news_conviction_score(news_t_raw)

                    cv_t = compute_conviction(tech_s, ml_t, fund_s, fwd_t, news_t)

                    results.append({
                        "ticker": tkr, "conviction": cv_t, "tech_score": tech_s,
                        "fund_score": fund_s, "forward": fwd_t, "news": news_t,
                        "lp": lp_t, "ml": ml_t,
                        "name": info_t.get("longName", tkr),
                        "sector": info_t.get("sector","N/A"),
                        "pe": safe_float(info_t.get("forwardPE",0)),
                        "rev_growth": safe_float(info_t.get("revenueGrowth",0)),
                        "profit_margin": safe_float(info_t.get("profitMargins",0)),
                        "mktcap": safe_float(info_t.get("marketCap",0)),
                    })
                except Exception as ex:
                    results.append({"ticker": tkr, "conviction": {"conviction":50,"verdict":"HOLD","verdict_color":"#ffd740",
                                    "tech_score":50,"fund_score":50,"forward_score":50,"news_score":50,"ci_low":40,"ci_high":60},
                                    "lp":{"price":0,"change_pct":0},"name":tkr,"sector":"N/A","error":str(ex)})

            # Sort by conviction score descending
            results.sort(key=lambda x: x["conviction"]["conviction"], reverse=True)
            st.session_state["pm_conviction_results"] = results

            # Overall AI portfolio summary
            prog.progress(1.0, text="Step 3/3 — AI writing portfolio rationale…")
            try:
                top_stocks = "; ".join([f"{r['ticker']} (conviction {r['conviction']['conviction']}/100, {r['conviction']['verdict']})" for r in results[:8]])
                summary_prompt = f"""Write a concise 4-paragraph institutional portfolio summary for this investor:

Investor: {ans['age']}, ${ans['acct']:,.0f} portfolio, {ans['horizon']} horizon, {ans['risk_level']} risk
Macro view: {ans['macro']}
Megatrend conviction: {ans['theme']}
Catalyst positioning: {ans['catalyst']}

Top-scored positions by conviction engine:
{top_stocks}

Write:
1. **Portfolio Thesis** — why this combination of stocks fits the investor's specific macro and theme views (2-3 sentences)
2. **Top Positions Rationale** — why the top 3 stocks scored highest and what the catalysts are
3. **Risk Management** — what could go wrong and how this portfolio hedges the stated fear ({ans['risk_fear']})
4. **Suggested Allocation** — approximate % weights for the top 8 positions based on conviction rank (highest conviction = highest weight, no single position over {rc['max_single_pos']*100:.0f}%)

Be direct and institutional. No generic disclaimers."""
                st.session_state["pm_ai_summary"] = groq_ask(ai, summary_prompt, max_tokens=900)
            except Exception as e:
                st.session_state["pm_ai_summary"] = f"Summary unavailable: {e}"

            st.session_state["pm_step"] = 3
            st.rerun()

    # ────────────────────────────────────────────────────────────────────────────
    # STEP 3 — Results
    # ────────────────────────────────────────────────────────────────────────────
    elif pm_step == 3:
        results = st.session_state.get("pm_conviction_results", [])
        ans = st.session_state.get("pm_answers", {})
        acct_size = safe_float(ans.get("acct", 25000))

        col_hdr, col_reset = st.columns([5,1])
        with col_reset:
            if st.button("🔄 Rebuild", key="pm_reset_btn", use_container_width=True):
                st.session_state["pm_step"] = 1
                st.session_state["pm_conviction_results"] = []
                st.rerun()

        buys  = [r for r in results if r["conviction"]["verdict"] in ("STRONG BUY","BUY")]
        holds = [r for r in results if r["conviction"]["verdict"] == "HOLD"]
        avoids= [r for r in results if r["conviction"]["verdict"] in ("SELL","STRONG SELL")]

        # ── Compute suggested allocations based on conviction weight
        # Higher conviction → higher weight; SELL positions get 0 allocation
        investable = [r for r in results if r["conviction"]["verdict"] in ("STRONG BUY","BUY","HOLD")]
        total_conv = sum(r["conviction"]["conviction"] for r in investable) or 1
        for r in results:
            if r["conviction"]["verdict"] in ("STRONG BUY","BUY","HOLD"):
                r["alloc_pct"] = round(r["conviction"]["conviction"] / total_conv * 100, 1)
                r["alloc_usd"] = round(r["alloc_pct"] / 100 * acct_size, 0)
            else:
                r["alloc_pct"] = 0.0
                r["alloc_usd"] = 0.0

        # ── TOP ROW: summary stats + pie chart
        st.markdown("<br>", unsafe_allow_html=True)
        top_left, top_right = st.columns([3, 2])

        with top_left:
            # Verdict summary cards
            vc_data = [
                ("STRONG BUY + BUY", len(buys), "#00e676"),
                ("HOLD", len(holds), "#ffd740"),
                ("AVOID / SELL", len(avoids), "#ff5252"),
            ]
            vc_cols = st.columns(3)
            for ci, (lbl, cnt, col) in enumerate(vc_data):
                with vc_cols[ci]:
                    st.markdown(f"<div style='background:#0a0a20;border:1px solid {col}33;border-radius:10px;padding:14px;text-align:center'>"
                                f"<div style='font-size:2em;font-weight:900;color:{col}'>{cnt}</div>"
                                f"<div style='font-size:0.65em;color:#4040a0;text-transform:uppercase;letter-spacing:.08em;margin-top:2px'>{lbl}</div>"
                                f"</div>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Portfolio summary strip
            avg_cv = round(sum(r["conviction"]["conviction"] for r in results) / max(len(results),1))
            top3   = ", ".join([r["ticker"] for r in buys[:3]])
            st.markdown(
                f"<div style='background:#0a0a1e;border:1px solid #2a2a5a;border-radius:10px;padding:14px 18px'>"
                f"<div style='display:flex;gap:24px;flex-wrap:wrap'>"
                f"<div><div style='font-size:0.6em;color:#3a3a6a;text-transform:uppercase'>Avg Conviction</div><div style='font-size:1.5em;font-weight:900;color:#a78bfa'>{avg_cv}/100</div></div>"
                f"<div><div style='font-size:0.6em;color:#3a3a6a;text-transform:uppercase'>Portfolio Size</div><div style='font-size:1.5em;font-weight:900;color:#e0e0ff'>${acct_size:,.0f}</div></div>"
                f"<div><div style='font-size:0.6em;color:#3a3a6a;text-transform:uppercase'>Top Picks</div><div style='font-size:0.9em;font-weight:700;color:#00e676;margin-top:4px'>{top3}</div></div>"
                f"</div></div>",
                unsafe_allow_html=True
            )

        with top_right:
            # Pie chart — allocation by conviction score
            import plotly.graph_objects as go
            pie_labels = [r["ticker"] for r in investable[:12]]
            pie_values = [r["alloc_pct"] for r in investable[:12]]
            pie_colors_map = {"STRONG BUY":"#00e676","BUY":"#69f0ae","HOLD":"#ffd740"}
            pie_colors = [pie_colors_map.get(r["conviction"]["verdict"],"#9090d0") for r in investable[:12]]
            if pie_labels:
                fig_alloc = go.Figure(go.Pie(
                    labels=pie_labels, values=pie_values, hole=0.52,
                    marker=dict(colors=pie_colors, line=dict(color="#08081a", width=2)),
                    textinfo="label+percent", textposition="outside", textfont=dict(size=11, color="#e0e0ff"),
                    hovertemplate="<b>%{label}</b><br>Allocation: %{value:.1f}%<br>$" + f"{acct_size:,.0f}" + " × %{value:.1f}% = $%{customdata:,.0f}<extra></extra>",
                    customdata=[r["alloc_usd"] for r in investable[:12]],
                ))
                fig_alloc.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(t=10,b=10,l=10,r=10), height=260,
                    font=dict(color="#a0a0d0"),
                    showlegend=False,
                    annotations=[dict(text=f"<b>${acct_size/1000:.0f}K</b>", x=0.5, y=0.5,
                                      font_size=16, font_color="#e0e0ff", showarrow=False)]
                )
                st.plotly_chart(fig_alloc, use_container_width=True, config={"displayModeBar":False})

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#1e1e44,transparent);margin:14px 0'></div>", unsafe_allow_html=True)

        # ── Allocation table
        st.markdown("**Suggested Allocation** (conviction-weighted · adjust to your preference)")
        alloc_cols = st.columns([1.5, 3, 1.5, 1.5, 1.5, 2, 2])
        for hdr, w in zip(["Rank","Ticker · Name","Score","Verdict","Alloc %","Alloc $","Action"], [1.5,3,1.5,1.5,1.5,2,2]):
            pass
        st.markdown(
            "<div style='display:grid;grid-template-columns:40px 1fr 60px 100px 70px 90px 100px;"
            "gap:0 12px;background:#0a0a1e;border:1px solid #1e1e44;border-radius:8px;"
            "padding:8px 14px;font-size:0.7em;color:#4040a0;text-transform:uppercase;letter-spacing:.08em;margin-bottom:4px'>"
            "<span>#</span><span>Stock</span><span>Score</span><span>Signal</span>"
            "<span>Alloc%</span><span>$ Amount</span><span>Shares est.</span></div>",
            unsafe_allow_html=True
        )
        for rank, r in enumerate(results, 1):
            cv = r["conviction"]
            vc = cv["verdict_color"]
            lp = r.get("lp") or {}
            price = safe_float(lp.get("price", 0))
            shares_est = int(r["alloc_usd"] / price) if price > 0 and r["alloc_usd"] > 0 else 0
            alloc_bar = int(r["alloc_pct"] * 6)
            st.markdown(
                f"<div style='display:grid;grid-template-columns:40px 1fr 60px 100px 70px 90px 100px;"
                f"gap:0 12px;background:#080816;border:1px solid {vc}22;border-radius:7px;"
                f"padding:8px 14px;margin:3px 0;font-size:0.78em;align-items:center'>"
                f"<span style='color:#3a3a6a;font-weight:700'>{rank}</span>"
                f"<span><b style='color:{vc}'>{r['ticker']}</b> <span style='color:#3a3a6a;font-size:0.88em'>{str(r.get('name',''))[:28]}</span></span>"
                f"<span style='color:{vc};font-weight:800'>{cv['conviction']}</span>"
                f"<span style='background:{vc}22;color:{vc};border-radius:4px;padding:2px 7px;font-weight:700;font-size:0.9em'>{cv['verdict']}</span>"
                f"<span style='color:#c0c0e0;font-weight:700'>{r['alloc_pct']}%</span>"
                f"<span style='color:#e0e0ff;font-weight:700'>${r['alloc_usd']:,.0f}</span>"
                f"<span style='color:#9090d0'>{shares_est} sh @ ${price:.0f}</span>"
                f"</div>",
                unsafe_allow_html=True
            )

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#1e1e44,transparent);margin:14px 0'></div>", unsafe_allow_html=True)

        # ── Stock detail cards (2-column grid)
        st.markdown("**Conviction Detail — All Positions**")

        def render_pm_card(r):
            cv = r["conviction"]
            score = cv["conviction"]
            vc = cv["verdict_color"]
            lp = r.get("lp") or {}
            price = safe_float(lp.get("price", 0))
            chg   = safe_float(lp.get("change_pct", 0))
            chg_c = "#00e676" if chg >= 0 else "#ff5252"
            chg_str = f"{chg:+.1f}%"
            price_str = f"${price:.2f}" if price else "N/A"
            news_lbl  = r.get("news", {}).get("sentiment_label", "Neutral")
            fwd_score = cv.get("forward_score", 50)
            days = r.get("forward", {}).get("earnings_days_away")
            earn_tag  = f"<span style='font-size:0.65em;background:#1a0a00;color:#ffd740;border-radius:4px;padding:1px 6px'>⏰ Earnings in {days}d</span>" if days and 0 <= days <= 45 else ""
            err = r.get("error", "")
            err_tag   = f"<span style='color:#ff6060;font-size:0.85em'>⚠ {err[:60]}</span>" if err else ""
            name_str  = str(r.get("name", ""))[:50]
            sector_str = str(r.get("sector", "N/A"))

            st.markdown(
                f"<div style='background:#0a0a1e;border:1px solid {vc}44;border-left:4px solid {vc};border-radius:10px;padding:12px 16px;margin:5px 0'>"
                f"<div style='display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px'>"
                f"<div>"
                f"<div style='display:flex;align-items:center;gap:10px;margin-bottom:3px'>"
                f"<span style='font-weight:900;color:{vc};font-size:1.15em'>{r['ticker']}</span>"
                f"<span style='font-size:0.7em;color:#3a3a6a;font-weight:600'>{sector_str}</span>"
                f"{earn_tag}"
                f"</div>"
                f"<div style='font-size:0.78em;color:#5050a0'>{name_str}</div>"
                f"</div>"
                f"<div style='text-align:right'>"
                f"<div style='font-size:1.9em;font-weight:900;color:{vc};line-height:1'>{score}</div>"
                f"<div style='font-size:0.68em;color:{vc};font-weight:700'>{cv['verdict']}</div>"
                f"</div>"
                f"</div>"
                f"<div style='display:flex;gap:14px;flex-wrap:wrap;margin-top:8px;font-size:0.73em'>"
                f"<span style='color:#4060a0'>Price: <b style='color:#d0d0ff'>{price_str}</b> <span style='color:{chg_c}'>{chg_str}</span></span>"
                f"<span style='color:#4060a0'>Tech: <b style='color:#9090ff'>{cv['tech_score']}</b></span>"
                f"<span style='color:#4060a0'>Fund: <b style='color:#9090ff'>{cv['fund_score']}</b></span>"
                f"<span style='color:#4060a0'>Fwd: <b style='color:#9090ff'>{fwd_score}</b></span>"
                f"<span style='color:#4060a0'>News: <b style='color:#9090ff'>{cv['news_score']}</b> ({news_lbl})</span>"
                f"{err_tag}"
                f"</div>"
                f"<div style='margin-top:8px;background:#080816;border-radius:4px;height:5px;overflow:hidden'>"
                f"<div style='height:100%;width:{score}%;background:linear-gradient(90deg,#3a3aff,{vc});border-radius:4px'></div>"
                f"</div>"
                f"</div>",
                unsafe_allow_html=True
            )

        def render_section_grid(items, label, color):
            if not items: return
            st.markdown(f"<div style='font-size:0.78em;font-weight:700;color:{color};margin:14px 0 6px;letter-spacing:.05em'>{label}</div>", unsafe_allow_html=True)
            gc1, gc2 = st.columns(2)
            for gi, r in enumerate(items):
                with (gc1 if gi % 2 == 0 else gc2):
                    render_pm_card(r)

        render_section_grid(buys,  f"▲ BUY  ·  {len(buys)} positions  ·  conviction ≥ 62", "#00e676")
        render_section_grid(holds, f"● HOLD  ·  {len(holds)} positions  ·  conviction 46–61", "#ffd740")
        render_section_grid(avoids,f"▼ AVOID  ·  {len(avoids)} positions  ·  conviction < 46", "#ff5252")

        # ── AI Portfolio Summary
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### AI Portfolio Rationale")
        ai_summ = st.session_state.get("pm_ai_summary","")
        if ai_summ:
            for section in ["**Portfolio Thesis**","**Top Positions Rationale**","**Risk Management**","**Suggested Allocation**"]:
                key = section.replace("**","")
                sec_c = {"Portfolio Thesis":"#a78bfa","Top Positions Rationale":"#00e676","Risk Management":"#ff9800","Suggested Allocation":"#ffd740"}.get(key,"#9090d0")
                ai_summ = ai_summ.replace(section, f"<div style='color:{sec_c};font-weight:800;font-size:0.8em;text-transform:uppercase;letter-spacing:.1em;margin:14px 0 4px'>{key}</div>")
            st.markdown(f"<div style='background:#080818;border:1px solid #1e1e44;border-radius:10px;padding:18px 22px;font-size:0.82em;color:#c0c0e0;line-height:1.85'>{ai_summ}</div>", unsafe_allow_html=True)

        # ── Changes to make (delta from existing exposure)
        existing = ans.get("existing","")
        if existing and existing != "No current positions":
            sell_signal = [r["ticker"] for r in results if r["conviction"]["verdict"] in ("SELL","STRONG SELL")]
            hold_signal = [r["ticker"] for r in results if r["conviction"]["verdict"] == "HOLD"]
            buy_signal  = [r["ticker"] for r in results if r["conviction"]["verdict"] in ("STRONG BUY","BUY")]
            st.markdown("#### Suggested Portfolio Actions")
            act_c1, act_c2, act_c3 = st.columns(3)
            with act_c1:
                st.markdown(f"<div style='background:#0a1a08;border:1px solid #00e67644;border-radius:8px;padding:10px 14px'><div style='color:#00e676;font-weight:700;font-size:0.78em;margin-bottom:6px'>ADD / INITIATE</div>" +
                            "".join([f"<div style='color:#a0d0a0;font-size:0.8em;padding:2px 0'>+ {t}</div>" for t in buy_signal[:6]]) + "</div>", unsafe_allow_html=True)
            with act_c2:
                st.markdown(f"<div style='background:#0a0a08;border:1px solid #ffd74044;border-radius:8px;padding:10px 14px'><div style='color:#ffd740;font-weight:700;font-size:0.78em;margin-bottom:6px'>HOLD / MONITOR</div>" +
                            "".join([f"<div style='color:#d0d0a0;font-size:0.8em;padding:2px 0'>● {t}</div>" for t in hold_signal[:6]]) + "</div>", unsafe_allow_html=True)
            with act_c3:
                st.markdown(f"<div style='background:#1a0808;border:1px solid #ff525244;border-radius:8px;padding:10px 14px'><div style='color:#ff5252;font-weight:700;font-size:0.78em;margin-bottom:6px'>AVOID / EXIT</div>" +
                            "".join([f"<div style='color:#d0a0a0;font-size:0.8em;padding:2px 0'>— {t}</div>" for t in sell_signal[:6]]) + "</div>", unsafe_allow_html=True)

        # ── Trade execution panel (existing logic, simplified)
        st.markdown("<br>", unsafe_allow_html=True)
        if st.session_state.get("alpaca_connected"):
            st.markdown("**Execute Top Buys via Alpaca**")
            buy_tickers = [r["ticker"] for r in buys[:6]]
            n_h = st.session_state["pm_answers"].get("acct_size", 25000)
            num_cols2 = 3
            exec_cols = st.columns(num_cols2)
            for idx2, tkr2 in enumerate(buy_tickers):
                lp2 = fetch_live_price(tkr2) or {"price":0,"change_pct":0}
                price2 = safe_float(lp2.get("price",0))
                rec_shares2 = max(1, int((n_h / max(len(buy_tickers),1)) / max(price2,1))) if price2 > 0 else 1
                with exec_cols[idx2 % num_cols2]:
                    st.markdown(f"<div style='background:#0c0c1c;border:1px solid #1a1a38;border-radius:8px;padding:10px;margin-bottom:6px;text-align:center'><div style='font-weight:700;color:#00e676'>{tkr2}</div><div style='font-size:1.2em;font-weight:800;color:#e2e2f0'>${price2:.2f}</div><div style='font-size:0.7em;color:#5050a0'>{rec_shares2} sh</div></div>", unsafe_allow_html=True)
                    if st.button(f"Buy {tkr2}", use_container_width=True, key=f"pm3_buy_{tkr2}"):
                        st.session_state["pm_trade_ticker"] = tkr2
                        st.session_state["pm_trade_shares"] = rec_shares2
                        st.session_state["pm_trade_price"] = price2
                        st.session_state["pm_trade_dollar"] = rec_shares2 * price2

        # Trade confirmation panel (reused)
        active_ticker = st.session_state.get("pm_trade_ticker")
        buy_tickers_all = [r["ticker"] for r in results]
        if active_ticker and active_ticker in buy_tickers_all:
            cached_price = st.session_state.get("pm_trade_price", 0)
            cached_shares = st.session_state.get("pm_trade_shares", 1)
            cached_dollar = st.session_state.get("pm_trade_dollar", cached_price * cached_shares)
            st.markdown(f"""<div style='background:linear-gradient(135deg,#081a10,#0d2a18);border:2px solid #00e676;border-radius:12px;padding:14px 18px;margin-top:10px'>
            <div style='font-size:0.75em;color:#00e676;font-weight:700;text-transform:uppercase;margin-bottom:8px'>📈 Buy Order — {active_ticker}</div>""", unsafe_allow_html=True)
            tc1,tc2,tc3,tc4 = st.columns(4)
            with tc1: st.markdown(f"<div style='font-size:0.75em;color:#5050a0'>Price</div><div style='font-size:1.3em;font-weight:800;color:#e2e2f0'>${cached_price:.2f}</div>",unsafe_allow_html=True)
            with tc2: st.markdown(f"<div style='font-size:0.75em;color:#5050a0'>Shares</div><div style='font-size:1.3em;font-weight:800;color:#a78bfa'>{cached_shares}</div>",unsafe_allow_html=True)
            with tc3: st.markdown(f"<div style='font-size:0.75em;color:#5050a0'>Total</div><div style='font-size:1.3em;font-weight:800;color:#ffd740'>${cached_dollar:,.0f}</div>",unsafe_allow_html=True)
            with tc4: st.markdown(f"<div style='font-size:0.75em;color:#5050a0'>% of Portfolio</div><div style='font-size:1.3em;font-weight:800;color:#00e676'>{(cached_dollar/max(port_account_size,1)*100):.1f}%</div>",unsafe_allow_html=True)
            eo1,eo2,eo3 = st.columns([2,2,3])
            with eo1: user_qty3 = st.number_input("Shares",min_value=1,value=cached_shares,step=1,key="pm3_user_qty",label_visibility="collapsed")
            with eo2: order_type3 = st.selectbox("Order",["market","limit"],key="pm3_order_type",label_visibility="collapsed")
            with eo3:
                ec1,ec2 = st.columns(2)
                with ec1: confirm3 = st.button("✅ CONFIRM BUY",use_container_width=True,key="pm3_confirm",type="primary")
                with ec2: cancel3  = st.button("Cancel",use_container_width=True,key="pm3_cancel")
            if cancel3: st.session_state["pm_trade_ticker"]=None; st.rerun()
            if confirm3:
                cl3 = st.session_state.get("alpaca_client")
                if cl3:
                    try: place_alpaca_order(cl3,active_ticker,user_qty3,"buy",order_type3); st.success(f"✅ {user_qty3} {active_ticker} order sent"); st.session_state["pm_trade_ticker"]=None
                    except Exception as e3: st.error(f"❌ {e3}")
            st.markdown("</div>",unsafe_allow_html=True)

    # ── show_questions fallback for legacy session state keys
    if "pm_show_questions" not in st.session_state:
        st.session_state["pm_show_questions"] = True
    if "pm_portfolio_result" not in st.session_state:
        st.session_state["pm_portfolio_result"] = None

    st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:16px 0'></div>",unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════════
    # PORTFOLIO ANALYZER — Analyze connected Alpaca positions
    # ══════════════════════════════════════════════════════════════════════════════

    # ══════════════════════════════════════════════════════════════════════════════
    # PORTFOLIO ANALYZER — Manual entry, no brokerage required
    # ══════════════════════════════════════════════════════════════════════════════
    st.markdown("""<div style='background:linear-gradient(135deg,#0a0a1e,#12123a);border:1px solid #2a2a5a;border-radius:12px;padding:16px 22px;margin-bottom:16px'>
      <div style='font-size:1.15em;font-weight:800;color:#e0e0ff'>🔍 Portfolio Analyzer</div>
      <div style='color:#5050a0;font-size:0.8em;margin-top:3px'>Enter any holdings → Conviction engine scores every position → AI tells you what to add, hold, and exit</div>
    </div>""", unsafe_allow_html=True)

    fa1, fa2, fa3, fa4, fa5 = st.columns([2, 1.5, 1.5, 1.5, 1])
    with fa1:
        nt_input = st.text_input("Ticker", "", placeholder="e.g. NVDA", key="pa_ticker")
        nt = (nt_input or "").upper().strip()
    with fa2:
        nshares = st.number_input("Shares", min_value=0.0, value=0.0, step=1.0, format="%.0f", key="pa_shares")
    with fa3:
        ncost = st.number_input("Avg Cost ($)", min_value=0.0, value=0.0, step=0.01, key="pa_cost")
    with fa4:
        pa_note = st.text_input("Note (optional)", "", placeholder="e.g. core holding", key="pa_note")
    with fa5:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        add_pa_btn = st.button("+ Add", use_container_width=True, key="pa_add_btn")

    if add_pa_btn and nt:
        lp_pa = fetch_live_price(nt)
        cost_pa = ncost if ncost > 0 else (safe_float(lp_pa.get("price",0)) if lp_pa else 0)
        val_pa = nshares * cost_pa if nshares > 0 and cost_pa > 0 else 0
        if val_pa > 0:
            existing_idx = next((i for i, p in enumerate(st.session_state.portfolio) if p["ticker"] == nt), None)
            pos_pa = {"ticker": nt, "shares": nshares, "avg_cost": cost_pa, "value": val_pa, "note": pa_note}
            if existing_idx is not None:
                st.session_state.portfolio[existing_idx] = pos_pa
            else:
                st.session_state.portfolio.append(pos_pa)
            st.success(f"Added {nt}")
            st.rerun()
        else:
            st.warning("Enter shares and avg cost to add.")

    alpaca_connected = st.session_state.get("alpaca_connected", False) and st.session_state.get("alpaca_client") is not None
    if alpaca_connected:
        if st.button("Import from Alpaca", key="pa_alpaca_import"):
            try:
                alp_pos = get_alpaca_positions(st.session_state["alpaca_client"])
                for pos in alp_pos:
                    val_a = safe_float(pos.get("market_value", 0))
                    if val_a > 0:
                        entry = {"ticker": pos["symbol"], "shares": safe_float(pos.get("qty",0)), "avg_cost": safe_float(pos.get("avg_entry_price",0)), "value": val_a, "note": "Alpaca"}
                        ix = next((i for i,p in enumerate(st.session_state.portfolio) if p["ticker"]==pos["symbol"]), None)
                        if ix is not None: st.session_state.portfolio[ix] = entry
                        else: st.session_state.portfolio.append(entry)
                st.success(f"Imported {len(alp_pos)} Alpaca positions"); st.rerun()
            except Exception as e: st.error(f"Alpaca import error: {e}")

    if st.session_state.portfolio:
        total_val = sum(safe_float(p.get("value", 0)) for p in st.session_state.portfolio)
        pa_rows = []
        for p in st.session_state.portfolio:
            lp_r = fetch_live_price(p["ticker"])
            cp_r = safe_float(lp_r.get("price", 0)) if lp_r else safe_float(p.get("avg_cost", 0))
            cur_val = safe_float(p.get("shares", 0)) * cp_r
            avg_c = safe_float(p.get("avg_cost",0))
            pnl_pct = round((cp_r - avg_c) / max(avg_c, 0.01) * 100, 2)
            pct_port = round(cur_val / max(total_val, 1) * 100, 1)
            pa_rows.append({**p, "cur_price": cp_r, "cur_val": cur_val, "pnl_pct": pnl_pct, "pct_port": pct_port})

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.markdown("<div style='display:grid;grid-template-columns:1fr 70px 80px 80px 90px 80px 70px 40px;gap:0 10px;background:#0a0a1e;border:1px solid #1e1e44;border-radius:8px;padding:7px 14px;font-size:0.67em;color:#3a3a6a;text-transform:uppercase;letter-spacing:.08em'><span>Stock</span><span>Shares</span><span>Avg Cost</span><span>Price</span><span>Value</span><span>P&L</span><span>% Port</span><span></span></div>", unsafe_allow_html=True)

        for i, row in enumerate(pa_rows):
            pnl_c = "#00e676" if row["pnl_pct"] >= 0 else "#ff5252"
            oversize = row["pct_port"] > rc["max_single_pos"] * 100
            flag = "<span style='background:#1a0505;color:#ff5252;border-radius:3px;padding:1px 4px;font-size:0.75em'>BIG</span>" if oversize else ""
            hdr_r, del_c = st.columns([12, 1])
            with hdr_r:
                st.markdown(
                    "<div style='display:grid;grid-template-columns:1fr 70px 80px 80px 90px 80px 70px;gap:0 10px;background:#080816;border:1px solid #1a1a3a;border-radius:7px;padding:8px 14px;margin:2px 0;font-size:0.78em;align-items:center'>"
                    f"<span><b style='color:#a78bfa'>{row['ticker']}</b> {flag} <span style='color:#3a3a6a;font-size:0.85em'>{str(row.get('note',''))[:18]}</span></span>"
                    f"<span style='color:#8080c0'>{row['shares']:.0f}</span>"
                    f"<span style='color:#6060a0'></span>"
                    f"<span style='color:#d0d0f0;font-weight:700'></span>"
                    f"<span style='color:#c0c0e0'></span>"
                    f"<span style='color:{pnl_c};font-weight:700'>{row['pnl_pct']:+.1f}%</span>"
                    f"<span style='color:#6060a0'>{row['pct_port']}%</span>"
                    "</div>", unsafe_allow_html=True)
            with del_c:
                if st.button("x", key=f"pa_del_{i}", help="Remove"):
                    st.session_state.portfolio.pop(i)
                    st.session_state["pa_results"] = []
                    st.session_state["pa_rebalance"] = []
                    st.session_state["pa_new_candidates"] = []
                    st.rerun()

        total_cur = sum(r["cur_val"] for r in pa_rows)
        total_cost_b = sum(safe_float(r.get("avg_cost",0)) * safe_float(r.get("shares",0)) for r in pa_rows)
        total_pnl_p = round((total_cur - total_cost_b) / max(total_cost_b, 1) * 100, 2)
        tpnl_c = "#00e676" if total_pnl_p >= 0 else "#ff5252"
        st.markdown(
            f"<div style='background:#0c0c20;border:1px solid #2a2a5a;border-radius:8px;padding:10px 14px;margin:6px 0;display:flex;justify-content:space-between;align-items:center'>"
            f"<span style='color:#5050a0;font-size:0.82em'><b style='color:#a0a0d0'>{len(pa_rows)} positions</b></span>"
            f"<div style='display:flex;gap:20px'><span style='color:#e0e0ff;font-weight:800'>${total_cur:,.0f}</span>"
            f"<span style='color:{tpnl_c};font-weight:700'>{total_pnl_p:+.1f}% overall P&L</span></div></div>",
            unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Run Full Conviction Analysis on All Holdings", use_container_width=True, key="pa_run_btn", type="primary"):
            pa_new = []
            prog2 = st.progress(0, text="Running conviction engine…")
            for pi, row in enumerate(pa_rows):
                prog2.progress((pi+1)/len(pa_rows), text=f"Scoring {row['ticker']} ({pi+1}/{len(pa_rows)})…")
                tkr_a = row["ticker"]
                try:
                    df_a = fetch_data(tkr_a, period="6mo")
                    if df_a is None or df_a.empty: raise ValueError("no data")
                    df_a = compute_indicators(df_a)
                    tech_sa = 50
                    try:
                        row_a = df_a.iloc[-1]; ea, ta = 0, 0
                        for cond, pts in [(row_a.get("Close",0)>row_a.get("EMA_20",0),10),(row_a.get("EMA_20",0)>row_a.get("EMA_50",0),8),(50<row_a.get("RSI_14",50)<75,8),(row_a.get("MACD_Hist",0)>0,8),(row_a.get("ADX",0)>25,7),(row_a.get("Close",0)>row_a.get("BB_Middle",0),6),(row_a.get("Vol_Ratio",1)>1.2,5),(row_a.get("Stoch_K",50)>40,5)]:
                            if cond: ea+=pts
                            ta+=pts
                        tech_sa = int((ea/ta)*100) if ta>0 else 50
                    except: pass
                    ml_a = {}
                    try: ml_a = build_ml_signal(df_a)
                    except: ml_a = {"confidence":50,"proba":0.5,"disagreement":20,"uncertainty_level":"Medium"}
                    t_obj_a = yf.Ticker(tkr_a); info_a = t_obj_a.info or {}
                    fs_a = 50
                    for cond, pts in [(0<safe_float(info_a.get("forwardPE",0))<25,8),(safe_float(info_a.get("forwardPE",0))>50,-8),(safe_float(info_a.get("grossMargins",0))>0.40,8),(safe_float(info_a.get("grossMargins",0))<0.15,-6),(safe_float(info_a.get("profitMargins",0))>0.10,6),(safe_float(info_a.get("profitMargins",0))<0,-8),(safe_float(info_a.get("debtToEquity",0))<50,5),(safe_float(info_a.get("debtToEquity",0))>200,-8),(safe_float(info_a.get("returnOnEquity",0))>0.15,7),(safe_float(info_a.get("returnOnEquity",0))<0,-6),(safe_float(info_a.get("revenueGrowth",0))>0.15,8),(safe_float(info_a.get("revenueGrowth",0))<0,-5)]:
                        if cond: fs_a += pts
                    fund_sa = int(np.clip(fs_a, 0, 100))
                    fwd_a = compute_forward_indicators({"info":info_a,"income_stmt":getattr(t_obj_a,'financials',pd.DataFrame()),"cash_flow":getattr(t_obj_a,'cashflow',pd.DataFrame()),"eps_trend":getattr(t_obj_a,'eps_trend',None),"calendar":getattr(t_obj_a,'calendar',None)})
                    news_a_r = []
                    try:
                        for n in (t_obj_a.news or [])[:12]:
                            news_a_r.append({"title":n.get("content",{}).get("title","") if isinstance(n.get("content"),dict) else n.get("title",""),"summary":""})
                    except: pass
                    news_a = compute_news_conviction_score(news_a_r)
                    cv_a = compute_conviction(tech_sa, ml_a, fund_sa, fwd_a, news_a)
                    pa_new.append({"ticker":tkr_a,"conviction":cv_a,"tech_score":tech_sa,"fund_score":fund_sa,"forward":fwd_a,"news":news_a,"lp":{"price":row["cur_price"],"change_pct":0},"ml":ml_a,"name":info_a.get("longName",tkr_a),"sector":info_a.get("sector","N/A"),"shares":row["shares"],"avg_cost":row.get("avg_cost",0),"cur_val":row["cur_val"],"pnl_pct":row["pnl_pct"],"pct_port":row["pct_port"]})
                except Exception as ex:
                    pa_new.append({"ticker":tkr_a,"conviction":{"conviction":50,"verdict":"HOLD","verdict_color":"#ffd740","tech_score":50,"fund_score":50,"forward_score":50,"news_score":50},"lp":{"price":row["cur_price"],"change_pct":0},"name":tkr_a,"sector":"N/A","shares":row["shares"],"cur_val":row["cur_val"],"pnl_pct":row["pnl_pct"],"pct_port":row["pct_port"],"error":str(ex)})
            st.session_state["pa_results"] = pa_new
            st.session_state["pa_analytics"] = compute_portfolio_analytics(st.session_state.portfolio)
            st.session_state["pa_rebalance"] = compute_rebalance_plan(pa_new, total_val, rc)
            an2 = st.session_state["pa_analytics"]; mc2 = fetch_all_indexes()
            if ai:
                try:
                    ps2 = "\n".join([f"{r['ticker']}: conviction {r['conviction']['conviction']}/100 {r['conviction']['verdict']} | P&L {r['pnl_pct']:+.1f}% | {r['pct_port']:.1f}% of port | fund {r['conviction']['fund_score']} tech {r['conviction']['tech_score']} news {r['conviction']['news_score']}" for r in pa_new])
                    pp2 = f"Portfolio manager reviewing client holdings.\n\nPORTFOLIO: {len(pa_new)} positions | Beta: {an2.get('portfolio_beta','N/A')} | Sharpe: {an2.get('sharpe','N/A')}\nVIX: {mc2.get('VIX',{}).get('value','N/A')} | S&P: {mc2.get('S&P 500',{}).get('change_pct','N/A')}%\n\nPOSITIONS:\n{ps2}\n\nSector: {an2.get('sector_exposure',{})}\n\nRespond:\n**EXIT NOW** — sell immediately. Why.\n**REDUCE** — trim. New target %.\n**HOLD** — keep. One line each.\n**ADD MORE** — build. Entry zone and %.\n**MISSING EXPOSURE** — what sectors this lacks.\n**TOP RISK** — single biggest risk.\n**3 SPECIFIC TRADES** — concrete actions.\n\nBe direct and specific."
                    st.session_state["pa_ai"] = groq_ask(ai, pp2, max_tokens=1400)
                except Exception as e: st.session_state["pa_ai"] = f"AI unavailable: {e}"

                # New-holding candidates: AI proposes tickers to fill gaps, then each
                # candidate is run through the same Conviction Score engine as the
                # existing holdings so the suggestion carries an actual score, not just prose.
                try:
                    held_tickers = ", ".join(r["ticker"] for r in pa_new)
                    sector_exp_str = ", ".join(f"{s}: {v:.0f}%" for s, v in an2.get("sector_exposure", {}).items()) or "N/A"
                    newtick_prompt = f"""You are an institutional portfolio strategist reviewing a client's existing holdings for gaps.

CURRENT HOLDINGS (do not repeat any of these): {held_tickers}
CURRENT SECTOR EXPOSURE: {sector_exp_str}
PORTFOLIO BETA: {an2.get('portfolio_beta','N/A')} | RISK LEVEL: {portfolio_risk_level}
VIX: {mc2.get('VIX',{}).get('value','N/A')} | S&P 500 today: {mc2.get('S&P 500',{}).get('change_pct','N/A')}%

Suggest 4-6 specific stock tickers NOT already held that would improve this portfolio — fill missing sector exposure, add diversification, or capitalize on a near-term catalyst. Each must be a real, liquid, US-listed stock or ETF.

Respond with ONLY a comma-separated list of tickers, nothing else. Example: LLY,VST,MELI,CEG"""
                    raw_new = groq_ask(ai, newtick_prompt, max_tokens=100)
                    cand_tickers = [t.strip().upper() for t in re.split(r"[,\s\n]+", raw_new) if re.match(r'^[A-Z]{1,5}$', t.strip())]
                    held_set = {r["ticker"] for r in pa_new}
                    cand_tickers = [t for t in dict.fromkeys(cand_tickers) if t not in held_set][:6]

                    cand_results = []
                    for ct in cand_tickers:
                        try:
                            cand_results.append(score_new_candidate_conviction(ct))
                        except Exception:
                            continue
                    cand_results.sort(key=lambda x: x["conviction"]["conviction"], reverse=True)
                    max_pos_pct = rc["max_single_pos"] * 100
                    for cr in cand_results:
                        conv_pct = safe_float(cr["conviction"]["conviction"]) / 100 * max_pos_pct
                        cr["suggested_pct"] = round(min(conv_pct, max_pos_pct), 1)
                        cr["suggested_val"] = cr["suggested_pct"] / 100 * total_val
                    st.session_state["pa_new_candidates"] = cand_results
                except Exception as e:
                    st.session_state["pa_new_candidates"] = []
            st.rerun()

        pa_results = st.session_state.get("pa_results", [])
        if pa_results:
            st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#1e1e44,transparent);margin:16px 0'></div>", unsafe_allow_html=True)
            ana = st.session_state.get("pa_analytics", {})
            met_l, pie_r = st.columns([3, 2])
            with met_l:
                mc_c = st.columns(4)
                bv = safe_float(ana.get("portfolio_beta", 1))
                bc_v = "#ff5252" if bv > rc["target_beta"]*1.3 else ("#ffd740" if bv > rc["target_beta"] else "#00e676")
                for mi, (lbl, val, col) in enumerate([("Portfolio Beta",f"{bv:.2f}",bc_v),("Sharpe",f"{ana.get('sharpe','N/A')}",score_color(safe_float(ana.get('sharpe',0))*25+50)),("Max DD",f"{ana.get('max_drawdown',0)}%","#ff5252"),("Ann. Vol",f"{ana.get('annual_vol',0)}%","#ffd740")]):
                    with mc_c[mi]:
                        st.markdown(f"<div style='background:#080816;border:1px solid #1a1a3a;border-radius:8px;padding:10px 12px;text-align:center'><div style='font-size:0.6em;color:#3a3a6a;text-transform:uppercase'>{lbl}</div><div style='font-size:1.4em;font-weight:900;color:{col}'>{val}</div></div>", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                sell_n = sum(1 for r in pa_results if r["conviction"]["verdict"] in ("SELL","STRONG SELL"))
                hold_n = sum(1 for r in pa_results if r["conviction"]["verdict"] == "HOLD")
                buy_n  = sum(1 for r in pa_results if r["conviction"]["verdict"] in ("BUY","STRONG BUY"))
                st.markdown(f"<div style='background:#080816;border:1px solid #1a1a3a;border-radius:8px;padding:12px 14px'><div style='font-size:0.65em;color:#3a3a6a;text-transform:uppercase;margin-bottom:8px'>Conviction Distribution</div><div style='display:flex;height:12px;border-radius:6px;overflow:hidden;gap:2px'><div style='flex:{max(buy_n,1)};background:#00e676'></div><div style='flex:{max(hold_n,1)};background:#ffd740'></div><div style='flex:{max(sell_n,1)};background:#ff5252'></div></div><div style='display:flex;gap:16px;margin-top:6px;font-size:0.72em'><span style='color:#00e676'>BUY {buy_n}</span><span style='color:#ffd740'>HOLD {hold_n}</span><span style='color:#ff5252'>SELL {sell_n}</span></div></div>", unsafe_allow_html=True)
            with pie_r:
                import plotly.graph_objects as go
                pa_lbl = [r["ticker"] for r in pa_results]
                pa_val = [safe_float(r.get("cur_val",0)) for r in pa_results]
                pa_clr = [r["conviction"]["verdict_color"] for r in pa_results]
                if pa_lbl and sum(pa_val) > 0:
                    fig_pp = go.Figure(go.Pie(labels=pa_lbl, values=pa_val, hole=0.52, marker=dict(colors=pa_clr, line=dict(color="#08081a",width=2)), textinfo="label+percent", textposition="outside", textfont=dict(size=11, color="#e0e0ff"), hovertemplate="<b>%{label}</b><br>$%{value:,.0f} (%{percent})<extra></extra>"))
                    fig_pp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=10,b=10,l=10,r=10), height=260, showlegend=False, font=dict(color="#a0a0d0"), annotations=[dict(text=f"<b>${sum(pa_val)/1000:.0f}K</b>",x=0.5,y=0.5,font_size=16,font_color="#e0e0ff",showarrow=False)])
                    st.plotly_chart(fig_pp, use_container_width=True, config={"displayModeBar":False})

            st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#1e1e44,transparent);margin:14px 0'></div>", unsafe_allow_html=True)
            st.markdown("**Position-by-Position Verdict**")
            pa_sorted = sorted(pa_results, key=lambda x: x["conviction"]["conviction"], reverse=True)
            gca, gcb = st.columns(2)
            for gi2, r2 in enumerate(pa_sorted):
                cv2 = r2["conviction"]; vc2 = cv2["verdict_color"]
                pnl2_c = "#00e676" if r2.get("pnl_pct",0)>=0 else "#ff5252"
                days2 = r2.get("forward",{}).get("earnings_days_away")
                earn2 = f"<span style='background:#1a0a00;color:#ffd740;border-radius:3px;padding:1px 4px;font-size:0.72em'>{days2}d</span>" if days2 and 0<=days2<=45 else ""
                err2 = r2.get("error","")
                ch = (f"<div style='background:#0a0a1e;border:1px solid {vc2}44;border-left:4px solid {vc2};border-radius:10px;padding:12px 16px;margin:4px 0'>"
                      f"<div style='display:flex;justify-content:space-between;align-items:flex-start'>"
                      f"<div><div style='display:flex;align-items:center;gap:8px;margin-bottom:2px'><b style='color:{vc2};font-size:1.1em'>{r2['ticker']}</b>"
                      f"<span style='font-size:0.68em;color:#3a3a6a'>{str(r2.get('sector',''))[:16]}</span>{earn2}</div>"
                      f"<div style='font-size:0.74em;color:#4040a0'>{str(r2.get('name',''))[:36]}</div></div>"
                      f"<div style='text-align:right'><div style='font-size:1.8em;font-weight:900;color:{vc2};line-height:1'>{cv2['conviction']}</div>"
                      f"<div style='font-size:0.65em;color:{vc2};font-weight:700'>{cv2['verdict']}</div></div></div>"
                      f"<div style='display:flex;gap:12px;flex-wrap:wrap;margin-top:7px;font-size:0.72em'>"
                      f"<span style='color:#4040a0'>Value: <b style='color:#c0c0e0'>${safe_float(r2.get('cur_val',0)):,.0f}</b></span>"
                      f"<span style='color:#4040a0'>P&L: <b style='color:{pnl2_c}'>{r2.get('pnl_pct',0):+.1f}%</b></span>"
                      f"<span style='color:#4040a0'>Port%: <b style='color:#9090d0'>{r2.get('pct_port',0):.1f}%</b></span></div>"
                      f"<div style='display:flex;gap:6px;margin-top:6px;font-size:0.7em'>"
                      f"<span style='background:#0a0a2a;border-radius:4px;padding:2px 6px;color:#6060a0'>Tech {cv2['tech_score']}</span>"
                      f"<span style='background:#0a0a2a;border-radius:4px;padding:2px 6px;color:#6060a0'>Fund {cv2['fund_score']}</span>"
                      f"<span style='background:#0a0a2a;border-radius:4px;padding:2px 6px;color:#6060a0'>Fwd {cv2.get('forward_score',50)}</span>"
                      f"<span style='background:#0a0a2a;border-radius:4px;padding:2px 6px;color:#6060a0'>News {cv2['news_score']}</span></div>"
                      f"<div style='margin-top:7px;background:#080816;border-radius:4px;height:4px;overflow:hidden'>"
                      f"<div style='height:100%;width:{cv2['conviction']}%;background:linear-gradient(90deg,#3a3aff,{vc2});border-radius:4px'></div></div></div>")
                with (gca if gi2 % 2 == 0 else gcb):
                    st.markdown(ch, unsafe_allow_html=True)

            # ── Suggested Rebalancing — conviction-driven target weights for existing holdings
            pa_rebal = st.session_state.get("pa_rebalance", [])
            if pa_rebal:
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**Suggested Rebalancing**")
                st.markdown("<div style='color:#4040a0;font-size:0.76em;margin-bottom:8px'>Target weight = Conviction Score shaped by verdict, capped by your risk level's max position size</div>", unsafe_allow_html=True)
                act_colors = {"INCREASE":"#00e676","DECREASE":"#ff9800","EXIT":"#ff5252","HOLD":"#6060a0"}
                st.markdown("<div style='display:grid;grid-template-columns:1fr 90px 90px 90px 90px 100px 110px;gap:0 10px;background:#0a0a1e;border:1px solid #1e1e44;border-radius:8px;padding:7px 14px;font-size:0.67em;color:#3a3a6a;text-transform:uppercase;letter-spacing:.08em'><span>Stock</span><span>Conviction</span><span>Cur %</span><span>Target %</span><span>Action</span><span>$ Change</span><span>Shares</span></div>", unsafe_allow_html=True)
                for rp in sorted(pa_rebal, key=lambda x: abs(x["delta_val"]), reverse=True):
                    ac = act_colors.get(rp["action"], "#6060a0")
                    shares_str = f"{rp['delta_shares']:+.1f}" if rp["action"] != "HOLD" else "—"
                    dollar_str = f"${rp['delta_val']:+,.0f}" if rp["action"] != "HOLD" else "—"
                    st.markdown(
                        "<div style='display:grid;grid-template-columns:1fr 90px 90px 90px 90px 100px 110px;gap:0 10px;background:#080816;border:1px solid #1a1a3a;border-radius:7px;padding:8px 14px;margin:2px 0;font-size:0.78em;align-items:center'>"
                        f"<span><b style='color:#a78bfa'>{rp['ticker']}</b></span>"
                        f"<span style='color:#c0c0e0'>{rp['conviction']:.0f}</span>"
                        f"<span style='color:#8080c0'>{rp['cur_pct']:.1f}%</span>"
                        f"<span style='color:#d0d0f0;font-weight:700'>{rp['target_pct']:.1f}%</span>"
                        f"<span style='color:{ac};font-weight:800'>{rp['action']}</span>"
                        f"<span style='color:{ac}'>{dollar_str}</span>"
                        f"<span style='color:#6060a0'>{shares_str}</span>"
                        "</div>", unsafe_allow_html=True)

            # ── New Holdings to Consider — AI-proposed gap-fillers, scored by the same Conviction engine
            pa_cands = st.session_state.get("pa_new_candidates", [])
            if pa_cands:
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**New Holdings to Consider**")
                st.markdown("<div style='color:#4040a0;font-size:0.76em;margin-bottom:8px'>AI-suggested gap-fillers, scored through the same Conviction engine as your current holdings</div>", unsafe_allow_html=True)
                cnc_a, cnc_b = st.columns(2)
                for ci2, cr in enumerate(pa_cands):
                    ccv = cr["conviction"]; cvc = ccv["verdict_color"]
                    price_c = safe_float(cr.get("lp",{}).get("price",0))
                    sugg_shares = (cr.get("suggested_val",0) / price_c) if price_c > 0 else 0
                    ch2 = (f"<div style='background:#0a0a1e;border:1px solid {cvc}44;border-left:4px solid {cvc};border-radius:10px;padding:12px 16px;margin:4px 0'>"
                           f"<div style='display:flex;justify-content:space-between;align-items:flex-start'>"
                           f"<div><div style='display:flex;align-items:center;gap:8px;margin-bottom:2px'><b style='color:{cvc};font-size:1.1em'>{cr['ticker']}</b>"
                           f"<span style='font-size:0.68em;color:#3a3a6a'>{str(cr.get('sector',''))[:16]}</span></div>"
                           f"<div style='font-size:0.74em;color:#4040a0'>{str(cr.get('name',''))[:36]}</div></div>"
                           f"<div style='text-align:right'><div style='font-size:1.8em;font-weight:900;color:{cvc};line-height:1'>{ccv['conviction']}</div>"
                           f"<div style='font-size:0.65em;color:{cvc};font-weight:700'>{ccv['verdict']}</div></div></div>"
                           f"<div style='display:flex;gap:12px;flex-wrap:wrap;margin-top:7px;font-size:0.72em'>"
                           f"<span style='color:#4040a0'>Price: <b style='color:#c0c0e0'>${price_c:,.2f}</b></span>"
                           f"<span style='color:#4040a0'>Suggested: <b style='color:#00e676'>${cr.get('suggested_val',0):,.0f}</b> ({cr.get('suggested_pct',0):.1f}%)</span></div></div>")
                    with (cnc_a if ci2 % 2 == 0 else cnc_b):
                        st.markdown(ch2, unsafe_allow_html=True)
                        if price_c > 0 and st.button(f"+ Add {cr['ticker']} ({sugg_shares:.1f} sh)", key=f"pa_addcand_{cr['ticker']}", use_container_width=True):
                            existing_ix = next((i for i, p in enumerate(st.session_state.portfolio) if p["ticker"] == cr["ticker"]), None)
                            new_pos = {"ticker": cr["ticker"], "shares": round(sugg_shares, 2), "avg_cost": price_c, "value": cr.get("suggested_val",0), "note": "AI suggested"}
                            if existing_ix is not None: st.session_state.portfolio[existing_ix] = new_pos
                            else: st.session_state.portfolio.append(new_pos)
                            st.success(f"Added {cr['ticker']}"); st.rerun()

            st.markdown("<br>", unsafe_allow_html=True)
            sc2, cc2 = st.columns(2)
            with sc2:
                st.markdown("**Sector Exposure**")
                if ana.get("sector_exposure"):
                    st.plotly_chart(build_sector_pie(ana["sector_exposure"]), use_container_width=True, config={"displayModeBar":False})
            with cc2:
                st.markdown("**Correlation Matrix**")
                cm = ana.get("corr_matrix")
                if cm is not None and hasattr(cm,"empty") and not cm.empty:
                    st.plotly_chart(build_corr_heatmap(cm), use_container_width=True, config={"displayModeBar":False})
                else:
                    st.markdown("<div style='color:#3a3a6a;font-size:0.8em;padding:20px 0'>Need 2+ positions for correlation</div>", unsafe_allow_html=True)

            pa_ai2 = st.session_state.get("pa_ai","")
            if pa_ai2:
                st.markdown("<br>"); st.markdown("**AI Portfolio Verdict**")
                ai_s2 = {"EXIT NOW":"#ff5252","REDUCE":"#ff9800","HOLD":"#ffd740","ADD MORE":"#00e676","MISSING EXPOSURE":"#40c4ff","TOP RISK":"#ff5252","3 SPECIFIC TRADES":"#e040fb"}
                c2 = pa_ai2
                for s2, cl2 in ai_s2.items():
                    c2 = c2.replace(f"**{s2}**", f"<div style='color:{cl2};font-weight:800;font-size:0.8em;text-transform:uppercase;letter-spacing:.1em;margin:14px 0 4px'>{s2}</div>")
                st.markdown(f"<div style='background:#080818;border:1px solid #1e1e44;border-radius:10px;padding:18px 22px;font-size:0.82em;color:#c0c0e0;line-height:1.85'>{c2}</div>", unsafe_allow_html=True)

    else:
        st.markdown("""<div style='background:#080818;border:1px solid #1e1e44;border-radius:10px;padding:40px;text-align:center'>
        <div style='font-size:1.8em;margin-bottom:8px'>📊</div>
        <div style='color:#a78bfa;font-weight:700;margin-bottom:6px'>No holdings yet</div>
        <div style='color:#3a3a6a;font-size:0.8em'>Add your positions above, then click Run Full Conviction Analysis</div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# (Options tab removed)
# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — NEWS (enhanced UI)
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    news_hdr1,news_hdr2 = st.columns([3,1])
    with news_hdr1:
        st.markdown("<div style='font-size:0.95em;font-weight:700;color:#c8c8f0;margin-bottom:3px'>Live Market Intelligence</div>",unsafe_allow_html=True)
        st.markdown("<div style='font-size:0.76em;color:#4040a0;margin-bottom:10px'>Real-time news from MarketWatch, Reuters, CNBC, Benzinga, Seeking Alpha & more</div>",unsafe_allow_html=True)
    with news_hdr2:
        st.markdown("<div class='live-badge' style='float:right;margin-top:4px'><div class='live-dot'></div>AUTO 2min</div>",unsafe_allow_html=True)

    news_t1,news_t2,news_t3 = st.tabs(["🌐 Market News","📌 Stock News","🔍 Search"])

    def render_news_card(n, hero=False):
        title = n.get("title",""); source = n.get("source",""); time_str = n.get("time","")[:20]; desc = n.get("desc",""); link = n.get("link","")
        src_color = NEWS_COLORS.get(source, NEWS_COLORS["Default"])
        sentiment = guess_sentiment(title)
        sent_label = f"<span class='sentiment-bull'>▲ Bullish</span>" if sentiment=="bull" else (f"<span class='sentiment-bear'>▼ Bearish</span>" if sentiment=="bear" else f"<span class='sentiment-neut'>◆ Neutral</span>")
        card_class = "news-hero" if hero else "news-card"
        desc_html = f"<div class='news-desc'>{desc[:200]}…</div>" if desc else ""
        st.markdown(f"""<div class='{card_class}'>
        <div style='display:flex;justify-content:space-between;align-items:flex-start;gap:10px'>
        <div style='flex:1'>
        <div style='display:flex;align-items:center;gap:6px;margin-bottom:5px'>
        <span class='news-source-badge' style='background:{src_color}22;color:{src_color};border:1px solid {src_color}44'>{source}</span>
        {sent_label}
        </div>
        <div class='news-title' style='{"font-size:0.95em;font-weight:600" if hero else ""}'>{title}</div>
        {desc_html}
        </div>
        <div style='font-size:0.7em;color:#3a3a5a;white-space:nowrap;margin-top:2px'>{time_str}</div>
        </div>
        {f'<div style="margin-top:7px"><a href="{link}" style="font-size:0.72em;color:#7c6fff;text-decoration:none">Read more →</a></div>' if link else ''}
        </div>""",unsafe_allow_html=True)

    with news_t1:
        with st.spinner("Fetching live news…"):
            all_news = fetch_all_market_news()

        if all_news:
            # Source filter
            all_sources = list(dict.fromkeys([n["source"] for n in all_news]))
            src_filter = st.multiselect("Filter sources",all_sources,default=all_sources,key="news_src_filter",label_visibility="collapsed")
            filtered = [n for n in all_news if n["source"] in src_filter]

            # Sentiment summary
            bull_ct = sum(1 for n in filtered if guess_sentiment(n["title"])=="bull")
            bear_ct = sum(1 for n in filtered if guess_sentiment(n["title"])=="bear")
            neut_ct = len(filtered)-bull_ct-bear_ct
            total_sent = len(filtered)
            if total_sent > 0:
                bull_pct = round(bull_ct/total_sent*100)
                bear_pct = round(bear_ct/total_sent*100)
                neut_pct = 100-bull_pct-bear_pct
                overall_sent = "Bullish" if bull_ct>bear_ct*1.3 else ("Bearish" if bear_ct>bull_ct*1.3 else "Mixed")
                sent_col = "#00e676" if overall_sent=="Bullish" else ("#ff5252" if overall_sent=="Bearish" else "#ffd740")
                st.markdown(f"""<div style='background:#0c0c1c;border:1px solid #1a1a38;border-radius:11px;padding:12px 16px;margin-bottom:12px;display:flex;align-items:center;gap:16px;flex-wrap:wrap'>
                <div><span style='font-size:0.68em;color:#4040a0;text-transform:uppercase;letter-spacing:0.08em'>Market Sentiment</span>
                <div style='font-size:1em;font-weight:700;color:{sent_col};margin-top:2px'>{overall_sent}</div></div>
                <div style='display:flex;gap:12px;font-size:0.8em'>
                <span>📈 <span style='color:#00e676;font-weight:600'>{bull_ct}</span> bullish ({bull_pct}%)</span>
                <span>📉 <span style='color:#ff5252;font-weight:600'>{bear_ct}</span> bearish ({bear_pct}%)</span>
                <span>➡️ <span style='color:#ffd740;font-weight:600'>{neut_ct}</span> neutral ({neut_pct}%)</span>
                </div>
                <div style='flex:1;background:#141428;border-radius:6px;height:6px;overflow:hidden'>
                <div style='height:100%;background:linear-gradient(90deg,#00e676 {bull_pct}%,#ff5252 {bull_pct+bear_pct}%,#ffd740 100%)'></div>
                </div>
                </div>""",unsafe_allow_html=True)

            # Hero story (top item)
            if filtered: render_news_card(filtered[0], hero=True)

            # Rest in 2 columns
            rest = filtered[1:25]
            if rest:
                nc1,nc2 = st.columns(2)
                for i,n in enumerate(rest):
                    with (nc1 if i%2==0 else nc2): render_news_card(n)
        else:
            st.info("Unable to fetch news. Check internet connection.")
            st.markdown("<div style='font-size:0.8em;color:#4040a0;margin-top:8px'>Tip: Enable auto-refresh in the sidebar to keep news updated.</div>",unsafe_allow_html=True)

    with news_t2:
        news_tk_input = st.text_input("Ticker","",placeholder="e.g. NVDA AAPL TSLA",key="news_tk_input")
        news_tk = news_tk_input.upper().strip() if news_tk_input else ""
        if news_tk:
            tickers_to_fetch = [t.strip() for t in news_tk.split() if t.strip()][:3]
            for tk in tickers_to_fetch:
                lp_n = fetch_live_price(tk)
                if lp_n:
                    lc = "#00e676" if lp_n["change_pct"]>0 else "#ff5252"
                    st.markdown(f"""<div style='background:#0c0c1c;border:1px solid #1a1a38;border-radius:10px;padding:10px 14px;margin-bottom:8px;display:flex;align-items:center;gap:12px'>
                    <span style='font-weight:700;color:#a78bfa;font-size:1.05em'>{tk}</span>
                    <span style='font-size:1.1em;font-weight:700;color:#e2e2f0'>${lp_n['price']}</span>
                    <span style='color:{lc};font-weight:600'>{"▲" if lp_n["change_pct"]>0 else "▼"} {abs(lp_n["change_pct"])}%</span>
                    </div>""",unsafe_allow_html=True)
                with st.spinner(f"Fetching {tk} news…"):
                    tn = fetch_ticker_news(tk,12)
                if tn:
                    for n in tn: render_news_card(n)
                    if ai:
                        if st.button(f"🤖 AI: Impact of today's {tk} news?",key=f"ai_news_{tk}"):
                            nc2 = news_to_context(tn,8)
                            macro = fetch_all_indexes()
                            prompt = f"Stock:{tk} Price:${lp_n['price'] if lp_n else 'N/A'} Change:{lp_n['change_pct'] if lp_n else 'N/A'}% VIX:{macro.get('VIX',{}).get('value','N/A')}\nNews:\n{nc2}\n**SENTIMENT** **KEY CATALYST** **PRICE IMPACT** **TRADE IMPLICATION** **WATCH FOR**"
                            with st.spinner("…"): result = groq_ask(ai,prompt)
                            render_ai_box(f"NEWS ANALYSIS — {tk}",result)
                else:
                    st.info(f"No recent news for {tk}.")

    with news_t3:
        search_q = st.text_input("Search",placeholder="e.g. Fed rates semiconductor tariffs AI earnings",key="news_search_q")
        if search_q:
            with st.spinner("Searching…"):
                all_mkt_news = fetch_all_market_news()
            terms = search_q.lower().split()
            matched = [n for n in all_mkt_news if any(t in n["title"].lower() for t in terms)]
            if matched:
                st.markdown(f"<div style='font-size:0.78em;color:#5050a0;margin-bottom:8px'>{len(matched)} results for '{search_q}'</div>",unsafe_allow_html=True)
                for n in matched[:20]: render_news_card(n)
            else:
                st.info("No matching news. Try different keywords.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — TRADING
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.markdown("<div style='font-size:0.78em;color:#4040a0;margin-bottom:14px'>Live trading with Alpaca Markets. Paper trading enabled.</div>",unsafe_allow_html=True)

    if not st.session_state.get("alpaca_connected", False):
        st.info("🔗 Connect to Alpaca in the sidebar to start trading.")
    else:
        client = st.session_state.get("alpaca_client")
        acc = st.session_state.get("alpaca_account", {})

        # Account Overview
        if acc:
            c1,c2,c3,c4 = st.columns(4)
            with c1:
                st.markdown(f"""<div class='metric-tile'>
                <div class='mt-label'>Portfolio Value</div>
                <div class='mt-value' style='color:#00e676'>${acc.get('portfolio_value',0):,.2f}</div>
                </div>""",unsafe_allow_html=True)
            with c2:
                st.markdown(f"""<div class='metric-tile'>
                <div class='mt-label'>Cash</div>
                <div class='mt-value' style='color:#ffd740'>${acc.get('cash',0):,.2f}</div>
                </div>""",unsafe_allow_html=True)
            with c3:
                st.markdown(f"""<div class='metric-tile'>
                <div class='mt-label'>Buying Power</div>
                <div class='mt-value' style='color:#a78bfa'>${acc.get('buying_power',0):,.2f}</div>
                </div>""",unsafe_allow_html=True)
            with c4:
                st.markdown(f"""<div class='metric-tile'>
                <div class='mt-label'>Day Trading Power</div>
                <div class='mt-value' style='color:#69f0ae'>${acc.get('day_trading_buying_power',0):,.2f}</div>
                </div>""",unsafe_allow_html=True)

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#1a1a38,transparent);margin:16px 0'></div>",unsafe_allow_html=True)

        # Place Order Section
        st.markdown("<div class='section-title'>📝 Place Order</div>",unsafe_allow_html=True)
        order_c1,order_c2,order_c3 = st.columns([2,1,1])

        with order_c1:
            trade_ticker_input = st.text_input("Ticker", placeholder="e.g. AAPL", key="trade_ticker")
            trade_ticker = trade_ticker_input.upper().strip() if trade_ticker_input else ""
        with order_c2:
            trade_side = st.selectbox("Side", ["BUY", "SELL"], key="trade_side")
        with order_c3:
            trade_qty = st.number_input("Quantity", min_value=1, value=1, key="trade_qty")

        order_c4,order_c5,order_c6 = st.columns([1,1,1])
        with order_c4:
            order_type_sel = st.selectbox("Order Type", ["market", "limit", "stop"], key="order_type_sel")
        with order_c5:
            limit_price = st.number_input("Limit Price $", min_value=0.01, step=0.01, key="limit_price") if order_type_sel == "limit" else None
        with order_c6:
            stop_price = st.number_input("Stop Price $", min_value=0.01, step=0.01, key="stop_price") if order_type_sel == "stop" else None

        # Live price preview
        if trade_ticker:
            lp_trade = fetch_live_price(trade_ticker)
            if lp_trade:
                st.markdown(f"""<div style='background:#0c0c1c;border:1px solid #1a1a38;border-radius:10px;padding:10px 14px;margin:12px 0;display:flex;align-items:center;gap:12px'>
                <span style='font-weight:700;color:#a78bfa'>{trade_ticker}</span>
                <span style='font-size:1.1em;font-weight:700;color:#e2e2f0'>${lp_trade['price']}</span>
                <span style='color:{"#00e676" if lp_trade["change_pct"]>0 else "#ff5252"}'>{"▲" if lp_trade["change_pct"]>0 else "▼"} {abs(lp_trade["change_pct"])}%</span>
                </div>""",unsafe_allow_html=True)

        # Submit button
        if st.button("📤 Submit Order", use_container_width=True, type="primary", key="submit_order"):
            if not trade_ticker:
                st.error("Please enter a ticker symbol.")
            else:
                with st.spinner("Placing order…"):
                    success, result = place_alpaca_order(
                        client, trade_ticker, trade_qty, trade_side.lower(),
                        order_type_sel, limit_price, stop_price
                    )
                    if success:
                        st.success(f"✅ Order submitted successfully! Order ID: `{result.id}`")
                        st.session_state["alpaca_orders"] = get_alpaca_orders(client)
                    else:
                        st.error(f"❌ Order failed: {result}")

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#1a1a38,transparent);margin:16px 0'></div>",unsafe_allow_html=True)

        # ══════════════════════════════════════════════════════════════════════════════
        # LIVE POSITIONS — Auto-updating with Buy/Sell/Liquidate
        # ══════════════════════════════════════════════════════════════════════════════

        # Fetch positions fresh
        positions = []
        conn_error = None
        try:
            if client:
                positions = get_alpaca_positions(client)
        except Exception as e:
            conn_error = str(e)

        # Quick actions bar
        qa_col1, qa_col2, qa_col3 = st.columns([3, 1, 1])
        with qa_col1:
            st.markdown("<div class='section-title'>📊 Live Positions</div>",unsafe_allow_html=True)
        with qa_col2:
            refresh_btn = st.button("🔄 Refresh", use_container_width=True, key="refresh_pos")
        with qa_col3:
            liq_all_btn = st.button("🔥 Liquidate All", use_container_width=True, key="liq_all", type="secondary")

        if refresh_btn:
            st.rerun()

        # Show connection error if any
        if conn_error:
            st.error(f"Connection error: {conn_error}")

        # Handle liquidate all
        if liq_all_btn and positions:
            st.session_state["show_liq_confirm"] = True

        if st.session_state.get("show_liq_confirm") and positions:
            st.markdown("<div style='background:#1a0505;border:2px solid #ff5252;border-radius:12px;padding:14px 18px;margin:12px 0'>",unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:1.1em;font-weight:700;color:#ff5252;margin-bottom:6px'>⚠️ Liquidate All {len(positions)} Position(s)?</div>",unsafe_allow_html=True)
            st.markdown("<div style='font-size:0.85em;color:#c8c8f0;margin-bottom:12px'>This will close ALL positions at market prices. This action cannot be undone.</div>",unsafe_allow_html=True)

            liq_col1, liq_col2 = st.columns(2)
            with liq_col1:
                if st.button("✅ Yes, Liquidate Everything", use_container_width=True, key="confirm_liq_all", type="primary"):
                    success_count = 0
                    for pos in positions:
                        try:
                            close_alpaca_position(client, pos["symbol"])
                            success_count += 1
                        except:
                            pass
                    st.success(f"✅ Liquidated {success_count}/{len(positions)} positions")
                    st.session_state["show_liq_confirm"] = False
                    st.rerun()
            with liq_col2:
                if st.button("Cancel", use_container_width=True, key="cancel_liq_all"):
                    st.session_state["show_liq_confirm"] = False
                    st.rerun()
            st.markdown("</div>",unsafe_allow_html=True)

        # Positions Section
        if not positions:
            st.markdown("<div style='text-align:center;padding:32px;color:#4040a0;background:#0c0c1c;border:1px solid #1a1a38;border-radius:12px'><div style='font-size:1.8em;margin-bottom:8px'>📭</div><div style='font-weight:600'>No open positions</div><div style='font-size:0.85em;margin-top:4px'>Start trading to see positions here</div></div>",unsafe_allow_html=True)
        else:
            total_pnl = sum(pos.get("unrealized_plc", 0) for pos in positions)
            total_pnl_pct = sum(pos.get("unrealized_plpc", 0) for pos in positions) / len(positions) * 100 if positions else 0
            total_pnl_color = "#00e676" if total_pnl >= 0 else "#ff5252"

            st.markdown(f"""<div style='background:#0c0c1c;border:1px solid #252550;border-radius:10px;padding:12px 16px;margin:12px 0;display:flex;justify-content:space-between;align-items:center'>
            <span style='font-size:0.85em;color:#5050a0'>Total Unrealized P/L</span>
            <span style='font-size:1.2em;font-weight:700;color:{total_pnl_color}'>${total_pnl:+,.2f} ({total_pnl_pct:+.2f}%)</span>
            </div>""",unsafe_allow_html=True)

            for idx, pos in enumerate(positions):
                pnl_color = "#00e676" if pos.get("unrealized_plc", 0) >= 0 else "#ff5252"
                ticker = pos.get("symbol", "N/A")
                qty = float(pos.get("qty", 0))
                avg_entry = float(pos.get("avg_entry_price", 0))
                current_price = float(pos.get("current_price", 0))
                market_value = float(pos.get("market_value", 0))
                unrealized_pnl = float(pos.get("unrealized_plc", 0))
                unrealized_pnl_pct = float(pos.get("unrealized_plpc", 0)) * 100 if pos.get("unrealized_plpc") else 0
                side = pos.get("side", "long")

                pct_25 = max(1, int(qty * 0.25))
                pct_50 = max(1, int(qty * 0.50))

                pos_key = f"pos_{idx}_{ticker}"

                # Position card
                st.markdown(f"""<div class='obs-card' style='border-left:3px solid {"#00e676" if side=="long" else "#ff5252"};padding:14px 16px;margin-bottom:8px'>
                <div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:10px'>
                    <div style='display:flex;align-items:center;gap:10px'>
                        <span style='font-weight:700;color:#a78bfa;font-size:1.1em'>{ticker}</span>
                        <span style='font-size:0.75em;color:#5050a0;background:#0c0c1c;padding:2px 8px;border-radius:8px'>{side.upper()}</span>
                    </div>
                    <div style='text-align:right'>
                        <div style='font-size:0.72em;color:#4040a0'>P/L</div>
                        <div style='font-size:1.1em;font-weight:700;color:{pnl_color}'>${unrealized_pnl:+,.2f} ({unrealized_pnl_pct:+.2f}%)</div>
                    </div>
                </div>

                <div style='display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:10px;font-size:0.82em'>
                    <div style='background:#0c0c1c;padding:8px;border-radius:8px'>
                        <div style='color:#4040a0;font-size:0.85em'>Qty</div>
                        <div style='color:#e2e2f0;font-weight:600'>{qty:.0f}</div>
                    </div>
                    <div style='background:#0c0c1c;padding:8px;border-radius:8px'>
                        <div style='color:#4040a0;font-size:0.85em'>Avg Entry</div>
                        <div style='color:#e2e2f0;font-weight:600'>${avg_entry:.2f}</div>
                    </div>
                    <div style='background:#0c0c1c;padding:8px;border-radius:8px'>
                        <div style='color:#4040a0;font-size:0.85em'>Current</div>
                        <div style='color:#e2e2f0;font-weight:600'>${current_price:.2f}</div>
                    </div>
                    <div style='background:#0c0c1c;padding:8px;border-radius:8px'>
                        <div style='color:#4040a0;font-size:0.85em'>Value</div>
                        <div style='color:#e2e2f0;font-weight:600'>${market_value:,.2f}</div>
                    </div>
                </div>
                </div>""",unsafe_allow_html=True)

                # Action buttons for this position
                act_col1, act_col2, act_col3, act_col4 = st.columns([1, 1, 1, 2])

                with act_col1:
                    buy_btn = st.button("📈 Buy More", use_container_width=True, key=f"{pos_key}_buy")
                    if buy_btn:
                        st.session_state["active_trade"] = {"type": "buy", "ticker": ticker, "pos_idx": idx, "qty": qty}

                with act_col2:
                    sell_25_btn = st.button(f"📉 Sell {pct_25} (25%)", use_container_width=True, key=f"{pos_key}_sell25")
                    if sell_25_btn:
                        try:
                            place_alpaca_order(client, ticker, pct_25, "sell", "market")
                            st.success(f"✅ Sold {pct_25} shares of {ticker}")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Order failed: {str(e)}")

                with act_col3:
                    sell_50_btn = st.button(f"📉 Sell {pct_50} (50%)", use_container_width=True, key=f"{pos_key}_sell50")
                    if sell_50_btn:
                        try:
                            place_alpaca_order(client, ticker, pct_50, "sell", "market")
                            st.success(f"✅ Sold {pct_50} shares of {ticker}")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Order failed: {str(e)}")

                with act_col4:
                    close_btn = st.button("🔴 Close All", use_container_width=True, key=f"{pos_key}_sell100")
                    if close_btn:
                        try:
                            close_alpaca_position(client, ticker)
                            st.success(f"✅ Closed {ticker} position")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Order failed: {str(e)}")

                # Buy More inline form
                if st.session_state.get("active_trade", {}).get("ticker") == ticker:
                    st.markdown("<div style='background:#081a10;border:1px solid #00e676;border-radius:8px;padding:10px;margin-top:8px'>",unsafe_allow_html=True)
                    st.markdown(f"<div style='font-size:0.85em;color:#00e676;font-weight:600;margin-bottom:6px'>📈 BUY MORE {ticker}</div>",unsafe_allow_html=True)

                    b_col1, b_col2, b_col3, b_col4 = st.columns([2, 1, 1, 1])
                    with b_col1:
                        buy_qty = st.number_input("Shares", min_value=1, value=max(1, int(qty * 0.25)), key=f"{pos_key}_buy_qty")
                    with b_col2:
                        buy_type = st.selectbox("Type", ["market", "limit"], index=0, key=f"{pos_key}_buy_type")
                    with b_col3:
                        st.markdown("<div style='height:26px'></div>",unsafe_allow_html=True)
                        if st.button("✅ Execute Buy", use_container_width=True, key=f"{pos_key}_buy_exec", type="primary"):
                            try:
                                place_alpaca_order(client, ticker, buy_qty, "buy", buy_type)
                                st.success(f"✅ Bought {buy_qty} shares of {ticker}")
                                st.session_state["active_trade"] = None
                                st.rerun()
                            except Exception as e:
                                st.error(f"Order failed: {str(e)}")
                    with b_col4:
                        st.markdown("<div style='height:26px'></div>",unsafe_allow_html=True)
                        if st.button("Cancel", use_container_width=True, key=f"{pos_key}_buy_cancel"):
                            st.session_state["active_trade"] = None
                            st.rerun()

                    st.markdown("</div>",unsafe_allow_html=True)

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#1a1a38,transparent);margin:16px 0'></div>",unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 — FUNDAMENTALS
# ══════════════════════════════════════════════════════════════════════════════
with tab7:
    st.markdown("<div style='font-size:0.95em;font-weight:700;color:#c8c8f0;margin-bottom:3px'>Fundamental Analysis</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.78em;color:#4040a0;margin-bottom:14px'>Financial statements · SEC 10-K/8-K filings · Analyst estimates · Combined technical + fundamental rating · AI forecast</div>", unsafe_allow_html=True)

    # ── Ticker selector
    fund_all_tickers = list(dict.fromkeys([t for tks in STOCK_UNIVERSE.values() for t in tks]))
    fc1, fc2 = st.columns([3, 1])
    with fc1:
        fund_ticker = st.selectbox("Select Stock", fund_all_tickers, key="fund_ticker_sel")
    with fc2:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        fund_load_btn = st.button("📊 Load Fundamentals", use_container_width=True, key="fund_load_btn", type="primary")

    if fund_load_btn:
        st.session_state["fund_active_ticker"] = fund_ticker
        st.session_state["fund_data"] = None
        st.session_state["fund_sec"] = None
        st.session_state["fund_ai_result"] = None

    ft = st.session_state.get("fund_active_ticker")

    if ft:
        # ── Load data
        if st.session_state.get("fund_data") is None:
            with st.spinner(f"Fetching financials for {ft}…"):
                st.session_state["fund_data"] = fetch_financials_deep(ft)
        if st.session_state.get("fund_sec") is None:
            with st.spinner(f"Fetching SEC filings for {ft}…"):
                st.session_state["fund_sec"] = fetch_sec_filings(ft)

        fin = st.session_state["fund_data"]
        sec = st.session_state["fund_sec"]
        info = fin.get("info", {})
        lp_fund = fetch_live_price(ft) or {}

        # ── Company header
        lc = "#00e676" if lp_fund.get("change_pct", 0) >= 0 else "#ff5252"
        arrow = "▲" if lp_fund.get("change_pct", 0) >= 0 else "▼"
        st.markdown(f"""<div style='background:linear-gradient(135deg,#0c0c22,#0a0a1c);border:1px solid #252550;border-radius:14px;padding:18px 22px;margin-bottom:16px'>
        <div style='display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px'>
        <div>
          <div style='font-size:1.6em;font-weight:800;color:#e2e2f0'>{info.get('longName', ft)}</div>
          <div style='font-size:0.78em;color:#5050a0;margin-top:4px'>{info.get('sector','N/A')} · {info.get('industry','N/A')} · {info.get('exchange','N/A')}</div>
        </div>
        <div style='text-align:right'>
          <div style='font-size:1.8em;font-weight:800;color:#e2e2f0'>${lp_fund.get('price','N/A')}</div>
          <div style='font-size:0.9em;color:{lc};font-weight:700'>{arrow} {abs(lp_fund.get('change_pct',0)):.2f}%</div>
        </div>
        </div>
        <div style='display:flex;flex-wrap:wrap;gap:14px;margin-top:14px;font-size:0.82em'>
        <span><span style='color:#4040a0'>Market Cap </span><span style='color:#c8c8f0;font-weight:600'>{fmt_num(info.get('marketCap',0))}</span></span>
        <span><span style='color:#4040a0'>EV </span><span style='color:#c8c8f0;font-weight:600'>{fmt_num(info.get('enterpriseValue',0))}</span></span>
        <span><span style='color:#4040a0'>52W High </span><span style='color:#00e676;font-weight:600'>${safe_float(info.get('fiftyTwoWeekHigh',0)):.2f}</span></span>
        <span><span style='color:#4040a0'>52W Low </span><span style='color:#ff5252;font-weight:600'>${safe_float(info.get('fiftyTwoWeekLow',0)):.2f}</span></span>
        <span><span style='color:#4040a0'>Beta </span><span style='color:#a78bfa;font-weight:600'>{safe_float(info.get('beta',0)):.2f}</span></span>
        <span><span style='color:#4040a0'>Employees </span><span style='color:#c8c8f0;font-weight:600'>{info.get('fullTimeEmployees','N/A'):,}</span></span>
        </div>
        </div>""", unsafe_allow_html=True)

        # ── Combined score tiles
        fund_score = compute_fundamental_score(fin)
        df_tech = st.session_state.get("active_df", pd.DataFrame())
        ml_tech = st.session_state.get("active_ml", {})
        sc_tech = st.session_state.get("active_score", {}) or {}
        if st.session_state.get("active_ticker") != ft or df_tech.empty:
            with st.spinner("Loading technical data…"):
                df_tech = fetch_data(ft)
                df_tech = compute_indicators(df_tech)
                ml_tech = build_ml_signal(df_tech)
                sc_tech = compute_score(df_tech, ml_tech)

        tech_score_val = safe_float(sc_tech.get("final_score", 50))
        combined_score = round(fund_score * 0.4 + tech_score_val * 0.6)

        def combined_signal(s):
            if s >= 72: return "STRONG BUY", "#00e676"
            if s >= 58: return "BUY", "#69f0ae"
            if s >= 44: return "HOLD", "#ffd740"
            if s >= 30: return "WEAK", "#ff9800"
            return "AVOID", "#ff5252"

        csig, csig_color = combined_signal(combined_score)

        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            st.markdown(f"""<div class='obs-card' style='text-align:center;padding:16px'>
            <div class='section-title'>Fundamental Score</div>
            <div style='font-size:2.2em;font-weight:800;color:{score_color(fund_score)}'>{fund_score}</div>
            <div style='font-size:0.7em;color:#4040a0'>/100</div></div>""", unsafe_allow_html=True)
        with sc2:
            st.markdown(f"""<div class='obs-card' style='text-align:center;padding:16px'>
            <div class='section-title'>Technical Score</div>
            <div style='font-size:2.2em;font-weight:800;color:{score_color(tech_score_val)}'>{tech_score_val:.0f}</div>
            <div style='font-size:0.7em;color:#4040a0'>/100</div></div>""", unsafe_allow_html=True)
        with sc3:
            st.markdown(f"""<div class='obs-card' style='text-align:center;padding:16px'>
            <div class='section-title'>ML Probability</div>
            <div style='font-size:2.2em;font-weight:800;color:{score_color(ml_tech.get("confidence",0))}'>{ml_tech.get("confidence",0)}%</div>
            <div style='font-size:0.7em;color:#4040a0'>Bullish</div></div>""", unsafe_allow_html=True)
        with sc4:
            st.markdown(f"""<div style='background:linear-gradient(135deg,#0a0a18,#0d0d28);border:2px solid {csig_color};border-radius:14px;padding:16px;text-align:center'>
            <div class='section-title'>Combined Rating</div>
            <div style='font-size:2.2em;font-weight:800;color:{csig_color}'>{combined_score}</div>
            <div style='font-size:0.78em;font-weight:700;color:{csig_color};margin-top:4px'>{csig}</div></div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:16px 0'></div>", unsafe_allow_html=True)

        # ── Valuation metrics
        st.markdown("<div class='section-title'>Valuation & Key Ratios</div>", unsafe_allow_html=True)
        vm_cols = st.columns(6)
        val_metrics = [
            ("Trailing P/E", f"{safe_float(info.get('trailingPE',0)):.1f}x"),
            ("Forward P/E", f"{safe_float(info.get('forwardPE',0)):.1f}x"),
            ("EV/EBITDA", f"{safe_float(info.get('enterpriseToEbitda',0)):.1f}x"),
            ("P/S Ratio", f"{safe_float(info.get('priceToSalesTrailing12Months',0)):.1f}x"),
            ("P/B Ratio", f"{safe_float(info.get('priceToBook',0)):.1f}x"),
            ("PEG Ratio", f"{safe_float(info.get('pegRatio',0)):.2f}x"),
        ]
        for i, (lbl, val) in enumerate(val_metrics):
            with vm_cols[i]:
                st.markdown(f"""<div class='metric-tile'><div class='mt-label'>{lbl}</div><div class='mt-value' style='font-size:1.1em'>{val}</div></div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        pm_cols = st.columns(6)
        perf_metrics = [
            ("Profit Margin", fmt_num(info.get('profitMargins',0), pct=True, dollar=False)),
            ("Operating Margin", fmt_num(info.get('operatingMargins',0), pct=True, dollar=False)),
            ("Gross Margin", fmt_num(info.get('grossMargins',0), pct=True, dollar=False)),
            ("ROE", fmt_num(info.get('returnOnEquity',0), pct=True, dollar=False)),
            ("ROA", fmt_num(info.get('returnOnAssets',0), pct=True, dollar=False)),
            ("Debt/Equity", f"{safe_float(info.get('debtToEquity',0)):.1f}%"),
        ]
        for i, (lbl, val) in enumerate(perf_metrics):
            with pm_cols[i]:
                st.markdown(f"""<div class='metric-tile'><div class='mt-label'>{lbl}</div><div class='mt-value' style='font-size:1.1em'>{val}</div></div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:16px 0'></div>", unsafe_allow_html=True)

        # ── Financial Statements tabs
        st.markdown("<div class='section-title'>Financial Statements</div>", unsafe_allow_html=True)
        fs_t1, fs_t2, fs_t3 = st.tabs(["📈 Income Statement", "🏦 Balance Sheet", "💵 Cash Flow"])

        def render_fin_table(df, max_cols=4):
            if df is None or df.empty:
                st.info("Financial data not available.")
                return
            try:
                df2 = df.iloc[:, :max_cols].copy()
                df2.columns = [str(c)[:10] if hasattr(c, 'strftime') else str(c)[:10] for c in df2.columns]
                df2.index = [str(i) for i in df2.index]
                def fmt_cell(x):
                    try:
                        v = float(x)
                        if abs(v) >= 1e12: return f"${v/1e12:.2f}T"
                        if abs(v) >= 1e9:  return f"${v/1e9:.2f}B"
                        if abs(v) >= 1e6:  return f"${v/1e6:.2f}M"
                        return f"${v:,.0f}"
                    except: return str(x)
                try:
                    styled = df2.applymap(fmt_cell)
                except AttributeError:
                    styled = df2.map(fmt_cell)
                st.dataframe(styled, use_container_width=True)
            except Exception as e:
                st.error(f"Error displaying table: {e}")

        with fs_t1:
            render_fin_table(fin.get("income_stmt"))
            st.markdown("<div style='font-size:0.72em;color:#4040a0;margin-top:8px'>Annual figures · Last 4 fiscal years</div>", unsafe_allow_html=True)
        with fs_t2:
            render_fin_table(fin.get("balance_sheet"))
        with fs_t3:
            render_fin_table(fin.get("cash_flow"))

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:16px 0'></div>", unsafe_allow_html=True)

        # ── Earnings history
        st.markdown("<div class='section-title'>Earnings History</div>", unsafe_allow_html=True)
        ed = fin.get("earnings_dates")
        if ed is not None and not ed.empty:
            try:
                ed2 = ed.head(8).copy()
                ed2 = ed2.reset_index()
                rows_html = ""
                for _, row in ed2.iterrows():
                    try:
                        date_str = str(row.iloc[0])[:10]
                        eps_est = safe_float(row.get("EPS Estimate", row.get("eps_estimate", np.nan)))
                        eps_act = safe_float(row.get("Reported EPS", row.get("reported_eps", np.nan)))
                        rev_est = safe_float(row.get("Revenue Estimate", 0))
                        surprise = ""
                        beat_color = "#5050a0"
                        if eps_est and eps_act and eps_est != 0:
                            diff = ((eps_act - eps_est) / abs(eps_est)) * 100
                            beat_color = "#00e676" if diff >= 0 else "#ff5252"
                            surprise = f"{'▲' if diff>=0 else '▼'} {abs(diff):.1f}%"
                        rows_html += f"""<div class='obs-card' style='padding:10px 15px;margin:4px 0;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:0.82em'>
                        <span style='color:#a78bfa;font-weight:600'>{date_str}</span>
                        <span><span style='color:#4040a0'>Est EPS </span><span style='color:#c8c8f0'>${eps_est:.2f}</span></span>
                        <span><span style='color:#4040a0'>Actual EPS </span><span style='color:{beat_color};font-weight:700'>${eps_act:.2f}</span></span>
                        <span style='color:{beat_color};font-weight:700'>{surprise}</span>
                        </div>"""
                    except: continue
                st.markdown(rows_html, unsafe_allow_html=True)
            except Exception as e:
                st.info(f"Earnings data parsing issue: {e}")
        else:
            st.info("Earnings history not available via yfinance for this ticker.")

        # ── Analyst data
        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:16px 0'></div>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Analyst Coverage</div>", unsafe_allow_html=True)
        ac1, ac2 = st.columns(2)
        with ac1:
            st.markdown("<div class='obs-card'>", unsafe_allow_html=True)
            st.markdown("<div style='font-size:0.72em;color:#7c6fff;font-weight:700;margin-bottom:10px'>PRICE TARGETS</div>", unsafe_allow_html=True)
            targets = fin.get("analyst_price_targets")
            if targets is not None:
                try:
                    if isinstance(targets, dict):
                        mean_t = safe_float(targets.get('mean', 0))
                        high_t = safe_float(targets.get('high', 0))
                        low_t  = safe_float(targets.get('low', 0))
                    else:
                        mean_t = safe_float(targets['mean'].iloc[0])
                        high_t = safe_float(targets['high'].iloc[0])
                        low_t  = safe_float(targets['low'].iloc[0])
                    curr   = safe_float(lp_fund.get('price', 0))
                    upside = ((mean_t - curr) / curr * 100) if curr > 0 else 0
                    render_kv("Mean Target", f"${mean_t:.2f}", "#a78bfa")
                    render_kv("High Target", f"${high_t:.2f}", "#00e676")
                    render_kv("Low Target",  f"${low_t:.2f}",  "#ff5252")
                    render_kv("Upside to Mean", f"{upside:+.1f}%", "#00e676" if upside > 0 else "#ff5252")
                    render_kv("Consensus", info.get('recommendationKey','N/A').upper(), "#ffd740")
                    render_kv("# Analysts", str(info.get('numberOfAnalystOpinions','N/A')), "#c8c8f0")
                except: st.info("Price target data unavailable.")
            else:
                st.info("No analyst price targets available.")
            st.markdown("</div>", unsafe_allow_html=True)
        with ac2:
            st.markdown("<div class='obs-card'>", unsafe_allow_html=True)
            st.markdown("<div style='font-size:0.72em;color:#7c6fff;font-weight:700;margin-bottom:10px'>RECENT UPGRADES / DOWNGRADES</div>", unsafe_allow_html=True)
            recs = fin.get("recommendations")
            if recs is not None and not recs.empty:
                try:
                    for _, row in recs.head(6).iterrows():
                        firm = row.get('Firm', row.get('firm', 'Unknown'))
                        to_g = row.get('To Grade', row.get('toGrade', 'N/A'))
                        from_g = row.get('From Grade', row.get('fromGrade', ''))
                        action = row.get('Action', row.get('action', ''))
                        gc = "#00e676" if any(w in str(to_g).lower() for w in ['buy','outperform','overweight','strong']) else ("#ff5252" if any(w in str(to_g).lower() for w in ['sell','underperform','underweight','reduce']) else "#ffd740")
                        from_str = f" ← {from_g}" if from_g else ""
                        st.markdown(f"""<div style='background:#0c0c1c;border:1px solid #1a1a38;border-radius:8px;padding:8px 12px;margin:3px 0;display:flex;justify-content:space-between;align-items:center;font-size:0.8em'>
                        <span style='color:#c8c8f0;font-weight:600'>{firm}</span>
                        <span style='color:{gc};font-weight:700'>{to_g}{from_str}</span>
                        </div>""", unsafe_allow_html=True)
                except: st.info("Recommendation data unavailable.")
            else:
                st.info("No recent analyst ratings available.")
            st.markdown("</div>", unsafe_allow_html=True)

        # ── SEC Filing status
        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:16px 0'></div>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>SEC Filings Retrieved</div>", unsafe_allow_html=True)
        sec_c1, sec_c2 = st.columns(2)
        with sec_c1:
            has_10k = bool(sec.get("10k_text"))
            color_10k = "#00e676" if has_10k else "#ff5252"
            st.markdown(f"""<div class='obs-card' style='border-left:3px solid {color_10k}'>
            <div style='font-size:0.72em;color:{color_10k};font-weight:700'>10-K ANNUAL REPORT (MD&A)</div>
            <div style='font-size:0.78em;color:#5050a0;margin-top:4px'>Date: {sec.get('10k_date','N/A')}</div>
            <div style='font-size:0.75em;color:#4040a0;margin-top:6px'>{"✅ Retrieved — " + str(len(sec.get('10k_text',''))) + " characters" if has_10k else "❌ Not retrieved"}</div>
            </div>""", unsafe_allow_html=True)
        with sec_c2:
            has_8k = bool(sec.get("8k_text"))
            color_8k = "#00e676" if has_8k else "#ff5252"
            st.markdown(f"""<div class='obs-card' style='border-left:3px solid {color_8k}'>
            <div style='font-size:0.72em;color:{color_8k};font-weight:700'>8-K EARNINGS PRESS RELEASE</div>
            <div style='font-size:0.78em;color:#5050a0;margin-top:4px'>Date: {sec.get('8k_date','N/A')}</div>
            <div style='font-size:0.75em;color:#4040a0;margin-top:6px'>{"✅ Retrieved — " + str(len(sec.get('8k_text',''))) + " characters" if has_8k else "❌ Not retrieved"}</div>
            </div>""", unsafe_allow_html=True)

        if sec.get("error"):
            st.warning(f"SEC EDGAR note: {sec['error']}")

        # Expandable raw excerpts
        if sec.get("10k_text"):
            with st.expander("📄 View 10-K MD&A Excerpt"):
                st.markdown(f"<div style='font-size:0.8em;color:#8080c0;line-height:1.8;white-space:pre-wrap'>{sec['10k_text'][:4000]}</div>", unsafe_allow_html=True)
        if sec.get("8k_text"):
            with st.expander("📄 View Earnings Press Release (8-K) Excerpt"):
                st.markdown(f"<div style='font-size:0.8em;color:#8080c0;line-height:1.8;white-space:pre-wrap'>{sec['8k_text'][:3000]}</div>", unsafe_allow_html=True)

        # ── AI Full Analysis
        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:16px 0'></div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:0.92em;font-weight:700;color:#c8c8f0;margin-bottom:8px'>🤖 AI Comprehensive Analysis</div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:0.76em;color:#4040a0;margin-bottom:12px'>Synthesizes financial statements · SEC filings · Technical signals · ML model · Analyst data → full investment report with forecast & guidance</div>", unsafe_allow_html=True)

        if not ai:
            st.info("Enter Groq API key in sidebar to generate AI analysis.")
        else:
            gen_btn = st.button("🤖 Generate Full Investment Report", use_container_width=True, key="fund_ai_btn", type="primary")
            if gen_btn:
                st.session_state["fund_ai_result"] = None
                prompt = build_fundamentals_prompt(ft, fin, sec, sc_tech, ml_tech, fund_score, lp_fund)
                with st.spinner(f"🤖 AI analyzing {ft} financials, SEC filings, and technicals — this takes ~20 seconds…"):
                    result = groq_ask(ai, prompt, max_tokens=3000)
                st.session_state["fund_ai_result"] = result

            if st.session_state.get("fund_ai_result"):
                render_ai_box(f"OBSIDIAN AI — {ft} INVESTMENT REPORT", st.session_state["fund_ai_result"])

    else:
        st.markdown("""<div class='obs-card' style='text-align:center;padding:56px'>
        <div style='font-size:2em;margin-bottom:10px'>📊</div>
        <div style='color:#a78bfa;font-weight:700;font-size:1.05em;margin-bottom:8px'>Fundamental Analysis</div>
        <div style='color:#4040a0;font-size:0.86em;line-height:1.9'>
        Select a stock above and click <b style='color:#c8c8f0'>Load Fundamentals</b>.<br>
        The app will fetch financial statements, SEC 10-K and 8-K filings,<br>
        analyst targets, and combine them with technical + ML signals<br>
        into a comprehensive investment report.
        </div></div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 8 — MODEL INTELLIGENCE (Phases 2, 3, 4)
# ══════════════════════════════════════════════════════════════════════════════
with tab8:
    st.markdown("<div style='font-size:0.95em;font-weight:700;color:#c8c8f0;margin-bottom:3px'>Model Intelligence</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.78em;color:#4040a0;margin-bottom:14px'>Walk-Forward Validation · Market Regime Analysis · SHAP Attribution · Drift Detection · Institutional Backtest · Sentiment Validation</div>", unsafe_allow_html=True)

    mi_all_tickers = list(dict.fromkeys([t for tks in STOCK_UNIVERSE.values() for t in tks]))
    mc1, mc2 = st.columns([3,1])
    with mc1:
        mi_ticker = st.selectbox("Select Stock for Analysis", mi_all_tickers, key="mi_ticker_sel")
    with mc2:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        mi_run_btn = st.button("🧠 Run Full Model Audit", use_container_width=True, key="mi_run_btn", type="primary")

    if mi_run_btn:
        st.session_state["mi_active_ticker"] = mi_ticker
        for k in ["mi_wfo","mi_shap","mi_drift","mi_backtest","mi_sentiment"]:
            st.session_state[k] = None

    mi_t = st.session_state.get("mi_active_ticker")

    if mi_t:
        if st.session_state.get("mi_wfo") is None:
            with st.spinner(f"Loading data & running Walk-Forward Engine for {mi_t}…"):
                df_mi = fetch_data(mi_t)
                df_mi = compute_indicators(df_mi)
                st.session_state["mi_df"] = df_mi

        df_mi = st.session_state.get("mi_df", pd.DataFrame())

        # Parallel compute all modules
        if not df_mi.empty:
            if st.session_state.get("mi_wfo") is None:
                with st.spinner("Walk-Forward Engine (5 folds)…"):
                    st.session_state["mi_wfo"] = walk_forward_engine(df_mi, n_splits=5)
            if st.session_state.get("mi_shap") is None:
                with st.spinner("SHAP Attribution…"):
                    st.session_state["mi_shap"] = compute_shap_attribution(df_mi)
            if st.session_state.get("mi_drift") is None:
                with st.spinner("Drift Detection…"):
                    st.session_state["mi_drift"] = compute_drift_metrics(df_mi)
            if st.session_state.get("mi_backtest") is None:
                with st.spinner("Institutional Backtest…"):
                    st.session_state["mi_backtest"] = institutional_backtest(df_mi, mi_t)
            if st.session_state.get("mi_sentiment") is None:
                with st.spinner("Sentiment Feature Validation…"):
                    # Score recent news with keyword heuristic → map to [-1,+1]
                    news_mi = fetch_ticker_news(mi_t, 20)
                    bull = sum(1 for n in news_mi if guess_sentiment(n.get("title","")) == "bull")
                    bear = sum(1 for n in news_mi if guess_sentiment(n.get("title","")) == "bear")
                    tot  = max(len(news_mi), 1)
                    sent_score = (bull - bear) / tot
                    st.session_state["mi_sentiment"] = validate_sentiment_feature(df_mi, sent_score)

        wfo    = st.session_state.get("mi_wfo")    or {}
        shap_r = st.session_state.get("mi_shap")   or {}
        drift  = st.session_state.get("mi_drift")  or {}
        bt     = st.session_state.get("mi_backtest") or {}
        sent_v = st.session_state.get("mi_sentiment") or {}

        # ─────────────────────────────────────────────────────────────────
        # SECTION 1: Walk-Forward Results
        # ─────────────────────────────────────────────────────────────────
        st.markdown("<div class='section-title' style='margin-top:6px'>Walk-Forward Validation — 5 Non-Overlapping OOS Folds</div>", unsafe_allow_html=True)
        if wfo.get("error") and not wfo.get("folds"):
            st.warning(f"WFO: {wfo.get('error','Unknown error')}")
        else:
            # Overall metrics strip
            ws1,ws2,ws3,ws4,ws5 = st.columns(5)
            def wfo_tile(col, label, val, color="#c8c8f0", suffix=""):
                col.markdown(f"""<div class='metric-tile' style='text-align:center'>
                <div class='mt-label'>{label}</div>
                <div class='mt-value' style='color:{color};font-size:1.25em'>{val}{suffix}</div></div>""", unsafe_allow_html=True)
            sh_c = "#00e676" if (wfo.get("overall_sharpe") or 0) > 0.5 else ("#ffd740" if (wfo.get("overall_sharpe") or 0) > 0 else "#ff5252")
            wfo_tile(ws1,"OOS Sharpe", wfo.get("overall_sharpe","N/A"), sh_c)
            wfo_tile(ws2,"Max Drawdown", wfo.get("overall_max_dd","N/A"), "#ff5252", "%")
            wfo_tile(ws3,"Win Rate", wfo.get("overall_win_rate","N/A"), "#a78bfa", "%")
            wfo_tile(ws4,"Total Trades", wfo.get("overall_trades","N/A"), "#c8c8f0")
            wfo_tile(ws5,"WFO Brier", wfo.get("brier_wfo","N/A"), "#ffd740")

            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

            # Per-fold table
            folds = wfo.get("folds", [])
            if folds:
                fdf = pd.DataFrame(folds)[["fold","date_start","date_end","bars_oos","trades","win_rate","avg_ret","sharpe","max_dd","brier"]]
                fdf.columns = ["Fold","From","To","OOS Bars","Trades","Win%","Avg Ret%","Sharpe","Max DD%","Brier"]
                st.dataframe(fdf, use_container_width=True, hide_index=True)

            # Regime breakdown
            regime_stats = wfo.get("regime_stats", {})
            if regime_stats:
                st.markdown("<div style='font-size:0.72em;color:#7c6fff;font-weight:700;margin:12px 0 8px;letter-spacing:1px'>PERFORMANCE BY MARKET REGIME</div>", unsafe_allow_html=True)
                reg_cols = st.columns(len(regime_stats))
                for ci, (rname, rdata) in enumerate(regime_stats.items()):
                    rc = rdata.get("color","#c8c8f0")
                    sh_col = "#00e676" if (rdata.get("sharpe") or 0) > 0.5 else ("#ffd740" if (rdata.get("sharpe") or 0) > 0 else "#ff5252")
                    with reg_cols[ci]:
                        st.markdown(f"""<div class='obs-card' style='border-left:3px solid {rc};padding:12px'>
                        <div style='font-size:0.7em;color:{rc};font-weight:700;margin-bottom:8px'>{rname.upper()}</div>
                        <div style='font-size:0.78em'><span style='color:#4040a0'>Trades </span><span style='color:#c8c8f0'>{rdata.get('n','N/A')}</span></div>
                        <div style='font-size:0.78em'><span style='color:#4040a0'>Win Rate </span><span style='color:#a78bfa'>{rdata.get('win_rate','N/A')}%</span></div>
                        <div style='font-size:0.78em'><span style='color:#4040a0'>Sharpe </span><span style='color:{sh_col}'>{rdata.get('sharpe','N/A')}</span></div>
                        <div style='font-size:0.78em'><span style='color:#4040a0'>Max DD </span><span style='color:#ff5252'>{rdata.get('max_dd','N/A')}%</span></div>
                        </div>""", unsafe_allow_html=True)

            # OOS prediction scatter (equity curve by fold)
            oos_preds = wfo.get("oos_predictions", [])
            if oos_preds:
                oos_df_chart = pd.DataFrame(oos_preds)
                oos_df_chart["cum_ret"] = (1 + (oos_df_chart["ret"] * oos_df_chart["signal"])).cumprod() - 1
                oos_df_chart["cum_bh"]  = (1 + oos_df_chart["ret"]).cumprod() - 1
                fig_eq = go.Figure()
                fig_eq.add_trace(go.Scatter(x=oos_df_chart["date"], y=(oos_df_chart["cum_ret"]*100).round(2),
                    name="Strategy (OOS)", line=dict(color="#7c6fff", width=2)))
                fig_eq.add_trace(go.Scatter(x=oos_df_chart["date"], y=(oos_df_chart["cum_bh"]*100).round(2),
                    name="Buy & Hold", line=dict(color="#2a2a5a", width=1, dash="dash")))
                fig_eq.update_layout(
                    height=220, margin=dict(l=0,r=0,t=20,b=0),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#5050a0", size=10),
                    xaxis=dict(gridcolor="#0e0e28"), yaxis=dict(gridcolor="#0e0e28", title="Cum Return %"),
                    legend=dict(font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
                    title=dict(text="Walk-Forward OOS Equity Curve", font=dict(color="#7c6fff", size=11)),
                )
                st.plotly_chart(fig_eq, use_container_width=True, config={"displayModeBar":False})

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:16px 0'></div>", unsafe_allow_html=True)

        # ─────────────────────────────────────────────────────────────────
        # SECTION 2: SHAP Attribution
        # ─────────────────────────────────────────────────────────────────
        st.markdown("<div class='section-title'>SHAP Per-Prediction Feature Attribution</div>", unsafe_allow_html=True)
        sh1, sh2 = st.columns([3,2])
        with sh1:
            if not SHAP_AVAILABLE:
                st.warning("shap not installed. Run: pip install shap")
            elif shap_r.get("available"):
                sv_list = shap_r["shap_values"]
                base    = shap_r["base_value"]
                pred    = shap_r["prediction"]
                st.markdown(f"<div style='font-size:0.76em;color:#5050a0;margin-bottom:10px'>Base value: <b style='color:#c8c8f0'>{base}</b> → Model output: <b style='color:#a78bfa'>{pred}</b> · SHAP decomposition for latest bar</div>", unsafe_allow_html=True)

                max_abs = max(abs(v) for _, v in sv_list) if sv_list else 1
                for fname, fval in sv_list[:10]:
                    bar_pct = min(abs(fval) / max_abs * 100, 100)
                    fc = "#00e676" if fval > 0 else "#ff5252"
                    sign = "+" if fval >= 0 else ""
                    st.markdown(f"""<div style='margin:4px 0'>
                    <div style='display:flex;justify-content:space-between;font-size:0.75em;margin-bottom:2px'>
                      <span style='color:#c8c8f0'>{fname}</span>
                      <span style='color:{fc};font-weight:700'>{sign}{fval:+.4f}</span>
                    </div>
                    <div style='background:#0c0c22;border-radius:4px;height:6px'>
                      <div style='width:{bar_pct:.0f}%;height:6px;border-radius:4px;background:{fc}'></div>
                    </div></div>""", unsafe_allow_html=True)
                st.markdown("<div style='font-size:0.65em;color:#2a2a4a;margin-top:8px'>Positive SHAP → pushes prediction bullish · Negative → pushes bearish</div>", unsafe_allow_html=True)
            elif shap_r.get("error"):
                st.info(f"SHAP: {shap_r['error']}")
            else:
                st.info("SHAP values not computed yet.")

        with sh2:
            if shap_r.get("available"):
                sv_list = shap_r["shap_values"][:8]
                names   = [f for f,_ in sv_list]
                vals    = [v for _,v in sv_list]
                colors  = ["#00e676" if v > 0 else "#ff5252" for v in vals]
                fig_sh = go.Figure(go.Bar(
                    x=vals, y=names, orientation="h",
                    marker_color=colors,
                    text=[f"{v:+.4f}" for v in vals],
                    textposition="outside",
                    textfont=dict(size=9, color="#8080c0"),
                ))
                fig_sh.update_layout(
                    height=280, margin=dict(l=0,r=40,t=10,b=0),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#5050a0", size=10),
                    xaxis=dict(gridcolor="#0e0e28", zeroline=True, zerolinecolor="#2a2a5a"),
                    yaxis=dict(gridcolor="rgba(0,0,0,0)", autorange="reversed"),
                    showlegend=False,
                )
                st.plotly_chart(fig_sh, use_container_width=True, config={"displayModeBar":False})

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:16px 0'></div>", unsafe_allow_html=True)

        # ─────────────────────────────────────────────────────────────────
        # SECTION 3: Drift Detection
        # ─────────────────────────────────────────────────────────────────
        st.markdown("<div class='section-title'>Concept Drift & OOD Detection</div>", unsafe_allow_html=True)
        drift_score = drift.get("drift_score", 0)
        drift_alert = drift.get("drift_alert", False)
        rec         = drift.get("recommendation","N/A")
        alert_c     = "#ff5252" if drift_alert else ("#ffd740" if drift_score > 20 else "#00e676")
        st.markdown(f"""<div style='background:{"#200008" if drift_alert else "#081808"};border:1px solid {alert_c};border-radius:10px;padding:12px 16px;margin-bottom:14px'>
        <div style='font-size:0.85em;font-weight:700;color:{alert_c}'>{rec}</div>
        <div style='font-size:0.75em;color:#4040a0;margin-top:4px'>Drifted features ({drift_score}% of monitored): {", ".join(drift.get("drifted_features",[]) or ["None"])}</div>
        </div>""", unsafe_allow_html=True)

        ks_res  = drift.get("ks_results",  {})
        psi_res = drift.get("psi_results", {})
        if ks_res:
            dc1, dc2 = st.columns(2)
            with dc1:
                st.markdown("<div style='font-size:0.7em;color:#7c6fff;font-weight:700;margin-bottom:8px'>KS TEST RESULTS</div>", unsafe_allow_html=True)
                for feat, kd in ks_res.items():
                    p   = kd.get("p", 1)
                    sig = p < 0.05
                    pc  = "#ff5252" if sig else "#00e676"
                    st.markdown(f"""<div style='display:flex;justify-content:space-between;font-size:0.78em;padding:4px 0;border-bottom:1px solid #0e0e28'>
                    <span style='color:#c8c8f0'>{feat}</span>
                    <span>KS={kd.get('stat','N/A')} <span style='color:{pc};font-weight:700'>p={p}</span></span></div>""", unsafe_allow_html=True)
            with dc2:
                st.markdown("<div style='font-size:0.7em;color:#7c6fff;font-weight:700;margin-bottom:8px'>POPULATION STABILITY INDEX (PSI)</div>", unsafe_allow_html=True)
                for feat, psi_v in psi_res.items():
                    if psi_v is None: continue
                    psi_c = "#ff5252" if psi_v > 0.25 else ("#ffd740" if psi_v > 0.10 else "#00e676")
                    label = "MAJOR SHIFT" if psi_v > 0.25 else ("SOME CHANGE" if psi_v > 0.10 else "STABLE")
                    st.markdown(f"""<div style='display:flex;justify-content:space-between;font-size:0.78em;padding:4px 0;border-bottom:1px solid #0e0e28'>
                    <span style='color:#c8c8f0'>{feat}</span>
                    <span style='color:{psi_c};font-weight:700'>PSI={psi_v} · {label}</span></div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:16px 0'></div>", unsafe_allow_html=True)

        # ─────────────────────────────────────────────────────────────────
        # SECTION 4: Institutional Backtest
        # ─────────────────────────────────────────────────────────────────
        st.markdown("<div class='section-title'>Institutional Backtest — Gross vs Net (with Transaction Costs)</div>", unsafe_allow_html=True)

        # Cost parameters
        bc1, bc2, bc3 = st.columns(3)
        with bc1:
            comm_pct = st.slider("Commission % (per side)", 0.0, 0.5, 0.10, 0.01, key="mi_comm") / 100
        with bc2:
            slip_mult = st.slider("Slippage (× ATR)", 0.0, 0.5, 0.10, 0.05, key="mi_slip")
        with bc3:
            fixed_fee_val = st.number_input("Fixed Fee ($)", min_value=0.0, max_value=5.0, value=0.0, step=0.25, key="mi_fee")

        if bt.get("error") and bt.get("n_trades", 0) == 0:
            st.warning(f"Backtest: {bt.get('error')}")
        else:
            bt1,bt2,bt3,bt4 = st.columns(4)
            def bt_tile(col, label, gross_v, net_v, suffix=""):
                gc = "#00e676" if (gross_v or 0) > 0 else "#ff5252"
                nc = "#00e676" if (net_v or 0) > 0 else "#ff5252"
                col.markdown(f"""<div class='metric-tile'>
                <div class='mt-label'>{label}</div>
                <div style='display:flex;gap:12px;margin-top:4px'>
                  <div><div style='font-size:0.6em;color:#4040a0'>GROSS</div><div style='font-size:1em;font-weight:700;color:{gc}'>{gross_v}{suffix}</div></div>
                  <div><div style='font-size:0.6em;color:#4040a0'>NET</div><div style='font-size:1em;font-weight:700;color:{nc}'>{net_v}{suffix}</div></div>
                </div></div>""", unsafe_allow_html=True)

            bt_tile(bt1,"Total Return",bt.get("gross_total_return","N/A"),bt.get("net_total_return","N/A"),"%")
            bt_tile(bt2,"Sharpe",bt.get("gross_sharpe","N/A"),bt.get("net_sharpe","N/A"))
            bt_tile(bt3,"Max Drawdown",bt.get("gross_max_dd","N/A"),bt.get("net_max_dd","N/A"),"%")
            bt_tile(bt4,"Win Rate",bt.get("win_rate_gross","N/A"),bt.get("win_rate_net","N/A"),"%")

            # Fee drag summary
            drag = bt.get("fee_drag",0) or 0
            total_fees = bt.get("total_fees_pct",0) or 0
            n_trades_bt = bt.get("n_trades",0)
            st.markdown(f"""<div style='background:#100a00;border:1px solid #ff9800;border-radius:8px;padding:10px 14px;margin:10px 0;font-size:0.82em'>
            <span style='color:#ff9800;font-weight:700'>Fee Drag: {drag}pp</span> &nbsp;|&nbsp;
            <span style='color:#4040a0'>Total cost across all trades: {total_fees}%</span> &nbsp;|&nbsp;
            <span style='color:#4040a0'>Trades: {n_trades_bt}</span> &nbsp;|&nbsp;
            <span style='color:#4040a0'>Commission: {bt.get("commission_pct","N/A")}% · Slippage mult: {bt.get("slippage_mult","N/A")}×ATR</span>
            </div>""", unsafe_allow_html=True)

            # Recent trades table
            trades_bt = bt.get("trades", [])
            if trades_bt:
                tdf = pd.DataFrame(trades_bt)[["date","entry","proba","gross_ret","net_ret","cost_pct","regime"]]
                tdf.columns = ["Date","Entry $","ML Prob","Gross Ret%","Net Ret%","Cost%","Regime"]
                st.dataframe(tdf, use_container_width=True, hide_index=True)

        if st.button("♻ Rerun Backtest with New Costs", key="mi_rerun_bt"):
            with st.spinner("Recalculating…"):
                df_mi2 = st.session_state.get("mi_df", pd.DataFrame())
                if not df_mi2.empty:
                    st.session_state["mi_backtest"] = institutional_backtest(df_mi2, mi_t, comm_pct, slip_mult, fixed_fee_val)
            st.rerun()

        st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#22225a,transparent);margin:16px 0'></div>", unsafe_allow_html=True)

        # ─────────────────────────────────────────────────────────────────
        # SECTION 5: Sentiment Feature Validation
        # ─────────────────────────────────────────────────────────────────
        st.markdown("<div class='section-title'>LLM Sentiment — Permutation Importance Validation</div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:0.76em;color:#4040a0;margin-bottom:12px'>Sentiment must earn its weight via measurable OOS accuracy lift before being used in position sizing.</div>", unsafe_allow_html=True)

        if sent_v.get("error") and sent_v.get("quant_accuracy") is None:
            st.warning(f"Sentiment validation: {sent_v.get('error')}")
        else:
            sv1, sv2, sv3, sv4 = st.columns(4)
            earns    = sent_v.get("sentiment_earns_weight", False)
            lift_val = sent_v.get("sentiment_lift", 0) or 0
            perm_imp = sent_v.get("permutation_importance", 0) or 0
            weight   = sent_v.get("sentiment_weight", 0) or 0
            earns_c  = "#00e676" if earns else "#ff5252"
            sv1.markdown(f"""<div class='metric-tile' style='text-align:center'>
            <div class='mt-label'>Quant-Only OOS Accuracy</div>
            <div class='mt-value' style='color:#a78bfa'>{sent_v.get('quant_accuracy','N/A')}%</div></div>""", unsafe_allow_html=True)
            sv2.markdown(f"""<div class='metric-tile' style='text-align:center'>
            <div class='mt-label'>+Sentiment OOS Accuracy</div>
            <div class='mt-value' style='color:#a78bfa'>{sent_v.get('sentiment_accuracy','N/A')}%</div></div>""", unsafe_allow_html=True)
            sv3.markdown(f"""<div class='metric-tile' style='text-align:center'>
            <div class='mt-label'>Accuracy Lift</div>
            <div class='mt-value' style='color:{"#00e676" if lift_val > 0 else "#ff5252"}'>{lift_val:+.1f}pp</div></div>""", unsafe_allow_html=True)
            sv4.markdown(f"""<div class='metric-tile' style='text-align:center'>
            <div class='mt-label'>Perm. Importance</div>
            <div class='mt-value' style='color:{earns_c}'>{perm_imp:.4f}</div></div>""", unsafe_allow_html=True)

            verdict_txt = f"✅ Sentiment earns {weight*100:.0f}% weight in sizing" if earns else "❌ Sentiment shows no measurable lift — excluded from model"
            st.markdown(f"""<div style='background:{"#081808" if earns else "#200008"};border:1px solid {earns_c};border-radius:8px;padding:10px 16px;margin-top:8px;font-size:0.82em;color:{earns_c};font-weight:700'>{verdict_txt}</div>""", unsafe_allow_html=True)
            st.markdown("""<div style='font-size:0.68em;color:#2a2a4a;margin-top:6px'>Permutation importance shuffles the feature and measures accuracy drop — near-zero means the feature adds no signal.</div>""", unsafe_allow_html=True)

    else:
        st.markdown("""<div class='obs-card' style='text-align:center;padding:56px'>
        <div style='font-size:2em;margin-bottom:10px'>🧠</div>
        <div style='color:#a78bfa;font-weight:700;font-size:1.05em;margin-bottom:8px'>Model Intelligence</div>
        <div style='color:#4040a0;font-size:0.86em;line-height:1.9'>
        Select a stock and click <b style='color:#c8c8f0'>Run Full Model Audit</b>.<br>
        Runs Walk-Forward Validation · SHAP Attribution · Drift Detection<br>
        Institutional Backtest with fees · Sentiment Permutation Test.
        </div></div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 9 — CONVICTION (Technical + Fundamental + News → Forward-Looking Signal)
# ══════════════════════════════════════════════════════════════════════════════
with tab9:
    st.markdown("""
    <div style='background:linear-gradient(135deg,#0a0a1e,#12123a);border:1px solid #2a2a5a;border-radius:12px;padding:18px 24px;margin-bottom:18px'>
      <div style='font-size:1.35em;font-weight:800;color:#e0e0ff;letter-spacing:.02em'>🎯 Conviction Score</div>
      <div style='color:#6060a0;font-size:0.82em;margin-top:4px'>Forward-looking signal combining Fundamentals (45%) · News Catalysts (35%) · Technicals (20%)<br>
      <span style='color:#9090d0'>Designed to surface setups BEFORE the move — not after technicals confirm it</span></div>
    </div>""", unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 3])
    with col_left:
        conv_ticker = st.text_input("Ticker", value=st.session_state.get("conv_active_ticker",""), key="conv_ticker_input",
                                    placeholder="e.g. AAPL") or ""
        conv_ticker = conv_ticker.upper().strip()
        run_conv = st.button("🎯  Run Conviction Analysis", use_container_width=True, key="run_conv_btn")

    with col_right:
        st.markdown("""<div style='background:#0d0d28;border:1px solid #1e1e44;border-radius:8px;padding:10px 16px;font-size:0.76em;color:#5050a0;line-height:1.85'>
        <b style='color:#9090d0'>Why forward-looking weights?</b><br>
        Technicals (RSI, MACD, EMAs) are lagging by construction — they improve AFTER a stock moves, not before.
        This tab flips the priority: <b style='color:#c0c0e8'>fundamentals and news catalysts lead; technicals confirm.</b>
        A stock with weak technicals but a fresh earnings beat, rising analyst estimates, and positive FCF will
        score highly here — that's the point. It shows you the setup before the crowd piles in.
        </div>""", unsafe_allow_html=True)

    if run_conv and conv_ticker:
        st.session_state["conv_active_ticker"] = conv_ticker
        st.session_state["conv_result"] = None
        st.session_state["conv_ai"] = None
        st.session_state["conv_news"] = None

        with st.spinner(f"Gathering data for {conv_ticker} — technicals, fundamentals, news…"):
            try:
                # ── 1. Price data + technicals
                raw_df = fetch_data(conv_ticker, period="6mo")
                if raw_df is None or raw_df.empty:
                    st.error(f"No price data found for {conv_ticker}.")
                    st.stop()
                df_conv = compute_indicators(raw_df.copy())

                lp_conv = fetch_live_price(conv_ticker) or {"price":"N/A","change_pct":"N/A"}

                # ── 2. Technical score (same calc as Analyse tab)
                tech_score = 50
                try:
                    row = df_conv.iloc[-1]
                    sigs = 0; total = 0
                    def _ts(cond, pts): return (pts, pts) if cond else (0, pts)
                    for cond, pts in [
                        (row.get("Close",0) > row.get("EMA_20",0), 10),
                        (row.get("EMA_20",0) > row.get("EMA_50",0), 8),
                        (row.get("RSI_14",50) > 50 and row.get("RSI_14",50) < 75, 8),
                        (row.get("MACD_Hist",0) > 0, 8),
                        (row.get("ADX",0) > 25, 7),
                        (row.get("Close",0) > row.get("BB_Middle",0), 6),
                        (row.get("Vol_Ratio",1) > 1.2, 5),
                        (row.get("Stoch_K",50) > 40, 5),
                    ]:
                        earned, possible = _ts(cond, pts)
                        sigs += earned; total += possible
                    tech_score = int((sigs / total) * 100) if total > 0 else 50
                except Exception:
                    pass

                # ── 3. ML signal
                ml_conv = {}
                try:
                    ml_conv = build_ml_signal(df_conv)
                except Exception:
                    ml_conv = {"confidence": 50, "proba": 0.5, "disagreement": 20, "uncertainty_level": "Medium"}

                # ── 4. Fundamentals
                fund_conv = {}
                forward_conv = {}
                try:
                    t_obj = yf.Ticker(conv_ticker)
                    fund_conv = {
                        "info": t_obj.info or {},
                        "income_stmt": getattr(t_obj, 'financials', pd.DataFrame()),
                        "cash_flow": getattr(t_obj, 'cashflow', pd.DataFrame()),
                        "eps_trend": getattr(t_obj, 'eps_trend', None),
                        "calendar": getattr(t_obj, 'calendar', None),
                    }
                    # Fundamental quality score (reuse same logic as Fundamentals tab)
                    info_c = fund_conv["info"]
                    f_score = 50
                    pe = safe_float(info_c.get("forwardPE",0) or info_c.get("trailingPE",0))
                    if 0 < pe < 25: f_score += 8
                    elif pe > 50: f_score -= 8
                    ps = safe_float(info_c.get("priceToSalesTrailing12Months",0))
                    if 0 < ps < 5: f_score += 6
                    pb = safe_float(info_c.get("priceToBook",0))
                    if 0 < pb < 3: f_score += 5
                    gm = safe_float(info_c.get("grossMargins",0))
                    if gm > 0.40: f_score += 8
                    elif gm < 0.15: f_score -= 6
                    pm2 = safe_float(info_c.get("profitMargins",0))
                    if pm2 > 0.10: f_score += 6
                    elif pm2 < 0: f_score -= 8
                    de = safe_float(info_c.get("debtToEquity",0))
                    if de < 50: f_score += 5
                    elif de > 200: f_score -= 8
                    roe = safe_float(info_c.get("returnOnEquity",0))
                    if roe > 0.15: f_score += 7
                    elif roe < 0: f_score -= 6
                    rg = safe_float(info_c.get("revenueGrowth",0))
                    if rg > 0.15: f_score += 8
                    elif rg < 0: f_score -= 5
                    fund_score_conv = int(np.clip(f_score, 0, 100))

                    forward_conv = compute_forward_indicators(fund_conv)
                except Exception as e:
                    fund_score_conv = 50
                    forward_conv = {"forward_score": 50, "factors": [], "analyst_consensus":"N/A",
                                    "analyst_count":0,"earnings_days_away":None,"earnings_soon":False,
                                    "fcf_positive":False,"revenue_accel":False,"eps_revision_trend":"N/A"}

                # ── 5. News
                news_items = []
                try:
                    t_news = yf.Ticker(conv_ticker)
                    news_raw = t_news.news or []
                    for n in news_raw[:20]:
                        news_items.append({
                            "title":   n.get("content",{}).get("title","") if isinstance(n.get("content"),dict) else n.get("title",""),
                            "summary": n.get("content",{}).get("summary","") if isinstance(n.get("content"),dict) else n.get("summary",""),
                        })
                except Exception:
                    pass
                news_conv = compute_news_conviction_score(news_items)
                st.session_state["conv_news"] = news_conv

                # ── 6. SEC data (reuse cached if same ticker)
                sec_conv = {"10k_text":"","8k_text":""}
                if st.session_state.get("fund_active_ticker") == conv_ticker and st.session_state.get("fund_sec"):
                    sec_conv = st.session_state["fund_sec"]

                # ── 7. Conviction score
                conviction = compute_conviction(tech_score, ml_conv, fund_score_conv, forward_conv, news_conv)

                st.session_state["conv_result"] = {
                    "conviction": conviction, "tech_score": tech_score,
                    "ml_conv": ml_conv, "fund_score_conv": fund_score_conv,
                    "forward_conv": forward_conv, "news_conv": news_conv,
                    "lp": lp_conv, "fund_data": fund_conv, "sec": sec_conv,
                    "news_items": news_items,
                }

                # ── 8. Groq AI synthesis
                try:
                    prompt_conv = build_conviction_prompt(
                        conv_ticker, lp_conv, conviction, {"tech_score": tech_score},
                        ml_conv, fund_conv, forward_conv, news_conv, sec_conv, news_items
                    )
                    ai_text = groq_ask(st.session_state["groq_client"], prompt_conv, max_tokens=1200)
                    st.session_state["conv_ai"] = ai_text
                except Exception as e:
                    st.session_state["conv_ai"] = f"AI synthesis unavailable: {e}"

            except Exception as e:
                st.error(f"Error running conviction analysis: {e}")

    # ── DISPLAY RESULTS
    conv_res = st.session_state.get("conv_result")
    if conv_res:
        conviction    = conv_res["conviction"]
        tech_score    = conv_res["tech_score"]
        ml_conv       = conv_res["ml_conv"]
        fund_score_v  = conv_res["fund_score_conv"]
        forward_v     = conv_res["forward_conv"]
        news_v        = conv_res["news_conv"]
        lp_v          = conv_res["lp"]
        ticker_label  = st.session_state.get("conv_active_ticker","")

        cv_score  = conviction["conviction"]
        verdict   = conviction["verdict"]
        v_color   = conviction["verdict_color"]
        ci_low    = conviction["ci_low"]
        ci_high   = conviction["ci_high"]

        # ── Hero conviction gauge
        bar_pct = cv_score
        bar_col = v_color
        st.markdown(f"""
        <div style='background:#0a0a20;border:1px solid {v_color}44;border-radius:14px;padding:24px 28px 20px;margin-bottom:18px'>
          <div style='display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px'>
            <div>
              <div style='font-size:0.72em;color:#5050a0;letter-spacing:.12em;text-transform:uppercase;margin-bottom:4px'>CONVICTION SCORE · {ticker_label}</div>
              <div style='font-size:3.4em;font-weight:900;color:{v_color};line-height:1;letter-spacing:-.02em'>{cv_score}</div>
              <div style='font-size:0.68em;color:#4040a0;margin-top:2px'>Range {ci_low}–{ci_high} (uncertainty band)</div>
            </div>
            <div style='text-align:right'>
              <div style='font-size:0.65em;color:#4040a0;letter-spacing:.1em;text-transform:uppercase'>VERDICT</div>
              <div style='font-size:1.8em;font-weight:900;color:{v_color}'>{verdict}</div>
              <div style='font-size:0.72em;color:#5050a0'>Price: ${lp_v.get("price","N/A")} &nbsp;|&nbsp; {lp_v.get("change_pct","N/A")}% today</div>
            </div>
          </div>
          <div style='margin-top:14px;background:#111130;border-radius:6px;height:10px;overflow:hidden'>
            <div style='height:100%;width:{bar_pct}%;background:linear-gradient(90deg,#3a3aff,{bar_col});border-radius:6px;transition:width .6s ease'></div>
          </div>
          <div style='display:flex;justify-content:space-between;font-size:0.6em;color:#2a2a4a;margin-top:3px'><span>0 SELL</span><span>50 HOLD</span><span>100 BUY</span></div>
        </div>""", unsafe_allow_html=True)

        # ── Pillar breakdown
        st.markdown("#### Signal Pillar Breakdown")
        pc1, pc2, pc3, pc4 = st.columns(4)
        def pillar_card(col, label, score, weight, sublabel, color):
            bar = int(score)
            col.markdown(f"""
            <div style='background:#0d0d24;border:1px solid #1e1e44;border-radius:10px;padding:12px 14px;text-align:center'>
              <div style='font-size:0.62em;color:#4040a0;text-transform:uppercase;letter-spacing:.1em'>{label}</div>
              <div style='font-size:0.58em;color:#2a2a4a;margin-bottom:4px'>Weight: {weight}%</div>
              <div style='font-size:2.1em;font-weight:900;color:{color};line-height:1.1'>{score}</div>
              <div style='font-size:0.6em;color:#3a3a6a;margin-top:4px'>{sublabel}</div>
              <div style='background:#0a0a1e;border-radius:4px;height:5px;margin-top:8px;overflow:hidden'>
                <div style='height:100%;width:{bar}%;background:{color};border-radius:4px'></div>
              </div>
            </div>""", unsafe_allow_html=True)

        pillar_card(pc1, "News / Catalysts", conviction["news_score"], 35,
                    news_v.get("sentiment_label","Neutral"),
                    "#00e676" if news_v.get("score",50) >= 60 else ("#ffd740" if news_v.get("score",50) >= 40 else "#ff5252"))
        pillar_card(pc2, "Forward Indicators", conviction["forward_score"], 20,
                    f"{forward_v.get('analyst_consensus','N/A')} · {forward_v.get('analyst_count',0)} analysts",
                    "#00e676" if conviction["forward_score"] >= 60 else ("#ffd740" if conviction["forward_score"] >= 40 else "#ff5252"))
        pillar_card(pc3, "Fundamental Quality", conviction["fund_score"], 25,
                    "Valuation + margins + FCF",
                    "#00e676" if conviction["fund_score"] >= 60 else ("#ffd740" if conviction["fund_score"] >= 40 else "#ff5252"))
        pillar_card(pc4, "Technicals (lagging)", conviction["tech_score"], 20,
                    "EMA · RSI · MACD · ADX",
                    "#00e676" if conviction["tech_score"] >= 60 else ("#ffd740" if conviction["tech_score"] >= 40 else "#ff5252"))

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Two columns: Catalysts + Forward Indicators
        col_cat, col_fwd = st.columns(2)

        with col_cat:
            st.markdown("**News Catalysts Detected**")
            bull_cats = news_v.get("catalysts_bull", [])
            bear_cats = news_v.get("catalysts_bear", [])
            if bull_cats:
                for kw, hdl in bull_cats[:4]:
                    st.markdown(f"""<div style='background:#041408;border-left:3px solid #00e676;border-radius:4px;padding:6px 10px;margin:3px 0;font-size:0.78em'>
                    <span style='color:#00e676;font-weight:700;text-transform:uppercase'>{kw}</span>&nbsp;&nbsp;<span style='color:#4060a0'>{hdl[:70]}</span></div>""", unsafe_allow_html=True)
            if bear_cats:
                for kw, hdl in bear_cats[:3]:
                    st.markdown(f"""<div style='background:#140404;border-left:3px solid #ff5252;border-radius:4px;padding:6px 10px;margin:3px 0;font-size:0.78em'>
                    <span style='color:#ff5252;font-weight:700;text-transform:uppercase'>{kw}</span>&nbsp;&nbsp;<span style='color:#4060a0'>{hdl[:70]}</span></div>""", unsafe_allow_html=True)
            if not bull_cats and not bear_cats:
                st.markdown("<div style='color:#3a3a6a;font-size:0.82em'>No specific catalysts detected in recent headlines</div>", unsafe_allow_html=True)

            st.markdown("**Top Headlines**")
            for h in news_v.get("top_headlines", [])[:5]:
                st.markdown(f"<div style='color:#6060a8;font-size:0.76em;padding:3px 0;border-bottom:1px solid #10103a'>— {h[:100]}</div>", unsafe_allow_html=True)

        with col_fwd:
            st.markdown("**Forward-Looking Factors**")
            factors = forward_v.get("factors", [])
            if factors:
                for ftype, msg in factors:
                    col_ic = "#00e676" if ftype == "bull" else ("#ff5252" if ftype == "bear" else "#ffd740")
                    icon = "▲" if ftype == "bull" else ("▼" if ftype == "bear" else "●")
                    st.markdown(f"""<div style='background:#0a0a20;border-left:3px solid {col_ic};border-radius:4px;padding:6px 10px;margin:3px 0;font-size:0.78em'>
                    <span style='color:{col_ic};font-weight:700'>{icon}</span>&nbsp;<span style='color:#a0a0d0'>{msg}</span></div>""", unsafe_allow_html=True)
            else:
                st.markdown("<div style='color:#3a3a6a;font-size:0.82em'>No forward signals detected</div>", unsafe_allow_html=True)

            # Earnings countdown
            days_away = forward_v.get("earnings_days_away")
            if days_away is not None and days_away >= 0:
                ec = "#ffd740" if days_away <= 14 else ("#9090d0" if days_away <= 30 else "#4040a0")
                cat_note = "<br><span style='color:#ffd740;font-size:0.85em'>Catalyst window — elevated volatility likely</span>" if days_away <= 30 else ""
                st.markdown(f"<div style='background:#0d0d28;border:1px solid {ec}44;border-radius:8px;padding:10px 14px;margin-top:8px;font-size:0.82em'><span style='color:{ec};font-weight:700'>⏰ Earnings in {days_away} days</span>{cat_note}</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── ML confidence strip
        ml_proba = safe_float(ml_conv.get("proba", 0.5))
        ml_conf  = safe_float(ml_conv.get("confidence", 50))
        ml_unc   = ml_conv.get("uncertainty_level","Medium")
        unc_col  = {"Low":"#00e676","Medium":"#ffd740","High":"#ff9800","Very High":"#ff5252"}.get(ml_unc,"#9090d0")
        st.markdown(f"""
        <div style='background:#0a0a20;border:1px solid #1a1a40;border-radius:8px;padding:12px 16px;margin-bottom:12px;display:flex;gap:24px;flex-wrap:wrap;align-items:center'>
          <div><div style='font-size:0.6em;color:#4040a0;text-transform:uppercase;letter-spacing:.1em'>ML Model Signal</div>
               <div style='font-size:1.3em;font-weight:800;color:#9090ff'>{ml_conf:.0f}% Bullish</div></div>
          <div><div style='font-size:0.6em;color:#4040a0;text-transform:uppercase;letter-spacing:.1em'>Calibrated Probability</div>
               <div style='font-size:1.3em;font-weight:800;color:#c0c0ff'>{ml_proba*100:.1f}%</div></div>
          <div><div style='font-size:0.6em;color:#4040a0;text-transform:uppercase;letter-spacing:.1em'>Model Uncertainty</div>
               <div style='font-size:1.3em;font-weight:800;color:{unc_col}'>{ml_unc}</div></div>
          <div style='flex:1;font-size:0.7em;color:#3a3a6a'>ML signal contributes to uncertainty band only — conviction is primarily driven by fundamentals and news catalysts</div>
        </div>""", unsafe_allow_html=True)

        # ── Groq AI synthesis
        st.markdown("#### AI Synthesis")
        ai_res = st.session_state.get("conv_ai","")
        if ai_res:
            sections = ["**VERDICT**","**IS THIS PRE-MOVE OR POST-MOVE?**","**BULL CASE**","**BEAR CASE**",
                        "**KEY CATALYSTS TO WATCH**","**SUGGESTED ACTION**"]
            sec_colors = {"VERDICT": v_color, "IS THIS PRE-MOVE OR POST-MOVE?": "#ffd740",
                          "BULL CASE":"#00e676","BEAR CASE":"#ff5252",
                          "KEY CATALYSTS TO WATCH":"#40c4ff","SUGGESTED ACTION":"#e040fb"}

            cleaned = ai_res
            for sec in sections:
                key = sec.replace("**","")
                col_s = sec_colors.get(key, "#9090d0")
                cleaned = cleaned.replace(sec, f"<div style='color:{col_s};font-weight:800;font-size:0.82em;text-transform:uppercase;letter-spacing:.12em;margin:14px 0 4px'>{key}</div>")

            st.markdown(f"""<div style='background:#080818;border:1px solid #1e1e44;border-radius:10px;padding:18px 22px;font-size:0.82em;color:#c0c0e0;line-height:1.8'>
            {cleaned}</div>""", unsafe_allow_html=True)

            # Regen button
            if st.button("🔄  Regenerate AI Synthesis", key="conv_regen"):
                try:
                    prompt_r = build_conviction_prompt(
                        ticker_label, lp_v, conviction, {"tech_score": tech_score},
                        ml_conv, conv_res["fund_data"], forward_v, news_v,
                        conv_res["sec"], conv_res["news_items"]
                    )
                    st.session_state["conv_ai"] = groq_ask(st.session_state["groq_client"], prompt_r, max_tokens=1200)
                    st.rerun()
                except Exception as ex:
                    st.error(f"Regen error: {ex}")
        else:
            st.markdown("<div style='color:#3a3a6a;font-size:0.82em'>AI synthesis will appear here after running analysis</div>", unsafe_allow_html=True)

    else:
        st.markdown("""<div style='background:#080818;border:1px solid #1e1e44;border-radius:12px;padding:56px 32px;text-align:center'>
        <div style='font-size:2.2em;margin-bottom:12px'>🎯</div>
        <div style='color:#a78bfa;font-weight:700;font-size:1.1em;margin-bottom:10px'>Conviction Score</div>
        <div style='color:#4040a0;font-size:0.84em;line-height:2;max-width:520px;margin:0 auto'>
        Enter a ticker and click <b style='color:#c0c0f0'>Run Conviction Analysis</b>.<br>
        Pulls technicals · fundamentals · analyst estimates · news catalysts<br>
        and synthesises them into a single forward-looking BUY / HOLD / SELL score.<br><br>
        <b style='color:#7060a0'>Designed to show setups BEFORE the move — not after the chart already looks great.</b>
        </div></div>""", unsafe_allow_html=True)


st.markdown("""<div style='text-align:center;padding:24px 0 10px'>
<div style='height:1px;background:linear-gradient(90deg,transparent,#1a1a38,transparent);margin-bottom:14px'></div>
<div style='font-size:0.68em;color:#22224a'>🖤 Obsidian Securities · For informational purposes only · Not financial advice · Always do your own research</div>
</div>""",unsafe_allow_html=True)

