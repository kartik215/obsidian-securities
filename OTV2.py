import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import pandas_ta as ta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy import stats
from datetime import datetime, timedelta
import warnings, time, requests, re
from xml.etree import ElementTree as ET
warnings.filterwarnings('ignore')

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

st.set_page_config(page_title="Obsidian Securities", page_icon="🖤", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
.stApp { background-color: #08080f; color: #e2e2f0; }
.block-container { padding: 1.2rem 2rem; max-width: 1400px; }
::-webkit-scrollbar { width: 5px; } ::-webkit-scrollbar-track { background: #0f0f1e; } ::-webkit-scrollbar-thumb { background: #3a3a6a; border-radius: 3px; }
.obs-header { background: linear-gradient(135deg,#0d0d1a,#151530,#0d0d1a); border:1px solid #2a2a5a; border-radius:20px; padding:32px 40px; margin-bottom:24px; text-align:center; position:relative; overflow:hidden; }
.obs-header::before { content:''; position:absolute; top:0; left:0; right:0; height:2px; background:linear-gradient(90deg,transparent,#7c6fff,#a78bfa,#7c6fff,transparent); }
.obs-card { background:#0f0f1e; border:1px solid #1e1e3f; border-radius:14px; padding:18px 22px; margin-bottom:14px; transition:border-color 0.2s; }
.obs-card:hover { border-color:#3a3a6a; }
.obs-card-accent { background:linear-gradient(135deg,#0f0f22,#0a0a18); border:1px solid #2d2d5a; border-radius:14px; padding:20px 22px; margin-bottom:14px; }
.metric-tile { background:#0f0f1e; border:1px solid #1e1e3a; border-radius:12px; padding:16px 14px; text-align:center; }
.mt-label { font-size:0.7em; color:#7070a0; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:5px; }
.mt-value { font-size:1.35em; font-weight:600; color:#e2e2f0; }
.mt-change { font-size:0.8em; margin-top:3px; }
.sig-strong-buy { background:linear-gradient(135deg,#0a2018,#0d2d1f); border:1.5px solid #00e676; border-radius:12px; padding:16px 22px; color:#00e676; font-size:1.1em; font-weight:600; text-align:center; margin:10px 0; }
.sig-buy { background:linear-gradient(135deg,#0a1e14,#0d2a1a); border:1.5px solid #69f0ae; border-radius:12px; padding:16px 22px; color:#69f0ae; font-size:1.1em; font-weight:600; text-align:center; margin:10px 0; }
.sig-hold { background:linear-gradient(135deg,#1e1a08,#2a2408); border:1.5px solid #ffd740; border-radius:12px; padding:16px 22px; color:#ffd740; font-size:1.1em; font-weight:600; text-align:center; margin:10px 0; }
.sig-avoid { background:linear-gradient(135deg,#200a0a,#2d0d0d); border:1.5px solid #ff5252; border-radius:12px; padding:16px 22px; color:#ff5252; font-size:1.1em; font-weight:600; text-align:center; margin:10px 0; }
.score-bar-bg { background:#1a1a2e; border-radius:8px; height:9px; margin:5px 0 12px 0; overflow:hidden; }
.score-bar-fill { height:100%; border-radius:8px; }
.ind-chip { display:inline-flex; flex-direction:column; align-items:center; background:#0f0f1e; border:1px solid #1e1e3a; border-radius:10px; padding:10px 14px; min-width:92px; margin:3px; }
.ic-label { font-size:0.65em; color:#6060a0; text-transform:uppercase; letter-spacing:0.06em; }
.ic-value { font-size:1em; font-weight:600; color:#c8c8f0; margin-top:3px; }
.chat-msg-user { background:#141428; border:1px solid #2a2a50; border-radius:14px 14px 4px 14px; padding:12px 16px; margin:8px 0; color:#c8c8f0; line-height:1.6; max-width:88%; margin-left:auto; }
.msg-label { font-size:0.7em; color:#6060a0; margin-bottom:5px; }
.chat-msg-ai { background:#0d1a26; border:1px solid #1e3a50; border-left:3px solid #7c6fff; border-radius:4px 14px 14px 14px; padding:16px 20px; margin:8px 0; color:#d0dce8; line-height:1.85; max-width:92%; font-size:0.91em; white-space:pre-wrap; word-wrap:break-word; }
.chat-msg-ai .msg-label { color:#7c6fff; font-weight:600; letter-spacing:0.04em; }
.scan-row { background:#0f0f1e; border:1px solid #1e1e3a; border-radius:11px; padding:12px 18px; margin:5px 0; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; transition:border-color 0.2s; }
.scan-row:hover { border-color:#3a3a6a; }
.scan-pill { background:#1a1a2e; border-radius:18px; padding:3px 11px; font-size:0.76em; font-weight:500; }
.section-title { font-size:0.7em; font-weight:600; text-transform:uppercase; letter-spacing:0.12em; color:#6060a0; margin-bottom:10px; padding-bottom:7px; border-bottom:1px solid #1e1e3a; }
.kv-row { display:flex; justify-content:space-between; align-items:center; padding:7px 0; border-bottom:1px solid #12122a; }
.kv-row:last-child { border-bottom:none; }
.kv-key { font-size:0.8em; color:#6060a0; }
.kv-val { font-size:0.86em; font-weight:600; color:#c8c8f0; }
.portfolio-row { background:#0f0f1e; border:1px solid #1e1e3a; border-radius:11px; padding:14px 18px; margin:5px 0; }
.decision-buy { background:linear-gradient(135deg,#001a0d,#002a14); border:1.5px solid #00e676; border-radius:12px; padding:18px; margin:7px 0; }
.decision-sell { background:linear-gradient(135deg,#1a0000,#2a0000); border:1.5px solid #ff5252; border-radius:12px; padding:18px; margin:7px 0; }
.decision-hold { background:linear-gradient(135deg,#1a1500,#2a2200); border:1.5px solid #ffd740; border-radius:12px; padding:18px; margin:7px 0; }
.live-badge { display:inline-block; background:#001a0d; border:1px solid #00e676; border-radius:18px; padding:2px 9px; font-size:0.7em; color:#00e676; font-weight:600; letter-spacing:0.06em; }
.news-card { background:#0f0f1e; border:1px solid #1e1e3a; border-radius:11px; padding:14px 18px; margin:6px 0; transition:border-color 0.2s; }
.news-card:hover { border-color:#3a3a6a; }
.news-source { font-size:0.68em; color:#7c6fff; font-weight:600; text-transform:uppercase; letter-spacing:0.08em; }
.news-title { font-size:0.88em; color:#c8c8f0; font-weight:500; margin:4px 0; line-height:1.4; }
.news-time { font-size:0.72em; color:#4040a0; }
.option-row { background:#0f0f1e; border:1px solid #1e1e3a; border-radius:10px; padding:12px 16px; margin:4px 0; }
.option-row-rec { border-color:#7c6fff66; background:linear-gradient(135deg,#0d0d22,#12122e); }
.stTabs [data-baseweb="tab-list"] { background:#0f0f1e; border-radius:11px; padding:3px; border:1px solid #1e1e3a; gap:2px; }
.stTabs [data-baseweb="tab"] { background:transparent; border-radius:9px; color:#6060a0; font-size:0.83em; font-weight:500; padding:7px 16px; border:none; }
.stTabs [aria-selected="true"] { background:#1e1e3a !important; color:#a78bfa !important; font-weight:600; }
section[data-testid="stSidebar"] { background:#0a0a14; border-right:1px solid #1a1a30; }
.stButton > button { background:linear-gradient(135deg,#1e1e3f,#2a2a5a); color:#c8c8f0; border:1px solid #3a3a6a; border-radius:9px; font-weight:500; font-size:0.86em; padding:7px 16px; width:100%; }
.stButton > button:hover { background:linear-gradient(135deg,#2a2a5a,#3a3a7a); border-color:#7c6fff; color:#fff; }
.stTextInput > div > div > input, .stTextArea > div > div > textarea, .stSelectbox > div > div { background:#0f0f1e !important; border:1px solid #2a2a4a !important; border-radius:9px !important; color:#e2e2f0 !important; font-size:0.86em !important; }
.stTextInput > div > div > input:focus, .stTextArea > div > div > textarea:focus { border-color:#7c6fff !important; box-shadow:0 0 0 2px rgba(124,111,255,0.15) !important; }
.stNumberInput > div > div > input { background:#0f0f1e !important; border:1px solid #2a2a4a !important; border-radius:9px !important; color:#e2e2f0 !important; }
.stMultiSelect > div > div { background:#0f0f1e !important; border:1px solid #2a2a4a !important; border-radius:9px !important; }
.stDataFrame { border-radius:11px; overflow:hidden; }
#MainMenu, footer, header { visibility:hidden; }
.obs-divider { height:1px; background:linear-gradient(90deg,transparent,#2a2a5a,transparent); margin:18px 0; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="obs-header">
  <div style="font-size:0.7em;letter-spacing:0.25em;color:#6060a0;text-transform:uppercase;margin-bottom:8px;">Advanced Swing Trading Intelligence</div>
  <div style="font-size:2.5em;font-weight:700;background:linear-gradient(135deg,#a78bfa,#c4b5fd,#7c6fff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;letter-spacing:-0.02em;">OBSIDIAN SECURITIES</div>
  <div style="font-size:0.8em;color:#5050a0;margin-top:8px;">Technical Analysis · ML Signals · Options Intelligence · Portfolio Analytics · Live News</div>
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

STOCK_UNIVERSE = {
    "Tech ETFs":["QQQ","XLK","SOXX","IGV","ARKK","SMH","QTUM"],
    "Mega Cap Tech":["AAPL","MSFT","NVDA","GOOGL","META","AMZN","TSLA"],
    "Semiconductors":["AMD","INTC","QCOM","AVGO","MU","AMAT","LRCX","MRVL","KLAC","ASML","TSM","ARM"],
    "Software & Cloud":["CRM","ORCL","ADBE","NOW","SNOW","PLTR","DDOG","ZS","CRWD","HUBS","TEAM"],
    "Growth Tech":["NFLX","UBER","SHOP","MELI","NET","COIN","RBLX","DKNG","ABNB"],
    "AI & Data":["NVDA","PLTR","AI","BBAI","SOUN","IREN","CIEN"],
    "Energy Majors":["XOM","CVX","COP","SLB","EOG","OXY","HAL","BKR"],
    "Clean Energy":["ENPH","FSLR","NEE","PLUG","BE","SEDG","ARRY","RUN"],
    "Energy ETFs":["XLE","VDE","OIH","DRLL"],
    "Pharma & Biotech":["JNJ","PFE","MRNA","ABBV","LLY","GILD","BIIB","REGN","VRTX"],
    "MedTech":["UNH","ABT","MDT","ISRG","TMO","DHR","SYK","EW"],
    "Healthcare ETFs":["XLV","IBB","XBI","ARKG"],
    "Consumer Discretionary":["HD","MCD","NKE","SBUX","TGT","BKNG","AMZN","LULU","CMG"],
    "Consumer Staples":["PG","KO","PEP","COST","WMT","CL","GIS","PM"],
    "Consumer ETFs":["XLY","XLP","VCR"],
    "Big Banks":["JPM","BAC","GS","MS","WFC","C","BLK","SCHW"],
    "Fintech":["V","MA","PYPL","SQ","AFRM","SOFI","NU","COIN"],
    "Finance ETFs":["XLF","KRE","IAI","KBE"],
    "Real Estate":["AMT","PLD","EQIX","SPG","O","VICI"],
    "Utilities":["NEE","DUK","SO","AEP","EXC","PCG"],
    "Commodities ETFs":["GLD","SLV","USO","CORN","WEAT","DBA"],
}

RISK_PROFILES = {
    "🔴 High Risk / High Growth":{"tickers":["COIN","ARKK","PLUG","BE","SEDG","BIIB","AFRM","SOFI","MRVL","SNOW","PLTR","NET","DDOG","SHOP","MU","XBI","ENPH","AMD","FSLR","UBER","RBLX","SOUN"],"description":"High-beta volatile names. Large swings both ways.","border":"#ff5252","bg":"#1a0808","text":"#ff5252"},
    "🟡 Medium Risk / Medium Growth":{"tickers":["MSFT","GOOGL","META","NVDA","CRM","ADBE","NOW","ORCL","AVGO","QCOM","V","MA","JPM","UNH","ABT","HD","NKE","XLK","QQQ","SOXX","CRWD","HUBS"],"description":"Quality compounders. Best balance of growth and stability.","border":"#ffd740","bg":"#1a1608","text":"#ffd740"},
    "🔵 Low Risk / Steady Growth":{"tickers":["AAPL","MSFT","JNJ","PG","KO","PEP","COST","WMT","XOM","CVX","NEE","GS","BLK","TMO","DHR","ISRG","XLV","XLE","XLF","XLP","VZ","T"],"description":"Blue chips and defensives. Capital preservation.","border":"#7c6fff","bg":"#0d0a1e","text":"#a78bfa"},
}

SECTOR_MAP = {
    "AAPL":"Tech","MSFT":"Tech","NVDA":"Semi","GOOGL":"Tech","META":"Tech","AMZN":"Tech","TSLA":"EV/Tech",
    "AMD":"Semi","INTC":"Semi","QCOM":"Semi","AVGO":"Semi","MU":"Semi","AMAT":"Semi","LRCX":"Semi","MRVL":"Semi","KLAC":"Semi","ASML":"Semi","TSM":"Semi","ARM":"Semi",
    "CRM":"Software","ORCL":"Software","ADBE":"Software","NOW":"Software","SNOW":"Software","PLTR":"Software","DDOG":"Software","ZS":"Software","CRWD":"Software","HUBS":"Software","TEAM":"Software",
    "NFLX":"Growth","UBER":"Growth","SHOP":"Growth","MELI":"Growth","NET":"Growth","COIN":"Crypto","RBLX":"Growth","DKNG":"Growth","ABNB":"Growth",
    "XOM":"Energy","CVX":"Energy","COP":"Energy","SLB":"Energy","EOG":"Energy","OXY":"Energy","HAL":"Energy","BKR":"Energy",
    "ENPH":"CleanE","FSLR":"CleanE","NEE":"CleanE","PLUG":"CleanE","BE":"CleanE","SEDG":"CleanE",
    "JNJ":"Health","PFE":"Health","MRNA":"Biotech","ABBV":"Health","LLY":"Health","GILD":"Biotech","BIIB":"Biotech","REGN":"Biotech","VRTX":"Biotech",
    "UNH":"Health","ABT":"MedTech","MDT":"MedTech","ISRG":"MedTech","TMO":"MedTech","DHR":"MedTech",
    "HD":"Consumer","MCD":"Consumer","NKE":"Consumer","SBUX":"Consumer","TGT":"Consumer","BKNG":"Consumer","LULU":"Consumer","CMG":"Consumer",
    "PG":"Staples","KO":"Staples","PEP":"Staples","COST":"Staples","WMT":"Staples","CL":"Staples",
    "JPM":"Finance","BAC":"Finance","GS":"Finance","MS":"Finance","WFC":"Finance","C":"Finance","BLK":"Finance","SCHW":"Finance",
    "V":"Fintech","MA":"Fintech","PYPL":"Fintech","SQ":"Fintech","AFRM":"Fintech","SOFI":"Fintech","NU":"Fintech",
}

SYSTEM_PROMPT = """You are Obsidian AI, an elite quantitative analyst at a top hedge fund. You have access to real-time market news and data that is provided to you in each query.

You specialise in:
- Swing trading, technical analysis, ML signal interpretation
- Options trading (Greeks, IV, strategies for Robinhood)
- Portfolio construction, Kelly Criterion, VaR, correlation analysis
- Entry/exit timing, VWAP analysis, limit order placement
- Interpreting breaking news impact on stocks and sectors

Rules:
- Always reference the live news and market data provided to you
- Be direct, specific, and actionable with exact price levels
- Think like a hedge fund PM, not a retail trader
- Never be vague — tie everything to real numbers
- For options: always specify exact strike, expiry, and max risk"""

NEWS_SOURCES = [
    {"name":"Yahoo Finance","url":"https://feeds.finance.yahoo.com/rss/2.0/headline?s={}&region=US&lang=en-US","type":"rss_ticker"},
    {"name":"Yahoo Finance Markets","url":"https://feeds.finance.yahoo.com/rss/2.0/headline?s=^GSPC,^NDX,^DJI&region=US&lang=en-US","type":"rss"},
    {"name":"Reuters Business","url":"https://feeds.reuters.com/reuters/businessNews","type":"rss"},
    {"name":"CNBC Top News","url":"https://feeds.nbcnews.com/nbcnews/public/news","type":"rss"},
    {"name":"Seeking Alpha","url":"https://seekingalpha.com/feed.xml","type":"rss"},
    {"name":"Investing.com","url":"https://www.investing.com/rss/news.rss","type":"rss"},
    {"name":"MarketWatch","url":"https://feeds.marketwatch.com/marketwatch/topstories/","type":"rss"},
    {"name":"Benzinga","url":"https://www.benzinga.com/feed","type":"rss"},
]

# ══════════════════════════════════════════════════════════════════════════════
# NEWS ENGINE
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=120)
def fetch_news_rss(url, source_name, max_items=8):
    try:
        headers={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        r=requests.get(url,headers=headers,timeout=8)
        if r.status_code!=200: return []
        root=ET.fromstring(r.content)
        items=root.findall(".//item")
        news=[]
        for item in items[:max_items]:
            title=item.findtext("title","").strip()
            link=item.findtext("link","").strip()
            pub=item.findtext("pubDate","").strip()
            desc=item.findtext("description","")
            if desc: desc=re.sub("<[^>]+>","",desc).strip()[:200]
            if title:
                news.append({"source":source_name,"title":title,"link":link,"time":pub,"desc":desc})
        return news
    except: return []

@st.cache_data(ttl=120)
def fetch_ticker_news(ticker, max_items=10):
    try:
        t=yf.Ticker(ticker)
        news=t.news
        if not news: return []
        result=[]
        for n in news[:max_items]:
            result.append({
                "source":n.get("publisher","Yahoo Finance"),
                "title":n.get("title",""),
                "link":n.get("link",""),
                "time":datetime.fromtimestamp(n.get("providerPublishTime",0)).strftime("%b %d %H:%M") if n.get("providerPublishTime") else "",
                "desc":""
            })
        return result
    except: return []

@st.cache_data(ttl=120)
def fetch_all_market_news():
    all_news=[]
    sources_to_try=[
        ("MarketWatch","https://feeds.marketwatch.com/marketwatch/topstories/"),
        ("Reuters","https://feeds.reuters.com/reuters/businessNews"),
        ("CNBC","https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
        ("Benzinga","https://www.benzinga.com/feed"),
        ("Seeking Alpha","https://seekingalpha.com/market_currents.xml"),
        ("Investing.com","https://www.investing.com/rss/news.rss"),
    ]
    for name,url in sources_to_try:
        items=fetch_news_rss(url,name,6)
        all_news.extend(items)
        if len(all_news)>=40: break
    # Also grab Yahoo Finance general market news
    yf_news=fetch_ticker_news("^GSPC",10)
    all_news.extend(yf_news)
    return all_news[:50]

def news_to_context_string(news_list, max_items=10):
    if not news_list: return "No recent news available."
    lines=[]
    for n in news_list[:max_items]:
        lines.append(f"[{n['source']}] {n['title']}")
    return "\n".join(lines)

# ══════════════════════════════════════════════════════════════════════════════
# GROQ ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def init_groq(api_key):
    if not GROQ_AVAILABLE: return None
    try:
        client=Groq(api_key=api_key)
        client.chat.completions.create(messages=[{"role":"user","content":"hi"}],model="llama-3.3-70b-versatile",max_tokens=3)
        return client
    except: return None

def groq_ask(client, prompt, max_tokens=1600):
    if not client: return "⚠️ Groq AI not connected."
    try:
        r=client.chat.completions.create(
            messages=[{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":prompt}],
            model="llama-3.3-70b-versatile",max_tokens=max_tokens,temperature=0.3)
        return r.choices[0].message.content
    except Exception as e:
        err=str(e)
        if "401" in err: return "⚠️ Invalid API key."
        if "429" in err: return "⚠️ Rate limit hit. Wait a moment."
        return f"⚠️ Error: {err}"

def groq_chat(client, messages, max_tokens=1200):
    if not client: return "⚠️ Groq AI not connected."
    try:
        r=client.chat.completions.create(
            messages=[{"role":"system","content":SYSTEM_PROMPT}]+messages,
            model="llama-3.3-70b-versatile",max_tokens=max_tokens,temperature=0.4)
        return r.choices[0].message.content
    except Exception as e:
        err=str(e)
        if "429" in err: return "⚠️ Rate limit hit. Wait a moment."
        return f"⚠️ Error: {err}"

# ══════════════════════════════════════════════════════════════════════════════
# DATA ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def safe_float(val, default=0.0):
    try:
        v=float(val)
        return default if (np.isnan(v) or np.isinf(v)) else v
    except: return default

def fetch_live_price(ticker):
    try:
        t=yf.Ticker(ticker)
        info=t.fast_info
        price=getattr(info,"last_price",None) or getattr(info,"regularMarketPrice",None)
        prev=getattr(info,"previous_close",None)
        if price and prev and prev!=0:
            return {"price":round(float(price),2),"change_pct":round((float(price)-float(prev))/float(prev)*100,2),"prev_close":round(float(prev),2)}
        return None
    except: return None

@st.cache_data(ttl=60)
def fetch_data(ticker, period="2y"):
    try:
        df=yf.download(ticker,period=period,interval="1d",progress=False,auto_adjust=True)
        if df.empty: return pd.DataFrame()
        df.columns=[c[0] if isinstance(c,tuple) else c for c in df.columns]
        df.dropna(inplace=True)
        return df
    except: return pd.DataFrame()

@st.cache_data(ttl=30)
def fetch_intraday(ticker, interval="5m"):
    try:
        period_map={"1m":"1d","5m":"5d","15m":"5d","1h":"1mo","1d":"3mo"}
        df=yf.download(ticker,period=period_map.get(interval,"5d"),interval=interval,progress=False,auto_adjust=True)
        if df.empty: return pd.DataFrame()
        df.columns=[c[0] if isinstance(c,tuple) else c for c in df.columns]
        df.dropna(inplace=True)
        return df
    except: return pd.DataFrame()

@st.cache_data(ttl=30)
def fetch_macro_lite():
    tickers={"VIX":"^VIX","10Y":"^TNX","SPX":"^GSPC","NDX":"^NDX","DJI":"^DJI"}
    result={}
    for name,t in tickers.items():
        try:
            d=yf.download(t,period="5d",interval="1d",progress=False,auto_adjust=True)
            if not d.empty:
                c=safe_float(d["Close"].iloc[-1]); p=safe_float(d["Close"].iloc[-2]) if len(d)>1 else c
                chg=round((c-p)/p*100,2) if p!=0 else 0.0
                result[name]={"value":round(c,2),"change_pct":chg}
        except: pass
    return result

# ══════════════════════════════════════════════════════════════════════════════
# OPTIONS ENGINE
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=15)
def fetch_options_chain(ticker, expiry=None):
    try:
        t=yf.Ticker(ticker)
        exps=t.options
        if not exps: return None, None, []
        if expiry is None or expiry not in exps:
            expiry=exps[0]
        chain=t.option_chain(expiry)
        return chain.calls, chain.puts, list(exps)
    except: return None, None, []

def score_option(row, option_type, current_price, iv_rank=50):
    """Score an option 0-100 for attractiveness."""
    score=0
    try:
        strike=safe_float(row.get("strike",0))
        bid=safe_float(row.get("bid",0))
        ask=safe_float(row.get("ask",0))
        volume=safe_float(row.get("volume",0))
        oi=safe_float(row.get("openInterest",0))
        iv=safe_float(row.get("impliedVolatility",0))
        delta=safe_float(row.get("delta",0))
        mid=(bid+ask)/2 if (bid+ask)>0 else 0

        if bid<=0 or ask<=0 or mid<=0: return 0

        spread_pct=(ask-bid)/mid if mid>0 else 1
        if spread_pct<0.05: score+=25
        elif spread_pct<0.10: score+=15
        elif spread_pct<0.20: score+=8

        if volume>500: score+=20
        elif volume>100: score+=12
        elif volume>10: score+=5

        liq=oi/1000 if oi>0 else 0
        score+=min(int(liq*10),20)

        if 0.25<=abs(delta)<=0.55: score+=20
        elif 0.15<=abs(delta)<0.25: score+=10

        if option_type=="call":
            moneyness=(current_price-strike)/current_price if current_price>0 else 0
        else:
            moneyness=(strike-current_price)/current_price if current_price>0 else 0
        if -0.05<=moneyness<=0.05: score+=15
        elif -0.10<=moneyness<-0.05 or 0.05<moneyness<=0.10: score+=8

        return min(int(score),100)
    except: return 0

def analyze_options_for_ai(calls_df, puts_df, ticker, current_price, expiry):
    """Build a compact options summary for AI analysis."""
    summary_lines=[f"OPTIONS CHAIN: {ticker} | Price: ${current_price} | Expiry: {expiry}"]
    for df, otype in [(calls_df,"CALLS"),(puts_df,"PUTS")]:
        if df is None or df.empty: continue
        df2=df.copy()
        df2.columns=[c.lower().replace(" ","_") for c in df2.columns]
        df2["strike"]=df2["strike"].apply(lambda x: safe_float(x))
        nearby=df2[(df2["strike"]>=current_price*0.92)&(df2["strike"]<=current_price*1.08)].head(6)
        summary_lines.append(f"\n{otype} (nearby strikes):")
        for _,row in nearby.iterrows():
            bid=safe_float(row.get("bid",0)); ask=safe_float(row.get("ask",0))
            iv=safe_float(row.get("impliedvolatility",0))*100
            vol=safe_float(row.get("volume",0)); oi=safe_float(row.get("openinterest",0))
            delta=safe_float(row.get("delta",0))
            summary_lines.append(f"  Strike ${row['strike']:.0f} | Bid${bid:.2f}/Ask${ask:.2f} | IV:{iv:.0f}% | Vol:{vol:.0f} | OI:{oi:.0f} | Δ:{delta:.2f}")
    return "\n".join(summary_lines)

# ══════════════════════════════════════════════════════════════════════════════
# INDICATORS
# ══════════════════════════════════════════════════════════════════════════════

def compute_indicators(df):
    if df.empty or len(df)<50: return df
    try:
        c,h,l,v=df["Close"],df["High"],df["Low"],df["Volume"]
        for p in [5,9,10,20,21,50,100,200]:
            try: df[f"EMA_{p}"]=ta.ema(c,p)
            except: pass
        for p in [10,20,50,200]:
            try: df[f"SMA_{p}"]=ta.sma(c,p)
            except: pass
        try: df["RSI_14"]=ta.rsi(c,14)
        except: pass
        try: df["RSI_7"]=ta.rsi(c,7)
        except: pass
        try:
            macd=ta.macd(c,12,26,9)
            if macd is not None and not macd.empty:
                df["MACD"]=macd.iloc[:,0]; df["MACD_Signal"]=macd.iloc[:,1]; df["MACD_Hist"]=macd.iloc[:,2]
        except: pass
        try:
            stoch=ta.stoch(h,l,c)
            if stoch is not None and not stoch.empty:
                df["Stoch_K"]=stoch.iloc[:,0]; df["Stoch_D"]=stoch.iloc[:,1]
        except: pass
        try: df["MOM_10"]=ta.mom(c,10)
        except: pass
        try: df["ROC_10"]=ta.roc(c,10)
        except: pass
        try: df["Williams_R"]=ta.willr(h,l,c,14)
        except: pass
        try:
            bb=ta.bbands(c,20,2)
            if bb is not None and not bb.empty:
                df["BB_Upper"]=bb.iloc[:,0]; df["BB_Mid"]=bb.iloc[:,1]; df["BB_Lower"]=bb.iloc[:,2]
                bb_range=df["BB_Upper"]-df["BB_Lower"]
                df["BB_Width"]=bb_range/df["BB_Mid"].replace(0,np.nan)
                df["BB_Pct"]=(c-df["BB_Lower"])/(bb_range.replace(0,np.nan))
        except: pass
        try:
            df["ATR_14"]=ta.atr(h,l,c,14)
            df["ATR_Pct"]=df["ATR_14"]/c.replace(0,np.nan)*100
        except: pass
        try: df["OBV"]=ta.obv(c,v)
        except: pass
        try:
            df["Vol_SMA"]=ta.sma(v,20)
            df["Vol_Ratio"]=v/df["Vol_SMA"].replace(0,np.nan)
        except: pass
        try:
            cum_vol=v.cumsum(); cum_tvol=((h+l+c)/3*v).cumsum()
            df["VWAP"]=cum_tvol/cum_vol.replace(0,np.nan)
        except: pass
        try:
            df["Returns"]=c.pct_change()
            df["Log_Returns"]=np.log(c/c.shift(1).replace(0,np.nan))
            df["Volatility_20"]=df["Log_Returns"].rolling(20).std()*np.sqrt(252)
            df["Volatility_5"]=df["Log_Returns"].rolling(5).std()*np.sqrt(252)
            df["Skewness_20"]=df["Returns"].rolling(20).skew()
            df["Kurtosis_20"]=df["Returns"].rolling(20).kurt()
            vol20_mean=df["Volatility_20"].rolling(20).mean()
            df["Z_Score"]=(c-c.rolling(20).mean())/c.rolling(20).std().replace(0,np.nan)
            df["HV_Ratio"]=df["Volatility_5"]/df["Volatility_20"].replace(0,np.nan)
        except: pass
        try:
            adx_r=ta.adx(h,l,c,14)
            if adx_r is not None and not adx_r.empty:
                df["ADX"]=adx_r.iloc[:,0]
        except: pass
        try:
            df["Above_200EMA"]=(c>df["EMA_200"]).astype(int)
            df["Golden_Cross"]=((df["EMA_50"]>df["EMA_200"])&(df["EMA_50"].shift(1)<=df["EMA_200"].shift(1))).astype(int)
            df["Death_Cross"]=((df["EMA_50"]<df["EMA_200"])&(df["EMA_50"].shift(1)>=df["EMA_200"].shift(1))).astype(int)
            df["Resistance_20"]=h.rolling(20).max()
            df["Support_20"]=l.rolling(20).min()
            resist_range=df["Resistance_20"]-c
            df["Near_Resistance"]=(resist_range/c.replace(0,np.nan)<0.02).astype(int)
            support_range=c-df["Support_20"]
            df["Near_Support"]=(support_range/c.replace(0,np.nan)<0.02).astype(int)
            df["Engulfing"]=((df["Close"]>df["Open"])&(df["Close"].shift(1)<df["Open"].shift(1))&
                             (df["Close"]>df["Open"].shift(1))&(df["Open"]<df["Close"].shift(1))).astype(int)
        except: pass
    except Exception as e:
        pass
    return df

# ══════════════════════════════════════════════════════════════════════════════
# ML ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def build_ml_signal(df):
    features=["RSI_14","RSI_7","MACD_Hist","Stoch_K","Stoch_D","BB_Pct","BB_Width","MOM_10",
              "ROC_10","Williams_R","Vol_Ratio","ATR_Pct","Z_Score","HV_Ratio","Skewness_20",
              "Kurtosis_20","ADX","Above_200EMA","Near_Support","Near_Resistance","Engulfing",
              "Volatility_20","Volatility_5"]
    empty={"signal":"N/A","confidence":0,"proba":0.5,"rf_proba":0,"gb_proba":0,"top_features":{}}
    available=[f for f in features if f in df.columns]
    if len(available)<10: return empty
    df2=df.dropna(subset=available).copy()
    if len(df2)<80: return empty
    try:
        df2["Future_Return"]=df2["Close"].shift(-5)/df2["Close"].replace(0,np.nan)-1
        df2["Label"]=(df2["Future_Return"]>0.02).astype(int)
        df2.dropna(subset=["Label"],inplace=True)
        X=df2[available].values; y=df2["Label"].values
        if len(X)<60 or y.sum()<5 or (len(y)-y.sum())<5: return empty
        scaler=StandardScaler(); Xs=scaler.fit_transform(X)
        Xtr,_,ytr,_=train_test_split(Xs,y,test_size=0.2,shuffle=False)
        rf=RandomForestClassifier(n_estimators=150,max_depth=5,min_samples_leaf=4,random_state=42)
        gb=GradientBoostingClassifier(n_estimators=80,max_depth=3,learning_rate=0.05,random_state=42)
        rf.fit(Xtr,ytr); gb.fit(Xtr,ytr)
        latest=scaler.transform(X[-1].reshape(1,-1))
        rfp=rf.predict_proba(latest)[0][1]; gbp=gb.predict_proba(latest)[0][1]; ens=rfp*0.5+gbp*0.5
        imp=pd.Series(rf.feature_importances_,index=available).sort_values(ascending=False).head(5)
        if ens>=0.65: sig="STRONG BUY"
        elif ens>=0.55: sig="BUY"
        elif ens<=0.35: sig="AVOID"
        elif ens<=0.45: sig="WEAK"
        else: sig="NEUTRAL"
        return {"signal":sig,"confidence":round(ens*100,1),"proba":ens,"rf_proba":round(rfp*100,1),"gb_proba":round(gbp*100,1),"top_features":imp.to_dict()}
    except: return empty

def compute_score(df,ml):
    if df.empty or len(df)<2: return {}
    row=df.iloc[-1]
    def g(k):
        v=row.get(k,np.nan)
        fv=safe_float(v,np.nan)
        return None if (fv is np.nan or np.isnan(fv)) else fv
    m=0; rsi=g("RSI_14")
    if rsi is not None:
        if 30<=rsi<40: m+=35
        elif 40<=rsi<=60: m+=20
        elif rsi<30: m+=25
        elif 60<rsi<=70: m+=15
        else: m+=5
    mh=g("MACD_Hist")
    if mh is not None and mh>0: m+=20
    sk=g("Stoch_K"); sd=g("Stoch_D")
    if sk is not None and sd is not None and sk>sd and sk<80: m+=20
    mom=g("MOM_10")
    if mom is not None and mom>0: m+=20
    wr=g("Williams_R")
    if wr is not None and wr>-50: m+=20
    t=0
    e9=g("EMA_9"); e21=g("EMA_21"); e50=g("EMA_50")
    if e9 is not None and e21 is not None and e9>e21: t+=25
    if e21 is not None and e50 is not None and e21>e50: t+=25
    a200=g("Above_200EMA")
    if a200 is not None and a200==1: t+=30
    adx=g("ADX")
    if adx is not None and adx>25: t+=20
    r=0; z=g("Z_Score")
    if z is not None:
        if z<-1.5: r+=40
        elif z<-1: r+=25
    ns=g("Near_Support")
    if ns is not None and ns==1: r+=30
    bbp=g("BB_Pct")
    if bbp is not None and bbp<0.2: r+=30
    w={"momentum":0.38,"trend":0.38,"mean_reversion":0.24}
    comp=min(m,100)*w["momentum"]+min(t,100)*w["trend"]+min(r,100)*w["mean_reversion"]
    ml_score=safe_float(ml.get("proba",0.5),0.5)*100
    final=min(comp*0.6+ml_score*0.4,100)
    if final>=70: overall="STRONG BUY"
    elif final>=58: overall="BUY"
    elif final>=45: overall="HOLD / WATCH"
    elif final>=32: overall="WEAK — WAIT"
    else: overall="AVOID"
    return {"overall":overall,"final_score":round(final,1),"momentum_score":round(min(m,100),1),"trend_score":round(min(t,100),1),"mean_reversion_score":round(min(r,100),1)}

def calc_entry(df,score):
    if df.empty or not score: return {}
    try:
        row=df.iloc[-1]
        price=safe_float(row["Close"],0)
        atr=safe_float(row.get("ATR_14",price*0.02),price*0.02)
        if atr==0: atr=price*0.02
        if price==0: return {}
        sl=round(price-2*atr,2); t1=round(price+2*atr,2); t2=round(price+3.5*atr,2); t3=round(price+5*atr,2)
        rr=round((t2-price)/(price-sl),2) if (price-sl)!=0 else 0
        return {"price":round(price,2),"stop_loss":sl,"target_1":t1,"target_2":t2,"target_3":t3,"risk_reward":rr,"position_size_pct":min(round(score.get("final_score",50)/10,1),10),"atr":round(atr,2)}
    except: return {}

def compute_vwap_zones(df):
    if df.empty or len(df)<20: return {}
    try:
        last30=df.tail(30).copy()
        c=last30["Close"]; h=last30["High"]; l=last30["Low"]; v=last30["Volume"]
        tp=(h+l+c)/3; cv=v.cumsum(); ctvol=(tp*v).cumsum()
        cv_safe=cv.replace(0,np.nan)
        vwap=ctvol/cv_safe
        dev=np.sqrt(((tp-vwap)**2*v).cumsum()/cv_safe)
        vv=safe_float(vwap.iloc[-1]); dd=safe_float(dev.iloc[-1])
        return {"vwap":round(vv,2),"upper1":round(vv+dd,2),"upper2":round(vv+2*dd,2),"lower1":round(vv-dd,2),"lower2":round(vv-2*dd,2)}
    except: return {}

def calculate_var(returns, confidence=0.95, portfolio_value=100000):
    try:
        clean=returns.dropna()
        if len(clean)<30: return 0,0
        mu=safe_float(clean.mean()); sigma=safe_float(clean.std())
        if sigma==0: return 0,0
        z=stats.norm.ppf(1-confidence)
        var_1d=-(mu+z*sigma)*portfolio_value
        return round(var_1d,2), round(var_1d*np.sqrt(10),2)
    except: return 0,0

def backtest_strategy(df):
    if df.empty or len(df)<60: return {}
    try:
        df2=df.copy().dropna(subset=["Close","RSI_14","MACD_Hist"] if "RSI_14" in df.columns else ["Close"])
        capital=100000.0; position=0.0; trades=[]; ep=0.0
        for i in range(1,len(df2)):
            row=df2.iloc[i]; prev=df2.iloc[i-1]
            rsi=safe_float(row.get("RSI_14",50)); mh=safe_float(row.get("MACD_Hist",0)); price=safe_float(row["Close"])
            if price==0: continue
            if position==0 and rsi<38 and mh>0:
                position=capital/price; ep=price; capital=0.0
            elif position>0:
                cur_ret=(price-ep)/ep if ep!=0 else 0
                if safe_float(row.get("RSI_14",50))>65 or cur_ret<-0.05 or cur_ret>0.12:
                    capital=position*price
                    trades.append({"pnl":capital-position*ep,"ret_pct":cur_ret*100})
                    position=0.0
        fv=capital if position==0 else position*safe_float(df2.iloc[-1]["Close"])
        total_ret=(fv-100000)/100000*100 if fv>0 else 0
        wins=[t for t in trades if t["pnl"]>0]; losses=[t for t in trades if t["pnl"]<=0]
        wr=len(wins)/len(trades) if trades else 0
        aw=float(np.mean([t["ret_pct"] for t in wins])) if wins else 0
        al=float(abs(np.mean([t["ret_pct"] for t in losses]))) if losses else 1
        kelly=max(0,min(wr-(1-wr)/max(aw/max(al,0.01),0.01),0.25)) if al>0 else 0
        rets=pd.Series([t["ret_pct"] for t in trades])
        sharpe=float(rets.mean()/rets.std()*np.sqrt(252)) if len(rets)>2 and rets.std()>0 else 0
        return {"total_return":round(total_ret,1),"trades":len(trades),"win_rate":round(wr*100,1),"avg_win":round(aw,2),"avg_loss":round(al,2),"sharpe":round(sharpe,2),"kelly":round(kelly*100,1)}
    except: return {}

def run_scan(tickers, min_score=0):
    results=[]; prog=st.progress(0); stat=st.empty()
    total=len(tickers)
    for i,ticker in enumerate(tickers):
        try:
            stat.markdown(f"<small style='color:#6060a0;'>Scanning {ticker}… {i+1}/{total}</small>",unsafe_allow_html=True)
            df_t=fetch_data(ticker)
            if df_t.empty:
                prog.progress((i+1)/total); continue
            df_t=compute_indicators(df_t)
            ml_t=build_ml_signal(df_t); sc_t=compute_score(df_t,ml_t); en_t=calc_entry(df_t,sc_t)
            if sc_t and en_t and sc_t.get("final_score",0)>=min_score:
                results.append({"Ticker":ticker,"Signal":sc_t["overall"],"Score":sc_t["final_score"],"ML %":ml_t["confidence"],"Price":en_t["price"],"Stop":en_t["stop_loss"],"Target 2":en_t["target_2"],"R/R":en_t["risk_reward"],"Size %":en_t["position_size_pct"]})
        except: pass
        prog.progress((i+1)/total)
    stat.empty(); prog.empty()
    if not results: return pd.DataFrame()
    return pd.DataFrame(results).sort_values("Score",ascending=False).reset_index(drop=True)

# ══════════════════════════════════════════════════════════════════════════════
# PORTFOLIO ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════

def compute_portfolio_analytics(portfolio):
    if not portfolio: return {}
    tickers=[p["ticker"] for p in portfolio]
    vals=[safe_float(p.get("value",0)) for p in portfolio]
    total_val=sum(vals)
    if total_val==0: return {}
    weights=[v/total_val for v in vals]
    returns_dict={}
    betas={}
    try:
        spy_df=fetch_data("SPY")
        spy_ret=spy_df["Close"].pct_change().dropna() if not spy_df.empty else pd.Series(dtype=float)
    except: spy_ret=pd.Series(dtype=float)
    for ticker in tickers:
        try:
            df=fetch_data(ticker)
            if not df.empty:
                ret=df["Close"].pct_change().dropna()
                returns_dict[ticker]=ret
                if len(spy_ret)>60 and len(ret)>60:
                    aligned=pd.concat([ret,spy_ret],axis=1).dropna()
                    if len(aligned)>30:
                        cov=float(aligned.cov().iloc[0,1]); var_spy=float(aligned.iloc[:,1].var())
                        betas[ticker]=round(cov/var_spy,2) if var_spy!=0 else 1.0
        except: pass
    if not returns_dict: return {}
    try:
        ret_df=pd.DataFrame(returns_dict).dropna()
        wts=weights[:len(ret_df.columns)]
        if sum(wts)>0: wts=[w/sum(wts) for w in wts]
        portfolio_returns=ret_df.dot(wts) if len(wts)==len(ret_df.columns) else ret_df.iloc[:,0]
    except: return {}
    corr_matrix=pd.DataFrame()
    if len(returns_dict)>1:
        try:
            corr_matrix=pd.DataFrame(returns_dict).dropna().corr()
        except: pass
    portfolio_beta=sum(betas.get(t,1.0)*w for t,w in zip(tickers,weights))
    var_1d,var_10d=calculate_var(portfolio_returns,0.95,total_val)
    sector_exp={}
    for ticker,w in zip(tickers,weights):
        sec=SECTOR_MAP.get(ticker,"Other")
        sector_exp[sec]=sector_exp.get(sec,0)+w*100
    try:
        ann_ret=safe_float(portfolio_returns.mean())*252
        ann_vol=safe_float(portfolio_returns.std())*np.sqrt(252)
        sharpe=round(ann_ret/ann_vol,2) if ann_vol!=0 else 0
        cum=(1+portfolio_returns).cumprod()
        roll_max=cum.cummax()
        dd=(cum-roll_max)/roll_max.replace(0,np.nan)
        max_dd=round(safe_float(dd.min())*100,1)
    except: ann_ret=ann_vol=sharpe=max_dd=0
    return {"portfolio_beta":round(portfolio_beta,2),"individual_betas":betas,"corr_matrix":corr_matrix,
            "var_1d":var_1d,"var_10d":var_10d,"sector_exposure":sector_exp,
            "annual_return":round(ann_ret*100,2),"annual_vol":round(ann_vol*100,2),
            "sharpe":sharpe,"max_drawdown":max_dd,"total_value":round(total_val,2)}

# ══════════════════════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════════════════════

CT={"bg":"#08080f","paper":"#0f0f1e","grid":"#1e1e3a","text":"#7070a0","up":"#00e676","down":"#ff5252","ma1":"#7c6fff","ma2":"#a78bfa","vwap":"#ffd740"}

def build_chart(df, ticker, interval_label="Daily", show_emas=True, show_bb=True, show_vwap=True, show_ichimoku=False):
    if df.empty or len(df)<20: return go.Figure()
    df2=df.tail(200).copy() if len(df)>200 else df.copy()
    rows=3; row_h=[0.6,0.2,0.2]
    fig=make_subplots(rows=rows,cols=1,shared_xaxes=True,row_heights=row_h,vertical_spacing=0.02)
    fig.add_trace(go.Candlestick(x=df2.index,open=df2["Open"],high=df2["High"],low=df2["Low"],close=df2["Close"],
        increasing_line_color=CT["up"],decreasing_line_color=CT["down"],increasing_fillcolor=CT["up"],
        decreasing_fillcolor=CT["down"],name="Price",line_width=1),row=1,col=1)
    if show_emas:
        for ema,col,w in [("EMA_9","#ff9800",1),("EMA_21",CT["ma1"],1.5),("EMA_50",CT["ma2"],1.8),("EMA_200","#ff5252",2)]:
            if ema in df2.columns:
                fig.add_trace(go.Scatter(x=df2.index,y=df2[ema],name=ema.replace("_"," "),line=dict(color=col,width=w),opacity=0.9),row=1,col=1)
    if show_bb and "BB_Upper" in df2.columns:
        fig.add_trace(go.Scatter(x=df2.index,y=df2["BB_Upper"],line=dict(color="#2a2a5a",width=1),showlegend=False,name="BB+"),row=1,col=1)
        fig.add_trace(go.Scatter(x=df2.index,y=df2["BB_Lower"],line=dict(color="#2a2a5a",width=1),fill="tonexty",fillcolor="rgba(42,42,90,0.07)",showlegend=False,name="BB-"),row=1,col=1)
    if show_vwap and "VWAP" in df2.columns:
        fig.add_trace(go.Scatter(x=df2.index,y=df2["VWAP"],name="VWAP",line=dict(color=CT["vwap"],width=1.5,dash="dot")),row=1,col=1)
    if show_ichimoku and "Ichimoku_Conv" in df2.columns:
        fig.add_trace(go.Scatter(x=df2.index,y=df2.get("Ichimoku_SpanA"),name="Span A",line=dict(color="#00bcd4",width=1),showlegend=False),row=1,col=1)
        fig.add_trace(go.Scatter(x=df2.index,y=df2.get("Ichimoku_SpanB"),name="Span B",line=dict(color="#e91e63",width=1),fill="tonexty",fillcolor="rgba(0,188,212,0.04)",showlegend=False),row=1,col=1)
    vc=[CT["up"] if safe_float(df2["Close"].iloc[i])>=safe_float(df2["Open"].iloc[i]) else CT["down"] for i in range(len(df2))]
    fig.add_trace(go.Bar(x=df2.index,y=df2["Volume"],marker_color=vc,opacity=0.65,showlegend=False,name="Vol"),row=2,col=1)
    if "Vol_SMA" in df2.columns:
        fig.add_trace(go.Scatter(x=df2.index,y=df2["Vol_SMA"],line=dict(color=CT["ma1"],width=1.2),showlegend=False),row=2,col=1)
    if "RSI_14" in df2.columns:
        fig.add_trace(go.Scatter(x=df2.index,y=df2["RSI_14"],line=dict(color=CT["ma2"],width=1.5),showlegend=False,name="RSI"),row=3,col=1)
        fig.add_hline(y=70,line_dash="dash",line_color=CT["down"],line_width=1,opacity=0.5,row=3,col=1)
        fig.add_hline(y=30,line_dash="dash",line_color=CT["up"],line_width=1,opacity=0.5,row=3,col=1)
        fig.add_hrect(y0=30,y1=70,fillcolor="rgba(124,111,255,0.03)",layer="below",line_width=0,row=3,col=1)
    fig.update_layout(title=dict(text=f"<b>{ticker}</b> — {interval_label}",font=dict(color=CT["ma2"],size=15),x=0.01),
        plot_bgcolor=CT["bg"],paper_bgcolor=CT["paper"],font=dict(color=CT["text"],size=10),
        xaxis_rangeslider_visible=False,height=580,
        legend=dict(orientation="h",y=1.02,x=1,xanchor="right",font=dict(size=9),bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=0,r=0,t=40,b=0))
    for i in range(1,4):
        fig.update_xaxes(showgrid=True,gridcolor=CT["grid"],gridwidth=0.5,zeroline=False,row=i,col=1)
        fig.update_yaxes(showgrid=True,gridcolor=CT["grid"],gridwidth=0.5,zeroline=False,row=i,col=1)
    return fig

def build_sector_pie(sector_exp):
    if not sector_exp: return go.Figure()
    colors=["#7c6fff","#a78bfa","#00e676","#69f0ae","#ffd740","#ffab40","#ff5252","#ff8a80","#40c4ff","#80d8ff","#ce93d8","#f48fb1"]
    fig=go.Figure(go.Pie(labels=list(sector_exp.keys()),values=[round(v,1) for v in sector_exp.values()],
        marker=dict(colors=colors[:len(sector_exp)],line=dict(color="#08080f",width=2)),
        textinfo="label+percent",textfont=dict(size=10,color="#e2e2f0"),hole=0.42))
    fig.update_layout(plot_bgcolor=CT["paper"],paper_bgcolor=CT["paper"],showlegend=False,margin=dict(l=0,r=0,t=10,b=0),height=280)
    return fig

def build_corr_heatmap(corr):
    if corr.empty: return go.Figure()
    fig=go.Figure(go.Heatmap(z=corr.values,x=corr.columns,y=corr.index,
        colorscale=[[0,"#ff5252"],[0.5,"#1e1e3a"],[1,"#00e676"]],zmid=0,zmin=-1,zmax=1,
        text=corr.round(2).values,texttemplate="%{text}",textfont=dict(size=10),showscale=True))
    fig.update_layout(plot_bgcolor=CT["paper"],paper_bgcolor=CT["paper"],font=dict(color=CT["text"],size=10),margin=dict(l=0,r=0,t=10,b=0),height=300)
    return fig

# ══════════════════════════════════════════════════════════════════════════════
# UI HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def signal_css(overall):
    if "STRONG BUY" in overall: return "sig-strong-buy"
    if "BUY" in overall: return "sig-buy"
    if "AVOID" in overall or "WEAK" in overall: return "sig-avoid"
    return "sig-hold"

def score_color(s):
    s=safe_float(s,0)
    if s>=70: return "#00e676"
    if s>=55: return "#69f0ae"
    if s>=40: return "#ffd740"
    return "#ff5252"

def render_score_bar(label,value,max_val=100):
    value=safe_float(value,0); color=score_color(value); pct=int(min(value/max_val,1)*100)
    st.markdown(f"""<div style='margin:6px 0;'>
    <div style='display:flex;justify-content:space-between;margin-bottom:3px;'>
    <span style='font-size:0.76em;color:#7070a0;'>{label}</span>
    <span style='font-size:0.76em;font-weight:600;color:{color};'>{value}</span></div>
    <div class='score-bar-bg'><div class='score-bar-fill' style='width:{pct}%;background:{color};'></div></div></div>""",unsafe_allow_html=True)

def render_kv(key,value,color="#c8c8f0"):
    st.markdown(f"""<div class='kv-row'>
    <span class='kv-key'>{key}</span>
    <span class='kv-val' style='color:{color};'>{value}</span></div>""",unsafe_allow_html=True)

def render_indicator_grid(df):
    if df.empty: return
    row=df.iloc[-1]
    def g(k): v=row.get(k,np.nan); return round(safe_float(v),2) if pd.notna(v) else None
    inds=[("RSI 14",g("RSI_14"),lambda x:"#ff5252" if x>70 else("#00e676" if x<30 else"#c8c8f0")),
          ("RSI 7",g("RSI_7"),lambda x:"#ff5252" if x>70 else("#00e676" if x<30 else"#c8c8f0")),
          ("MACD",g("MACD_Hist"),lambda x:"#00e676" if x>0 else"#ff5252"),
          ("Stoch K",g("Stoch_K"),lambda x:"#ff5252" if x>80 else("#00e676" if x<20 else"#c8c8f0")),
          ("BB %",g("BB_Pct"),lambda x:"#00e676" if x<0.2 else("#ff5252" if x>0.8 else"#c8c8f0")),
          ("Z-Score",g("Z_Score"),lambda x:"#00e676" if x<-1.5 else("#ff5252" if x>1.5 else"#c8c8f0")),
          ("ADX",g("ADX"),lambda x:"#a78bfa" if x>30 else("#ffd740" if x>20 else"#c8c8f0")),
          ("Vol Ratio",g("Vol_Ratio"),lambda x:"#a78bfa" if x>2 else("#ffd740" if x>1.3 else"#c8c8f0")),
          ("HV Ratio",g("HV_Ratio"),lambda x:"#ff5252" if x>1.3 else("#00e676" if x<0.7 else"#c8c8f0")),
          ("Williams",g("Williams_R"),lambda x:"#00e676" if x<-80 else("#ff5252" if x>-20 else"#c8c8f0")),
          ("Vol 20d",g("Volatility_20"),lambda x:"#c8c8f0"),
          ("VWAP",g("VWAP"),lambda x:"#ffd740")]
    cols=st.columns(6)
    for i,(label,val,cfn) in enumerate(inds):
        if val is not None:
            with cols[i%6]:
                st.markdown(f"""<div class='ind-chip'>
                <span class='ic-label'>{label}</span>
                <span class='ic-value' style='color:{cfn(val)};'>{val}</span></div>""",unsafe_allow_html=True)

def render_ai_box(title, result):
    st.markdown(f"""<div class='obs-card-accent'>
    <div style='font-size:0.68em;color:#7c6fff;font-weight:600;letter-spacing:0.1em;margin-bottom:12px;'>🤖 {title}</div>
    <div style='color:#c8d8e8;line-height:1.88;font-size:0.89em;white-space:pre-wrap;'>{result}</div></div>""",unsafe_allow_html=True)

def render_news_item(n, idx=0):
    st.markdown(f"""<div class='news-card'>
    <div style='display:flex;justify-content:space-between;align-items:flex-start;gap:10px;'>
    <div style='flex:1;'>
    <div class='news-source'>{n.get("source","")}</div>
    <div class='news-title'>{n.get("title","")}</div>
    {f"<div style='font-size:0.78em;color:#5050a0;margin-top:4px;'>{n.get('desc','')[:160]}…</div>" if n.get("desc") else ""}
    </div>
    <div class='news-time' style='white-space:nowrap;'>{n.get("time","")[:16]}</div>
    </div></div>""",unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
for k,v in {
    "chat_history":[],"groq_client":None,"active_ticker":None,"active_score":None,
    "active_entry":None,"active_df":pd.DataFrame(),"active_ml":{},"last_key":"",
    "portfolio":[],"portfolio_analytics":{},"last_scan":pd.DataFrame(),
    "last_scan_sectors":[],"auto_refresh":False,"last_refresh":0,
    "options_ticker":"","options_expiry":None,
}.items():
    if k not in st.session_state: st.session_state[k]=v

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("<div style='font-size:1.05em;font-weight:700;color:#a78bfa;margin-bottom:14px;'>🖤 Obsidian</div>",unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Groq AI — Free</div>",unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.73em;color:#5050a0;margin-bottom:6px;'>Free key: console.groq.com</div>",unsafe_allow_html=True)
    groq_key=st.text_input("API Key",type="password",placeholder="gsk_...",label_visibility="collapsed")
    if groq_key and groq_key!=st.session_state["last_key"]:
        with st.spinner("Connecting…"):
            c=init_groq(groq_key)
        if c:
            st.session_state["groq_client"]=c; st.session_state["last_key"]=groq_key
            st.success("✅ Connected")
        else: st.error("Invalid key")
    elif st.session_state["groq_client"]:
        st.markdown("<div style='font-size:0.76em;color:#00e676;'>✅ Groq AI active</div>",unsafe_allow_html=True)

    st.markdown("<div class='obs-divider'></div>",unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Scan Settings</div>",unsafe_allow_html=True)
    selected_sectors=st.multiselect("Sectors",list(STOCK_UNIVERSE.keys()),default=["Mega Cap Tech","Semiconductors","Tech ETFs"],label_visibility="collapsed")
    custom_ticker=st.text_input("Custom ticker","",placeholder="e.g. NVDA",label_visibility="collapsed").upper().strip()
    min_score=st.slider("Min score",0,100,50)
    run_scan_btn=st.button("🚀 Run Scan",use_container_width=True)

    st.markdown("<div class='obs-divider'></div>",unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Live Updates</div>",unsafe_allow_html=True)
    auto_refresh=st.toggle("Auto-refresh (30s)",value=st.session_state["auto_refresh"])
    st.session_state["auto_refresh"]=auto_refresh
    if auto_refresh:
        st.markdown("<div style='font-size:0.73em;color:#00e676;'>🟢 Live on</div>",unsafe_allow_html=True)
        now=time.time()
        if now-st.session_state["last_refresh"]>30:
            st.session_state["last_refresh"]=now
            st.cache_data.clear(); st.rerun()

    if st.session_state.active_ticker:
        st.markdown("<div class='obs-divider'></div>",unsafe_allow_html=True)
        s=st.session_state.active_score
        sc2="#00e676" if s and "BUY" in s.get("overall","") else("#ff5252" if s and("AVOID" in s.get("overall","") or "WEAK" in s.get("overall","")) else"#ffd740")
        st.markdown(f"""<div style='background:#0f0f1e;border:1px solid #1e1e3a;border-radius:10px;padding:10px;'>
        <div style='font-size:0.68em;color:#5050a0;'>ACTIVE</div>
        <div style='font-weight:700;color:#c8c8f0;'>{st.session_state.active_ticker}</div>
        <div style='font-size:0.8em;color:{sc2};font-weight:600;margin-top:2px;'>{s.get("overall","") if s else ""} · {s.get("final_score","") if s else ""}/100</div>
        </div>""",unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1,tab2,tab3,tab4,tab5,tab6,tab7=st.tabs([
    "🔬  Analyse","📡  Scan","⚡  Risk","💼  Portfolio","📊  Options","📰  News","💬  AI Chat"
])
ai=st.session_state["groq_client"]

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — ANALYSE
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    all_tickers=list(dict.fromkeys([t for tks in STOCK_UNIVERSE.values() for t in tks]))
    if custom_ticker: all_tickers.insert(0,custom_ticker)

    c_sel,c_btn=st.columns([3,1])
    with c_sel: sel_ticker=st.selectbox("Stock",all_tickers,label_visibility="visible")
    with c_btn:
        st.markdown("<div style='height:28px;'></div>",unsafe_allow_html=True)
        analyse_btn=st.button("🔬 Analyse",use_container_width=True)

    # Live price strip — always shown, no click needed
    live=fetch_live_price(sel_ticker)
    if live:
        lc="#00e676" if live["change_pct"]>0 else"#ff5252"; arrow="▲" if live["change_pct"]>0 else"▼"
        st.markdown(f"""<div style='display:flex;align-items:center;gap:18px;background:#0f0f1e;border:1px solid #1e1e3a;border-radius:11px;padding:12px 18px;margin-bottom:14px;'>
        <div class='live-badge'>⚡ LIVE</div>
        <div style='font-size:1.5em;font-weight:700;color:#e2e2f0;'>${live['price']}</div>
        <div style='font-size:0.95em;color:{lc};font-weight:600;'>{arrow} {abs(live['change_pct'])}%</div>
        <div style='font-size:0.8em;color:#5050a0;'>vs prev close ${live['prev_close']}</div>
        <div style='font-size:0.72em;color:#3a3a6a;margin-left:auto;'>{datetime.now().strftime("%H:%M:%S")}</div>
        </div>""",unsafe_allow_html=True)

    if analyse_btn:
        with st.spinner(f"Analysing {sel_ticker}…"):
            df_a=fetch_data(sel_ticker); df_a=compute_indicators(df_a)
            ml_a=build_ml_signal(df_a); sc_a=compute_score(df_a,ml_a); en_a=calc_entry(df_a,sc_a)
            st.session_state.update({"active_ticker":sel_ticker,"active_score":sc_a,"active_entry":en_a,"active_df":df_a,"active_ml":ml_a})

    if st.session_state.active_ticker and st.session_state.active_score:
        sc=st.session_state.active_score; en=st.session_state.active_entry
        ml=st.session_state.active_ml; df_d=st.session_state.active_df; ticker=st.session_state.active_ticker
        st.markdown(f"""<div class='{signal_css(sc["overall"])}'>
        {sc["overall"]} — <b>{ticker}</b> &nbsp;|&nbsp; Score: {sc["final_score"]}/100</div>""",unsafe_allow_html=True)

        # Chart controls + timeframe
        ct1,ct2,ct3,ct4,ct5=st.columns(5)
        chart_tf=ct1.selectbox("Timeframe",["Daily","1 Hour","15 Min","5 Min","1 Min"],key="chart_tf")
        show_emas=ct2.checkbox("EMAs",True,key="ce")
        show_bb=ct3.checkbox("BB",True,key="cb")
        show_vwap=ct4.checkbox("VWAP",True,key="cv")
        show_ichi=ct5.checkbox("Ichimoku",False,key="ci")

        tf_map={"Daily":"1d","1 Hour":"1h","15 Min":"15m","5 Min":"5m","1 Min":"1m"}
        interval=tf_map[chart_tf]
        if interval=="1d":
            chart_df=df_d
        else:
            chart_df=fetch_intraday(ticker,interval)
            chart_df=compute_indicators(chart_df) if not chart_df.empty else chart_df

        fig=build_chart(chart_df if not chart_df.empty else df_d,ticker,chart_tf,show_emas,show_bb,show_vwap,show_ichi)
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})

        # Score / ML / Trade plan
        c1,c2,c3=st.columns(3)
        with c1:
            st.markdown("<div class='obs-card'>",unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Score Breakdown</div>",unsafe_allow_html=True)
            render_score_bar("Overall",sc["final_score"])
            render_score_bar("Momentum",sc["momentum_score"])
            render_score_bar("Trend",sc["trend_score"])
            render_score_bar("Mean Reversion",sc["mean_reversion_score"])
            st.markdown("</div>",unsafe_allow_html=True)
        with c2:
            st.markdown("<div class='obs-card'>",unsafe_allow_html=True)
            st.markdown("<div class='section-title'>ML Model</div>",unsafe_allow_html=True)
            mlc=score_color(ml.get("confidence",0))
            st.markdown(f"""<div style='text-align:center;padding:8px 0;'>
            <div style='font-size:2em;font-weight:700;color:{mlc};'>{ml.get("confidence",0)}%</div>
            <div style='font-size:0.73em;color:#5050a0;'>Bullish probability (5-bar)</div></div>""",unsafe_allow_html=True)
            render_kv("Signal",ml.get("signal","N/A"),mlc)
            render_kv("Random Forest",f"{ml.get('rf_proba',0)}%")
            render_kv("Gradient Boost",f"{ml.get('gb_proba',0)}%")
            # Backtest
            bt=backtest_strategy(df_d)
            if bt:
                render_kv("Backtest Win Rate",f"{bt.get('win_rate',0)}%",score_color(bt.get('win_rate',0)))
                render_kv("Kelly %",f"{bt.get('kelly',0)}%","#a78bfa")
                render_kv("Sharpe",f"{bt.get('sharpe',0)}")
            st.markdown("</div>",unsafe_allow_html=True)
        with c3:
            st.markdown("<div class='obs-card'>",unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Trade Plan</div>",unsafe_allow_html=True)
            if en:
                vwap_z=compute_vwap_zones(df_d)
                render_kv("Entry",f"${en['price']}")
                render_kv("Stop Loss",f"${en['stop_loss']}","#ff5252")
                if vwap_z: render_kv("VWAP Entry Zone",f"${vwap_z.get('lower1','N/A')}","#ffd740")
                render_kv("Target 1",f"${en['target_1']}","#69f0ae")
                render_kv("Target 2",f"${en['target_2']}","#00e676")
                render_kv("Target 3",f"${en['target_3']}","#00e676")
                rrc="#00e676" if en['risk_reward']>=2 else("#ffd740" if en['risk_reward']>=1.5 else"#ff5252")
                render_kv("R/R",f"{en['risk_reward']}x",rrc)
                render_kv("Position Size",f"{en['position_size_pct']}%","#a78bfa")
            st.markdown("</div>",unsafe_allow_html=True)

        # VaR row
        if "Returns" in df_d.columns:
            v1,v10=calculate_var(df_d["Returns"].dropna(),0.95,100000)
            vc1,vc2,vc3,vc4=st.columns(4)
            for i,(lbl,val,col) in enumerate([("VaR 1D (95%,100k)",f"${v1:,.0f}","#ff5252"),("VaR 10D",f"${v10:,.0f}","#ff5252"),("Ann. Vol",f"{round(safe_float(df_d['Volatility_20'].iloc[-1])*100,1)}%","#ffd740"),("ATR",f"${en.get('atr',0)}","#c8c8f0")]):
                [vc1,vc2,vc3,vc4][i].markdown(f"""<div class='metric-tile'><div class='mt-label'>{lbl}</div><div class='mt-value' style='color:{col};font-size:1.1em;'>{val}</div></div>""",unsafe_allow_html=True)

        st.markdown("<div class='section-title' style='margin-top:14px;'>Indicators</div>",unsafe_allow_html=True)
        st.markdown("<div class='obs-card'>",unsafe_allow_html=True)
        render_indicator_grid(df_d)
        st.markdown("</div>",unsafe_allow_html=True)

        st.markdown("<div class='obs-divider'></div>",unsafe_allow_html=True)
        ai_r1,ai_r2=st.columns([3,1])
        with ai_r1: st.markdown("<div style='font-size:0.95em;font-weight:600;color:#c8c8f0;'>🤖 AI Analysis</div>",unsafe_allow_html=True)
        with ai_r2: run_ai=st.button("Generate",use_container_width=True,key="gen_ai_stock")
        if run_ai:
            if ai:
                news=fetch_ticker_news(ticker,5)
                news_ctx=news_to_context_string(news)
                macro=fetch_macro_lite()
                vwap_z=compute_vwap_zones(df_d)
                prompt=f"""STOCK: {ticker} | {datetime.now().strftime('%Y-%m-%d')}
LIVE PRICE: ${live['price'] if live else en.get('price','N/A')} ({live['change_pct'] if live else 'N/A'}% today)
SIGNAL: {sc['overall']} | SCORE: {sc['final_score']}/100 | ML: {ml['confidence']}% bullish
Entry=${en.get('price','N/A')} | Stop=${en.get('stop_loss','N/A')} | T2=${en.get('target_2','N/A')} | RR={en.get('risk_reward','N/A')}x
RSI14={df_d.iloc[-1].get('RSI_14','N/A') if not df_d.empty else 'N/A'} | MACD_Hist={df_d.iloc[-1].get('MACD_Hist','N/A') if not df_d.empty else 'N/A'} | ADX={df_d.iloc[-1].get('ADX','N/A') if not df_d.empty else 'N/A'}
VWAP: {vwap_z.get('vwap','N/A')} | VIX:{macro.get('VIX',{}).get('value','N/A')} | 10Y:{macro.get('10Y',{}).get('value','N/A')}%

LATEST NEWS FOR {ticker}:
{news_ctx}

Provide structured analysis using the news and data:
**VERDICT** — Buy/Sell/Wait + conviction
**NEWS IMPACT** — How today's news affects this trade
**TREND & MOMENTUM** — Technical read
**TRADE PLAN** — Entry, stop, targets with VWAP context
**RISKS** — Key risks right now
**BOTTOM LINE** — One final paragraph"""
                with st.spinner("Groq AI analysing…"):
                    result=groq_ask(ai,prompt)
                render_ai_box(f"OBSIDIAN AI — {ticker}",result)
            else: st.info("Enter Groq key in the sidebar.")

        q1,q2=st.columns([4,1])
        with q1: sq=st.text_input("Ask about this stock",placeholder=f"e.g. Is {ticker} a good entry right now?",label_visibility="collapsed",key="sq")
        with q2: ask_q=st.button("Ask",use_container_width=True,key="ask_sq_btn")
        if ask_q and sq:
            if ai:
                news=fetch_ticker_news(ticker,5); news_ctx=news_to_context_string(news)
                prompt=f"Stock:{ticker}|Score:{sc['final_score']}/100|ML:{ml['confidence']}%|Price:${en.get('price','N/A')}|Stop:${en.get('stop_loss','N/A')}\nRecent news:\n{news_ctx}\n\nQuestion: {sq}\nAnswer directly using the data and news."
                with st.spinner("…"):
                    result=groq_ask(ai,prompt)
                render_ai_box("OBSIDIAN AI",result)
            else: st.warning("Enter Groq key.")
    else:
        st.markdown("""<div class='obs-card' style='text-align:center;padding:48px;'>
        <div style='font-size:2em;margin-bottom:10px;'>🔬</div>
        <div style='color:#5050a0;'>Select a stock and click Analyse.</div></div>""",unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SCAN
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    if run_scan_btn:
        scan_tickers=list(dict.fromkeys([t for sec in selected_sectors for t in STOCK_UNIVERSE.get(sec,[])]))
        if custom_ticker: scan_tickers.insert(0,custom_ticker)
        if not scan_tickers: st.warning("Select at least one sector.")
        else:
            with st.spinner("Running scan…"):
                rdf=run_scan(scan_tickers,min_score)
            st.session_state["last_scan"]=rdf; st.session_state["last_scan_sectors"]=selected_sectors
    rdf=st.session_state.get("last_scan",pd.DataFrame())

    if not rdf.empty:
        buy_ct=int(rdf["Signal"].str.contains("BUY").sum())
        avoid_ct=int(rdf["Signal"].str.contains("AVOID|WEAK").sum())
        sc_cols=st.columns(4)
        for i,(lbl,val,col) in enumerate([("Stocks",len(rdf),"#a78bfa"),("Buy Signals",buy_ct,"#00e676"),("Avoid",avoid_ct,"#ff5252"),("Avg Score",round(safe_float(rdf["Score"].mean()),1),"#ffd740")]):
            with sc_cols[i]:
                st.markdown(f"""<div class='metric-tile'><div class='mt-label'>{lbl}</div><div class='mt-value' style='color:{col};'>{val}</div></div>""",unsafe_allow_html=True)
        st.markdown("<div class='obs-divider'></div>",unsafe_allow_html=True)
        for _,r in rdf.iterrows():
            sig=str(r["Signal"])
            if "BUY" in sig: sc2,sb="#00e676","#001a0d"
            elif "AVOID" in sig or "WEAK" in sig: sc2,sb="#ff5252","#1a0000"
            else: sc2,sb="#ffd740","#1a1500"
            st.markdown(f"""<div class='scan-row' style='border-color:{sc2}33;'>
            <span style='color:{sc2};font-weight:700;font-size:1.02em;min-width:65px;'>{r['Ticker']}</span>
            <span class='scan-pill' style='color:{sc2};background:{sb};border:1px solid {sc2}44;'>{sig}</span>
            <span style='font-size:0.8em;'><span style='color:#5050a0;'>Score </span><span style='color:{score_color(r["Score"])};font-weight:600;'>{r['Score']}</span></span>
            <span style='font-size:0.8em;'><span style='color:#5050a0;'>ML </span><span style='color:#a78bfa;font-weight:600;'>{r['ML %']}%</span></span>
            <span style='font-size:0.8em;color:#c8c8f0;font-weight:600;'>${r['Price']}</span>
            <span style='font-size:0.8em;'><span style='color:#5050a0;'>Stop </span><span style='color:#ff5252;'>${r['Stop']}</span></span>
            <span style='font-size:0.8em;'><span style='color:#5050a0;'>T2 </span><span style='color:#00e676;'>${r['Target 2']}</span></span>
            <span style='font-size:0.8em;'><span style='color:#5050a0;'>R/R </span><span style='color:#a78bfa;'>{r['R/R']}x</span></span>
            </div>""",unsafe_allow_html=True)
        with st.expander("📊 Full Table"):
            st.dataframe(rdf,use_container_width=True)
        scanned_secs=st.session_state.get("last_scan_sectors",selected_sectors)
        if scanned_secs and ai:
            st.markdown("<div class='obs-divider'></div>",unsafe_allow_html=True)
            bc1,bc2=st.columns([2,1])
            with bc1: sec_sel=st.selectbox("AI Sector Brief:",scanned_secs,key="sec_brief_sel")
            with bc2:
                st.markdown("<div style='height:28px;'></div>",unsafe_allow_html=True)
                if st.button("🤖 Generate",use_container_width=True,key="gen_sec_btn"):
                    sec_rdf=rdf[rdf["Ticker"].isin(STOCK_UNIVERSE.get(sec_sel,[]))]
                    if not sec_rdf.empty:
                        top5=sec_rdf.head(5)[["Ticker","Signal","Score","ML %","Price","Stop","Target 2","R/R"]].to_string(index=False)
                        macro=fetch_macro_lite()
                        news=fetch_all_market_news()[:5]; news_ctx=news_to_context_string(news)
                        prompt=f"""Sector:{sec_sel}|{datetime.now().strftime('%Y-%m-%d')}
Top5:\n{top5}
VIX:{macro.get('VIX',{}).get('value','N/A')}|10Y:{macro.get('10Y',{}).get('value','N/A')}%
Market news:\n{news_ctx}
**SECTOR HEALTH**|**BEST SETUP with entry/stop/target**|**NEWS IMPACT on sector**|**RISKS**|**SIZING GUIDANCE**"""
                        with st.spinner("…"):
                            result=groq_ask(ai,prompt)
                        render_ai_box(f"{sec_sel.upper()} — SECTOR BRIEF",result)
    else:
        st.markdown("""<div class='obs-card' style='text-align:center;padding:48px;'>
        <div style='font-size:2em;margin-bottom:10px;'>📡</div>
        <div style='color:#5050a0;'>Select sectors in the sidebar and click 🚀 Run Scan.</div></div>""",unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — RISK PROFILES
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    for pname,profile in RISK_PROFILES.items():
        st.markdown(f"""<div style='background:{profile["bg"]};border:1px solid {profile["border"]}44;border-radius:12px;padding:16px 20px;margin:8px 0;'>
        <div style='font-weight:700;color:{profile["text"]};font-size:1em;'>{pname}</div>
        <div style='font-size:0.78em;color:#5050a0;margin-top:4px;'>{profile["description"]}</div></div>""",unsafe_allow_html=True)
        ca,cb,_=st.columns([1,1,3])
        if ca.button("Scan",key=f"scan_{pname}",use_container_width=True):
            with st.spinner("Scanning…"):
                rdf_p=run_scan(profile["tickers"],min_score)
            st.session_state[f"rdf_{pname}"]=rdf_p
        if cb.button("🤖 Brief",key=f"ai_{pname}",use_container_width=True):
            rdf_p=st.session_state.get(f"rdf_{pname}",pd.DataFrame())
            if rdf_p.empty:
                with st.spinner("Scanning…"):
                    rdf_p=run_scan(profile["tickers"],0)
                st.session_state[f"rdf_{pname}"]=rdf_p
            if not rdf_p.empty and ai:
                top5=rdf_p.head(5)[["Ticker","Signal","Score","Price","Stop","Target 2","R/R"]].to_string(index=False)
                macro=fetch_macro_lite(); news=fetch_all_market_news()[:5]; nc=news_to_context_string(news)
                prompt=f"""Risk profile:{pname}|VIX:{macro.get('VIX',{}).get('value','N/A')}|10Y:{macro.get('10Y',{}).get('value','N/A')}%
Top5:\n{top5}
Market news:\n{nc}
**BEST PICK with entry/stop/target**|**Is now right for this risk profile?**|**POSITION SIZING**|**STOP MANAGEMENT**|**EXIT PLAN**"""
                with st.spinner("…"):
                    result=groq_ask(ai,prompt)
                render_ai_box(f"{pname} — BRIEF",result)
            elif not ai: st.warning("Enter Groq key.")
        rdf_s=st.session_state.get(f"rdf_{pname}",pd.DataFrame())
        if not rdf_s.empty:
            for _,r in rdf_s.head(6).iterrows():
                sig=str(r["Signal"]); sc2="#00e676" if "BUY" in sig else("#ff5252" if "AVOID" in sig or "WEAK" in sig else"#ffd740")
                st.markdown(f"""<div style='background:#0f0f1e;border:1px solid #1e1e3a;border-radius:9px;padding:9px 14px;margin:3px 0;display:flex;justify-content:space-between;flex-wrap:wrap;gap:7px;font-size:0.82em;'>
                <span style='color:{sc2};font-weight:700;'>{r['Ticker']}</span>
                <span style='color:#7070a0;'>{sig}</span>
                <span style='color:{score_color(r["Score"])};'>Score:{r["Score"]}</span>
                <span style='color:#c8c8f0;'>${r['Price']}</span>
                <span style='color:#ff5252;'>Stop${r['Stop']}</span>
                <span style='color:#00e676;'>T2${r['Target 2']}</span>
                <span style='color:#a78bfa;'>R/R {r['R/R']}x</span>
                </div>""",unsafe_allow_html=True)
        st.markdown("<div style='height:6px;'></div>",unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — PORTFOLIO (redesigned, easy to use)
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div style='font-size:1em;font-weight:600;color:#c8c8f0;margin-bottom:4px;'>My Portfolio</div>",unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.8em;color:#5050a0;margin-bottom:14px;'>Add your holdings. Get portfolio-level risk analytics, correlation analysis, and AI-powered entry/exit decisions.</div>",unsafe_allow_html=True)

    # Compact add form
    st.markdown("<div class='obs-card'>",unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Add Position</div>",unsafe_allow_html=True)
    fc1,fc2,fc3,fc4=st.columns([2,2,2,1])
    with fc1: nt=st.text_input("Ticker","",placeholder="e.g. NVDA",key="pt").upper().strip()
    with fc2: nshares=st.number_input("Shares",min_value=0.0,value=0.0,step=1.0,format="%.0f",key="ps")
    with fc3: ncost=st.number_input("Avg Cost ($)",min_value=0.0,value=0.0,step=0.01,key="pc")
    with fc4:
        st.markdown("<div style='height:26px;'></div>",unsafe_allow_html=True)
        add_btn=st.button("＋ Add",use_container_width=True,key="padd")
    if add_btn and nt:
        lp=fetch_live_price(nt)
        cost=ncost if ncost>0 else (lp["price"] if lp else 0)
        val=(nshares*cost) if nshares>0 and cost>0 else 0
        if val>0:
            existing=[i for i,p in enumerate(st.session_state.portfolio) if p["ticker"]==nt]
            pos={"ticker":nt,"shares":nshares,"avg_cost":cost,"value":val}
            if existing: st.session_state.portfolio[existing[0]]=pos
            else: st.session_state.portfolio.append(pos)
            st.success(f"✅ Added {nt}"); st.rerun()
        else: st.warning("Enter shares and cost.")
    st.markdown("</div>",unsafe_allow_html=True)

    if not st.session_state.portfolio:
        st.markdown("""<div class='obs-card' style='text-align:center;padding:36px;'>
        <div style='font-size:1.8em;margin-bottom:8px;'>💼</div>
        <div style='color:#5050a0;'>No positions yet. Add your holdings above.</div></div>""",unsafe_allow_html=True)
    else:
        # Holdings table
        st.markdown("<div class='section-title'>Holdings</div>",unsafe_allow_html=True)
        total_val=sum(safe_float(p.get("value",0)) for p in st.session_state.portfolio)
        for i,pos in enumerate(st.session_state.portfolio):
            lp=fetch_live_price(pos["ticker"])
            cp=lp["price"] if lp else pos["avg_cost"]
            pnl=round((cp-pos["avg_cost"])/pos["avg_cost"]*100,2) if pos["avg_cost"]>0 else 0
            pnl_c="#00e676" if pnl>=0 else"#ff5252"
            pct_port=round(pos["value"]/total_val*100,1) if total_val>0 else 0
            r1,r2=st.columns([8,1])
            with r1:
                st.markdown(f"""<div class='portfolio-row'>
                <div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;'>
                <span style='font-weight:700;color:#a78bfa;font-size:1.05em;'>{pos['ticker']}</span>
                <span style='font-size:0.85em;'><span style='color:#5050a0;'>Price </span><span style='color:#e2e2f0;font-weight:600;'>${cp}</span></span>
                <span style='font-size:0.85em;'><span style='color:#5050a0;'>Cost </span><span style='color:#c8c8f0;'>${pos['avg_cost']}</span></span>
                <span style='font-size:0.85em;color:{pnl_c};font-weight:600;'>P&L {'+' if pnl>=0 else ''}{pnl}%</span>
                <span style='font-size:0.82em;color:#7070a0;'>{pos['shares']:.0f} shares · ${pos['value']:,.0f} · {pct_port}%</span>
                </div></div>""",unsafe_allow_html=True)
            with r2:
                if st.button("✕",key=f"rm_{i}",use_container_width=True):
                    st.session_state.portfolio.pop(i); st.rerun()

        # Total value
        st.markdown(f"""<div style='background:#0f0f1e;border:1px solid #2a2a5a;border-radius:10px;padding:12px 18px;margin:8px 0;display:flex;justify-content:space-between;'>
        <span style='color:#7070a0;font-size:0.85em;'>Total Portfolio Value</span>
        <span style='color:#a78bfa;font-weight:700;font-size:1.1em;'>${total_val:,.2f}</span>
        </div>""",unsafe_allow_html=True)

        st.markdown("<div class='obs-divider'></div>",unsafe_allow_html=True)

        if st.button("📊 Run Portfolio Analysis",use_container_width=True,key="run_port_btn"):
            with st.spinner("Computing analytics…"):
                analytics=compute_portfolio_analytics(st.session_state.portfolio)
                st.session_state["portfolio_analytics"]=analytics

        analytics=st.session_state.get("portfolio_analytics",{})
        if analytics:
            # Key metrics
            mc=st.columns(4)
            bc="#ff5252" if analytics["portfolio_beta"]>1.3 else("#ffd740" if analytics["portfolio_beta"]>1 else"#00e676")
            for j,(lbl,val,col) in enumerate([
                ("Portfolio Beta",analytics["portfolio_beta"],bc),
                ("Sharpe Ratio",analytics["sharpe"],score_color(analytics["sharpe"]*25+50)),
                ("Max Drawdown",f"{analytics['max_drawdown']}%","#ff5252"),
                ("Annual Vol",f"{analytics['annual_vol']}%","#ffd740"),
            ]):
                with mc[j]:
                    st.markdown(f"""<div class='metric-tile'><div class='mt-label'>{lbl}</div><div class='mt-value' style='color:{col};font-size:1.2em;'>{val}</div></div>""",unsafe_allow_html=True)

            st.markdown("<div style='height:10px;'></div>",unsafe_allow_html=True)
            pc1,pc2,pc3=st.columns(3)
            with pc1:
                st.markdown("<div class='obs-card'>",unsafe_allow_html=True)
                st.markdown("<div class='section-title'>Risk Metrics</div>",unsafe_allow_html=True)
                render_kv("VaR 1D (95%)",f"${analytics['var_1d']:,.0f}","#ff5252")
                render_kv("VaR 10D (95%)",f"${analytics['var_10d']:,.0f}","#ff5252")
                render_kv("Annual Return",f"{analytics['annual_return']}%",score_color(max(analytics['annual_return'],0)))
                render_kv("Total Value",f"${analytics['total_value']:,.0f}")
                st.markdown("</div>",unsafe_allow_html=True)
            with pc2:
                st.markdown("<div class='obs-card'>",unsafe_allow_html=True)
                st.markdown("<div class='section-title'>Sector Exposure</div>",unsafe_allow_html=True)
                fig_pie=build_sector_pie(analytics["sector_exposure"])
                st.plotly_chart(fig_pie,use_container_width=True,config={"displayModeBar":False})
                st.markdown("</div>",unsafe_allow_html=True)
            with pc3:
                st.markdown("<div class='obs-card'>",unsafe_allow_html=True)
                st.markdown("<div class='section-title'>Beta by Position</div>",unsafe_allow_html=True)
                for tk,beta in analytics.get("individual_betas",{}).items():
                    bc2="#ff5252" if beta>1.5 else("#ffd740" if beta>1 else"#00e676")
                    render_kv(tk,f"β {beta}",bc2)
                st.markdown("</div>",unsafe_allow_html=True)

            if not analytics.get("corr_matrix",pd.DataFrame()).empty:
                st.markdown("<div class='section-title' style='margin-top:14px;'>Correlation Matrix</div>",unsafe_allow_html=True)
                st.markdown("<div style='font-size:0.78em;color:#5050a0;margin-bottom:6px;'>Green = low correlation (diversified). Red = high correlation (concentrated risk).</div>",unsafe_allow_html=True)
                fig_corr=build_corr_heatmap(analytics["corr_matrix"])
                st.plotly_chart(fig_corr,use_container_width=True,config={"displayModeBar":False})

            st.markdown("<div class='obs-divider'></div>",unsafe_allow_html=True)
            st.markdown("<div style='font-size:0.95em;font-weight:600;color:#c8c8f0;margin-bottom:8px;'>🤖 AI Portfolio Decisions</div>",unsafe_allow_html=True)
            if st.button("Generate Entry/Exit Decisions",use_container_width=True,key="gen_port_decisions"):
                if ai:
                    # Build per-position signals
                    decisions=[]
                    for pos in st.session_state.portfolio:
                        try:
                            df_p=fetch_data(pos["ticker"]); df_p=compute_indicators(df_p)
                            ml_p=build_ml_signal(df_p); sc_p=compute_score(df_p,ml_p); en_p=calc_entry(df_p,sc_p)
                            lp=fetch_live_price(pos["ticker"]); cp=lp["price"] if lp else pos["avg_cost"]
                            pnl=round((cp-pos["avg_cost"])/pos["avg_cost"]*100,2) if pos["avg_cost"]>0 else 0
                            decisions.append(f"{pos['ticker']}: Signal={sc_p.get('overall','N/A')} Score={sc_p.get('final_score',0)}/100 ML={ml_p.get('confidence',0)}% P&L={pnl}% Entry=${en_p.get('price','N/A')} Stop=${en_p.get('stop_loss','N/A')}")
                        except: decisions.append(f"{pos['ticker']}: Error fetching data")
                    macro=fetch_macro_lite(); news=fetch_all_market_news()[:6]; nc=news_to_context_string(news)
                    prompt=f"""PORTFOLIO ANALYSIS — {datetime.now().strftime('%Y-%m-%d')}
Beta:{analytics['portfolio_beta']} | Sharpe:{analytics['sharpe']} | MaxDD:{analytics['max_drawdown']}%
VaR1D:${analytics['var_1d']:,.0f} | Sector exposure:{analytics['sector_exposure']}
VIX:{macro.get('VIX',{}).get('value','N/A')} | 10Y:{macro.get('10Y',{}).get('value','N/A')}%

POSITION SIGNALS:
{chr(10).join(decisions)}

MARKET NEWS:
{nc}

As a hedge fund PM, provide:
**PORTFOLIO HEALTH** — Beta, concentration, correlation risks
**EXIT THESE NOW** — Which to cut, why, at what level
**ADD TO THESE** — Which to size up and entry zone
**ENTER THESE NEW** — Any new names to add based on current market
**RISK MANAGEMENT** — Position sizing, hedges, max exposure
**BOTTOM LINE** — Overall portfolio action plan"""
                    with st.spinner("Groq AI analysing portfolio…"):
                        result=groq_ask(ai,prompt,max_tokens=2000)
                    render_ai_box("OBSIDIAN AI — PORTFOLIO DECISIONS",result)
                else: st.info("Enter Groq key.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — OPTIONS
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("<div style='font-size:1em;font-weight:600;color:#c8c8f0;margin-bottom:4px;'>Options Trading Intelligence</div>",unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.8em;color:#5050a0;margin-bottom:14px;'>Live options chains with AI-powered trade recommendations for Robinhood. Data refreshes every 15 seconds.</div>",unsafe_allow_html=True)

    oc1,oc2,oc3=st.columns([2,1,1])
    with oc1: opt_ticker=st.text_input("Ticker",value=st.session_state.get("options_ticker","AAPL"),placeholder="e.g. AAPL",label_visibility="visible",key="opt_t").upper().strip()
    with oc3:
        st.markdown("<div style='height:26px;'></div>",unsafe_allow_html=True)
        load_opts=st.button("Load Options Chain",use_container_width=True,key="load_opts_btn")

    if load_opts or opt_ticker!=st.session_state.get("options_ticker",""):
        st.session_state["options_ticker"]=opt_ticker

    if st.session_state.get("options_ticker"):
        opt_tk=st.session_state["options_ticker"]

        # Live price
        lp=fetch_live_price(opt_tk)
        if lp:
            lc="#00e676" if lp["change_pct"]>0 else"#ff5252"
            st.markdown(f"""<div style='display:flex;align-items:center;gap:16px;background:#0f0f1e;border:1px solid #1e1e3a;border-radius:10px;padding:10px 16px;margin-bottom:12px;'>
            <div class='live-badge'>⚡ LIVE</div>
            <span style='font-size:1.4em;font-weight:700;color:#e2e2f0;'>${lp['price']}</span>
            <span style='color:{lc};font-weight:600;'>{"▲" if lp["change_pct"]>0 else "▼"} {abs(lp["change_pct"])}%</span>
            <span style='font-size:0.75em;color:#3a3a6a;margin-left:auto;'>Refreshes every 15s · {datetime.now().strftime("%H:%M:%S")}</span>
            </div>""",unsafe_allow_html=True)
            current_price=lp["price"]
        else:
            current_price=0

        with st.spinner("Fetching live options chain…"):
            calls_df,puts_df,exps=fetch_options_chain(opt_tk,st.session_state.get("options_expiry"))

        if not exps:
            st.error(f"No options data found for {opt_tk}. Check the ticker.")
        else:
            with oc2:
                exp_sel=st.selectbox("Expiry",exps,key="opt_exp_sel")
                if exp_sel!=st.session_state.get("options_expiry"):
                    st.session_state["options_expiry"]=exp_sel
                    calls_df,puts_df,_=fetch_options_chain(opt_tk,exp_sel)

            if calls_df is not None and not calls_df.empty:
                calls_df.columns=[c.lower().replace(" ","_") for c in calls_df.columns]
                puts_df.columns=[c.lower().replace(" ","_") for c in puts_df.columns]

                # Score each option
                if current_price>0:
                    calls_df["obs_score"]=calls_df.apply(lambda r: score_option(r,"call",current_price),axis=1)
                    puts_df["obs_score"]=puts_df.apply(lambda r: score_option(r,"put",current_price),axis=1)

                # Filter to nearby strikes
                if current_price>0:
                    rng=current_price*0.12
                    c_near=calls_df[(calls_df["strike"]>=current_price-rng)&(calls_df["strike"]<=current_price+rng)].copy()
                    p_near=puts_df[(puts_df["strike"]>=current_price-rng)&(puts_df["strike"]<=current_price+rng)].copy()
                else:
                    c_near=calls_df.head(12); p_near=puts_df.head(12)

                # Display tabs
                opt_t1,opt_t2,opt_t3=st.tabs(["📈 Calls","📉 Puts","🤖 AI Recommendations"])

                def render_options_table(df_opt, otype):
                    if df_opt.empty:
                        st.info(f"No {otype} data in range."); return
                    disp_cols=[c for c in ["strike","bid","ask","lastPrice","volume","openInterest","impliedVolatility","delta","gamma","theta","obs_score"] if c in df_opt.columns]
                    df_show=df_opt[disp_cols].copy()
                    rename={"lastPrice":"Last","impliedVolatility":"IV","openInterest":"OI","obs_score":"Score","delta":"Δ","gamma":"Γ","theta":"Θ"}
                    df_show.rename(columns=rename,inplace=True)
                    if "IV" in df_show.columns:
                        df_show["IV"]=df_show["IV"].apply(lambda x: f"{safe_float(x)*100:.0f}%")
                    for col in ["bid","ask","Last","strike"]:
                        if col in df_show.columns:
                            df_show[col]=df_show[col].apply(lambda x: f"${safe_float(x):.2f}")
                    for col in ["Δ","Γ","Θ"]:
                        if col in df_show.columns:
                            df_show[col]=df_show[col].apply(lambda x: f"{safe_float(x):.3f}")
                    st.dataframe(df_show.reset_index(drop=True),use_container_width=True,height=380)

                    # Top picks
                    if "obs_score" in df_opt.columns:
                        top=df_opt.nlargest(3,"obs_score")
                        st.markdown(f"<div class='section-title' style='margin-top:12px;'>Top {otype} Picks by Obsidian Score</div>",unsafe_allow_html=True)
                        for _,row in top.iterrows():
                            if safe_float(row.get("obs_score",0))<20: continue
                            bid=safe_float(row.get("bid",0)); ask=safe_float(row.get("ask",0))
                            mid=round((bid+ask)/2,2); iv=safe_float(row.get("impliedVolatility",0))*100
                            vol=safe_float(row.get("volume",0)); oi=safe_float(row.get("openInterest",0))
                            delta_v=safe_float(row.get("delta",0)); score_v=safe_float(row.get("obs_score",0))
                            sc2=score_color(score_v)
                            st.markdown(f"""<div class='option-row option-row-rec'>
                            <div style='display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;align-items:center;'>
                            <div>
                            <span style='color:#a78bfa;font-weight:700;font-size:1.05em;'>${row['strike']:.0f} {otype.upper()} — {exp_sel}</span>
                            <span style='background:#1a1a2e;border-radius:14px;padding:2px 9px;font-size:0.76em;color:{sc2};font-weight:600;margin-left:8px;'>Score: {score_v:.0f}</span>
                            </div>
                            <div style='display:flex;gap:14px;flex-wrap:wrap;font-size:0.82em;'>
                            <span><span style='color:#5050a0;'>Mid </span><span style='color:#e2e2f0;font-weight:600;'>${mid:.2f}</span></span>
                            <span><span style='color:#5050a0;'>Bid/Ask </span><span style='color:#c8c8f0;'>${bid:.2f}/${ask:.2f}</span></span>
                            <span><span style='color:#5050a0;'>IV </span><span style='color:#ffd740;'>{iv:.0f}%</span></span>
                            <span><span style='color:#5050a0;'>Vol </span><span style='color:#a78bfa;'>{vol:.0f}</span></span>
                            <span><span style='color:#5050a0;'>OI </span><span style='color:#7070a0;'>{oi:.0f}</span></span>
                            <span><span style='color:#5050a0;'>Delta </span><span style='color:#c8c8f0;'>{delta_v:.2f}</span></span>
                            </div>
                            </div>
                            <div style='font-size:0.77em;color:#5050a0;margin-top:8px;'>Max risk on Robinhood: <b style='color:#ff5252;'>${mid*100:.0f} per contract</b> · Break-even: <b style='color:#c8c8f0;'>${row['strike']+mid if otype=="Calls" else row["strike"]-mid:.2f}</b></div>
                            </div>""",unsafe_allow_html=True)

                with opt_t1: render_options_table(c_near,"Calls")
                with opt_t2: render_options_table(p_near,"Puts")
                with opt_t3:
                    if ai:
                        df_daily=fetch_data(opt_tk); df_daily=compute_indicators(df_daily)
                        ml_opt=build_ml_signal(df_daily); sc_opt=compute_score(df_daily,ml_opt)
                        news_opt=fetch_ticker_news(opt_tk,5); nc=news_to_context_string(news_opt)
                        opt_summary=analyze_options_for_ai(c_near,p_near,opt_tk,current_price,exp_sel)
                        macro=fetch_macro_lite()
                        prompt=f"""OPTIONS TRADE ANALYSIS — {opt_tk} | {datetime.now().strftime('%Y-%m-%d')}
Underlying: ${current_price} | Signal:{sc_opt.get('overall','N/A')} | Score:{sc_opt.get('final_score',0)}/100 | ML:{ml_opt.get('confidence',0)}%
VIX:{macro.get('VIX',{}).get('value','N/A')} | 10Y:{macro.get('10Y',{}).get('value','N/A')}%

{opt_summary}

RECENT NEWS:
{nc}

As a professional options trader trading on Robinhood, provide:
**DIRECTIONAL BIAS** — Bullish/Bearish/Neutral based on technicals + news
**EXACT TRADE RECOMMENDATION** — Specific strike, expiry, call or put, mid price, max risk per contract
**WHY THIS STRIKE** — Delta, IV, risk/reward reasoning
**ENTRY TIMING** — When exactly to enter (near VWAP? On a pullback? At open?)
**PROFIT TARGET** — At what stock price does this double? Triple?
**EXIT PLAN** — Stop loss on the option (%, absolute price)
**GREEKS RISK** — Theta decay warning, IV crush risk (if near earnings)
**ROBINHOOD NOTE** — Specific steps to place this order on Robinhood"""
                        if st.button("🤖 Generate AI Options Recommendation",use_container_width=True,key="gen_opts_ai"):
                            with st.spinner("Groq AI analysing options chain…"):
                                result=groq_ask(ai,prompt,max_tokens=1800)
                            render_ai_box(f"OBSIDIAN AI — {opt_tk} OPTIONS",result)
                    else:
                        st.info("Enter your Groq API key in the sidebar to get AI options recommendations.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — NEWS
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    nc1,nc2=st.columns([2,1])
    with nc1: st.markdown("<div style='font-size:1em;font-weight:600;color:#c8c8f0;margin-bottom:4px;'>Live Market News</div>",unsafe_allow_html=True)
    with nc2: st.markdown("<div class='live-badge' style='float:right;margin-top:4px;'>⚡ AUTO-REFRESH 2min</div>",unsafe_allow_html=True)

    news_tab1,news_tab2,news_tab3=st.tabs(["🌐 Market News","📌 Stock News","🔍 Search"])

    with news_tab1:
        with st.spinner("Fetching latest news…"):
            all_news=fetch_all_market_news()
        if all_news:
            # Group by source
            sources=list(dict.fromkeys([n["source"] for n in all_news]))
            source_filter=st.multiselect("Filter by source",sources,default=sources[:6],key="nf")
            filtered=[n for n in all_news if n["source"] in source_filter]
            for n in filtered[:30]:
                render_news_item(n)
        else:
            st.info("Unable to fetch news right now. Check your internet connection.")

    with news_tab2:
        news_tk=st.text_input("Enter ticker for stock-specific news","",placeholder="e.g. NVDA",key="news_tk").upper().strip()
        if news_tk:
            with st.spinner(f"Fetching news for {news_tk}…"):
                ticker_news=fetch_ticker_news(news_tk,20)
            if ticker_news:
                for n in ticker_news:
                    render_news_item(n)
                if ai:
                    if st.button(f"🤖 AI: How does today's news affect {news_tk}?",key="ai_news_tk"):
                        nc2=news_to_context_string(ticker_news,10)
                        lp=fetch_live_price(news_tk)
                        prompt=f"""Stock: {news_tk} | Price: ${lp['price'] if lp else 'N/A'} ({('+' if lp and lp['change_pct']>0 else '') + str(lp['change_pct']) + '%' if lp else 'N/A'} today)
Latest news:
{nc2}

Analyse the news impact:
**SENTIMENT** — Overall bullish/bearish/neutral from news
**KEY CATALYST** — What's the most important story and why
**PRICE IMPACT** — Expected near-term price reaction
**TRADE IMPLICATION** — Should this change your position? Entry/exit levels
**WATCH FOR** — What to monitor in next 24-48 hours"""
                        with st.spinner("…"):
                            result=groq_ask(ai,prompt)
                        render_ai_box(f"NEWS ANALYSIS — {news_tk}",result)
            else:
                st.info(f"No recent news found for {news_tk}.")

    with news_tab3:
        search_q=st.text_input("Search news topics","",placeholder="e.g. Fed interest rates, semiconductor tariffs, AI earnings",key="news_search")
        if search_q:
            with st.spinner("Searching…"):
                all_market_news=fetch_all_market_news()
            search_terms=search_q.lower().split()
            matched=[n for n in all_market_news if any(t in n["title"].lower() for t in search_terms)]
            if matched:
                st.markdown(f"<div style='font-size:0.8em;color:#7070a0;margin-bottom:10px;'>{len(matched)} results for '{search_q}'</div>",unsafe_allow_html=True)
                for n in matched[:20]: render_news_item(n)
            else:
                st.info("No matching news found. Try different keywords.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 — AI CHAT (with live news context)
# ══════════════════════════════════════════════════════════════════════════════
with tab7:
    if not ai:
        st.markdown("""<div class='obs-card' style='text-align:center;padding:44px;border-color:#2a2a5a;'>
        <div style='font-size:2.2em;margin-bottom:14px;'>🤖</div>
        <div style='font-size:1.1em;font-weight:600;color:#a78bfa;margin-bottom:16px;'>Connect Groq AI — Free</div>
        <div style='color:#5050a0;font-size:0.88em;line-height:2.2;'>
        1. Go to <b style='color:#c8c8f0;'>console.groq.com</b><br>
        2. Sign up — no credit card<br>
        3. API Keys → Create API Key<br>
        4. Paste key (starts with <b style='color:#c8c8f0;'>gsk_</b>) in the sidebar
        </div></div>""",unsafe_allow_html=True)
    else:
        # Context strip
        ctx_parts=[]
        if st.session_state.active_ticker:
            s=st.session_state.active_score; e=st.session_state.active_entry
            sc2="#00e676" if s and "BUY" in s.get("overall","") else"#ff5252"
            ctx_parts.append(f"<span style='color:#a78bfa;font-weight:600;'>{st.session_state.active_ticker}</span> <span style='color:{sc2};'>{s.get('overall','') if s else ''}</span> <span style='color:#7070a0;'>{s.get('final_score','') if s else ''}/100 · ${e.get('price','') if e else ''}</span>")
        macro=fetch_macro_lite()
        ctx_parts.append(f"<span style='color:#5050a0;'>VIX:{macro.get('VIX',{}).get('value','N/A')} · SPX:{macro.get('SPX',{}).get('change_pct','N/A')}% · NDX:{macro.get('NDX',{}).get('change_pct','N/A')}%</span>")
        st.markdown(f"""<div style='background:#0f0f1e;border:1px solid #1e1e3a;border-radius:10px;padding:10px 16px;margin-bottom:14px;display:flex;align-items:center;gap:16px;font-size:0.8em;flex-wrap:wrap;'>
        <span style='color:#5050a0;font-size:0.9em;'>Live context:</span>
        {'  ·  '.join(ctx_parts)}</div>""",unsafe_allow_html=True)

        st.markdown("<div style='font-size:0.78em;color:#5050a0;margin-bottom:10px;'>Every answer is grounded in live news and market data fetched right now — not stale training data.</div>",unsafe_allow_html=True)

        st.markdown("<div class='section-title'>Quick Questions</div>",unsafe_allow_html=True)
        quick_qs=[
            ("📊","What are the biggest market moving stories today?"),
            ("📏","How do I size positions when VIX is above 25?"),
            ("📈","RSI divergence — how to use it for entries?"),
            ("💰","How do rising rates affect tech stocks specifically?"),
            ("🎯","When to take partial profits vs hold the full position?"),
            ("🛡️","What's the most reliable swing trade setup right now?"),
            ("📊","Best options strategy for a stock breaking out today?"),
            ("✂️","How do I manage a losing options position?"),
        ]
        qq_c=st.columns(2)
        for i,(icon,q) in enumerate(quick_qs):
            with qq_c[i%2]:
                if st.button(f"{icon} {q}",key=f"qq_{i}",use_container_width=True):
                    # Fetch live news to ground the answer
                    live_news=fetch_all_market_news()[:8]
                    nc2=news_to_context_string(live_news)
                    macro2=fetch_macro_lite()
                    ctx_str=""
                    if st.session_state.active_ticker:
                        s=st.session_state.active_score; e=st.session_state.active_entry
                        ctx_str=f"\nActive stock context: {st.session_state.active_ticker} {s.get('overall','') if s else ''} {s.get('final_score','') if s else ''}/100 ${e.get('price','') if e else ''} Stop${e.get('stop_loss','') if e else ''}"
                    full_q=f"""Question: {q}
{ctx_str}
LIVE MARKET DATA ({datetime.now().strftime('%Y-%m-%d %H:%M')}):
VIX:{macro2.get('VIX',{}).get('value','N/A')} | SPX:{macro2.get('SPX',{}).get('change_pct','N/A')}% | NDX:{macro2.get('NDX',{}).get('change_pct','N/A')}%

BREAKING NEWS:
{nc2}

Answer using the live data and news above."""
                    st.session_state.chat_history.append({"role":"user","content":q})
                    with st.spinner("…"):
                        reply=groq_chat(ai,[{"role":"user","content":full_q}])
                    st.session_state.chat_history.append({"role":"assistant","content":reply})
                    st.rerun()

        st.markdown("<div class='obs-divider'></div>",unsafe_allow_html=True)
        if st.session_state.chat_history:
            st.markdown("<div class='section-title'>Conversation</div>",unsafe_allow_html=True)
            st.markdown("<div class='chat-wrap'>",unsafe_allow_html=True)
            for msg in st.session_state.chat_history:
                if msg["role"]=="user":
                    st.markdown(f"""<div class='chat-msg-user'>
                    <div class='msg-label'>YOU</div>{msg['content']}</div>""",unsafe_allow_html=True)
                else:
                    st.markdown(f"""<div class='chat-msg-ai'>
                    <div class='msg-label'>🤖 OBSIDIAN AI</div>{msg['content']}</div>""",unsafe_allow_html=True)
            st.markdown("</div>",unsafe_allow_html=True)

        st.markdown("<div class='section-title'>Ask Anything</div>",unsafe_allow_html=True)
        user_input=st.text_area("",placeholder="e.g. Should I buy NVDA calls or wait for a pullback given today's news?",height=75,key="chat_in",label_visibility="collapsed")
        sc2_col,cc_col=st.columns([3,1])
        if sc2_col.button("🧠 Send",use_container_width=True,key="send_chat") and user_input.strip():
            # Always inject live news + macro into every message
            live_news=fetch_all_market_news()[:8]; nc_fresh=news_to_context_string(live_news)
            macro2=fetch_macro_lite()
            ticker_news_ctx=""
            if st.session_state.active_ticker:
                tn=fetch_ticker_news(st.session_state.active_ticker,3)
                if tn: ticker_news_ctx=f"\nNews for {st.session_state.active_ticker}:\n"+news_to_context_string(tn,3)
            ctx_inject=f"""

[LIVE CONTEXT — {datetime.now().strftime('%Y-%m-%d %H:%M')}]
Market: VIX:{macro2.get('VIX',{}).get('value','N/A')} SPX:{macro2.get('SPX',{}).get('change_pct','N/A')}% NDX:{macro2.get('NDX',{}).get('change_pct','N/A')}%
Breaking news:
{nc_fresh}{ticker_news_ctx}"""
            st.session_state.chat_history.append({"role":"user","content":user_input})
            msgs=[{"role":m["role"],"content":m["content"]} for m in st.session_state.chat_history]
            msgs[-1]["content"]+=ctx_inject
            with st.spinner("Groq AI thinking with live data…"):
                reply=groq_chat(ai,msgs)
            st.session_state.chat_history.append({"role":"assistant","content":reply})
            st.rerun()
        if cc_col.button("🗑 Clear",use_container_width=True,key="clear_chat"):
            st.session_state.chat_history=[]; st.rerun()

st.markdown("""<div style='text-align:center;padding:28px 0 12px;'>
<div style='height:1px;background:linear-gradient(90deg,transparent,#1e1e3a,transparent);margin-bottom:16px;'></div>
<div style='font-size:0.7em;color:#2a2a4a;'>🖤 Obsidian Securities · For informational purposes only · Not financial advice · Always do your own research</div>
</div>""",unsafe_allow_html=True)

