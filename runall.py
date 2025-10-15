import os, re, time
import pandas as pd
from playwright.sync_api import sync_playwright

# ================== KULLANICI AYARI ==================
TOPIC_URL = "https://consumer.huawei.com/tr/community/"
TARGET_COUNT = int(os.getenv("TARGET_COUNT", "100"))
TIME_BUDGET_SEC = int(os.getenv("TIME_BUDGET_SEC", "550"))
HEADLESS = os.getenv("HEADLESS", "1") != "0"  # HEADLESS=0 ile görünür çalıştır

# ===== SADECE HF / BERT =====
HF_MODEL = "savasy/bert-base-turkish-sentiment-cased"

# ================== SEÇİCİLER ==================
SEL = {
    "item_containers": "article, li[class*='post'], div[class*='post'], div[class*='card'], li[class*='topic'], div[class*='topic']",
    "comment_container": "div[class*='comment'], li[class*='comment'], div[class*='reply'], li[class*='reply']",
    "comment_text": "div[class*='content'], div[class*='text'], p, article, div[class*='rich'], div[class*='desc'], div[class*='post__content']",
    "comment_user": "a[class*='user'], a[class*='author'], span[class*='user'], span[class*='author']",
    "comment_date": "time, span[class*='time'], div[class*='time']",
}
UI_PATTERNS = [
    r"\b(Öne Çıkanlar|Üst Öne Çıkanlar|Öne Çıkan İçerikler|Popüler İçerikler)\b",
    r"^Show\s+\d+\s+of\s+\d+\s+items$",
    r"\bDaha fazla\b",
    r"^Gündem En Son( Takip Edilenler)?$",
    r"^TESF\b",
    r"Popüler Hashtag", r"How to get EXP\?", r"Oturum Açın|Log In",
    r"Ayın Yıldızları|Haftanın Yıldızları|Gün(lük)? Check[- ]?in",
]

SEARCH_VARIANTS = [
    TOPIC_URL,
    TOPIC_URL.rstrip("/") + "/?q=Huawei",
    TOPIC_URL.rstrip("/") + "/?q=Mate",
    TOPIC_URL.rstrip("/") + "/?q=FreeBuds",
]

TOPIC_PATTERNS = ["/tr/community/topic/", "/community/topic/", "/club/topic/", "/forum/topic/", "/forward/club/", "tid="]

# ================== YARDIMCILAR ==================
def ensure_out():
    os.makedirs("output", exist_ok=True)

def norm(s: str) -> str:
    if not s: return ""
    return re.sub(r"\s+", " ", s).strip()

def looks_like_ui(s: str) -> bool:
    s = (s or "").strip()
    if not s:
        return True
    for p in UI_PATTERNS:
        if re.search(p, s, flags=re.I): return True
    toks = s.split()
    hash_toks = [t for t in toks if t.startswith("#")]
    # 1) Tamamen hashtag ve 1–4 kelimelik
    if len(toks) <= 4 and len(hash_toks) == len(toks): return True
    # 2) Metnin %60+’ı hashtag
    if toks and len(hash_toks)/len(toks) >= 0.6: return True
    # 3) En az 3 hashtag art arda
    if re.fullmatch(r"(#\S+\s*){3,}", s): return True
    # 4) Sadece tarih/sayı (örn. 11/10 21:01 5)
    if re.fullmatch(r"[0-9/:\s]+(?:\s+\d+)?", s): return True
    return False

def safe_goto(page, url, total_timeout_ms=30000):
    for m in ["commit", "domcontentloaded", "load"]:
        try:
            page.goto(url, wait_until=m, timeout=total_timeout_ms)
            try: page.wait_for_load_state("networkidle", timeout=5000)
            except: pass
            return True
        except Exception:
            continue
    return False

def find_forum_frames(page):
    cand, fallback = [], []
    for fr in page.frames:
        u = (fr.url or "").lower()
        if any(k in u for k in ["sgw-", "sgw.", "forward/club", "club", "community", "forum", "myhuawei"]):
            cand.append(fr)
        else:
            fallback.append(fr)
    uniq = []
    for fr in cand + fallback + [page.main_frame]:
        if fr not in uniq:
            uniq.append(fr)
    return uniq

def js_scroll_bottom(frame):
    try: frame.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    except: pass

def try_click_load_more(frame):
    for locator in [
        frame.get_by_role("button", name=re.compile(r"(Daha\s*fazla|Load\s*more)", re.I)),
        frame.locator("button:has-text('Daha fazla')"),
        frame.locator("button:has-text('Daha Fazla')"),
        frame.locator("button:has-text('Load more')"),
        frame.locator("[role=button]:has-text('Daha fazla')"),
        frame.locator("[role=button]:has-text('Load more')"),
        frame.locator("a:has-text('Daha fazla')"),
        frame.locator("a:has-text('Load more')"),
    ]:
        try:
            if locator.count() > 0:
                locator.first.scroll_into_view_if_needed()
                locator.first.click(timeout=1200, force=True)
                return True
        except:
            pass
    try:
        return bool(frame.evaluate("""
        (()=>{const m=t=>/daha\\s*fazla|load\\s*more/i.test((t||'').trim());
          const v=e=>{const s=getComputedStyle(e),r=e.getBoundingClientRect();
            return s.display!=='none'&&s.visibility!=='hidden'&&r.width>0&&r.height>0;};
          for(const e of document.querySelectorAll('button,a,[role=button],div,span')){
            if(e.textContent&&m(e.textContent)&&v(e)){e.scrollIntoView({block:'center'});e.click();return true;}
          }return false;})()
        """))
    except:
        return False

def parse_blocks(frame):
    rows = []
    sel_blocks = f"{SEL['comment_container']}, {SEL['item_containers']}"
    try:
        blocks = frame.locator(sel_blocks)
        n = blocks.count()
    except Exception:
        n = 0
    limit = min(n, 500)
    for i in range(limit):
        loc = blocks.nth(i)
        try:
            txt = norm(loc.inner_text(timeout=1500))
        except Exception:
            continue
        if not txt:
            continue
        user, date = "", ""
        try:
            u_loc = loc.locator(SEL["comment_user"]).first
            if u_loc.count() > 0:
                user = norm(u_loc.inner_text(timeout=800))
        except: pass
        try:
            d_loc = loc.locator(SEL["comment_date"]).first
            if d_loc.count() > 0:
                date = norm(d_loc.inner_text(timeout=800))
        except: pass
        rows.append({"user": user, "date": date, "review_text": txt})
    return rows

def looks_like_topic(href: str) -> bool:
    if not href or "javascript:" in href.lower(): return False
    h = href.lower()
    return any(p in h for p in TOPIC_PATTERNS)

def collect_topic_links_from_frames(page):
    links = []
    scopes = [page] + page.frames
    for sc in scopes:
        hrefs = []
        try:
            hrefs = sc.locator("a").evaluate_all("els => els.map(e => e.href).filter(Boolean)")
        except:
            try:
                hrefs = sc.evaluate("Array.from(document.querySelectorAll('a')).map(a=>a.href).filter(Boolean)")
            except:
                hrefs = []
        for h in hrefs:
            if looks_like_topic(h):
                links.append(h.split("#")[0])
    prim = [u for u in links if "/topic/" in u]
    sec  = [u for u in links if u not in prim]
    ordered = prim + sec
    return list(dict.fromkeys(ordered))

def open_topic_and_collect_comments(page, topic_url, max_clicks=10):
    out = []
    if not safe_goto(page, topic_url, 30000):
        return out
    frames = find_forum_frames(page)
    for fr in frames:
        try:
            tab = fr.locator("button:has-text('Yorumlar'), [role=tab]:has-text('Yorumlar'), a:has-text('Yorumlar')")
            if tab.count() > 0:
                tab.first.scroll_into_view_if_needed()
                tab.first.click(timeout=1200, force=True)
                fr.wait_for_timeout(400)
        except: pass
        clicks = 0
        while clicks < max_clicks:
            if not try_click_load_more(fr):
                break
            clicks += 1
            fr.wait_for_timeout(350)
        rows = parse_blocks(fr)
        for r in rows:
            r["thread_url"] = topic_url
        out.extend(rows)
    return out

# ================== SCRAPE ==================
def scrape_collect():
    ensure_out()
    deadline = time.time() + TIME_BUDGET_SEC
    all_rows = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=HEADLESS, args=["--disable-blink-features=AutomationControlled"])
        ctx = browser.new_context(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36")
        ctx.add_init_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        page = ctx.new_page()

        # 1) Akış/arama sayfaları
        for url in SEARCH_VARIANTS:
            if time.time() > deadline or len(all_rows) >= TARGET_COUNT + 80:
                break
            print(f"[i] Sayfa açılıyor: {url}")
            if not safe_goto(page, url, total_timeout_ms=30000):
                continue
            frames = find_forum_frames(page)
            for fr in frames:
                for _ in range(8):
                    if not try_click_load_more(fr):
                        js_scroll_bottom(fr)
                    fr.wait_for_timeout(300)
                rows = parse_blocks(fr)
                for r in rows:
                    r["thread_url"] = url
                all_rows.extend(rows)

        # 2) Fallback: topic sayfaları
        if len(all_rows) < TARGET_COUNT:
            topic_links = collect_topic_links_from_frames(page)
            topic_links = topic_links[:25]
            for i, turl in enumerate(topic_links, 1):
                if time.time() > deadline or len(all_rows) >= TARGET_COUNT + 60:
                    break
                print(f"[i] Fallback konu ({i}/{len(topic_links)}): {turl}")
                rows = open_topic_and_collect_comments(page, turl, max_clicks=10)
                all_rows.extend(rows)

        browser.close()

    # 3) DF & temizlik
    df = pd.DataFrame(all_rows)
    if df.empty:
        df = pd.DataFrame(columns=["user","date","review_text","thread_url"])

    df["review_text"] = df["review_text"].fillna("").astype(str)
    df = df[~df["review_text"].apply(looks_like_ui)].copy()

    if "thread_url" in df.columns:
        df.drop_duplicates(subset=["thread_url","review_text"], inplace=True)
    else:
        df.drop_duplicates(subset=["review_text"], inplace=True)

    if len(df) > TARGET_COUNT:
        df = df.iloc[:TARGET_COUNT].copy()

    if "review_text" not in df.columns:
        df["review_text"] = ""
    df_out = df[["review_text"]].copy()
    df_out.to_csv("output/reviews_clean.csv", index=False)
    print(f"[✓] Temiz veri: output/reviews_clean.csv ({len(df_out)} satır)")
    return df_out

# ================== ÇIKTI NORMALİZE EDİCİ ==================
def _pick_label_score(out):
    """
    pipeline elemanı 'out' şu iki biçimden biri olabilir:
    - {'label': 'POSITIVE', 'score': 0.98}
    - [{'label':'NEGATIVE','score':0.12}, {'label':'POSITIVE','score':0.88}]
    En yüksek skorlu etiketi döndürür.
    """
    if isinstance(out, dict):
        return out.get("label", ""), float(out.get("score", 0.0))
    if isinstance(out, list) and out and isinstance(out[0], dict):
        best = max(out, key=lambda d: d.get("score", 0.0))
        return best.get("label", ""), float(best.get("score", 0.0))
    return "", 0.0

# ================== SADECE BERT (HF) ==================
def sentiment_hf(texts, batch_size=16, max_length=512):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline
    import torch

    tok = AutoTokenizer.from_pretrained(HF_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(HF_MODEL)
    device = 0 if torch.cuda.is_available() else -1

    pipe = TextClassificationPipeline(
        model=mdl,
        tokenizer=tok,
        device=device,
        truncation=True,
        max_length=max_length,
        # Tüm skorları isteyerek çıktıyı tutarlı hale getiriyoruz (list[dict]).
        return_all_scores=True
    )

    labels, scores = [], []
    for i in range(0, len(texts), batch_size):
        batch = [t if isinstance(t, str) else str(t) for t in texts[i:i+batch_size]]
        outputs = pipe(batch)  # list; her eleman dict veya list[dict] olabilir
        for out in outputs:
            lab, sc = _pick_label_score(out)
            labels.append(lab)
            scores.append(sc)
    return labels, scores

def map_binary(label: str) -> str:
    """
    Model etiketini (positive/negative/neutral/LABEL_0/1...) Türkçe ikili etikete çevirir.
    Not: neutral'ı da "olumlu" kabul ediyoruz (isteğe göre).
    """
    if not label:
        return "olumlu"
    ll = label.lower()
    # HuggingFace bazı modellerde LABEL_0=NEGATIVE / LABEL_1=POSITIVE şeması kullanır
    if "neg" in ll or ll in {"label_0", "0"}:
        return "olumsuz"
    return "olumlu"

def run_sentiment(df):
    if df is None or df.empty or "review_text" not in df.columns:
        out = pd.DataFrame(columns=["review_text", "sentiment_label", "sentiment_score", "sentiment_binary"])
        out.to_csv("output/reviews_scored.csv", index=False)
        print("[✓] Etiketli çıktı: output/reviews_scored.csv (0 satır)")
        return out

    texts = df["review_text"].astype(str).tolist()

    # SADECE BERT
    labels, scores = sentiment_hf(texts)

    out = pd.DataFrame({"review_text": texts})
    out["sentiment_label"] = labels
    out["sentiment_score"] = scores
    out["sentiment_binary"] = out["sentiment_label"].apply(map_binary)

    out = out[["review_text", "sentiment_label", "sentiment_score", "sentiment_binary"]]
    out.to_csv("output/reviews_scored.csv", index=False)
    print(f"[✓] Etiketli çıktı: output/reviews_scored.csv ({len(out)} satır)")
    return out

# ================== MAIN ==================
def main():
    ensure_out()
    df = scrape_collect()

    if len(df) < TARGET_COUNT:
        print(f"[!] Uyarı: {len(df)} satır toplanabildi (< {TARGET_COUNT}).")
        print("    İpucu: HEADLESS=0 ile gözlemle; TIME_BUDGET_SEC ve scroll sayısını artır;")
        print("    Gerekirse UI_PATTERNS’i yumuşat ya da SEARCH_VARIANTS’e anahtar kelime ekle.")
    run_sentiment(df)

if __name__ == "__main__":
    main()
