from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from typing import Any
from urllib.parse import quote_plus

from bs4 import BeautifulSoup
import feedparser
import pandas as pd
import requests

from src.news_events import score_headline


NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nseindia.com/market-data/all-upcoming-issues-ipo",
}


def _extract_gmp_pct(text: str) -> float | None:
    """Best-effort extraction of GMP / listing gain % if explicitly mentioned in headline."""
    m = re.search(r"(?:gmp|listing gain|premium)[^0-9%]{0,20}(\d{1,3}(?:\.\d+)?)\s*%", text, flags=re.IGNORECASE)
    if m:
        val = float(m.group(1))
        if 0.0 <= val <= 300.0:
            return val
    return None


def _fetch_ipo_news(company_name: str, max_items: int = 5) -> dict[str, Any]:
    clean_name = re.sub(r"\b(Limited|Ltd\.?|India|Private|Pvt\.?)\b", "", company_name, flags=re.IGNORECASE).strip()
    q = f'"{clean_name}" IPO GMP OR review OR listing'
    url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"

    headlines: list[dict[str, Any]] = []
    gmp_mentions: list[float] = []
    try:
        feed = feedparser.parse(url)
        for entry in (feed.entries or [])[:max_items]:
            title = getattr(entry, "title", "").strip()
            if not title:
                continue
            scored = score_headline(title)
            gmp_val = _extract_gmp_pct(title)
            if gmp_val is not None:
                gmp_mentions.append(gmp_val)
            headlines.append(
                {
                    "title": title,
                    "url": getattr(entry, "link", ""),
                    "sentiment_label": scored["sentiment_label"],
                    "sentiment_score": scored["sentiment_score"],
                }
            )
    except Exception:
        pass

    avg_sent = sum(h["sentiment_score"] for h in headlines) / len(headlines) if headlines else 0.0
    if avg_sent >= 0.12:
        regime = "Bullish"
    elif avg_sent <= -0.12:
        regime = "Bearish"
    else:
        regime = "Neutral"

    return {
        "headlines": headlines,
        "sentiment_score": round(avg_sent, 3),
        "sentiment_regime": regime,
        "gmp_pct_mention": round(sum(gmp_mentions) / len(gmp_mentions), 1) if gmp_mentions else None,
    }


def _estimate_listing_gain_and_verdict(
    sub_times: float | None,
    sentiment_regime: str,
    gmp_pct: float | None,
    status_label: str,
) -> tuple[str, str]:
    if gmp_pct is not None:
        gain_str = f"~{gmp_pct:.1f}% (Reported GMP)"
    elif sub_times is not None and sub_times > 0:
        if sub_times >= 20.0:
            gain_str = "High (+25% to +50%+ est. demand)"
        elif sub_times >= 8.0:
            gain_str = "Strong (+12% to +25% est. demand)"
        elif sub_times >= 3.0:
            gain_str = "Moderate (+5% to +12% est. demand)"
        elif sub_times >= 1.0:
            gain_str = "Flat / Mild (0% to +5% est. demand)"
        else:
            gain_str = "Low / Undersubscribed (<1x so far)"
    else:
        gain_str = "Not Yet Open (Watch Subscription & GMP)"

    if (gmp_pct is not None and gmp_pct >= 20.0) or (sub_times is not None and sub_times >= 10.0 and sentiment_regime != "Bearish"):
        verdict = "🔥 Strong Interest / Listing Gain Candidate"
    elif (sub_times is not None and sub_times >= 3.0) or sentiment_regime == "Bullish":
        verdict = "✅ Moderate / Positive Buzz"
    elif status_label == "Upcoming":
        verdict = "⏳ Upcoming (Track GMP & Day-2/3 Subscription)"
    elif sentiment_regime == "Bearish":
        verdict = "⚠️ Cautious / Negative Buzz"
    else:
        verdict = "⚖️ Neutral / Selective"

    return gain_str, verdict


def fetch_indian_ipos() -> tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]:
    """Fetch live Active & Upcoming Indian IPOs from NSE and enrich with news/GMP research."""
    session = requests.Session()
    session.get("https://www.nseindia.com", headers=NSE_HEADERS, timeout=8)

    raw_items: list[tuple[str, dict[str, Any]]] = []
    for status_label, endpoint in [
        ("Open Now", "https://www.nseindia.com/api/ipo-current-issue"),
        ("Upcoming", "https://www.nseindia.com/api/all-upcoming-issues?category=ipo"),
    ]:
        try:
            resp = session.get(endpoint, headers=NSE_HEADERS, timeout=8)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list):
                    for item in data:
                        if item.get("companyName"):
                            raw_items.append((status_label, item))
        except Exception:
            pass

    if not raw_items:
        return pd.DataFrame(), {}

    # Deduplicate by symbol/companyName
    seen: set[str] = set()
    unique_items: list[tuple[str, dict[str, Any]]] = []
    for st_label, item in raw_items:
        key = (item.get("symbol") or item.get("companyName") or "").upper()
        if key and key not in seen:
            seen.add(key)
            unique_items.append((st_label, item))

    news_by_company: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(_fetch_ipo_news, item["companyName"]): item["companyName"] for _, item in unique_items}
        for fut in as_completed(futs):
            cname = futs[fut]
            try:
                news_by_company[cname] = fut.result()
            except Exception:
                news_by_company[cname] = {"headlines": [], "sentiment_score": 0.0, "sentiment_regime": "Neutral", "gmp_pct_mention": None}

    rows: list[dict[str, Any]] = []
    headlines_map: dict[str, list[dict[str, Any]]] = {}

    for st_label, item in unique_items:
        cname = item.get("companyName", "")
        start_dt = item.get("issueStartDate") or "TBA"
        end_dt = item.get("issueEndDate") or "TBA"
        apply_range = f"{start_dt} to {end_dt}"

        sub_raw = item.get("noOfTotalMeantcons") or item.get("noOfTime")
        try:
            sub_val = round(float(sub_raw), 2) if sub_raw not in (None, "", "-") else None
        except Exception:
            sub_val = None

        seg = item.get("series") or item.get("segment") or "EQ"
        board = "SME" if str(seg).upper() == "SM" else "Mainboard"

        n_info = news_by_company.get(cname, {})
        sent_regime = n_info.get("sentiment_regime", "Neutral")
        gmp_pct = n_info.get("gmp_pct_mention")
        headlines_map[cname] = n_info.get("headlines", [])

        est_gain, verdict = _estimate_listing_gain_and_verdict(sub_val, sent_regime, gmp_pct, st_label)

        rows.append(
            {
                "Status": st_label,
                "Company": cname,
                "Symbol": item.get("symbol") or "-",
                "Board": board,
                "Apply Date Range": apply_range,
                "Price Band": item.get("issuePrice") or "TBA",
                "Issue Type": item.get("issueType") or "IPO",
                "Subscription (x)": f"{sub_val:.2f}x" if sub_val is not None else "Not Open",
                "News Sentiment": sent_regime,
                "Est. Listing Gain / GMP": est_gain,
                "Research Verdict": verdict,
            }
        )

    df = pd.DataFrame(rows)
    return df, headlines_map


def _parse_rupee_num(text: str) -> float | None:
    cleaned = re.sub(r"[^0-9.\-]", "", text or "")
    try:
        return float(cleaned) if cleaned else None
    except Exception:
        return None


def fetch_recently_listed_ipos(limit: int = 15) -> pd.DataFrame:
    """Fetch up to `limit` recently listed Indian IPOs with Issue Price, Listing Price,
    Actual Listing Gain (Actual GMP), and Reported Pre-Listing GMP from news research.
    """
    headers = {"User-Agent": NSE_HEADERS["User-Agent"]}
    records: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 1) Primary source: IPOWatch latest listings table (has List Date + Issue + List Price)
    try:
        r1 = requests.get("https://ipowatch.in/ipo-grey-market-premium-latest-ipo-gmp/", headers=headers, timeout=8)
        if r1.status_code == 200:
            soup1 = BeautifulSoup(r1.text, "html.parser")
            tables1 = soup1.find_all("table")
            if len(tables1) >= 2:
                for tr in tables1[1].find_all("tr")[1:]:
                    cols = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                    if len(cols) >= 6 and cols[0]:
                        name = cols[0]
                        key = re.sub(r"[^a-z0-9]", "", name.lower())
                        if key in seen:
                            continue
                        seen.add(key)
                        issue_p = _parse_rupee_num(cols[2])
                        list_p = _parse_rupee_num(cols[3])
                        actual_gain_rs = (list_p - issue_p) if (issue_p is not None and list_p is not None) else None
                        actual_gain_pct = (
                            ((list_p - issue_p) / issue_p * 100.0)
                            if (issue_p and list_p is not None)
                            else None
                        )
                        records.append(
                            {
                                "Company": name,
                                "List Date": cols[1],
                                "Issue Price": cols[2],
                                "List Price": cols[3],
                                "Actual Gain (₹)": f"{actual_gain_rs:+.2f}" if actual_gain_rs is not None else cols[4],
                                "Actual Listing Gain %": round(actual_gain_pct, 2) if actual_gain_pct is not None else None,
                            }
                        )
    except Exception:
        pass

    # 2) Backfill to `limit` from IPOWatch IPO Performance Tracker
    if len(records) < limit:
        try:
            r2 = requests.get("https://ipowatch.in/ipo-performance-tracker/", headers=headers, timeout=8)
            if r2.status_code == 200:
                soup2 = BeautifulSoup(r2.text, "html.parser")
                tables2 = soup2.find_all("table")
                if tables2:
                    for tr in tables2[0].find_all("tr")[1:]:
                        cols = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                        if len(cols) >= 4 and cols[0]:
                            name = cols[0]
                            key = re.sub(r"[^a-z0-9]", "", name.lower())
                            if key in seen:
                                continue
                            seen.add(key)
                            issue_p = _parse_rupee_num(cols[1])
                            list_p = _parse_rupee_num(cols[2])
                            actual_gain_rs = (list_p - issue_p) if (issue_p is not None and list_p is not None) else None
                            actual_gain_pct = (
                                ((list_p - issue_p) / issue_p * 100.0)
                                if (issue_p and list_p is not None)
                                else None
                            )
                            records.append(
                                {
                                    "Company": name,
                                    "List Date": "Recent",
                                    "Issue Price": cols[1],
                                    "List Price": cols[2],
                                    "Actual Gain (₹)": f"{actual_gain_rs:+.2f}" if actual_gain_rs is not None else "-",
                                    "Actual Listing Gain %": round(actual_gain_pct, 2) if actual_gain_pct is not None else None,
                                }
                            )
                            if len(records) >= limit:
                                break
        except Exception:
            pass

    records = records[:limit]
    if not records:
        return pd.DataFrame()

    # Fetch reported pre-listing GMP % & news sentiment in parallel for comparison
    gmp_by_name: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(_fetch_ipo_news, rec["Company"], 4): rec["Company"] for rec in records}
        for fut in as_completed(futs):
            cname = futs[fut]
            try:
                gmp_by_name[cname] = fut.result()
            except Exception:
                gmp_by_name[cname] = {"gmp_pct_mention": None, "sentiment_regime": "Neutral"}

    final_rows: list[dict[str, Any]] = []
    for rec in records:
        n_info = gmp_by_name.get(rec["Company"], {})
        pred_gmp = n_info.get("gmp_pct_mention")
        act_pct = rec["Actual Listing Gain %"]

        if pred_gmp is not None and act_pct is not None:
            diff_pct = act_pct - pred_gmp
            match_str = "✅ Same Dir" if ((pred_gmp >= 0 and act_pct >= 0) or (pred_gmp < 0 and act_pct < 0)) else "❌ Missed"
            pred_str = f"{pred_gmp:+.1f}%"
            diff_str = f"{diff_pct:+.1f}%"
        elif pred_gmp is not None:
            pred_str = f"{pred_gmp:+.1f}%"
            diff_str = "—"
            match_str = "—"
        else:
            pred_str = "Not in News"
            diff_str = "—"
            match_str = "—"

        final_rows.append(
            {
                "Company": rec["Company"],
                "List Date": rec["List Date"],
                "Issue Price": rec["Issue Price"],
                "List Price": rec["List Price"],
                "Predicted GMP %": pred_str,
                "Actual Listing Gain %": f"{act_pct:+.2f}%" if act_pct is not None else "—",
                "Actual Gain (₹)": rec["Actual Gain (₹)"],
                "GMP vs Actual Diff": diff_str,
                "News Buzz": n_info.get("sentiment_regime", "Neutral"),
                "Outcome": match_str,
            }
        )

    return pd.DataFrame(final_rows)
