import os
import re
import io
import json
import math
import time
import base64
import textwrap
import urllib.parse
import logging
from logging.handlers import RotatingFileHandler
import datetime
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
import matplotlib.pyplot as plt
from crewai import Agent, Task, Crew, LLM
from tavily import TavilyClient
from fpdf import FPDF

# Load preconfigured API keys from .env file
load_dotenv()

# --- 0. Storage & Developer Diagnostic Logger Setup ---
LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "app.log")
HISTORY_DIR = "history"
HISTORY_FILE = os.path.join(HISTORY_DIR, "reports_history.json")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)

logger = logging.getLogger("MarketResearchAgent")
logger.setLevel(logging.DEBUG)

if not logger.handlers:
    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(funcName)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

# --- API Cost & Verification Constants ---
CHARS_PER_TOKEN = 4
CANDIDATES_PER_QUERY = 5
MAX_VERIFIED_SOURCES = 6
SNIPPET_CHAR_LIMIT = 650
MAX_OUTPUT_TOKENS = 1850
MAX_HISTORY_ITEMS = 25

GEMINI_INPUT_RATE_PER_1M = 0.30    # $0.30 per 1M input tokens
GEMINI_OUTPUT_RATE_PER_1M = 2.50   # $2.50 per 1M output tokens
TAVILY_SEARCH_COST = 0.008         # $0.008 per basic search request

EXCLUDED_DOMAINS = [
    "linkedin.com",
    "youtube.com",
    "youtu.be",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "pinterest.com",
    "reddit.com",
    "x.com",
    "twitter.com",
    "tavily.com",
    "investing.com",
    "au.investing.com",
    "uk.investing.com",
    "finance.yahoo.com"
]

NOISY_URL_PATHS = (
    "/knowledge/company/",
    "/equities/",
    "/quote/",
    "/stock/",
    "/dividend-",
    ".csv",
    ".xlsx",
    ".xls",
    ".zip",
    ".tsv",
    ".json"
)

AUTHORITATIVE_DOMAINS = (
    ".gov", ".edu", ".org", "bnm.gov", "mida.gov", "miti.gov", "dosm.gov",
    "adb.org", "worldbank.org", "paultan.org", "theedgemalaysia.com",
    "thestar.com.my", "nst.com.my", "soyacincau.com", "bernama.com",
    "reuters.com", "bloomberg.com", "just-auto.com", "gasgoo.com", "proton.com",
    "drb-hicom.com", "zigwheels.my"
)

def scroll_to_top():
    """Force all Streamlit scroll containers and the top title anchor back to the top of the viewport."""
    components.html(
        f"""
        <script>
            // Unique nonce to ensure Streamlit re-executes on every trigger: {time.time()}
            function jumpToTop() {{
                const doc = window.parent.document;
                const selectors = [
                    '[data-testid="stAppViewContainer"]',
                    '[data-testid="stMain"]',
                    'section.main',
                    '.main'
                ];
                selectors.forEach(sel => {{
                    const el = doc.querySelector(sel);
                    if (el) {{
                        el.scrollTop = 0;
                        el.scrollTo({{ top: 0, behavior: 'instant' }});
                    }}
                }});
                const topAnchor = doc.getElementById('top-of-page');
                if (topAnchor) {{
                    topAnchor.scrollIntoView({{ behavior: 'instant', block: 'start' }});
                }}
                window.parent.scrollTo(0, 0);
            }}
            jumpToTop();
            setTimeout(jumpToTop, 80);
            setTimeout(jumpToTop, 250);
        </script>
        """,
        height=0,
        width=0
    )

# --- Persistent Search History Helpers ---
def load_history() -> list:
    """Load saved research reports from local JSON storage."""
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as hf:
            data = json.load(hf)
            return data if isinstance(data, list) else []
    except Exception as e:
        logger.warning("Failed to load history file: %s", e)
        return []

def save_to_history(entry: dict):
    """Persist a completed report (with snippets, confidence score, PDF & charts) to JSON."""
    history = load_history()
    charts_b64 = [
        base64.b64encode(c).decode("ascii")
        for c in entry.get("charts_png", [])
        if c
    ]
    serialized = {
        "id": entry["file_name"],
        "topic": entry["topic"],
        "timestamp": entry["timestamp"],
        "body": entry["body"],
        "sources": entry["sources"],
        "confidence": entry.get("confidence", {}),
        "follow_up_prompts": entry.get("follow_up_prompts", []),
        "file_name": entry["file_name"],
        "elapsed": entry["elapsed"],
        "source_count": entry["source_count"],
        "cost": entry["cost"],
        "pdf_b64": base64.b64encode(entry["pdf_bytes"]).decode("ascii"),
        "charts_b64": charts_b64,
    }
    history = [serialized] + [h for h in history if h.get("id") != serialized["id"]]
    history = history[:MAX_HISTORY_ITEMS]
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as hf:
            json.dump(history, hf, indent=2, ensure_ascii=False)
        logger.debug("Saved report '%s' to local history (%d total items).", entry["topic"], len(history))
    except Exception as e:
        logger.error("Failed to save report to history: %s", e)

def delete_history_item(item_id: str):
    """Remove a single saved report from local JSON storage."""
    history = [h for h in load_history() if h.get("id") != item_id]
    with open(HISTORY_FILE, "w", encoding="utf-8") as hf:
        json.dump(history, hf, indent=2, ensure_ascii=False)

def restore_history_item(item: dict) -> dict:
    """Decode base64 PDF and chart bytes from a saved history item into active session format."""
    charts_png = []
    if item.get("charts_b64"):
        charts_png = [base64.b64decode(b) for b in item["charts_b64"] if b]
    elif item.get("chart_b64"):
        charts_png = [base64.b64decode(item["chart_b64"])]

    sources = item.get("sources", [])
    confidence = item.get("confidence") or evaluate_evidence_confidence(sources)

    return {
        "topic": item["topic"],
        "timestamp": item.get("timestamp", ""),
        "body": item["body"],
        "sources": sources,
        "confidence": confidence,
        "follow_up_prompts": item.get("follow_up_prompts", []),
        "pdf_bytes": base64.b64decode(item["pdf_b64"]),
        "file_name": item["file_name"],
        "elapsed": item.get("elapsed", 0.0),
        "source_count": item.get("source_count", len(sources)),
        "cost": item.get("cost", 0.0),
        "charts_png": charts_png,
    }

def evaluate_evidence_confidence(sources_list: list) -> dict:
    """Compute a deterministic trust & verification badge from source count, domain authority, and recency."""
    total = len(sources_list)
    if total == 0:
        return {"level": "Low Confidence", "score": 0, "icon": "🔴", "reason": "No verified sources available."}

    auth_count = 0
    recent_count = 0
    for src in sources_list:
        domain = src.get("domain", "").lower()
        combined = f"{src.get('title', '')} {src.get('snippet', '')} {src.get('url', '')}".lower()
        if any(ext in domain for ext in AUTHORITATIVE_DOMAINS):
            auth_count += 1
        if "2026" in combined or "2025" in combined:
            recent_count += 1

    coverage_pts = min(40, int((total / MAX_VERIFIED_SOURCES) * 40))
    authority_pts = min(30, int((auth_count / max(1, total)) * 45))
    recency_pts = min(30, int((recent_count / max(1, total)) * 40))
    score = min(100, coverage_pts + authority_pts + recency_pts)

    if score >= 75 and total >= 5:
        level, icon = "High Confidence", "🟢"
    elif score >= 50:
        level, icon = "Moderate Confidence", "🟡"
    else:
        level, icon = "Baseline Confidence", "🟠"

    reason = (
        f"{total} verified sources | {auth_count} authoritative/tier-1 outlets | "
        f"{recent_count} sources citing 2025–2026 data (Trust Score: {score}/100)"
    )
    return {"level": level, "score": score, "icon": icon, "reason": reason}

def clean_and_validate_url(raw_url: str) -> str | None:
    """Validate URL structure, canonicalize 'www.' hosts, and strip tracking parameters."""
    if not raw_url or not isinstance(raw_url, str):
        return None
    candidate = raw_url.strip()
    try:
        parsed = urllib.parse.urlsplit(candidate)
        if parsed.scheme not in ("http", "https") or "." not in parsed.netloc:
            return None
        canonical_netloc = re.sub(r"^www\.", "", parsed.netloc.lower())
        canonical_path = parsed.path.rstrip("/") or "/"
        if not parsed.query:
            return urllib.parse.urlunsplit((parsed.scheme, canonical_netloc, canonical_path, "", ""))
        keep_keys = {"v", "id", "article", "p", "q"}
        filtered_params = [
            (k, v) for k, v in urllib.parse.parse_qsl(parsed.query)
            if k.lower() in keep_keys
        ]
        clean_query = urllib.parse.urlencode(filtered_params)
        return urllib.parse.urlunsplit((parsed.scheme, canonical_netloc, canonical_path, clean_query, ""))
    except Exception:
        return None

def normalize_title_fingerprint(title: str) -> str:
    """Create a normalized headline fingerprint to catch syndicated reposts across different domains."""
    base_title = re.split(r"\s+[\|\-–—]\s+(?=[A-Za-z0-9 .]+$)", title.strip())[0]
    return re.sub(r"[^a-z0-9]", "", base_title.lower())[:55]

def build_focused_queries(raw_topic: str) -> list:
    """Create 2 complementary search queries while keeping joint entities (e.g., 'Geely and Proton') intact."""
    cleaned = re.sub(r"[?!.]+$", "", raw_topic.strip())
    geo_match = re.findall(
        r"\b(?:Malaysia|Malaysian|Johor|Kuala Lumpur|Selangor|Melaka|Penang|Sarawak|Sabah|Singapore|202\d)\b",
        cleaned, flags=re.IGNORECASE
    )
    anchor = " ".join(dict.fromkeys(geo_match))

    # Only split on explicit comparative/relational connectors—never split on 'and'
    parts = re.split(
        r"\b(?:and how it is related to|and how|related to|impact on|versus|vs\.?)\b",
        cleaned, maxsplit=1, flags=re.IGNORECASE
    )
    parts = [p.strip(" ,:-") for p in parts if len(p.strip()) >= 4]

    if len(parts) == 2:
        q1 = f"{parts[0]} {anchor}".strip() if anchor and anchor.lower() not in parts[0].lower() else parts[0]
        q2 = f"{parts[1]} {anchor} 2025 2026".strip()
        return [q1, q2]

    has_recent_year = bool(re.search(r"\b202[56]\b", cleaned))
    q2 = f"{cleaned} statistics report trends" if has_recent_year else f"{cleaned} 2025 2026 latest update investment"
    return [cleaned, q2]

def filter_and_rank_sources(raw_items: list, topic_text: str, max_keep: int = MAX_VERIFIED_SOURCES) -> list:
    """Score search candidates by keyword relevance, recency, and domain authority while deduplicating syndication."""
    stop_words = {"the", "and", "for", "with", "from", "into", "how", "what", "why", "post", "related", "coming", "years", "ever", "since", "assess", "evaluate", "analyze"}
    keywords = [
        w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", topic_text)
        if w.lower() not in stop_words
    ]
    geo_anchors = [
        g.lower() for g in re.findall(
            r"\b(?:Malaysia|Malaysian|Johor|Kuala Lumpur|Selangor|Melaka|Penang|Sarawak|Sabah|Singapore)\b",
            topic_text, flags=re.IGNORECASE
        )
    ]

    scored = []
    seen_urls = set()

    for item in raw_items:
        valid_url = clean_and_validate_url(item.get("url", ""))
        if not valid_url or valid_url in seen_urls:
            continue

        parsed_url = urllib.parse.urlsplit(valid_url)
        domain = parsed_url.netloc.lower()
        path_lower = parsed_url.path.lower()

        if any(ex in domain for ex in EXCLUDED_DOMAINS):
            continue
        if any(noisy in path_lower for noisy in NOISY_URL_PATHS):
            logger.debug("Filtered out directory/raw data file: %s", valid_url)
            continue

        seen_urls.add(valid_url)
        title = item.get("title", "").strip()
        content = item.get("content", "").strip()
        if not title or len(content) < 60:
            continue

        title_lower = title.lower()
        if any(noise in title_lower for noise in ("share price today", "dividend analysis", "stock price", "hk 0175", "download csv")) and not any(
            fin in topic_text.lower() for fin in ("share price", "dividend", "stock", "valuation", "csv")
        ):
            logger.debug("Filtered out generic ticker/data dump page: '%s'", title)
            continue

        combined_lower = f"{title} {content} {valid_url}".lower()

        if geo_anchors and not any(g in combined_lower for g in geo_anchors):
            logger.debug("Filtered out off-geo source: '%s' (%s)", title, valid_url)
            continue

        kw_hits = sum(1 for kw in keywords if kw in combined_lower)
        if kw_hits == 0:
            continue

        score = kw_hits * 2.0 + float(item.get("score", 0.5))
        if "2026" in combined_lower:
            score += 2.5
        elif "2025" in combined_lower:
            score += 1.5
        if any(ext in domain for ext in AUTHORITATIVE_DOMAINS):
            score += 2.5

        item["clean_url"] = valid_url
        item["domain"] = domain
        item["relevance_score"] = score
        item["title_fp"] = normalize_title_fingerprint(title)
        scored.append(item)

    scored.sort(key=lambda x: x["relevance_score"], reverse=True)

    # Deduplicate syndicated copies after sorting so the highest-authority outlet wins
    unique_sources = []
    seen_title_fps = set()
    for candidate in scored:
        fp = candidate["title_fp"]
        if fp and fp in seen_title_fps:
            logger.debug("Filtered out syndicated duplicate headline: '%s' (%s)", candidate.get("title"), candidate["clean_url"])
            continue
        if fp:
            seen_title_fps.add(fp)
        unique_sources.append(candidate)
        if len(unique_sources) >= max_keep:
            break

    return unique_sources

def estimate_query_cost(topic_text: str) -> float:
    """Estimate maximum API cost (2 Tavily Searches + 1 Gemini Synthesis) in USD."""
    num_searches = len(build_focused_queries(topic_text))
    topic_tokens = max(1, math.ceil(len(topic_text) / CHARS_PER_TOKEN))
    fixed_prompt_tokens = 440
    max_context_tokens = math.ceil((MAX_VERIFIED_SOURCES * SNIPPET_CHAR_LIMIT) / CHARS_PER_TOKEN)
    max_input_tokens = topic_tokens + fixed_prompt_tokens + max_context_tokens

    gemini_cost = (
        (max_input_tokens / 1_000_000) * GEMINI_INPUT_RATE_PER_1M
        + (MAX_OUTPUT_TOKENS / 1_000_000) * GEMINI_OUTPUT_RATE_PER_1M
    )
    return (num_searches * TAVILY_SEARCH_COST) + gemini_cost

def summarize_log_file(log_path: str) -> dict:
    """Parse app.log into a clean developer summary."""
    summary = {"total_runs": 0, "succeeded": 0, "failed": 0, "last_status": "No runs recorded yet"}
    if not os.path.exists(log_path):
        return summary

    with open(log_path, "r", encoding="utf-8") as lf:
        for line in lf:
            if "New Research Request Started" in line:
                summary["total_runs"] += 1
            elif "Request Succeeded" in line:
                summary["succeeded"] += 1
                summary["last_status"] = f"✅ Success ({line.split('|')[0].strip()})"
            elif "ERROR" in line and "Pipeline failed" in line:
                summary["failed"] += 1
                summary["last_status"] = f"❌ Error ({line.split('|')[0].strip()})"
    return summary

def sanitize_text(text: str, keep_bold_markers: bool = False) -> str:
    """Normalize Unicode punctuation with clean spacing and strip stray inline bracket citations."""
    replacements = {
        "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2013": " - ", "\u2014": " - ",
        "--": " - ",
        "\u2022": "-",
        "\u2026": "...",
        "__": ""
    }
    if not keep_bold_markers:
        replacements["**"] = ""
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\s*\[\d+(?:,\s*\d+)*\]", "", text)
    return text.encode("latin-1", "replace").decode("latin-1")

def generate_single_chart_png(chart_spec: dict, report_prose: str = "") -> bytes | None:
    """Render one single-series chart and suppress redundant equal-value or mixed-unit charts."""
    try:
        chart_type = chart_spec.get("chart_type", "vertical_bar").strip().lower()
        labels = [str(lbl) for lbl in chart_spec.get("labels", [])]
        values = [float(v) for v in chart_spec.get("values", [])]
        title = sanitize_text(chart_spec.get("title", "Key Quantitative Metrics"))
        unit = sanitize_text(chart_spec.get("unit", "Value"))

        if "/" in unit and not any(ok in unit.lower() for ok in ("per ", "/year", "/month", "/capita")):
            logger.warning("Rejected mixed-unit chart label: '%s'", unit)
            return None

        if len(labels) < 2 or len(labels) != len(values) or any(v < 0 for v in values) or len(set(values)) <= 1:
            logger.info("Skipped uninformative or invalid chart '%s' (values=%s)", title, values)
            return None

        if len(labels) >= 3 and ("ytd" in labels[-1].lower() or "9m" in labels[-1].lower()):
            if "surpassed" in report_prose.lower() and values[-1] < values[-2]:
                labels = labels[:-1]
                values = values[:-1]
                if len(labels) < 2 or len(set(values)) <= 1:
                    return None

        if chart_type == "donut":
            total_pct = sum(values)
            if not (95.0 <= total_pct <= 105.0):
                chart_type = "horizontal_bar"

        palette = ["#1f4e78", "#2e75b6", "#3b8ea5", "#52b788", "#8ecae6"][:len(labels)]
        fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=200)

        if chart_type == "donut":
            clean_labels = [textwrap.fill(sanitize_text(lbl), width=22) for lbl in labels]
            wedges, texts, autotexts = ax.pie(
                values,
                labels=clean_labels,
                autopct="%1.1f%%",
                startangle=140,
                colors=palette,
                pctdistance=0.76,
                wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
                textprops={"fontsize": 8.5, "color": "#1a1a1a"}
            )
            for at in autotexts:
                at.set_fontsize(8)
                at.set_fontweight("bold")
                at.set_color("white")
            ax.set_title(f"{title} ({unit})", fontsize=11, fontweight="bold", pad=12, color="#1a1a1a")

        elif chart_type == "horizontal_bar":
            wrapped_labels = [textwrap.fill(sanitize_text(lbl), width=24) for lbl in labels]
            y_pos = range(len(wrapped_labels))
            bars = ax.barh(y_pos, values, color=palette, height=0.52)
            ax.set_yticks(list(y_pos))
            ax.set_yticklabels(wrapped_labels, fontsize=8.5)
            ax.invert_yaxis()
            ax.set_xlabel(unit, fontsize=9, color="#333333")
            ax.set_title(title, fontsize=11, fontweight="bold", pad=12, color="#1a1a1a")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            ax.set_axisbelow(True)

            max_val = max(values) if values else 1
            ax.set_xlim(0, max_val * 1.22)
            for bar, val in zip(bars, values):
                label_txt = f"{val:,.2f}".rstrip("0").rstrip(".")
                ax.text(
                    bar.get_width() + (max_val * 0.02),
                    bar.get_y() + bar.get_height() / 2,
                    label_txt,
                    va="center", ha="left", fontsize=8.5, fontweight="bold", color="#1f4e78"
                )

        else:  # vertical_bar
            wrapped_labels = [textwrap.fill(sanitize_text(lbl), width=18) for lbl in labels]
            bars = ax.bar(wrapped_labels, values, color=palette, width=0.48)
            ax.set_ylabel(unit, fontsize=9, color="#333333")
            ax.set_title(title, fontsize=11, fontweight="bold", pad=12, color="#1a1a1a")
            ax.tick_params(axis="x", labelsize=8.5)
            ax.tick_params(axis="y", labelsize=8.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.set_axisbelow(True)

            max_val = max(values) if values else 1
            ax.set_ylim(0, max_val * 1.2)
            for bar, val in zip(bars, values):
                label_txt = f"{val:,.2f}".rstrip("0").rstrip(".")
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (max_val * 0.025),
                    label_txt,
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1f4e78"
                )

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200)
        plt.close(fig)
        buf.seek(0)
        return buf.getvalue()
    except Exception as e:
        logger.warning("Chart generation skipped due to invalid chart payload: %s", e)
        return None

def build_formatted_pdf(
    topic_title: str,
    report_markdown: str,
    sources_list: list,
    generated_dt: datetime.datetime,
    charts_png_list: list | None = None,
    confidence_info: dict | None = None
) -> bytes:
    """Render an executive-styled PDF with trust metadata, visible bullets, sequential sources, and charts."""
    charts_png_list = [c for c in (charts_png_list or []) if c]
    conf = confidence_info or evaluate_evidence_confidence(sources_list)
    logger.debug("Building PDF for topic='%s' | Sources: %d | Charts: %d", topic_title, len(sources_list), len(charts_png_list))

    pdf = FPDF()
    pdf.set_margins(16, 16, 16)
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    usable_width = pdf.w - pdf.l_margin - pdf.r_margin

    # Executive Title Banner
    pdf.set_fill_color(31, 78, 120)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", style="B", size=14)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(usable_width, 9, text=sanitize_text(f"  Market Trend Report: {topic_title.strip()}"), fill=True)

    # Metadata & Evidence Confidence Sub-bar
    pdf.set_fill_color(240, 244, 248)
    pdf.set_text_color(70, 80, 90)
    pdf.set_font("Helvetica", style="I", size=8.8)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        usable_width, 6.2,
        text=sanitize_text(
            f"  Generated on {generated_dt.strftime('%d %B %Y, %I:%M %p')} | Evidence Rating: {conf['level']} ({conf['score']}/100) | Verified Sources: {len(sources_list)}"
        ),
        fill=True
    )
    pdf.set_text_color(25, 25, 25)
    pdf.ln(5)

    known_headings = {
        "executive summary & market overview",
        "direct topic synthesis & correlation analysis",
        "key growth drivers, skills & industry players",
        "risks, challenges & strategic outlook",
        "verified sources"
    }

    heading_count = 0
    charts_inserted = 0

    for idx, raw_line in enumerate(report_markdown.splitlines()):
        line = raw_line.strip()
        if not line:
            pdf.ln(2)
            continue

        clean_check = re.sub(r"^#+\s*", "", line).strip().rstrip(":")
        if idx == 0 and ("market trend" in clean_check.lower() or "executive report" in clean_check.lower()):
            continue

        is_heading = line.startswith("#") or clean_check.lower() in known_headings
        is_bullet = (
            not is_heading
            and (
                bool(re.match(r"^[\*\-\•\–]\s*", line))
                or bool(re.match(r"^\*\*[^*]+:\*\*\s+", line))
                or bool(re.match(r"^[A-Z][A-Za-z0-9 &/\-]{2,42}:\s+", line))
            )
        )

        if is_heading:
            if charts_inserted < len(charts_png_list) and heading_count in (1, 2):
                chart_height_mm = 78
                if pdf.get_y() + chart_height_mm > (pdf.h - pdf.b_margin):
                    pdf.add_page()
                pdf.ln(2)
                pdf.image(io.BytesIO(charts_png_list[charts_inserted]), x=pdf.l_margin + 4, w=usable_width - 8)
                pdf.ln(4)
                charts_inserted += 1

            heading_count += 1
            if pdf.get_y() + 18 > (pdf.h - pdf.b_margin):
                pdf.add_page()

            pdf.ln(3)
            pdf.set_x(pdf.l_margin)
            pdf.set_fill_color(235, 241, 247)
            pdf.set_text_color(31, 78, 120)
            pdf.set_font("Helvetica", style="B", size=11.5)
            pdf.multi_cell(usable_width, 7.5, text=sanitize_text(f"  {clean_check}"), fill=True)
            pdf.set_text_color(25, 25, 25)
            pdf.ln(2)
        elif is_bullet:
            stripped = re.sub(r"^[\*\-\•\–]\s*", "", line).strip()
            # Leading spaces prevent fpdf2 markdown parser from stripping the literal '-' bullet character
            formatted_bullet = "  - " + sanitize_text(stripped, keep_bold_markers=True)
            pdf.set_x(pdf.l_margin + 2)
            pdf.set_font("Helvetica", size=10)
            pdf.multi_cell(usable_width - 2, 6, text=formatted_bullet, markdown=True)
            pdf.ln(1)
        else:
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", size=10.5)
            pdf.multi_cell(usable_width, 6.2, text=sanitize_text(line, keep_bold_markers=True), markdown=True)
            pdf.ln(1)

    while charts_inserted < len(charts_png_list):
        if pdf.get_y() + 78 > (pdf.h - pdf.b_margin):
            pdf.add_page()
        pdf.ln(3)
        pdf.image(io.BytesIO(charts_png_list[charts_inserted]), x=pdf.l_margin + 4, w=usable_width - 8)
        pdf.ln(4)
        charts_inserted += 1

    if sources_list:
        if pdf.get_y() + 25 > (pdf.h - pdf.b_margin):
            pdf.add_page()
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_fill_color(235, 241, 247)
        pdf.set_text_color(31, 78, 120)
        pdf.set_font("Helvetica", style="B", size=11.5)
        pdf.multi_cell(usable_width, 7.5, text="  Verified Sources", fill=True)
        pdf.set_text_color(40, 40, 40)
        pdf.ln(2)

        for idx, src in enumerate(sources_list, start=1):
            if pdf.get_y() + 14 > (pdf.h - pdf.b_margin):
                pdf.add_page()
            pdf.set_x(pdf.l_margin + 2)
            pdf.set_font("Helvetica", style="B", size=9.5)
            pdf.multi_cell(usable_width - 2, 5.2, text=sanitize_text(f"{idx}. {src['title']}"))
            pdf.set_x(pdf.l_margin + 6)
            pdf.set_font("Helvetica", size=8.8)
            pdf.set_text_color(31, 78, 120)
            pdf.multi_cell(usable_width - 6, 4.8, text=sanitize_text(src["url"]), wrapmode="CHAR")
            pdf.set_text_color(40, 40, 40)
            pdf.ln(1.5)

    pdf_output = bytes(pdf.output())
    logger.debug("PDF generated successfully (%d bytes).", len(pdf_output))
    return pdf_output

def run_research_pipeline(clean_topic: str, gemini_api_key: str, tavily_api_key: str):
    """Execute dual-angle Tavily verification, CrewAI synthesis, confidence scoring, and PDF/history persistence."""
    logger.info("=== New Research Request Started | Topic: '%s' ===", clean_topic)
    os.environ["GEMINI_API_KEY"] = gemini_api_key
    pipeline_start = time.perf_counter()

    with st.status("🚀 Verifying Multi-Source Intelligence & Building Report...", expanded=True) as status:
        try:
            sub_queries = build_focused_queries(clean_topic)
            tavily_client = TavilyClient(api_key=tavily_api_key)

            raw_candidates = []
            t0 = time.perf_counter()

            for q_idx, sub_q in enumerate(sub_queries, start=1):
                st.write(f"🌐 **Search Angle {q_idx}/{len(sub_queries)}:** *'{sub_q}'*...")
                resp = tavily_client.search(
                    query=sub_q,
                    max_results=CANDIDATES_PER_QUERY,
                    search_depth="basic",
                    exclude_domains=EXCLUDED_DOMAINS
                )
                raw_candidates.extend(resp.get("results", []))

            verified_items = filter_and_rank_sources(raw_candidates, clean_topic, max_keep=MAX_VERIFIED_SOURCES)
            tavily_elapsed = time.perf_counter() - t0

            logger.info(
                "Search & verification completed in %.2fs | Candidates: %d -> Verified kept: %d",
                tavily_elapsed, len(raw_candidates), len(verified_items)
            )

            if not verified_items:
                raise ValueError("No verified on-topic sources matched this query. Try broadening your phrasing.")

            compact_context = []
            sources_metadata = []
            for idx, item in enumerate(verified_items, start=1):
                title = item.get("title", "Untitled Source").strip()
                url = item["clean_url"]
                domain = item["domain"]
                snippet = item.get("content", "").strip()[:SNIPPET_CHAR_LIMIT]
                st.write(f"✅ **Verified Source {idx}** (`{domain}`): [{title}]({url})")
                compact_context.append(f"Source {idx} ({title} | {domain}): {snippet}")
                sources_metadata.append({
                    "title": title,
                    "url": url,
                    "domain": domain,
                    "snippet": snippet
                })

            confidence_info = evaluate_evidence_confidence(sources_metadata)
            context_block = "\n".join(compact_context)

            st.write(f"🧠 **Cross-checking {len(verified_items)} verified sources & synthesizing visualizations...**")
            t1 = time.perf_counter()
            llm = LLM(
                model="gemini/gemini-3.5-flash-lite",
                api_key=gemini_api_key,
                temperature=0.2,
                max_tokens=MAX_OUTPUT_TOKENS
            )

            analyst = Agent(
                role="Principal Market & Economic Research Analyst",
                goal=f"Synthesize {len(verified_items)} verified sources into an up-to-date, publication-grade report with meaningful charts and 3 follow-up research questions on '{clean_topic}'.",
                backstory=(
                    "Senior research director who prioritizes recent 2025-2026 benchmarks alongside historical context, "
                    "bolds key takeaways for fast executive reading, builds meaningful single-metric charts with distinct values, "
                    "and proposes insightful follow-up research avenues."
                ),
                llm=llm,
                max_iter=1,
                allow_delegation=False,
                verbose=False
            )

            task_prompt = (
                f"User Query: '{clean_topic}'\n"
                f"Verified Research Snippets ({len(verified_items)} cross-checked sources):\n{context_block}\n\n"
                "Write a thorough, easy-to-scan executive report (650 to 850 words) directly answering "
                "EVERY part of the user's query using ONLY verified facts from the snippets above. "
                "Prioritize the latest 2025-2026 data points while summarizing historical milestones chronologically.\n\n"
                "Organize the report under these exact 4 Markdown headings:\n"
                "## Executive Summary & Market Overview\n"
                "## Direct Topic Synthesis & Correlation Analysis\n"
                "## Key Growth Drivers, Skills & Industry Players\n"
                "## Risks, Challenges & Strategic Outlook\n\n"
                "Formatting & Readability Rules:\n"
                "- Do NOT include bracketed source numbers like [1] or [2] in the prose.\n"
                "- Under each heading, write one crisp analytical paragraph (3-4 sentences) followed by 3 bullet points starting strictly with '- **Bold Lead-In:** '.\n"
                "- Do NOT add a document title at the top and do NOT list URLs.\n\n"
                "At the VERY END of your response, append a valid JSON block wrapped in ```json and ``` containing:\n"
                "1. `\"charts\"`: an array of **1 to 2 distinct, complementary single-metric charts** (chosen from `\"vertical_bar\"`, `\"horizontal_bar\"`, or `\"donut\"`). Inside each chart, every number in `values` MUST share ONE single unit, match the report text, and show meaningful comparison across distinct values (NEVER plot two identical numbers). If the sources do not contain a valid multi-point numeric comparison sharing one unit, return `\"charts\": []`.\n"
                "2. `\"follow_up_prompts\"`: an array of **3 concise, high-value follow-up research queries** (8-12 words each) the user might want to explore next.\n\n"
                "```json\n"
                '{"charts": [\n'
                '  {"chart_type": "vertical_bar", "title": "Chart 1 Title", "unit": "Thousand Units", "labels": ["2017", "2020", "2023", "2025"], "values": [70.9, 109.7, 154.6, 162.6]},\n'
                '  {"chart_type": "horizontal_bar", "title": "Chart 2 Title", "unit": "Units", "labels": ["Aug 2026 Global", "Aug 2026 Domestic", "Oct 2026 Exports"], "values": [22632, 20155, 2610]}\n'
                '], "follow_up_prompts": [\n'
                '  "Compare Proton EV roadmap against Perodua and BYD in Malaysia",\n'
                '  "Analyze Proton Tanjung Malim export hub growth across ASEAN markets",\n'
                '  "Evaluate DRB-HICOM financial performance following Geely partnership"\n'
                "]}\n"
                "```"
            )

            synthesis_task = Task(
                description=task_prompt,
                expected_output="A scannable 4-section executive report (650-850 words) with '- **Bold:**' bullets followed by a ```json block with charts and 3 follow_up_prompts.",
                agent=analyst
            )

            crew = Crew(
                agents=[analyst],
                tasks=[synthesis_task],
                verbose=False
            )
            result = crew.kickoff()
            llm_elapsed = time.perf_counter() - t1
            raw_output = str(result).strip()

            charts_png = []
            follow_up_prompts = []
            json_match = re.search(r"```json\s*(\{.*?\})\s*```", raw_output, flags=re.DOTALL)
            if json_match:
                report_body = raw_output[:json_match.start()].strip()
                try:
                    parsed_json = json.loads(json_match.group(1))
                    chart_specs = parsed_json.get("charts", [parsed_json] if "values" in parsed_json else [])
                    for spec in chart_specs[:2]:
                        png_bytes = generate_single_chart_png(spec, report_body)
                        if png_bytes:
                            charts_png.append(png_bytes)
                    raw_prompts = parsed_json.get("follow_up_prompts", [])
                    if isinstance(raw_prompts, list):
                        follow_up_prompts = [str(p).strip() for p in raw_prompts if str(p).strip()][:3]
                except json.JSONDecodeError as je:
                    logger.warning("Failed to parse JSON block: %s", je)
            else:
                report_body = raw_output

            clean_report_display = re.sub(r"\s*\[\d+(?:,\s*\d+)*\]", "", report_body)

            actual_in_tokens = max(1, math.ceil(len(task_prompt + analyst.backstory) / CHARS_PER_TOKEN))
            actual_out_tokens = max(1, math.ceil(len(raw_output) / CHARS_PER_TOKEN))
            actual_cost = (
                (len(sub_queries) * TAVILY_SEARCH_COST)
                + (actual_in_tokens / 1_000_000) * GEMINI_INPUT_RATE_PER_1M
                + (actual_out_tokens / 1_000_000) * GEMINI_OUTPUT_RATE_PER_1M
            )
            st.session_state.session_cost += actual_cost

            logger.info(
                "CrewAI synthesis completed in %.2fs | Sources: %d | Confidence: %s | Est. Cost: $%.4f",
                llm_elapsed, len(sources_metadata), confidence_info["level"], actual_cost
            )

            now = datetime.datetime.now()
            short_topic = re.sub(r"[^A-Za-z0-9]+", "_", clean_topic).strip("_")[:25]
            file_name = f"{now.strftime('%Y%m%d_%H%M%S')}_{short_topic}.pdf"
            pdf_bytes = build_formatted_pdf(
                clean_topic, clean_report_display, sources_metadata, now, charts_png, confidence_info
            )

            elapsed_total = time.perf_counter() - pipeline_start
            report_payload = {
                "topic": clean_topic,
                "timestamp": now.strftime("%d %b %Y, %I:%M %p"),
                "body": clean_report_display,
                "sources": sources_metadata,
                "confidence": confidence_info,
                "follow_up_prompts": follow_up_prompts,
                "pdf_bytes": pdf_bytes,
                "file_name": file_name,
                "elapsed": elapsed_total,
                "source_count": len(sources_metadata),
                "cost": actual_cost,
                "charts_png": charts_png
            }
            st.session_state.report_data = report_payload
            save_to_history(report_payload)

            logger.info("=== Request Succeeded in %.2fs | File: %s ===", elapsed_total, file_name)
            status.update(label="✅ Multi-Source Verification & Synthesis Complete!", state="complete", expanded=False)

        except Exception as e:
            logger.exception("Pipeline failed for topic '%s': %s", clean_topic, str(e))
            status.update(label="❌ Execution Failed", state="error", expanded=True)
            st.error(f"Error: {e} (Full stack trace saved to `{LOG_FILE}`)")

# --- 1. Wide Web Dashboard UI ---
st.set_page_config(
    page_title="AI Market Research Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1320px;
        }
        .trust-banner {
            background-color: rgba(46, 117, 182, 0.09);
            border-left: 4px solid #2e75b6;
            padding: 0.65rem 1rem;
            border-radius: 6px;
            margin-bottom: 0.8rem;
            font-size: 0.92rem;
        }
    </style>
    <div id="top-of-page"></div>
    """,
    unsafe_allow_html=True
)

st.title("🤖 Autonomous Market Trend Research Agent")
st.caption("Synthesize multi-source, verified market intelligence with confidence scoring, visual charts, deep-dive recommendations, and saved history.")

if "topic_input" not in st.session_state:
    st.session_state.topic_input = ""
if "report_data" not in st.session_state:
    st.session_state.report_data = None
if "session_cost" not in st.session_state:
    st.session_state.session_cost = 0.0
if "queued_topic" not in st.session_state:
    st.session_state.queued_topic = None
if "scroll_top_pending" not in st.session_state:
    st.session_state.scroll_top_pending = False

def clear_all():
    logger.info("User triggered 'Clear All' action. Resetting active view.")
    st.session_state.topic_input = ""
    st.session_state.report_data = None
    st.session_state.queued_topic = None

default_gemini_key = os.getenv("GEMINI_API_KEY", "")
default_tavily_key = os.getenv("TAVILY_API_KEY", "")

with st.sidebar:
    st.header("🕒 Saved Research History")
    saved_items = load_history()
    if saved_items:
        st.caption(f"{len(saved_items)} saved report(s) available offline:")
        for item in saved_items:
            short_label = f"{item['topic'][:28]}..." if len(item["topic"]) > 28 else item["topic"]
            h_col1, h_col2 = st.columns([4, 1.3], vertical_alignment="center")
            with h_col1:
                if st.button(
                    f"📄 {short_label}",
                    key=f"load_{item['id']}",
                    help=f"{item['topic']} ({item.get('timestamp', '')})",
                    use_container_width=True
                ):
                    st.session_state.report_data = restore_history_item(item)
                    st.session_state.scroll_top_pending = True
                    st.rerun()
            with h_col2:
                if st.button(
                    "",
                    icon=":material/delete:",
                    key=f"del_{item['id']}",
                    help="Delete saved report",
                    use_container_width=True
                ):
                    delete_history_item(item["id"])
                    if st.session_state.report_data and st.session_state.report_data.get("file_name") == item["id"]:
                        st.session_state.report_data = None
                    st.rerun()
    else:
        st.caption("No saved reports yet. Generate your first report to archive it here automatically.")

    st.divider()
    with st.expander("🔑 API Configuration", expanded=not (default_gemini_key and default_tavily_key)):
        if default_gemini_key and default_tavily_key:
            st.success("✅ API Keys preloaded from .env")
        gemini_api_key = st.text_input("Google Gemini API Key:", value=default_gemini_key, type="password")
        tavily_api_key = st.text_input("Tavily Search API Key:", value=default_tavily_key, type="password")

    st.metric(
        label="💵 Estimated Session Spend",
        value=f"~${st.session_state.session_cost:.4f} USD",
        help="Combined estimated API usage across new queries run in this session."
    )

    with st.expander("🛠️ Developer Diagnostics", expanded=False):
        log_stats = summarize_log_file(LOG_FILE)
        st.markdown(
            f"- **Total Logged Runs:** {log_stats['total_runs']}\n"
            f"- **Successful:** {log_stats['succeeded']} | **Failed:** {log_stats['failed']}\n"
            f"- **Last Activity:** {log_stats['last_status']}"
        )
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, "r", encoding="utf-8") as lf:
                full_log_data = lf.read()
            st.download_button(
                label="📥 Download Diagnostic Log (.log)",
                data=full_log_data,
                file_name=f"diagnostic_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
                mime="text/plain",
                use_container_width=True
            )

# Scroll smoothly to the top if triggered by a deep-dive button or saved history click
if st.session_state.scroll_top_pending:
    scroll_to_top()
    st.session_state.scroll_top_pending = False

# Handle one-click next-step research suggestion triggers before drawing text_input
if st.session_state.queued_topic:
    st.session_state.topic_input = st.session_state.queued_topic
    st.session_state.queued_topic = None
    auto_trigger = True
    scroll_to_top()
else:
    auto_trigger = False

in_col, btn_gen_col, btn_clr_col = st.columns([6, 2, 1], vertical_alignment="bottom")
with in_col:
    topic = st.text_input(
        "Research Topic:",
        key="topic_input"
    )
with btn_gen_col:
    generate_clicked = st.button(
        "Generate Report",
        type="primary",
        disabled=not topic.strip(),
        use_container_width=True
    )
with btn_clr_col:
    st.button("Clear All", on_click=clear_all, use_container_width=True)

if topic.strip():
    est_cost = estimate_query_cost(topic.strip())
    st.caption(f"💰 **Estimated API Cost to Run Query:** ~**${est_cost:.4f} USD**")

if generate_clicked or auto_trigger:
    clean_topic = topic.strip()
    if not gemini_api_key or not tavily_api_key:
        logger.warning("Execution aborted: Missing Gemini or Tavily API key.")
        st.error("Please ensure both API keys are configured in the .env file.")
    else:
        run_research_pipeline(clean_topic, gemini_api_key, tavily_api_key)

# --- 4. Clean, Scannable Dashboard Output + Trust Signals + Next-Step Deep Dives ---
if st.session_state.report_data:
    st.divider()
    active_report = st.session_state.report_data
    conf = active_report.get("confidence") or evaluate_evidence_confidence(active_report.get("sources", []))

    header_col, dl_col = st.columns([4, 1], vertical_alignment="center")
    with header_col:
        st.subheader(f"Market Trend Synthesis: {active_report.get('topic', '')}")
        st.caption(
            f"✅ Cross-verified across **{active_report['source_count']} filtered live sources** in "
            f"**{active_report['elapsed']:.1f}s** | Estimated API Cost: **~${active_report['cost']:.4f} USD**"
        )
    with dl_col:
        st.download_button(
            label="📄 Download PDF Report",
            data=active_report["pdf_bytes"],
            file_name=active_report["file_name"],
            mime="application/pdf",
            type="primary",
            use_container_width=True
        )

    # Evidence Confidence Banner
    st.markdown(
        f'<div class="trust-banner">'
        f'<strong>{conf["icon"]} Evidence Confidence Rating: {conf["level"]} ({conf["score"]}/100)</strong> — {conf["reason"]}'
        f'</div>',
        unsafe_allow_html=True
    )

    tab_overview, tab_full_report, tab_sources = st.tabs([
        "📊 Visual & Executive Overview",
        "📑 Complete Detailed Report",
        f"🔗 Verified Sources & Evidence ({active_report['source_count']})"
    ])

    sections = re.split(r"(?=^## )", active_report["body"], flags=re.MULTILINE)
    sections = [s.strip() for s in sections if s.strip()]
    active_charts = active_report.get("charts_png", [])

    with tab_overview:
        ov_left, ov_right = st.columns([1.25, 1], gap="large")
        with ov_left:
            if sections:
                st.markdown(sections[0])
            if len(sections) > 1:
                st.markdown(sections[1])
        with ov_right:
            if active_charts:
                for chart_bytes in active_charts:
                    st.image(chart_bytes, use_container_width=True)
            else:
                st.info("📋 **Qualitative Policy & Strategic Synthesis:** No multi-point single-unit numeric series was detected in the verified sources, so decorative charts were omitted.")
            st.markdown("#### Top Verified References")
            for idx, src in enumerate(active_report["sources"][:4], start=1):
                st.markdown(f"**{idx}.** [{src['title']}]({src['url']}) — `{src['domain']}`")

    with tab_full_report:
        if len(sections) >= 4:
            r1_c1, r1_c2 = st.columns(2, gap="large")
            with r1_c1:
                st.markdown(sections[0])
            with r1_c2:
                st.markdown(sections[1])
            st.divider()
            r2_c1, r2_c2 = st.columns(2, gap="large")
            with r2_c1:
                st.markdown(sections[2])
            with r2_c2:
                st.markdown(sections[3])
        else:
            st.markdown(active_report["body"])

    # Interactive Source-to-Claim Highlighting
    with tab_sources:
        st.caption("Inspect the exact verified evidence passages extracted from each source before synthesis.")
        for idx, src in enumerate(active_report["sources"], start=1):
            st.markdown(f"**{idx}. [{src['title']}]({src['url']})** — Domain: `{src['domain']}`")
            snippet_txt = src.get("snippet", "").strip()
            if snippet_txt:
                with st.expander(f"📄 Inspect Verified Evidence Snippet #{idx}", expanded=(idx == 1)):
                    st.info(f'"{snippet_txt}"')

    # Suggested Next-Step Deep Dives (Auto-scrolls page to top when clicked)
    suggested_prompts = active_report.get("follow_up_prompts", [])
    if suggested_prompts:
        st.divider()
        st.markdown("#### 🧭 Suggested Next-Step Deep Dives")
        st.caption("Click any suggested angle below to scroll back to the top and launch a full multi-source research report:")
        p_cols = st.columns(len(suggested_prompts))
        for p_idx, prompt_text in enumerate(suggested_prompts):
            with p_cols[p_idx]:
                if st.button(
                    f"🔍 {prompt_text}",
                    key=f"next_prompt_{active_report['file_name']}_{p_idx}",
                    use_container_width=True
                ):
                    st.session_state.queued_topic = prompt_text
                    st.session_state.scroll_top_pending = True
                    st.rerun()