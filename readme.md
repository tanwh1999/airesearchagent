# Autonomous Market Trend Research Agent

An AI-powered market intelligence and strategic research application built with **Streamlit**, **CrewAI**, **Google Gemini**, and **Tavily Search**. Given any market, industry, or policy topic, the agent performs multi-angle live web verification, filters and scores source authority, synthesizes an executive-level analytical report, generates data visualizations, and exports a formatted PDF dossier.

---

## Key Features

- **Dual-Angle Live Web Verification:** Automatically decomposes complex user queries into complementary search angles via the Tavily Search API to ensure comprehensive coverage across multiple sub-topics and recent 2025–2026 developments.
- **Deterministic Source Filtering & Trust Scoring:** Filters out low-signal social media, stock-ticker noise, raw data dumps, and duplicate syndicated reposts, then computes an **Evidence Confidence Rating (0–100)** based on source coverage, domain authority, and recency.
- **Agentic Synthesis with Automatic Model Fallback:** Uses a CrewAI Principal Market & Economic Research Analyst agent powered by **Google Gemini** (`gemini-3.8-flash` with automatic fallback to `gemini-3.5-flash-lite`) to produce structured, scannable executive reports without fabricated figures.
- **Automated Data Visualization:** Extracts verified single-unit quantitative series from source evidence to render publication-ready Matplotlib charts (vertical bar, horizontal bar, or donut charts) while automatically suppressing misleading or extrapolated graphics.
- **Executive PDF Export & Offline History:** Generates multi-page formatted PDF reports (`fpdf2`) complete with embedded charts and numbered source citations, and archives all generated reports locally in JSON for offline review and instant one-click deep dives.
- **Real-Time API Cost Estimation & Diagnostics:** Displays pre-execution and session-level API usage estimates alongside rotating developer diagnostic logs (`logs/app.log`).

---

## Project Structure

```text
FYP_Market_Research_Agent/
├── app.py                  # Main Streamlit web application & CrewAI research pipeline
├── requirements.txt        # Pinned Python dependencies
├── .env            		# Template for Gemini and Tavily API keys
├── run_app.bat             # One-click Windows setup and launch script
├── README.md               # Project documentation and setup guide
├── history/                # Local JSON archive of generated reports (offline-ready)
│   └── reports_history.json
└── logs/                   # Rotating runtime diagnostic logs

System Prerequisites
Operating System: Windows 10/11, macOS, or Linux
Python Version: Python 3.10, 3.11, or 3.12 (recommended for full compatibility with CrewAI dependencies)

API Keys Required:
Google Gemini API Key (from Google AI Studio)
Tavily Search API Key (from Tavily)

Quick Start (Windows — One-Click Launcher)
1. Extract the project folder to your local drive.
2. Double-click run_app.bat.
3. The script will automatically create an isolated virtual environment (.venv), install all packages from requirements.txt, generate a .env file if missing, and launch the web dashboard in your default browser at http://localhost:8501.

Usage Guide
1. Enter a Research Topic: Type a specific market or strategic research prompt into the main search bar.
2. Review Estimated Cost & Generate: Check the estimated API cost indicator below the input box and click Generate Report.
3. Explore the Results Dashboard:

📊 Visual & Executive Overview: View the Executive Summary, Direct Topic Synthesis, generated charts, and top verified references.
📑 Complete Detailed Report: Read the full 4-section analytical breakdown in a two-column layout.
🔗 Verified Sources & Evidence: Inspect the exact source snippets extracted prior to LLM synthesis.

Download or Deep-Dive: Click 📄 Download PDF Report to save the formatted dossier, click any Suggested Next-Step Deep Dive button at the bottom to launch a follow-up investigation, or load archived reports anytime from 🕒 Saved Research History in the sidebar.