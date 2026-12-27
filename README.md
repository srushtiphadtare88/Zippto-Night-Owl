# Zippto Night Owl

## Night Delivery Profitability Analysis

An end-to-end data analytics project investigating whether Zippto's midnight-to-4 AM grocery delivery service creates profitable growth or financial losses.

## Business Problem

Zippto introduced late-night delivery across four cities and tested free delivery for a randomly assigned group of users. The business challenge was to understand whether increased late-night order activity justified the associated delivery and operating costs.

This project evaluates night-time unit economics, customer behaviour, city-level profitability and the impact of the free-delivery experiment.

## Key Findings

- **29,343** delivered night orders after launch.
- Night orders represented **16.89%** of post-launch delivered orders.
- Night average order value was **₹475.08**, compared with **₹575.30** during the day.
- Night final contribution margin was **−₹24.36 per order**, compared with **₹94.88** during the day.
- Night repeat-buyer rate was **85.72%**.
- Free delivery increased night-order frequency by **14.85%**, but reduced variable contribution margin per assigned user.

**Business recommendation:** Avoid blanket free-delivery subsidies. Focus on targeted experiments and city-specific improvements that demonstrate profitable incremental growth.

## Technology Stack

- Python
- Pandas
- DuckDB
- SQL
- SQLGlot
- Streamlit
- Plotly
- SciPy
- Gemini API

## Project Features

1. Data cleaning and validation.
2. Night-time and daytime unit economics analysis.
3. City-level profitability comparison.
4. Free-delivery experiment analysis.
5. Answers to all 12 official business questions.
6. Interactive Streamlit dashboard.
7. Natural-language data assistant.
8. Automated PDF report generation.
9. SQL-based result validation.

## Repository Structure

- `app.py` — Original local Streamlit dashboard application.
- `public_app.py` — Privacy-safe public dashboard application.
- `src/` — Data cleaning, analysis, experiment and report-generation modules.
- `dashboard/` — Dashboard charts and chatbot.
- `dashboard/public_chatbot.py` — Public dashboard chatbot.
- `sql/` — SQL queries used for report validation.
- `reports/` — Final analytical report.
- `data/zippto_public.duckdb` — Aggregate-only public database.

## Data Privacy

Raw challenge data, the original private database, processed datasets and credentials are excluded from this repository. Only verified aggregate data is included for public dashboard functionality. Store labels are anonymized, and published store groups meet a minimum threshold of 10 orders.

## Project Status

The analytical report and SQL validation have been completed. Public dashboard deployment is in progress.