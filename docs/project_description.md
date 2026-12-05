# Project Description: Automated Data Cleaning & Validation System

## 1. Context & Objective
Backend **Data Gatekeeper** designed to profile, clean, and validate raw tabular datasets before downstream analytics or ML ingestion.

## 2. Selected Domain & Dataset
- **Domain:** Finance — Credit Risk Assessment (*Home Credit Default Risk*)
- **Target Anomalies:** Sentinel values (`DAYS_EMPLOYED = 365243`), disguised missing categories (`XNA`), high missingness rates (40–70%), and financial domain inconsistencies.

## 3. Validation & Generalisation Strategy
- **Controlled Noise Injection:** Synthetic PII (`email`, `phone`, `IBAN`) and ground-truth corruption labels are generated locally to benchmark anomaly detection precision, recall, and ROC curves.
- **Domain Agnosticism:** All thresholds and rules are externalised in `config/pipeline.yaml`.
