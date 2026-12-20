#!/usr/bin/env bash
# Reproduces all experiments of the paper. Run from the repository root.
set -euo pipefail
mkdir -p data
[ -d data/vanetik ] || git clone https://github.com/NataliaVanetik/vacancy-resume-matching-dataset.git data/vanetik
python src/extract.py data/vanetik   # Vanetik–Kogan resumes and vacancies -> data.json
python src/gold.py                   # annotator rankings -> A1.npy, A2.npy (+ agreement)
python src/prep.py                   # Resume–JD Fit test split -> rjf.json
python src/translate.py              # job descriptions EN -> RU (OPUS-MT) -> results/jd_ru.json
M="BM25 TF-IDF MiniLM-L6 MPNet-base mMiniLM-L12 LaBSE mE5-base mE5-large BGE-M3 CE-MiniLM-msmarco CE-mMiniLM-mmarco"
for t in van rjf_en rjf_en350 rjf_ru; do for m in $M; do python src/run.py $t $m; done; done
python src/evaluate.py               # metrics, bootstrap CIs, paired tests -> results/results.json
python src/xl.py                     # cross-lingual EN vs RU -> results/xl.json
python src/van_analysis.py           # vacancy-prior analysis of the Vanetik–Kogan corpus
python src/figs.py                   # figures -> results/fig1.png, results/fig2.png
