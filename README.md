# Resume–Vacancy Matching: Reproducible Baselines

Code and results for the paper *"Resume–Vacancy Matching with NLP: A Review and Reproducible Baseline Comparison of Lexical, Dense, and Cross-Encoder Approaches"* (D. Zakir, Astana IT University).

The study compares, without any training or tuning, lexical retrieval (BM25, TF-IDF), seven pre-trained bi-encoders, two cross-encoders and a reciprocal-rank-fusion hybrid on two open datasets, plus a cross-lingual test with job descriptions machine-translated into Russian.

## Data

| Dataset | Use | Source |
|---|---|---|
| Resume–JD Fit (test split) | main benchmark: 61 job descriptions, 1,703 graded pairs | [Hugging Face](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) |
| Vanetik & Kogan (2023) | human-annotated corpus: 30 resumes × 5 vacancies | [GitHub](https://github.com/NataliaVanetik/vacancy-resume-matching-dataset), GPL-3.0 |

Both are downloaded by the scripts; no data is redistributed here except the Russian machine translations of the job descriptions (`results/jd_ru.json`).

## Reproduce

```bash
pip install -r requirements.txt
./run_all.sh
```

Everything runs on CPU (about 1–2 hours on 4 cores). Models are pulled from the Hugging Face Hub. Bootstrap and permutation tests use fixed seeds.

## Tasks and methods

`src/run.py <task> <method>` writes per-query scores to `results/scores/<task>__<method>.json`.

- Tasks: `rjf_en` (main benchmark), `rjf_en350` (job descriptions cut to 350 words), `rjf_ru` (same 350 words translated into Russian), `van` (Vanetik–Kogan corpus).
- Methods: `BM25`, `TF-IDF`, `MiniLM-L6`, `MPNet-base`, `mMiniLM-L12`, `LaBSE`, `mE5-base`, `mE5-large`, `BGE-M3`, `CE-MiniLM-msmarco`, `CE-mMiniLM-mmarco`. Model identifiers are listed in `src/run.py`.

## Results

`results/results.json` holds every metric with 95% bootstrap confidence intervals and the paired test against BM25; `results/xl.json` holds the EN-vs-RU comparison; `results/eval_out.txt` is the console summary.

| Method | nDCG@10 (EN) | nDCG@10 (RU job descriptions) |
|---|---|---|
| BM25 | 0.662 | 0.532 |
| all-mpnet-base-v2 | 0.721 | 0.647 |
| multilingual-e5-large | 0.710 | 0.706 |
| BGE-M3 | 0.701 | 0.674 |

The RU column is compared with the 350-word English condition in the paper (Table IV).

## Notes

- The Russian translation uses `Helsinki-NLP/opus-mt-en-ru` with safetensors weights from the Hub revision `refs/pr/1`; the main revision only ships a legacy PyTorch checkpoint.
- Two of the Vanetik–Kogan annotator arrays contain a repeated rank; they are used as published.
- Time values in the score files were measured on a shared CPU and are not a controlled benchmark.

## License

MIT for the code in this repository. The datasets keep their own licenses.
