# Fine-tuning on free Colab / Kaggle GPU

The laptop has no NVIDIA GPU, so transformer fine-tuning runs on Colab (T4, free) or Kaggle (P100/T4x2).
The script is `research/06_finetune_transformer.py`; it evaluates on a **held-out dataset**, exactly
like the TF-IDF baselines in experiment 3, so the numbers are directly comparable.

## One-time setup (Colab: Runtime > Change runtime type > T4 GPU)

```python
!git clone <your-repo-url> fakenews && cd fakenews
!pip install -q -e . transformers accelerate
# Rebuild the corpus on Colab (downloads ~1 GB of public datasets; place ISOT Fake.csv/True.csv in data/raw/isot/ first)
!python -m fakenews.data.build
```
Alternative: zip `data/processed/corpus.parquet` (laptop) and upload it to `data/processed/` on Colab.

## Runs to do (each ~15-40 min on a T4)

| Question | Command |
|---|---|
| MuRIL, hold out Hindi posts | `python research/06_finetune_transformer.py --model google/muril-base-cased --lang hi,en --holdout constraint_hi` |
| XLM-R, same split | `python research/06_finetune_transformer.py --model xlm-roberta-base --lang hi,en --holdout constraint_hi` |
| MuRIL, hold out OpenSources (English) | `... --lang en,hi --holdout opensources` |
| MuRIL, hold out ISOT | `... --lang en,hi --holdout isot` |
| Bangla | `... --model xlm-roberta-base --lang bn,en --holdout banfakenews` |

Download `results/finetune_*.json` back into the repo's `results/` folder. The paper's table script
(`research/07_make_tables.py`) picks them up automatically.

## Reading the result honestly
- Compare `test_held_out_dataset.auroc` against the TF-IDF number for the *same held-out dataset*
  in `results/lodo_calibration.json`. A transformer that wins in-distribution but not here has
  learned the same shortcuts.
- Report `ece` too; fine-tuned transformers are usually over-confident under shift.
- Use at least 3 seeds for any number you put in the paper (`--seed` can be added; seeds change the
  group split and initialisation).
- Do not train on `indic_news`: its positive label means "debunk article", not "fake article".
