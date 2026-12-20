# Transformer Length Generalization in Integer Addition

This research assignment tests decoder-only Transformers trained on 1–5 digit addition and evaluated on unseen lengths of 6–10 digits, with cumulative arithmetic inductive biases. The retained notebook cells preserve their original outputs. All core experiments use seeds 42, 123 and 456.

## Notebooks

| Experiment | Notebook |
|---|---|
| E0 — Baseline | [E0_Baseline](E0_Baseline.ipynb) |
| E0-N — No positional embeddings | [E0_N_NoPE](E0_N_NoPE.ipynb) |
| E1 — Reversed generation | [E1_Reversed_Generation](E1_Reversed_Generation.ipynb) |
| E2 — Column-aware attention | [E2_Column_Aware_Attention](E2_Column_Aware_Attention_Final.ipynb) |
| E3 — Carry prediction and feedback | [E3_Carry_Prediction_Feedback](E3_Carry_Prediction_Feedback.ipynb) |

- [Error Analysis](Length_Generalization_Error_Analysis_Final.ipynb): comparative diagnostics across all five configurations.
- [Extended Length Generalization](E3_Extended_Length_Generalization_Final.ipynb): inference with the trained E3 models at additional lengths up to 100 digits.

## How to run

Saved outputs are available directly in the notebooks. To reproduce the analysis, download or clone the repository and run these commands from its root:

```bash
python -m zipfile -e results.zip .
python make_addition_data.py --out data --seed 0
```

- **Error analysis (CPU):** open the error-analysis notebook in Jupyter with NumPy, pandas and Matplotlib. Set `RESULTS_DIR_OVERRIDE = Path.cwd() / "results"` in the setup cell and run all cells.
- **Extended evaluation (GPU):** run the extended-length notebook from the repository root in a CUDA-enabled PyTorch environment (originally JupyterHub). It loads the provided E3 checkpoints and verifies the original ID/OOD predictions before evaluating longer additions.
- **Training from scratch (GPU):** run E0 → E0-N → E1 → E2 in Google Colab, uploading the original generator when prompted. Use a fresh results directory at `/content/drive/MyDrive/Length_Generalization_Research/results`. Copy the newly generated results to a fresh JupyterHub project directory alongside the generator and E3 notebook, then run E3. Skip the optional recovery cells for successful fresh runs.

The results archive includes predictions, training histories, evaluation metadata, the three E3 checkpoints and extended evaluation outputs. The pilot and E0–E2 checkpoints are not included. Overwrite guards protect existing experiments; the saved E0 assertion reflects an attempted repeat evaluation, followed by successful recovery of the original results.

The original pilot selected 22,000 updates for all main experiments. Fresh runs may differ across hardware/software, and the notebooks check the recorded pilot budget. All error-analysis cells have been rerun successfully using the archived predictions; full fresh GPU retraining has not been independently verified.

## Research Materials

- [Research Report](Report.pdf)
- [Presentation](Length_Generalization_PhD_Interview_Final.pptx)
