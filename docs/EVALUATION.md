# Gesture Pipeline Evaluation & Filter Ablation

> **Evaluation Source:** Deterministic noisy synthetic landmark stress test (`σ=0.010`, ±18° tilt, scale 0.12–0.22) (`1152` frames)
> Reproduced via `python scripts/evaluate_gestures.py`

## 1. Classification Summary

| Metric | Value |
| :--- | ---: |
| **Overall Accuracy** | **95.66%** |
| **Macro-F1 Score** | **0.9730** |
| **Mean Activation Lag (incl. debounce)** | **22.2 ms** |
| **Accidental 180° Reversals** | **0** (0.000%) |

### Per-Class Metrics

| Class | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: |
| `UP` | 1.0000 | 0.9583 | 0.9787 | 192 |
| `DOWN` | 1.0000 | 0.9115 | 0.9537 | 192 |
| `LEFT` | 1.0000 | 0.9583 | 0.9787 | 192 |
| `RIGHT` | 1.0000 | 0.9479 | 0.9733 | 192 |
| `FIST` | 0.9455 | 0.9948 | 0.9695 | 192 |
| `OPEN_PALM` | 1.0000 | 0.9688 | 0.9841 | 192 |

![Gesture Confusion Matrix](assets/confusion_matrix.png)

## 2. Smoothing Filter Ablation Study

Measured on a 1,800-sample square-wave step signal at 60 Hz with injected Gaussian noise (`σ = 0.04`):

| Filter | Steady-State Jitter MAE ↓ | Step-Response Lag (ms) ↓ | Deadzone False Triggers ↓ |
| :--- | ---: | ---: | ---: |
| **Raw** | `0.03202` | `0.0` | `40` |
| **Moving Avg (k=5)** | `0.01464` | `66.7` | `0` |
| **EMA (alpha=0.25)** | `0.01247` | `122.2` | `0` |
| **One-Euro (adaptive)** | `0.01016` | `50.0` | `0` |

![Filter Ablation Study](assets/filter_ablation.png)

### Takeaway
Static low-pass filters (`Moving Avg`, `EMA`) cut jitter at the cost of higher step-response lag. The **One-Euro filter** adapts its cutoff frequency proportionally to velocity (`fc = fc_min + β|dx/dt|`), keeping resting noise suppressed while snapping rapidly during intentional directional turns.
