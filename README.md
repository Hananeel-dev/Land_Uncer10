# Uncertainty-Aware Autonomous UAV Emergency Landing Zone Selection

A vision-based pipeline for selecting safe emergency landing zones from UAV aerial imagery, combining semantic segmentation with epistemic uncertainty estimation and temporal label disagreement tracking.

![Seven Panel Visualization](outputs/seven_panel.png)

---

## Motivation

Most existing UAV landing zone selection systems rely solely on semantic segmentation — classifying each pixel and assigning risk based on what the model *thinks* it sees. The problem is that these models are overconfident. A model might label a dimly lit rooftop as safe with high confidence, or be fooled by a shadow passing over a road. The system has no mechanism to tell you when it does not know.

This project introduces two additional risk signals that operate independently of semantic classification:

- **Epistemic uncertainty** — how confident is the model in its own prediction?
- **Temporal label disagreement** — has the model been consistent about this region across recent frames?

A landing zone is only selected if it scores low on all three signals simultaneously.

---

## Pipeline

The system processes a rolling window of N=10 consecutive aerial frames through five stages:

**Stage 1 — Frame ingestion.** RGB frames are resized to 512x512, normalized to ImageNet statistics, and buffered for temporal analysis.

**Stage 2 — Semantic segmentation.** SegFormer-B2, fine-tuned on the UAVid dataset for 8 urban aerial classes, produces per-pixel class predictions. Each class is mapped to a semantic risk score based on landing physics.

**Stage 3 — Epistemic uncertainty (R_unc).** MC Dropout is injected into the segmentation decoder head. 20 stochastic forward passes are run per frame. The entropy of the mean probability distribution across passes produces a normalized uncertainty map.

**Stage 4 — Temporal label disagreement (R_temp).** Per-pixel label entropy is computed across the N-frame prediction buffer. Regions where the predicted class fluctuated across frames score high.

**Stage 5 — Risk fusion and zone selection.** The three channels are fused as a weighted sum into R_final. Connected regions below a risk threshold are identified, filtered by minimum area, and ranked by mean risk. The deepest interior point of the lowest-risk region is selected as the landing target.

---

## Semantic Risk Mapping

| Class | Risk Score | Rationale |
|---|---|---|
| Background clutter | 0.85 | Unknown content, treat conservatively |
| Building | 0.85 | Hard surface, structural obstacles |
| Road | 0.75 | Flat but shared public surface with traffic |
| Tree | 0.95 | Rotor damage risk from branches |
| Low vegetation | 0.20 | Primary safe landing target |
| Moving car | 0.90 | Dynamic obstacle |
| Static car | 0.70 | Hard curved surface, poor landing geometry |
| Human | 1.00 | Categorically unacceptable |

---

## Ablation Study

Four conditions were evaluated across 7 independent 10-frame aerial sequences from the UAVid validation set. A selected zone is classified as a false safe zone if more than 20% of ground truth pixels in a 40x40 patch around the selected point belong to high-risk classes (risk > 0.5).

| Condition | False Safe Rate | False Safe Count | Abstain Count | Selection Rate |
|---|---|---|---|---|
| sem_only | 0.000 | 0 | 7 | 0.0 |
| sem_unc | 0.000 | 0 | 7 | 0.0 |
| sem_temp | 0.857 | 6 | 0 | 1.0 |
| full | 0.000 | 0 | 7 | 0.0 |

**Key finding:** Temporal label consistency used in isolation produces an 85.7% false safe zone rate. All conditions incorporating epistemic uncertainty produce zero false safe selections.

**Limitation:** Evaluation is conducted on 7 sequences from a single dataset. Results demonstrate directional validity rather than statistical significance.

---

## Dataset

[UAVid](https://uavid.nl/) — Urban aerial video dataset with 8 semantic classes. Fine-tuning on train split, evaluation on val split (seq16, 70 frames, 7 independent scenes).

---

## Model

SegFormer-B2 pretrained on ADE20K, fine-tuned on UAVid for 8-class aerial semantic segmentation. MC Dropout injected into decode head via nn.Sequential wrapper. Fine-tuned for 5 epochs, then 3 additional epochs post-dropout injection.

---

## Setup

```bash
git clone https://github.com/Hananeel-dev/Land_Uncer10
cd Land_Uncer10
pip install -r requirements.txt
```

Download UAVid from https://uavid.nl/ and place under data/archive/ following the original folder structure.

Download model checkpoint from releases and place at checkpoints/latest.pth.

```bash
python src/inference.py
python src/ablation.py
```

---

## Limitations and Future Work

- Evaluation on a single dataset. Aeroscapes evaluation planned.
- Closed-loop re-selection during descent not implemented.
- AirSim simulation integration planned.

---

## Author

Hananeel Ephraim Mandam — B.E. Mechanical Engineering, BITS Pilani Hyderabad Campus

[LinkedIn](https://www.linkedin.com/in/hananeel-ephraim-205b00319) | [GitHub](https://github.com/Hananeel-dev)
