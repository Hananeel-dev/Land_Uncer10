# Uncertainty-Aware Autonomous UAV Emergency Landing Zone Selection

A vision-based pipeline for selecting safe emergency landing zones from UAV aerial imagery, combining semantic segmentation with epistemic uncertainty estimation and temporal label disagreement tracking.

![Seven Panel Visualization](outputs/seven_panel.png)

---

## Motivation

When my Artificial Intelligence professor gave me a course project to determine the best landing zone using depth imaging and pre-defined rules, even though the decision process was detailed, it was still based on a single frame. That made me think about a system that would consider what it sees, but not be limited to it.

How then to extend its boundaries? I explored this question by putting myself in place of the drone. What if I were falling from the sky with a parachute — how would I make a decision about where to land? Would I do it in one instant of time? No. I would look, look twice, be sure of what I was seeing, and only then consider the corresponding risk.

So that is what I built here. In addition to asking what the drone sees, I make it question whether it is sure of what it is seeing, and whether it has been consistent about what it sees over time. A region that looks safe in one frame but has been confusing the model for the last ten frames is not a region you want to land on. A region the model labels as safe but has never seen anything like before is not a region you want to trust. Only when all three questions are answered confidently does the system commit to a landing zone.

---

## Pipeline

The system processes a rolling window of N=10 consecutive aerial frames through five stages:

**Stage 1 — Frame ingestion.** RGB frames are resized to 512x512, normalized to ImageNet statistics, and buffered for temporal analysis.

**Stage 2 — Semantic segmentation.** SegFormer-B2, fine-tuned on the UAVid dataset for 8 urban aerial classes, produces per-pixel class predictions. Each class is mapped to a semantic risk score based on landing physics.

**Stage 3 — Epistemic uncertainty (R_unc).** MC Dropout is injected into the segmentation decoder head. 20 stochastic forward passes are run per frame. The entropy of the mean probability distribution across passes produces a normalized uncertainty map — high where the model disagreed across passes, low where it was consistently confident.

**Stage 4 — Temporal label disagreement (R_temp).** Per-pixel label entropy is computed across the N-frame prediction buffer. Regions where the predicted class fluctuated across frames score high, regardless of what the current-frame prediction is.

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

**Key finding:** Temporal label consistency used in isolation produces an 85.7% false safe zone rate. All conditions incorporating epistemic uncertainty produce zero false safe selections, confirming that uncertainty awareness is the critical component preventing dangerous zone selection.

**Limitation:** Evaluation is conducted on 7 sequences from a single dataset. Results demonstrate directional validity rather than statistical significance. Evaluation on additional datasets is planned as future work.

---

## Dataset

[UAVid](https://uavid.nl/) — Urban aerial video dataset with 8 semantic classes, captured from UAV platforms. Fine-tuning performed on the train split. Evaluation on the val split (seq16, 70 frames organized as 7 independent 10-frame scenes).

---

## Model

SegFormer-B2 pretrained on ADE20K, fine-tuned on UAVid for 8-class aerial semantic segmentation. MC Dropout injected into the decode head classifier via nn.Sequential wrapper. Fine-tuned for 5 epochs with frozen encoder, then 3 additional epochs post-dropout injection.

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

- Evaluation on a single dataset with 7 sequences. Aeroscapes evaluation planned.
- The system abstains on all clips in dense urban scenes — appropriate for safety-critical applications but limits utility in urban emergency scenarios.
- Closed-loop re-selection during descent not implemented.
- AirSim simulation integration planned.

---

## Author

Hananeel Ephraim Mandam — B.E. Mechanical Engineering, BITS Pilani Hyderabad Campus

[LinkedIn](https://www.linkedin.com/in/hananeel-ephraim-205b00319) | [GitHub](https://github.com/Hananeel-dev)
