# Uncertainty-Aware Autonomous UAV Emergency Landing Zone Selection

A vision-based pipeline for selecting safe emergency landing zones from UAV aerial imagery, combining semantic segmentation with epistemic uncertainty estimation and temporal label disagreement tracking.

![Seven Panel Visualization](outputs/seven_panel.png)

---

## Motivation

When my Artificial Intelligence professor gave me a course project to determine the best landing zone using depth imaging and pre-defined rules, even though the decision process was detailed, it was still based on a single frame. That made me think about a system that would consider what it sees, but not be limited to it.

How then to extend its boundaries? I explored this question by putting myself in place of the drone. What if I were falling from the sky with a parachute -- how would I make a decision about where to land? Would I do it in one instant of time? No. I would look, look twice, be sure of what I was seeing, and only then consider the corresponding risk.

So that is what I built here. In addition to asking what the drone sees, I make it question whether it is sure of what it is seeing, and whether it has been consistent about what it sees over time. A region that looks safe in one frame but has been confusing the model for the last ten frames is not a region you want to land on. A region the model labels as safe but has never seen anything like before is not a region you want to trust. Only when all three questions are answered confidently does the system commit to a landing zone.

---

## Pipeline

The system processes a rolling window of N=10 consecutive aerial frames through five stages:

**Stage 1 -- Frame ingestion.** RGB frames are resized to 512x512, normalized to ImageNet statistics, and buffered for temporal analysis.

**Stage 2 -- Semantic segmentation.** SegFormer-B2, fine-tuned on the UAVid dataset for 8 urban aerial classes, produces per-pixel class predictions. Each class is mapped to a semantic risk score based on landing physics.

**Stage 3 -- Epistemic uncertainty (R_unc).** MC Dropout is injected into the segmentation decoder head. 20 stochastic forward passes are run per frame. The entropy of the mean probability distribution across passes produces a normalized uncertainty map -- high where the model disagreed across passes, low where it was consistently confident.

**Stage 4 -- Temporal label disagreement (R_temp).** Per-pixel label entropy is computed across the N-frame prediction buffer. Regions where the predicted class fluctuated across frames score high, regardless of what the current-frame prediction is.

**Stage 5 -- Risk fusion and zone selection.** The three channels are fused as a weighted sum into R_final. Connected regions below a risk threshold are identified, filtered by minimum area, and ranked by mean risk. The deepest interior point of the lowest-risk region is selected as the landing target.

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

## Results

The seven-panel visualization shows left to right: original aerial image with selected landing zone marked, ground truth segmentation, predicted segmentation, semantic risk map (R_sem), epistemic uncertainty map (R_unc), temporal disagreement map (R_temp), and fused risk map (R_final).

The selected landing zone is marked with a green circle and crosshair on the original image.

**Reading the visualization:** In dense urban scenes, R_sem is high almost everywhere because the scene is genuinely dangerous. R_unc is highest at class boundaries -- the thin red lines in the uncertainty map -- where the model is unsure which class a pixel belongs to. R_temp shows smoother regional instability where labels have been inconsistent across frames. R_final combines all three. When no region scores below the safety threshold, the system abstains rather than selecting a dangerous zone.

---
## Visual Proof

The figure below demonstrates exactly why epistemic uncertainty is the critical safety signal.

![Visual Proof](outputs/visual_proof.png)

**Top row -- sem+temp failure on Aeroscapes sequence 200004.** The scene is an elevated urban highway. The red box marks the zone sem+temp selected. R_temp is dark green in that region -- the model has been labeling it consistently across 10 frames, so temporal stability pulls R_final below the 0.5 threshold. The histogram shows a tiny spike of pixels just below threshold -- enough to trigger a selection. Ground truth labels in that patch: Obstacle, Vegetation, Road. None are safe to land on. This is a false safe zone.

**Bottom row -- full system on the same scene.** R_unc is uniformly dark red across the entire image. The model was trained on UAVid and has never seen this Aeroscapes domain -- it correctly reflects high uncertainty everywhere. Adding R_unc to the fusion pushes R_final above 0.5 for every pixel. The histogram shows no pixels below threshold. The system abstains. That is the correct decision.

The uncertainty signal did not make the system smarter about what it was seeing. It made the system honest about what it did not know.

## Ablation Study

Four conditions were evaluated across two independent aerial datasets. A selected zone is classified as a false safe zone if more than 20% of ground truth pixels in a 40x40 patch around the selected point belong to high-risk classes (risk > 0.5).

**UAVid -- 7 independent 10-frame sequences (in-distribution)**

| Condition | False Safe Rate | False Safe Count | Safe Count | Abstain Count | Selection Rate |
|---|---|---|---|---|---|
| sem_only | 0.000 | 0 | 0 | 7 | 0.0 |
| sem_unc | 0.000 | 0 | 0 | 7 | 0.0 |
| sem_temp | 0.857 | 6 | 1 | 0 | 1.0 |
| full | 0.000 | 0 | 0 | 7 | 0.0 |

**Aeroscapes -- 11 independent 10-frame sequences (zero-shot, out-of-distribution)**

| Condition | False Safe Rate | False Safe Count | Safe Count | Abstain Count | Selection Rate |
|---|---|---|---|---|---|
| sem_only | 0.000 | 0 | 0 | 11 | 0.0 |
| sem_unc | 0.000 | 0 | 0 | 11 | 0.0 |
| sem_temp | 0.091 | 1 | 0 | 10 | 0.091 |
| full | 0.000 | 0 | 0 | 11 | 0.0 |

**Key finding:** The sem_temp degradation pattern is consistent across both datasets. Temporal consistency without uncertainty awareness produces false safe zone selections on both in-distribution and out-of-distribution data. All uncertainty-aware conditions produce zero false safe selections on both datasets, confirming epistemic uncertainty as the critical safety signal. On Aeroscapes, the model correctly identifies out-of-distribution inputs through elevated uncertainty, causing conservative abstention rather than dangerous zone selection.

**Limitation:** UAVid evaluation uses 7 sequences from a single val set. Aeroscapes evaluation is zero-shot with no fine-tuning on that domain. Results demonstrate directional validity rather than statistical significance.

---

## Dataset

**UAVid** -- Urban aerial video dataset with 8 semantic classes, captured from UAV platforms. Fine-tuning performed on the train split (5 epochs then 3 additional epochs post MC Dropout injection). Evaluation on the val split (seq16, 70 frames organized as 7 independent 10-frame scenes). Download at https://uavid.nl/

**Aeroscapes** -- Aerial semantic segmentation benchmark with 11 classes, 3269 images from 141 video sequences captured at 5-50m altitude. Evaluated zero-shot with no fine-tuning. Val split used (648 images, 11 sequences with 10+ consecutive frames). Download at https://github.com/ishann/aeroscapes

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

Download UAVid from https://uavid.nl/ and place under `data/archive/` following the original folder structure.

Download Aeroscapes from https://github.com/ishann/aeroscapes and place under `data/aeroscapes/`.

Download model checkpoint from releases and place at `checkpoints/latest.pth`.

```bash
python src/inference.py            # Run inference and generate seven-panel visualization
python src/ablation.py             # Run UAVid ablation study
python src/aeroscapes_ablation.py  # Run Aeroscapes zero-shot ablation
```

---

## Limitations and Future Work

- UAVid evaluation uses 7 sequences from a single val set. Aeroscapes adds 11 zero-shot sequences but statistical significance requires a larger study.
- The system abstains on dense urban scenes under most conditions. This is the correct safety behavior but limits utility in urban emergency scenarios where safe zones are rare.
- Closed-loop re-selection during descent is not implemented. The system makes one decision and commits. A drone descending toward a selected zone has no mechanism to update its target if the scene changes during approach.
- The model was fine-tuned on UAVid only. Fine-tuning on Aeroscapes or a combined dataset would improve segmentation quality and likely change the uncertainty dynamics.
- AirSim simulation integration for dynamic landing demonstrations is planned.

---

## Author

Hananeel Ephraim Mandam -- B.E. Mechanical Engineering, BITS Pilani Hyderabad Campus

[LinkedIn](https://www.linkedin.com/in/hananeel-ephraim-205b00319) | [GitHub](https://github.com/Hananeel-dev)

ENDOFFILE
