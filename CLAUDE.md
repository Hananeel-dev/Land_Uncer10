# What the AI did in this project

This project is my own work: the idea, the motivation, the pipeline design (the three questions and the danger score), the risk table, the training of the model, and the original code.

In December 2026 I used an AI coding assistant (Claude, made by Anthropic) to help build the live demo video and to check my code. This file says exactly what it did, so it is clear which parts are mine and which parts the AI helped with.

## What the AI checked and found

I asked the AI to check my work before building anything. It found real problems, and I decided how to fix each one:

1. **The model was loading wrong in some scripts.** `build_model.py` built a slightly different final layer from the one my saved model actually has. Because the loading was set to "don't complain about mismatches", that layer was silently left random. The AI measured the effect: about 1% correct with the broken loading, against about 83% with the correct loading. This affected the old ablation results.
2. **The validation clips mixed different flights.** A renaming script sorted the files in a way that shuffled seven separate drone flights together. So the "last 10 looks" often compared completely different places.
3. **Smaller issues:**
   - The landing-spot picker could choose a point right on the edge of the camera view.
   - The danger threshold lets confident roads and buildings count as "safe enough".
   - The Aeroscapes test scores UAVid classes with the Aeroscapes risk table.
   - Training took an extra optimiser step during validation.
   - Some code only ran on a GPU.

## What the AI wrote or changed

- **New:** `src/live_demo.py`, the live demo. It flies a pretend camera over a real drone photo and runs my existing pipeline (`mc_dropout`, `risk`, `temporal`, `zone_selection`) one frame at a time, then draws the video. It does not replace my pipeline logic, it calls it.
- **New:** `src/fix_val_order.py`, which rebuilds the validation flights in the correct order. It copies files and never changes the original data.
- **New:** `requirements.txt`.
- **Fixed:**
  - `build_model.py` now loads the model the correct way and stops with an error if anything does not match.
  - `risk.py` now works without a GPU.
  - `train.py` no longer takes the extra step during validation.
  - All scripts now use paths relative to the repo instead of my home folder.
- **Rerun:** the ablations, with the fixed loading and the fixed flight order. The new results are in `outputs/*_fixed.csv`. The old result files were left untouched.
- **Rewritten:** the README, in plain language around the video. My Motivation section is kept word for word.

## What the AI did not do

- It did not train or change the model weights.
- It did not change the pipeline design, the risk scores or the decision rules.
- It did not fix the danger-threshold problem or the Aeroscapes class mismatch. Those are left for me to decide, and the README says so honestly.
