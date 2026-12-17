# Where Should the Drone Land?

An AI that picks a safe place for a drone to make an emergency landing, and that knows when it should not trust itself.

![The drone choosing a landing spot](outputs/live_demo.gif)

*([MP4 version](outputs/live_demo.mp4))*

---

## Motivation

When my Artificial Intelligence professor gave me a course project to determine the best landing zone using depth imaging and pre-defined rules, even though the decision process was detailed, it was still based on a single frame. That made me think about a system that would consider what it sees, but not be limited to it.

How then to extend its boundaries? I explored this question by putting myself in place of the drone. What if I were falling from the sky with a parachute -- how would I make a decision about where to land? Would I do it in one instant of time? No. I would look, look twice, be sure of what I was seeing, and only then consider the corresponding risk.

So that is what I built here. In addition to asking what the drone sees, I make it question whether it is sure of what it is seeing, and whether it has been consistent about what it sees over time. A region that looks safe in one frame but has been confusing the model for the last ten frames is not a region you want to land on. A region the model labels as safe but has never seen anything like before is not a region you want to trust. Only when all three questions are answered confidently does the system commit to a landing zone.

---

## What you are watching

Imagine a drone that has lost power and has to come down **now**. It needs to find a safe spot on the ground on its own.

The video shows what the drone's camera sees as it flies and comes down, and what the AI thinks about every part of the ground.

- **The picture is real.** It is a photo taken by a real drone over a real neighbourhood (from a public drone dataset called UAVid).
- **The flight is pretend.** We fly a "camera window" over that one large photo. Sliding the window means the drone is moving. Making the window smaller means the drone is getting lower, so things look bigger.
- **Every frame, the AI looks again and decides again.** It is never "locked in". If the spot it picked starts to look bad, it can change its mind or refuse to land.

---

## The three questions the AI asks

For every small patch of ground in view, the AI asks three questions. You can see the answer to each one in the three small panels on the right of the video (green = good news, red = bad news).

| Panel | Question | In plain words |
|---|---|---|
| **1. What is down there?** | What kind of ground is this? | Grass is a good place to land. Roads, roofs, trees, cars and people are not. |
| **2. Is the AI unsure?** | How confident is the AI about what it sees? | We ask the AI the same question 20 times, each time with a small part of its "brain" randomly switched off. If its answers stay the same, it is sure. If they keep changing, it is unsure, and unsure means risky. |
| **3. Did its answer change?** | Has the AI said the same thing over its last 10 looks? | The AI remembers its last 10 looks at the ground. If a patch was called "grass", then "road", then "grass" again, something is off, so that patch is marked as risky. |

These three answers are blended into one **danger score** for every spot, from **0 (safe)** to **1 (dangerous)**. Half of the score comes from question 1, and a quarter each from questions 2 and 3.

---

## How to read the screen

**The big picture (left)** is the camera view with the danger score painted on top:

- **Green** means low danger. **Yellow to red** means high danger. The colour bar at the bottom right shows the scale.
- **The green circle with a cross** is the landing spot the AI has picked right now.
- **The small white cross** in the middle is where the drone is currently pointing.

**The box in the top left** says what the drone is doing:

| Message | Meaning |
|---|---|
| **LOOKING BEFORE DECIDING** | The drone needs 10 looks before it is allowed to choose. It is still building up its memory, and the counter shows how far along it is. |
| **SAFE SPOT FOUND - HEADING THERE** | A spot passed the test. The drone steers towards it and comes down a little. |
| **NO SAFE SPOT - WAITING** | Nothing below looks safe enough. The drone stays where it is instead of guessing. |
| **LANDED** | The drone reached its lowest height while still sitting over a safe spot. |

The box also shows the frame number, the **height** (100% is where it started), and the **danger score at the chosen spot**.

**The panels on the right:**

- **Map**: the whole photo. The blue box is what the camera sees right now, the yellow line is the path the drone has flown, and the green dot is the chosen spot.
- **Panels 1, 2 and 3**: the three questions described above.

### How a spot gets picked

1. Only ground with a danger score **below 0.5** is allowed.
2. The allowed patch must be **big enough** for a drone to land on.
3. Among the patches that pass, the AI picks the one with the **lowest average danger**.
4. It aims for the **middle** of that patch, as far from the edges as possible.
5. Anything outside the camera view counts as unknown, so it is treated as dangerous.

If no patch passes, the drone does not land. Refusing is a valid answer.

---

## What happens in this flight

1. **Frames 0 to 8, looking before deciding.** The drone starts high up over houses and gardens and drifts forward while it builds up its memory. Roofs, trees and the street show up as red in panel 1.
2. **Frame 9, first decision.** The drone now has 10 looks in memory. It finds a garden lawn with a danger score of about 0.15, well below the limit, and starts heading there and coming down.
3. **Frames 14 and 15, change of mind.** As the drone gets lower and sees more detail, a different lawn scores better, so the target jumps. A frame later the first lawn is the best choice again and the drone goes back to it. It re-checks every single frame.
4. **Frame 27, landed.** The drone reaches its lowest height right over the lawn, with a danger score of about 0.2.

---

## It is not perfect yet

Here is the same system flying over a busy city street:

![The drone over a city street](outputs/live_demo_urban.gif)

*([MP4 version](outputs/live_demo_urban.mp4))*

At first the drone heads for a small strip of grass between the buildings. Lower down, that strip no longer passes, and its next choice is **pavement next to a parked van**. A person would never land there.

**Why it happens:** at the moment, a road only counts as "fairly dangerous" (0.75 out of 1). Since that is only half of the danger score, a road the AI is confident about still scores below the 0.5 limit and is allowed. So the "unsure" and "changing" checks work, but they cannot save a spot that the first question did not mark as dangerous enough.

**What comes next:** make roads, cars and buildings count as truly off-limits, and re-test so that in a scene like this the drone answers "**NO SAFE SPOT - WAITING**" instead of landing.

---

## Try it yourself

```bash
git clone https://github.com/Hananeel-dev/Land_Uncer10
cd Land_Uncer10
pip install -r requirements.txt
```

1. Download the UAVid drone photos from https://uavid.nl/ and put them in `data/archive/`.
2. Put the trained AI file at `checkpoints/latest.pth`.
3. Make the video:

```bash
python src/live_demo.py
```

The video is saved to `outputs/live_demo.gif` and `outputs/live_demo.mp4`. A frame-by-frame log of every decision is saved to `outputs/live_demo_log.csv`.

---

## Author

Hananeel Ephraim Mandam -- B.E. Mechanical Engineering, BITS Pilani Hyderabad Campus

[LinkedIn](https://www.linkedin.com/in/hananeel-ephraim-205b00319) | [GitHub](https://github.com/Hananeel-dev)
