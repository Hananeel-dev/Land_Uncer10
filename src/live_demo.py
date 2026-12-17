"""
live_demo.py - closed-loop "live" emergency-landing demo over real UAVid imagery.

A virtual drone camera (a 16:9 crop window) flies over ONE full-resolution
UAVid frame (3840x2160). Each step the crop is resized to 512x512 and pushed
through the existing pipeline, one frame at a time:

    MC Dropout (20 passes)  -> prediction, R_unc        (mc_dropout.py math)
    risk.SEMANTIC_RISK_SCORES -> R_sem                  (risk.py)
    10-frame rolling buffer -> R_temp                   (temporal.compute_r_temp)
    risk.compute_r_final    -> R_final                  (risk.py)
    zone_selection.select_landing_zone -> target / None (zone_selection.py)

Closed loop: while a zone is selected the crop centre is steered toward the
target (in world coordinates) and the crop shrinks (descent). If selection
returns None the drone holds altitude (abstain) and resumes searching.

Design notes (see README discussion / final report):
* Model comes from build_model.py (plain Conv2d head matching latest.pth,
  loaded with strict=True).
* Temporal alignment: the camera moves, so raw pixel-wise comparison of
  buffered predictions would mostly measure ego-motion. Because the virtual
  camera geometry is known exactly, every buffered prediction is warped into
  the current crop's pixel grid before temporal.compute_r_temp is called.
  Pixels never seen by an older frame take the current prediction (no
  evidence of disagreement). Disable with --no-align.
* MC Dropout speed-up: the only stochastic modules in this model are the
  nn.Dropout layers in decode_head (encoder dropout p=0, DropPath is left in
  eval by mc_dropout_inference). The encoder + fuse layers are therefore
  deterministic, so they are run once and only dropout+classifier are sampled
  20 times. This is the same estimator as mc_dropout.mc_dropout_inference,
  ~20x cheaper on CPU. --exact-mc uses mc_dropout.mc_dropout_inference itself.

Usage (from repo root):
    python src/live_demo.py                      # defaults: val/seq16 frame 28
    python src/live_demo.py --validate-mc        # compare fast vs exact MC once
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

import risk                                   # noqa: E402
import temporal                               # noqa: E402
import zone_selection                         # noqa: E402
from mc_dropout import mc_dropout_inference   # noqa: E402

N_WINDOWS = temporal.N_WINDOWS                # 10
INPUT = 512
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def load_model(ckpt, device):
    """build_model.py: plain Conv2d head, strict load (fails loudly on mismatch)."""
    import build_model
    return build_model.build_model(checkpoint_path=ckpt).to(device).eval()


class FastMCDropout:
    """Run encoder + decode-head fusion once, sample dropout+classifier n times."""

    def __init__(self, model, n_passes=20):
        self.model, self.n = model, n_passes
        head = model.decode_head
        self.p = head.dropout.p
        self.classifier = head.classifier
        # sanity: no other active stochastic layer may exist
        others = [n for n, m in model.named_modules()
                  if isinstance(m, nn.Dropout) and m.p > 0 and m is not head.dropout]
        assert not others, f"extra dropout layers {others}: use --exact-mc"
        self._feat = None
        head.dropout.register_forward_hook(lambda m, i, o: setattr(self, "_feat", i[0]))

    @torch.no_grad()
    def __call__(self, x):
        self.model.eval()
        self.model(pixel_values=x)                     # fills self._feat
        feat = self._feat
        mean_probs = 0
        for _ in range(self.n):
            logits = self.classifier(F.dropout(feat, self.p, training=True))
            logits = F.interpolate(logits, size=(INPUT, INPUT), mode="bilinear", align_corners=False)
            mean_probs = mean_probs + F.softmax(logits, dim=1)
        mean_probs = (mean_probs / self.n)[0]
        prediction = mean_probs.argmax(dim=0)
        entropy = -(mean_probs * torch.log(mean_probs + 1e-10)).sum(dim=0)
        return prediction, entropy / torch.log(torch.tensor(8.0))


def r_sem_from_prediction(pred):
    """risk.returnR_sem hard-codes .to('cuda'); use it on GPU, same table on CPU."""
    if pred.is_cuda:
        return risk.returnR_sem(pred)
    table = torch.tensor([risk.SEMANTIC_RISK_SCORES[i]
                          for i in range(len(risk.SEMANTIC_RISK_SCORES))])
    return torch.take(table, pred.long())


# ----------------------------------------------------------------------------
# Virtual camera
# ----------------------------------------------------------------------------
class Camera:
    """16:9 crop window over the world image. w = crop width in world px."""
    ASPECT = 9 / 16

    def __init__(self, world_wh, cx, cy, w, w_min):
        self.W, self.H = world_wh
        self.cx, self.cy, self.w, self.w_min = cx, cy, w, w_min
        self.clamp()

    @property
    def h(self):
        return self.w * self.ASPECT

    def clamp(self):
        self.w = float(np.clip(self.w, self.w_min, min(self.W, self.H / self.ASPECT)))
        self.cx = float(np.clip(self.cx, self.w / 2, self.W - self.w / 2))
        self.cy = float(np.clip(self.cy, self.h / 2, self.H - self.h / 2))

    def box(self):
        return (self.cx - self.w / 2, self.cy - self.h / 2, self.w, self.h)

    def grab(self, world_pil):
        x0, y0, w, h = self.box()
        crop = world_pil.crop((round(x0), round(y0), round(x0 + w), round(y0 + h)))
        return crop

    def crop_to_world(self, r, c):
        x0, y0, w, h = self.box()
        return x0 + (c + 0.5) / INPUT * w, y0 + (r + 0.5) / INPUT * h


def preprocess(crop_pil):
    """Same as training: bilinear resize to 512x512 (16:9 -> square), ImageNet norm."""
    a = np.asarray(crop_pil.resize((INPUT, INPUT), Image.BILINEAR), np.float32) / 255.0
    return torch.from_numpy(((a - MEAN) / STD).transpose(2, 0, 1)).float()[None]


def warp_prediction(pred_old, box_old, box_cur, pred_cur):
    """Resample an old prediction into the current crop's 512x512 grid."""
    x0o, y0o, wo, ho = box_old
    x0c, y0c, wc, hc = box_cur
    j = (np.arange(INPUT) + 0.5) / INPUT
    wx = x0c + j * wc                                  # world x of current columns
    wy = y0c + j * hc                                  # world y of current rows
    mx = ((wx - x0o) / wo * INPUT - 0.5).astype(np.float32)
    my = ((wy - y0o) / ho * INPUT - 0.5).astype(np.float32)
    map_x, map_y = np.meshgrid(mx, my)
    out = cv2.remap(pred_old.astype(np.float32), map_x, map_y, cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    out = np.where(out < 0, pred_cur, out)
    return out.astype(np.int64)


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def _font(size, bold=False):
    for name in (["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def colorize(m, cmap_name="RdYlGn_r"):
    import matplotlib
    cmap = matplotlib.colormaps[cmap_name]
    return (cmap(np.clip(m, 0, 1))[..., :3] * 255).astype(np.uint8)


def sem_cmap(m):
    # matches the seven-panel's R_sem colormap (green -> dark red)
    lo, hi = np.array([0, 128, 0], np.float32), np.array([139, 0, 0], np.float32)
    return (lo + (hi - lo) * np.clip(m, 0, 1)[..., None]).astype(np.uint8)


class Renderer:
    MAIN = (960, 540)
    SIDE = (240, 135)

    def __init__(self, world_pil):
        self.f_big, self.f_med, self.f_small = _font(22, True), _font(16, True), _font(13)
        mini = world_pil.resize(self.SIDE, Image.BILINEAR)
        self.mini = mini
        self.sx = self.SIDE[0] / world_pil.width
        self.trail = []

    def panel(self, arr_rgb, title, extra=""):
        im = Image.fromarray(arr_rgb).resize(self.SIDE, Image.BILINEAR)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, self.SIDE[0], 18], fill=(0, 0, 0))
        d.text((5, 2), f"{title}  {extra}", fill=(255, 255, 255), font=self.f_small)
        return im

    def render(self, crop_pil, cam, maps, info):
        W, H = self.MAIN
        base = crop_pil.resize(self.MAIN, Image.BILINEAR)
        heat = Image.fromarray(colorize(maps["final"])).resize(self.MAIN, Image.BILINEAR)
        main = Image.blend(base, heat, 0.42)
        d = ImageDraw.Draw(main)
        sx, sy = W / INPUT, H / INPUT
        if not hasattr(self, "start_w"):
            self.start_w = cam.w

        # camera-centre reticle
        d.line([W / 2 - 8, H / 2, W / 2 + 8, H / 2], fill=(255, 255, 255), width=1)
        d.line([W / 2, H / 2 - 8, W / 2, H / 2 + 8], fill=(255, 255, 255), width=1)

        # status box (plain-English wording; the CSV log keeps the technical names)
        status = info["status"]
        col = {"SELECTED": (0, 230, 0), "ABSTAIN": (255, 70, 70),
               "WARM-UP": (255, 210, 0), "LANDED": (0, 230, 0)}[status]
        title = {"SELECTED": "SAFE SPOT FOUND - HEADING THERE",
                 "ABSTAIN": "NO SAFE SPOT - WAITING",
                 "WARM-UP": "LOOKING BEFORE DECIDING",
                 "LANDED": "LANDED"}[status]
        lines = [f"Frame {info['frame']}",
                 f"Height: {cam.w / self.start_w * 100:.0f}% of starting height"]
        if status == "WARM-UP":
            lines.append(f"Needs {N_WINDOWS} looks before choosing ({info['buf']}/{N_WINDOWS})")
        elif info["zone_mean"] is not None:
            lines.append(f"Danger score at the spot: {info['zone_mean']:.2f}  (0 safe, 1 dangerous)")
        else:
            lines.append("Nothing below it looks safe enough")
        box = Image.new("RGBA", (440, 104), (0, 0, 0, 170))
        main.paste(box, (10, 10), box)
        d.text((20, 16), title, fill=col, font=self.f_big)
        for k, t in enumerate(lines):
            d.text((20, 46 + k * 18), t, fill=(255, 255, 255), font=self.f_small)

        # landing spot marker, drawn last so nothing covers it
        if info["target"] is not None:
            r, c = info["target"]
            x, y = c * sx, r * sy
            rad = 20 * sx                               # radius 20 in 512 space, as in seven_panel
            d.ellipse([x - rad, y - rad * sy / sx, x + rad, y + rad * sy / sx], outline=(0, 255, 0), width=3)
            d.line([x - 14, y, x + 14, y], fill=(0, 255, 0), width=3)
            d.line([x, y - 14, x, y + 14], fill=(0, 255, 0), width=3)

        # danger legend
        bar = colorize(np.tile(np.linspace(0, 1, 200), (10, 1)))
        main.paste(Image.fromarray(bar), (W - 220, H - 30))
        d.text((W - 220, H - 48), "Danger:  safe  ->  dangerous", fill=(255, 255, 255), font=self.f_small)

        # side column: minimap + component maps
        mini = self.mini.copy()
        md = ImageDraw.Draw(mini)
        x0, y0, w, h = cam.box()
        self.trail.append((cam.cx * self.sx, cam.cy * self.sx))
        if len(self.trail) > 1:
            md.line(self.trail, fill=(255, 255, 0), width=1)
        md.rectangle([x0 * self.sx, y0 * self.sx, (x0 + w) * self.sx, (y0 + h) * self.sx],
                     outline=(0, 255, 255), width=2)
        if info["target_world"] is not None:
            tx, ty = info["target_world"]
            md.ellipse([tx * self.sx - 3, ty * self.sx - 3, tx * self.sx + 3, ty * self.sx + 3], fill=(0, 255, 0))
        md.rectangle([0, 0, self.SIDE[0], 18], fill=(0, 0, 0))
        md.text((5, 2), "Map: where the camera is", fill=(255, 255, 255), font=self.f_small)

        side = [mini,
                self.panel(sem_cmap(maps["sem"]), "1. What is down there?"),
                self.panel(colorize(maps["unc"]), "2. Is the AI unsure?"),
                self.panel(colorize(maps["temp"]), "3. Did its answer change?")]
        canvas = Image.new("RGB", (W + self.SIDE[0], H), (0, 0, 0))
        canvas.paste(main, (0, 0))
        for k, p in enumerate(side):
            canvas.paste(p, (W, k * self.SIDE[1]))
        return canvas


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(ROOT / "data/archive/val/seq16/Images/000028.png"))
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/latest.pth"))
    ap.add_argument("--out", default=str(ROOT / "outputs/live_demo"))
    ap.add_argument("--max-frames", type=int, default=70)
    ap.add_argument("--mc-passes", type=int, default=20)
    ap.add_argument("--exact-mc", action="store_true", help="use mc_dropout.mc_dropout_inference")
    ap.add_argument("--validate-mc", action="store_true", help="compare fast vs exact MC on frame 0 and exit")
    ap.add_argument("--no-align", action="store_true", help="do not motion-compensate the buffer")
    ap.add_argument("--no-border-pad", action="store_true",
                    help="call select_landing_zone on raw R_final (targets can sit on the image edge)")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    # flight parameters (world px, 3840x2160)
    ap.add_argument("--start", type=float, nargs=2, default=[950, 1250], help="start centre x y")
    ap.add_argument("--start-w", type=float, default=1700)
    ap.add_argument("--min-w", type=float, default=700)
    ap.add_argument("--drift", type=float, default=70, help="forward drift px/frame while searching")
    ap.add_argument("--descent", type=float, default=0.045, help="crop shrink per frame when locked")
    ap.add_argument("--search-descent", type=float, default=0.008)
    ap.add_argument("--gain", type=float, default=0.35, help="steering gain toward target")
    ap.add_argument("--max-step", type=float, default=90, help="max centre move px/frame")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    model = load_model(args.ckpt, device)
    fast = FastMCDropout(model, args.mc_passes)

    def infer(x):
        if args.exact_mc:
            p, u = mc_dropout_inference(model, x, n_passes=args.mc_passes)
            return p, u
        return fast(x)

    world = Image.open(args.image).convert("RGB")
    print(f"world {args.image} {world.size}  device={device}  exact_mc={args.exact_mc}  align={not args.no_align}")

    cam = Camera(world.size, args.start[0], args.start[1], args.start_w, args.min_w)

    if args.validate_mc:
        x = preprocess(cam.grab(world)).to(device)
        torch.manual_seed(0); pe, ue = mc_dropout_inference(model, x, n_passes=args.mc_passes)
        torch.manual_seed(0); pf, uf = fast(x)
        model.eval()
        print(f"prediction agreement exact vs fast: {(pe == pf).float().mean():.4f}")
        print(f"R_unc mean exact {ue.mean():.4f} fast {uf.mean():.4f}  MAE {(ue - uf).abs().mean():.4f}")
        return

    renderer = Renderer(world)
    buffer = []                       # list of (pred_np, box)
    frames, log = [], []
    target_world, abstain_streak, landed_at = None, 0, None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    for k in range(args.max_frames):
        t0 = time.time()
        crop = cam.grab(world)
        x = preprocess(crop).to(device)
        pred, r_unc = infer(x)
        pred_np = pred.cpu().numpy()
        box = cam.box()

        buffer.append((pred_np, box))
        buffer = buffer[-N_WINDOWS:]
        if args.no_align:
            aligned = [p for p, _ in buffer]
        else:
            aligned = [warp_prediction(p, b, box, pred_np) for p, b in buffer]
        # temporal.compute_r_temp divides by N_WINDOWS; during warm-up pad with the
        # current prediction (= "no disagreement evidence") so it stays well-formed.
        aligned += [pred_np] * (N_WINDOWS - len(aligned))
        R_temp = temporal.compute_r_temp([torch.from_numpy(a) for a in aligned]).cpu()

        R_sem = r_sem_from_prediction(pred).cpu().float()
        R_unc = r_unc.cpu().float()
        R_final = risk.compute_r_final(R_sem, R_unc, R_temp)
        rf = R_final.numpy()

        warm = len(buffer) < N_WINDOWS
        if warm:
            target = None
        elif args.no_border_pad:
            target = zone_selection.select_landing_zone(rf)
        else:
            # Out-of-view = unknown = risky: a 1-px ring of R=1 stops
            # distance_transform_edt from treating the image edge as safe interior.
            t = zone_selection.select_landing_zone(np.pad(rf, 1, constant_values=1.0))
            target = None if t is None else (t[0] - 1, t[1] - 1)

        zone_mean = comp = None
        if target is not None:
            rr, cc = np.ogrid[:INPUT, :INPUT]
            disc = (rr - target[0]) ** 2 + (cc - target[1]) ** 2 <= 20 ** 2
            zone_mean = float(rf[disc].mean())
            comp = {n: float(m.numpy()[disc].mean()) for n, m in
                    [("sem", R_sem), ("unc", R_unc), ("temp", R_temp)]}
            target_world = cam.crop_to_world(*target)
            abstain_streak = 0
            status = "SELECTED"
        else:
            status = "WARM-UP" if warm else "ABSTAIN"
            if not warm:
                abstain_streak += 1
            target_world_draw = None

        info = dict(frame=k, status=status, target=target, zone_mean=zone_mean,
                    target_world=cam.crop_to_world(*target) if target is not None else None,
                    buf=len(buffer))
        if landed_at is None and status == "SELECTED" and cam.w <= args.min_w + 1:
            err = math.hypot(target_world[0] - cam.cx, target_world[1] - cam.cy)
            if err < 0.05 * cam.w:
                landed_at = k
                info["status"] = "LANDED"

        maps = dict(final=rf, sem=R_sem.numpy(), unc=R_unc.numpy(), temp=R_temp.numpy())
        frames.append(renderer.render(crop, cam, maps, info))

        log.append(dict(
            frame=k, status=info["status"],
            crop_cx=round(cam.cx, 1), crop_cy=round(cam.cy, 1), crop_w=round(cam.w, 1),
            target_r=None if target is None else round(target[0], 1),
            target_c=None if target is None else round(target[1], 1),
            target_world_x=None if target is None else round(info["target_world"][0], 1),
            target_world_y=None if target is None else round(info["target_world"][1], 1),
            zone_mean_R_final=None if zone_mean is None else round(zone_mean, 4),
            zone_R_sem=None if comp is None else round(comp["sem"], 4),
            zone_R_unc=None if comp is None else round(comp["unc"], 4),
            zone_R_temp=None if comp is None else round(comp["temp"], 4),
            frame_mean_R_final=round(float(rf.mean()), 4),
            frame_mean_R_temp=round(float(R_temp.mean()), 4),
            sec=round(time.time() - t0, 2)))
        print(f"[{k:03d}] {info['status']:8s} w={cam.w:6.0f} c=({cam.cx:6.0f},{cam.cy:6.0f}) "
              f"target={None if target is None else tuple(round(v) for v in target)} "
              f"zoneR={'-' if zone_mean is None else f'{zone_mean:.3f}'} "
              f"meanRtemp={R_temp.mean():.3f} {time.time() - t0:.1f}s", flush=True)

        if landed_at is not None:
            break

        # ---- control update (closed loop) -----------------------------------
        if status == "SELECTED":
            ex, ey = target_world[0] - cam.cx, target_world[1] - cam.cy
            step = np.array([ex, ey]) * args.gain
            n = np.linalg.norm(step)
            if n > args.max_step:
                step *= args.max_step / n
            cam.cx += step[0]; cam.cy += step[1]
            cam.w *= (1 - args.descent)
        elif status == "ABSTAIN" and abstain_streak <= 3 and target_world is not None:
            pass                                    # hover: hold position and altitude
        else:                                       # warm-up / persistent abstain: search
            cam.cx += args.drift
            cam.w *= (1 - args.search_descent)
            if cam.cx >= cam.W - cam.w / 2 - 1:     # reached the edge: turn around
                args.drift = -abs(args.drift)
            elif cam.cx <= cam.w / 2 + 1:
                args.drift = abs(args.drift)
        cam.clamp()

    # ---- outputs -------------------------------------------------------------
    csv_path = out.with_name(out.name + "_log.csv")
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(log[0].keys()))
        wr.writeheader(); wr.writerows(log)

    hold = 15                                       # freeze last frame ~1.5 s
    durations = [1000 // args.fps] * len(frames)
    durations[-1] = 1000 // args.fps * hold

    import imageio.v2 as imageio
    mp4 = out.with_suffix(".mp4")
    with imageio.get_writer(mp4, fps=args.fps, codec="libx264", quality=8,
                            macro_block_size=8, pixelformat="yuv420p") as wr:
        for fr in frames + [frames[-1]] * (hold - 1):
            wr.append_data(np.asarray(fr))

    gif = out.with_suffix(".gif")
    scale = 1.0
    while True:
        gf = [f.resize((int(f.width * scale) // 2 * 2, int(f.height * scale) // 2 * 2), Image.LANCZOS)
              .quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
              for f in frames]
        gf[0].save(gif, save_all=True, append_images=gf[1:], duration=durations, loop=0, optimize=True)
        mb = gif.stat().st_size / 2 ** 20
        if mb <= 10 or scale < 0.5:
            break
        scale *= 0.85
    print(f"\nframes={len(frames)}  gif={gif} ({mb:.1f} MB, scale {scale:.2f})  mp4={mp4}  log={csv_path}")


if __name__ == "__main__":
    main()
