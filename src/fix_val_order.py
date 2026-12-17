"""
Rebuild the UAVid val split as real, time-ordered sequences.

Why: the downloaded val folder mixes 7 flights in one directory
(000000.png ... 000900.png, file20-1.png ... file29-10.png). rename_files.py
sorted them by the trailing number only, which interleaves the flights, so
every "10-frame clip" contained ~6 unrelated scenes and the temporal channel
compared different places instead of the same place over time.

This script groups the ORIGINAL files by flight (prefix) and orders each flight
by frame number, writing data/archive/val_fixed/<flight>/{Images,Labels}/.
Source files are only copied, never moved or renamed.

    python src/fix_val_order.py [--src data/backup/archive/val/seq16]
"""
import argparse
import os
import re
import shutil
from collections import defaultdict

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def flight_and_index(name):
    stem = os.path.splitext(name)[0]
    m = re.fullmatch(r"(.*?)-(\d+)", stem)
    if m:                                   # file20-7.png -> ("file20", 7)
        return m.group(1), int(m.group(2))
    return "seq16", int(stem)               # 000300.png   -> ("seq16", 300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT_DIR, "data/backup/archive/val/seq16"))
    ap.add_argument("--dst", default=os.path.join(ROOT_DIR, "data/archive/val_fixed"))
    args = ap.parse_args()

    groups = defaultdict(list)
    for name in os.listdir(os.path.join(args.src, "Images")):
        if name.lower().endswith(".png"):
            flight, idx = flight_and_index(name)
            groups[flight].append((idx, name))

    for flight, items in sorted(groups.items()):
        items.sort()
        for sub in ("Images", "Labels"):
            out = os.path.join(args.dst, flight, sub)
            os.makedirs(out, exist_ok=True)
            for k, (_, name) in enumerate(items):
                shutil.copy2(os.path.join(args.src, sub, name), os.path.join(out, f"{k:06d}.png"))
        print(f"{flight}: {len(items)} frames  ({items[0][1]} ... {items[-1][1]})")


if __name__ == "__main__":
    main()
