"""Entry point.

Run the avatar:
    python main.py

Add a clothing photo (background is removed automatically):
    python main.py add-clothing path\\to\\photo.jpg --kind top --name red_tee
    python main.py add-clothing path\\to\\pants.jpg --kind bottom --name jeans

Keys in the avatar window:
    n / m   next top / next bottom garment
    t / y   show or hide top / bottom garment
    c       toggle camera image behind the avatar
    r       reload the clothing folder (after adding new photos)
    q / Esc quit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from avatar_state import AvatarState
from clothing import KINDS, Wardrobe, add_garment
from config import CAMERA_HEIGHT, CAMERA_INDEX, CAMERA_WIDTH, WINDOW_NAME
from renderer import BG_COLOR, render


def _hud(canvas: np.ndarray, state: AvatarState, wardrobe: Wardrobe,
         show_top: bool, show_bottom: bool) -> None:
    top = wardrobe.current("top")
    bottom = wardrobe.current("bottom")
    lines = [
        f"Face: {state.face.head.shape if state.face.head else 'not found'}",
        f"Top: {top.name if top else '-'} {'ON' if show_top else 'off'}",
        f"Bottom: {bottom.name if bottom else '-'} {'ON' if show_bottom else 'off'}",
        "n/m next  t/y toggle  c camera  r reload  q quit",
    ]
    y = 22
    for text in lines:
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (240, 240, 240), 1, cv2.LINE_AA)
        y += 22


def run_avatar() -> int:
    # Import here so `add-clothing` works even when MediaPipe is not installed yet.
    from tracking import Tracker

    tracker = Tracker()
    wardrobe = Wardrobe()
    state = AvatarState()

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(CAMERA_INDEX, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    if not cap.isOpened():
        print("Could not open the webcam. Check that no other app is using it.")
        tracker.close()
        return 1

    show_top = show_bottom = True
    show_camera = False
    print("Avatar running. Press q in the window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)  # mirror, so it feels like a mirror
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            result = tracker.process(rgb)
            state.update(result, w, h)

            if show_camera:
                canvas = frame.copy()
            else:
                canvas = np.full((h, w, 3), BG_COLOR, dtype=np.uint8)

            render(canvas, state, wardrobe, show_top, show_bottom)
            _hud(canvas, state, wardrobe, show_top, show_bottom)
            cv2.imshow(WINDOW_NAME, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("n"):
                wardrobe.cycle("top", 1)
            elif key == ord("m"):
                wardrobe.cycle("bottom", 1)
            elif key == ord("t"):
                show_top = not show_top
            elif key == ord("y"):
                show_bottom = not show_bottom
            elif key == ord("c"):
                show_camera = not show_camera
            elif key == ord("r"):
                wardrobe.reload()
                print("Clothing reloaded.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
    return 0


def run_add_clothing(args: argparse.Namespace) -> int:
    photo = Path(args.photo)
    if not photo.exists():
        print(f"File not found: {photo}")
        return 1
    try:
        out = add_garment(photo, args.kind, args.name)
    except (ValueError, IOError) as exc:
        print(f"Could not add clothing: {exc}")
        return 1
    print(f"Saved: {out}")
    print("Run the avatar and press r to reload, or restart it.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Webcam-driven animated avatar with clothing.")
    sub = parser.add_subparsers(dest="command")

    add = sub.add_parser("add-clothing", help="Add a clothing photo to the library")
    add.add_argument("photo", help="Path to a photo of the garment")
    add.add_argument("--kind", choices=KINDS, required=True, help="top or bottom")
    add.add_argument("--name", required=True, help="Short name, letters/numbers/_ only")

    args = parser.parse_args(argv)
    if args.command == "add-clothing":
        if not args.name.replace("_", "").replace("-", "").isalnum():
            print("Name can only contain letters, numbers, _ and -")
            return 1
        return run_add_clothing(args)
    return run_avatar()


if __name__ == "__main__":
    raise SystemExit(main())
