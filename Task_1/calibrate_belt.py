import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np


WINDOW = "Belt calibration"
CORNER_NAMES = ("near-left", "far-left", "far-right", "near-right")


def positive_cm(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Enter a positive measurement in centimeters.")
    return number


def make_setup(points, length, width, camera_index, frame_size):
    image_points = np.asarray(points, dtype=np.float32)
    if image_points.shape != (4, 2) or not cv2.isContourConvex(image_points):
        raise ValueError("Click four distinct corners in the displayed order.")
    if cv2.contourArea(image_points) < 100:
        raise ValueError("Corners are too close together. Use a larger rectangle.")

    # World X increases along the pull direction. World Y goes across the belt.
    belt_points = np.asarray([(0, 0), (length, 0), (length, width), (0, width)], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(image_points, belt_points)
    if not np.isfinite(transform).all() or np.linalg.matrix_rank(transform) < 3:
        raise ValueError("The selected rectangle did not produce a valid transform.")

    frame_width, frame_height = frame_size
    return {
        "camera": {"index": camera_index, "requested_width": 640, "requested_height": 480},
        "calibration": {
            "image_size_px": [frame_width, frame_height],
            "image_points_px": [list(point) for point in points],
            "belt_plane_points_cm": belt_points.tolist(),
            "image_to_belt_homography": transform.tolist(),
        },
        "count_line_x_cm": length / 2,
        "belt_marker_roi_px": None,
    }


def main():
    parser = argparse.ArgumentParser(description="Map the belt plane from pixels to centimeters.")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--length-cm", type=positive_cm, required=True, help="Rectangle length along the pull")
    parser.add_argument("--width-cm", type=positive_cm, required=True, help="Rectangle width across the belt")
    project_root = Path(__file__).resolve().parent.parent
    parser.add_argument("--output", type=Path, default=project_root / "config" / "setup.json")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing calibration")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} exists. Use --overwrite to recalibrate.")

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    camera = cv2.VideoCapture(args.camera, backend)
    points = []
    frozen = None

    def on_click(event, x, y, _flags, _user_data):
        if frozen is not None and event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    try:
        if not camera.isOpened():
            raise SystemExit(f"Could not open camera {args.camera}. Close any other preview first.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, on_click)

        print("For bottom-to-top travel, click bottom-left, top-left, top-right, bottom-right.")
        while True:
            if frozen is None:
                ok, frame = camera.read()
                if not ok:
                    raise SystemExit("The webcam opened but did not return a frame.")
            else:
                frame = frozen

            preview = frame.copy()
            for index, point in enumerate(points, start=1):
                cv2.circle(preview, point, 4, (0, 255, 255), -1)
                cv2.putText(preview, str(index), (point[0] + 7, point[1] - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            if len(points) > 1:
                cv2.polylines(preview, [np.asarray(points, dtype=np.int32)], len(points) == 4,
                              (0, 255, 255), 1, cv2.LINE_AA)

            if frozen is None:
                message = "SPACE: freeze | Q: quit"
            elif len(points) < 4:
                message = f"Click {len(points) + 1}: {CORNER_NAMES[len(points)]} | R: redo"
            else:
                message = "S: save calibration | R: redo"
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 26), (0, 0, 0), -1)
            cv2.putText(preview, message, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, preview)

            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" ") and frozen is None:
                frozen = frame.copy()
            if key == ord("r"):
                points.clear()
                frozen = None
            if key == ord("s") and len(points) == 4:
                try:
                    setup = make_setup(points, args.length_cm, args.width_cm,
                                       args.camera, (frame.shape[1], frame.shape[0]))
                except ValueError as error:
                    print(f"{error} Press R to redo.")
                    continue
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("w" if args.overwrite else "x", encoding="utf-8") as file:
                    json.dump(setup, file, indent=2, allow_nan=False)
                    file.write("\n")
                print(f"Saved calibration to {args.output}")
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
