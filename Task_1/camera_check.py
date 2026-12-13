# Install: python -m pip install opencv-python
# Run:     python camera_check.py 1
# Try index 0 or 2 if index 1 does not open your Logitech webcam.

import sys

import cv2


def main():
    camera_index = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    try:
        if not camera.isOpened():
            raise SystemExit(f"Could not open camera {camera_index}. Try index 0 or 2.")

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("Check that the belt path and pinhole row are both visible. Press Q to quit.")

        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit(f"Could not read a frame from camera {camera_index}.")

            height, width = frame.shape[:2]
            cv2.imshow(f"CCTV framing check | Camera {camera_index} | {width}x{height}", frame)

            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()