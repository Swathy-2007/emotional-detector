"""Real-time facial expression detection in an OpenCV window. Press Q to quit."""
import argparse
import sys

import cv2

import utils


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    args = parser.parse_args()

    try:
        model = utils.load_emotion_model()
        detector = utils.load_face_detector()
        camera = utils.open_camera(args.camera)
    except (FileNotFoundError, RuntimeError) as error:
        sys.exit(f"ERROR: {error}")

    title = "Facial expression detection - press Q to quit"
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("ERROR: The camera stopped sending frames.")
                break
            frame = cv2.flip(frame, 1)  # mirror view
            utils.analyze_frame(frame, model, detector)
            cv2.imshow(title, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:  # X button
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
