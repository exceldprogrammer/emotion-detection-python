"""Command line app: detect facial emotions in a photo or on a webcam."""

import argparse
import sys
from pathlib import Path

import cv2

from emotion_engine import EmotionEngine, draw, load_image


def run_image(args):
    image = load_image(args.path)
    results = EmotionEngine().analyse(image)
    print(f"Found {len(results)} face(s)")
    for number, result in enumerate(results, start=1):
        print(f"\nFace {number}: {result['emotion']} ({result['confidence']:.0%})")
        ranked = sorted(result["all"].items(), key=lambda item: item[1], reverse=True)
        for emotion, probability in ranked:
            print(f"  {emotion:<10} {probability:>4.0%} {'#' * round(probability * 30)}")
    source = Path(args.path)
    output = source.with_name(source.stem + "_result.jpg")
    cv2.imwrite(str(output), draw(image, results))
    print(f"\nSaved {output}")


def run_webcam(args):
    engine = EmotionEngine()
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise ValueError("Could not open the webcam.")
    print("Press Q in the video window to quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            cv2.imshow("Emotion detection", draw(frame, engine.analyse(frame)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    image = commands.add_parser("image", help="analyse a photo")
    image.add_argument("path")
    image.set_defaults(run=run_image)

    webcam = commands.add_parser("webcam", help="analyse the webcam live")
    webcam.add_argument("--camera", type=int, default=0)
    webcam.set_defaults(run=run_webcam)

    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
