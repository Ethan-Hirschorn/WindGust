
import argparse
import csv
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

# ==========================================
# DRONE VISUAL ANEMOMETRY - MVP
# ==========================================

ROWS = 4
COLS = 4
IMAGE_SIZE = 320
WINDOW_SECONDS = 1.0

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        default="0",
        help="Camera number (0) or video filename"
    )

    parser.add_argument(
        "--output",
        default="jetson_motion.csv"
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display video (requires monitor)"
    )

    args = parser.parse_args()

    # USB camera index or video file
    source = (
        int(args.source)
        if args.source.isdigit()
        else args.source
    )

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera/video: {args.source}"
        )

    is_camera = isinstance(source, int)

    if is_camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not is_camera and fps <= 0:
        cap.release()
        raise RuntimeError("Video FPS unavailable")

    success, frame = cap.read()

    if not success:
        cap.release()
        raise RuntimeError("Cannot read first frame")

    def prepare(image):
        return cv2.cvtColor(
            cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE)),
            cv2.COLOR_BGR2GRAY
        )

    previous = prepare(frame)
    previous_time = time.monotonic()

    frame_number = 0
    history = {
        region: deque()
        for region in range(1, ROWS * COLS + 1)
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    print("Visual anemometry started")
    print("Source:", args.source)
    print("Output:", output)
    print("Press Q to stop (if preview is enabled)")
    print("Press Ctrl+C to stop in terminal")

    try:
        with open(
            output, "w", newline="", buffering=1
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "Time (s)",
                "Region",
                "RMS Motion (pixels/sec)",
                "Samples"
            ])

            start_time = previous_time
            last_output_time = 0.0

            while True:
                success, frame = cap.read()

                if not success:
                    break

                frame_number += 1

                now = time.monotonic()

                if is_camera:
                    current_time = now - start_time
                    dt = now - previous_time
                else:
                    current_time = frame_number / fps
                    dt = 1.0 / fps

                previous_time = now

                if dt <= 0:
                    continue

                gray = prepare(frame)

                flow = cv2.calcOpticalFlowFarneback(
                    previous,
                    gray,
                    None,
                    0.5, 3, 15, 3, 5, 1.2, 0
                )

                # Convert pixels/frame to pixels/sec
                flow = flow / dt

                region_id = 1

                for r in range(ROWS):
                    for c in range(COLS):

                        x1 = c * IMAGE_SIZE // COLS
                        x2 = (c + 1) * IMAGE_SIZE // COLS

                        y1 = r * IMAGE_SIZE // ROWS
                        y2 = (r + 1) * IMAGE_SIZE // ROWS

                        region_flow = flow[y1:y2, x1:x2]

                        vx = float(
                            np.mean(region_flow[..., 0])
                        )

                        vy = float(
                            np.mean(region_flow[..., 1])
                        )

                        history[region_id].append(
                            (current_time, vx, vy)
                        )

                        region_id += 1

                previous = gray

                # Calculate RMS each second
                if (
                    current_time - last_output_time
                    >= WINDOW_SECONDS
                ):

                    print(
                        f"\nTime: {current_time:.1f} s"
                    )

                    for region, samples in history.items():

                        # Remove samples outside the window
                        while (
                            samples
                            and samples[0][0]
                            < current_time - WINDOW_SECONDS
                        ):
                            samples.popleft()

                        if len(samples) < 2:
                            continue

                        values = np.array(
                            [(s[1], s[2]) for s in samples]
                        )

                        fluctuations = (
                            values - np.mean(values, axis=0)
                        )

                        rms = float(
                            np.sqrt(
                                np.mean(
                                    np.sum(
                                        fluctuations ** 2,
                                        axis=1
                                    )
                                )
                            )
                        )

                        writer.writerow([
                            round(current_time, 3),
                            region,
                            round(rms, 3),
                            len(samples)
                        ])

                        if region in (5, 6, 12):
                            print(
                                f"Region {region}: "
                                f"{rms:.2f} pixels/sec"
                            )

                    last_output_time = current_time

                if args.show:
                    cv2.imshow(
                        "Jetson Visual Anemometry",
                        frame
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    except KeyboardInterrupt:
        print("\nStopped by user")

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("Measurements saved to:", output)


if __name__ == "__main__":
    main()
