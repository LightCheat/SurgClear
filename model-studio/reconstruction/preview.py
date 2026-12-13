"""Create a bounded set of metadata-free JPEGs for local review before opt-in."""
import base64
import json
import sys
from pathlib import Path

import cv2 as cv
from imaging import frames, quality, scaled


def previews(directory, source):
    files = json.loads((directory / "project.json").read_text())["files"]
    order = [source] + [i for i in range(len(files)) if i != source]
    samples = []
    for index in order:
        # Pick a sharp frame from each third of the primary clip. Sample the same
        # indices during reconstruction so a selected frame is reproducible.
        groups = [None] * (3 if index == source else 1)
        limit = 12 if index == source else 3
        try:
            for i, (rgb, alpha, frame) in enumerate(frames(directory, files[index], limit)):
                score = quality(rgb)
                part = i // 4 if index == source else 0
                if score < 0 or (groups[part] and groups[part][0] >= score):
                    continue
                if alpha is not None:
                    rgb[alpha == 0] = 0
                bgr = cv.cvtColor(scaled(rgb, 960), cv.COLOR_RGB2BGR)
                ok, jpeg = cv.imencode(".jpg", bgr, [cv.IMWRITE_JPEG_QUALITY, 87])
                if ok:
                    groups[part] = (score, dict(
                        index=index, frame=frame,
                        url="data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
                    ))
        except (OSError, ValueError, cv.error):
            if index == source:
                raise
        samples.extend(pair[1] for pair in groups if pair)
        if not samples or len(samples) >= 6:
            break
    return samples[:6]


if __name__ == "__main__":
    print(json.dumps(previews(Path(sys.argv[1]), int(sys.argv[2]))))
