from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import POSE_WEIGHTS_PATH

SOURCE = 0
WINDOW_T = 64
MAX_PERSONS = 2
DET_CONF = 0.5
KPT_CONF = 0.3
ALERT_THRESHOLD = 0.5


def get_persons(result, w, h):
    persons = {}
    if result.boxes.id is None or result.keypoints.conf is None:
        return persons

    ids = result.boxes.id.int().tolist()
    xy = result.keypoints.xy.cpu().numpy()
    conf = result.keypoints.conf.cpu().numpy()

    for i, track_id in enumerate(ids):
        c = np.where(conf[i] >= KPT_CONF, conf[i], 0)
        x = np.where(c > 0, xy[i, :, 0] / w - 0.5, 0)
        y = np.where(c > 0, xy[i, :, 1] / h - 0.5, 0)
        persons[track_id] = np.stack([x, y, c])
    return persons


def make_tensor(buffer):
    score = {}
    for frame in buffer:
        for track_id, p in frame.items():
            score[track_id] = score.get(track_id, 0) + p[2].sum()
    chosen = sorted(score, key=score.get, reverse=True)[:MAX_PERSONS]

    x = np.zeros((1, 3, WINDOW_T, 17, MAX_PERSONS), dtype=np.float32)
    for t, frame in enumerate(buffer):
        for m, track_id in enumerate(chosen):
            if track_id in frame:
                x[0, :, t, :, m] = frame[track_id]
    return x


def predict(x):
    xy = x[0, :2]
    c = x[0, 2]
    valid = (c[1:] > 0) & (c[:-1] > 0)
    if not valid.any():
        return 0.0
    speed = np.linalg.norm(np.diff(xy, axis=1), axis=0)
    return min(speed[valid].mean() * 40, 1.0)


def main():
    model = YOLO(str(POSE_WEIGHTS_PATH))
    cap = cv2.VideoCapture(1, cv2.CAP_MSMF)
    buffer = deque(maxlen=WINDOW_T)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]

        result = model.track(
            frame, persist=True, tracker='bytetrack.yaml', conf=DET_CONF, verbose=False
        )[0]
        buffer.append(get_persons(result, w, h))

        img = result.plot()

        if len(buffer) < WINDOW_T:
            text, color = f'Collecting frames {len(buffer)}/{WINDOW_T}', (200, 200, 200)
        else:
            prob = predict(make_tensor(buffer))
            if prob >= ALERT_THRESHOLD:
                text, color = f'AGGRESSION {prob:.0%}', (0, 0, 255)
                cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, 8)
            else:
                text, color = f'OK {prob:.0%}', (0, 200, 0)

        cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.imshow('Aggression detection', img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
