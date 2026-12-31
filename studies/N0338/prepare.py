"""N0338 (doi:10.1371/journal.pone.0165508): the 168 eye-movement features, from the deposited recordings.

Figshare 4204824 deposits the raw tracking signal only -- one `A1R.txt` per subject with columns
T, LX, LY, RX, RY at 50 Hz -- and `Subject codes.txt`, which carries the labels:

    "Subjects with a code ending in 1 or 2 were reading disabled.
     Subjects with a code ending in 3 or 4 were controls."

giving 97 high-risk and 88 low-risk subjects, exactly the paper's 97 and 88.  The 168-feature matrix the
classifiers were trained on is not deposited, so it is rebuilt here from the Methods:

  "we first analyzed the raw recording signal of eye position over time using a dynamic dispersion
   threshold algorithm ... The algorithm analyzes the tracking signal sample by sample and switches between
   four mutually exclusive states: distortions, transients, fixations, and saccades.  A distortion state is
   detected if the horizontal or vertical signal is missing for both eyes.  A transient state is detected if
   the horizontal and vertical position is within a threshold distance of 0.5 degrees + signal noise
   (2.5 x RMS error of the last 25 samples) from the average of the samples in the current state.  A
   fixation state is detected when the eyes have remained stable for at least 50 ms, and a saccade state
   when the eyes have moved beyond the threshold distance.  Once a change of state is detected, the samples
   of the previous state are identified as a new event."

  "Saccades were divided into progressive (left-to-right) and regressive (right-to-left) movements and
   fixations were defined accordingly, depending on the direction of the preceding saccade.  For each type
   of fixation and saccade, we defined parameters measuring (1) the duration of the event; (2) the distance
   spanning the event; (3) the average eye position during the event; (4) the standard deviation of the
   average position; (5) the maximum range between any two positions; and, (6) the accumulated distance
   over all subsequent positions.  The parameters 2-6 were measured horizontally and vertically, and for
   both version and vergence, computed as the average position of the two eyes ((left + right)/2), and as
   the difference in the positions of the two eyes (left-right), respectively.  Finally, the mean and
   standard deviation over each parameter distribution were computed, producing in total 168 features."

which is 4 event types x (1 duration + 5 parameters x 4 signals) x 2 statistics = 168, and reproduces the
published count exactly.

Three details the Methods do not fix, decided here and recorded as assumptions in meta.yaml:
  * "RMS error of the last 25 samples" is read as the root mean square of the last 25 sample-to-sample
    displacements of the version signal, which is the standard precision measure for an eye tracker.
  * a saccade ends at the first sample whose displacement from the previous sample is inside the threshold;
    the stable-state test compares against the running mean of the samples of the current event, as the text
    says, but that mean lags a moving signal and cannot close a saccade.
  * the recordings carry no missing-data code -- one all-zero row at T = 0 and nothing else -- so a
    distortion state effectively never fires; `n_distortions` is recorded so that this is visible.
  * a fixation before the first saccade has no preceding saccade to take its direction from and is counted
    as progressive, reading being left-to-right.

Writes /data/rba4/processed/N0338/features.npz with X (185, 168), y, ids, feature names and per-subject
event counts, and prepare_check.json.
"""
import json
import zipfile
from pathlib import Path

import numpy as np

RAW = Path("/data/rba4/raw/N0338/Recording_Data.zip")
D = Path("/data/rba4/processed/N0338")
HZ = 50.0
DT_MS = 1000.0 / HZ
DISPERSION_DEG = 0.5
NOISE_K = 2.5
NOISE_WINDOW = 25
FIXATION_MS = 50.0

SIGNALS = ["hor_version", "vert_version", "hor_vergence", "vert_vergence"]
PARAMS = ["distance", "mean", "sd", "range", "accumulated"]
EVENT_TYPES = ["progressive_fixation", "regressive_fixation", "progressive_saccade", "regressive_saccade"]


def feature_names():
    names = []
    for e in EVENT_TYPES:
        for stat in ("mean", "sd"):
            names.append(f"{e}__duration__{stat}")
            for p in PARAMS:
                for s in SIGNALS:
                    names.append(f"{e}__{p}_{s}__{stat}")
    return names


def read_recording(z, member):
    txt = z.read(member).decode("latin1").replace(",", ".")
    lines = txt.replace("\r\n", "\n").strip().split("\n")
    rows = [l.split("\t") for l in lines[1:] if l.strip()]
    a = np.array([[float(v) for v in r] for r in rows], float)
    assert a.shape[1] == 5, (member, a.shape)
    return a


def signals(a):
    lx, ly, rx, ry = a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    return np.column_stack([(lx + rx) / 2, (ly + ry) / 2, lx - rx, ly - ry])


def segment(S):
    """The paper's four-state dispersion algorithm on the version signal; returns (kind, start, stop)."""
    vx, vy = S[:, 0], S[:, 1]
    n = len(vx)
    step = np.r_[0.0, np.hypot(np.diff(vx), np.diff(vy))]
    missing = (S[:, 0] == 0) & (S[:, 1] == 0) & (S[:, 2] == 0) & (S[:, 3] == 0)

    def threshold(i):
        w = step[max(1, i - NOISE_WINDOW + 1): i + 1]
        rms = float(np.sqrt(np.mean(w ** 2))) if len(w) else 0.0
        return DISPERSION_DEG + NOISE_K * rms

    out = []
    state = "distortion" if missing[0] else "stable"
    start = 0
    for i in range(1, n):
        th = threshold(i)
        if missing[i]:
            if state != "distortion":
                out.append((state, start, i))
                state, start = "distortion", i
            continue
        if state == "distortion":
            out.append(("distortion", start, i))
            state, start = "stable", i
        elif state == "stable":
            cx, cy = vx[start:i].mean(), vy[start:i].mean()
            if np.hypot(vx[i] - cx, vy[i] - cy) > th:
                out.append(("stable", start, i))
                state, start = "moving", i
        else:                                   # moving: the saccade ends when the eye settles
            if step[i] <= th:
                out.append(("moving", start, i))
                state, start = "stable", i
    out.append((state, start, n))

    events = []
    last_dir = "progressive"                     # reading starts left to right
    for kind, a, b in out:
        m = b - a
        if kind == "distortion":
            events.append(("distortion", a, b))
        elif kind == "stable":
            if m * DT_MS >= FIXATION_MS:
                events.append((f"{last_dir}_fixation", a, b))
            else:
                events.append(("transient", a, b))
        else:
            # A saccade at 50 Hz occupies one to three samples, so the transit samples on their own do not
            # span it: a one-sample saccade would have a spanning distance of zero and no direction at all.
            # The event is therefore taken from the last sample of the preceding state through the first
            # sample of the following one, which is the displacement between the two stable positions the
            # saccade joins, and is how a saccade's amplitude is measured.  Recorded as an assumption; it
            # adds a constant 40 ms to every saccade duration and leaves fixations untouched.
            a, b = max(a - 1, 0), min(b + 1, n)
            last_dir = "progressive" if S[b - 1, 0] - S[a, 0] > 0 else "regressive"
            events.append((f"{last_dir}_saccade", a, b))
    return events


def event_parameters(S, a, b):
    """The paper's six parameters for one event: duration, then 2-6 on each of the four signals."""
    v = [float((b - a) * DT_MS)]
    for p in PARAMS:
        for j in range(4):
            u = S[a:b, j]
            if p == "distance":
                v.append(float(abs(u[-1] - u[0])))
            elif p == "mean":
                v.append(float(u.mean()))
            elif p == "sd":
                v.append(float(u.std(ddof=0)))
            elif p == "range":
                v.append(float(u.max() - u.min()))
            else:
                v.append(float(np.abs(np.diff(u)).sum()) if len(u) > 1 else 0.0)
    return v


def features_of(a):
    S = signals(a)
    ev = segment(S)
    per = {e: [] for e in EVENT_TYPES}
    counts = {"transient": 0, "distortion": 0}
    for kind, i, j in ev:
        if kind in per:
            per[kind].append(event_parameters(S, i, j))
        else:
            counts[kind] = counts.get(kind, 0) + 1
    f, n_param = [], 1 + len(PARAMS) * len(SIGNALS)
    for e in EVENT_TYPES:
        M = np.array(per[e], float) if per[e] else np.zeros((0, n_param))
        counts[e] = len(M)
        for stat in ("mean", "sd"):
            if len(M) == 0:
                f.extend([0.0] * n_param)
            elif stat == "mean":
                f.extend(M.mean(0).tolist())
            else:
                f.extend((M.std(0, ddof=1) if len(M) > 1 else np.zeros(n_param)).tolist())
    return np.array(f, float), counts


if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(RAW)
    members = sorted(m for m in z.namelist() if m.endswith("A1R.txt"))
    ids = [m.split("/")[1] for m in members]
    assert len(ids) == 185, len(ids)
    y = np.array(["HR" if i[-1] in "12" else "LR" for i in ids])
    assert (y == "HR").sum() == 97 and (y == "LR").sum() == 88, np.unique(y, return_counts=True)

    X, counts, lengths = [], [], []
    for m in members:
        a = read_recording(z, m)
        lengths.append(len(a))
        f, c = features_of(a)
        X.append(f)
        counts.append(c)
    X = np.array(X)
    names = feature_names()
    assert X.shape == (185, 168), X.shape
    assert len(names) == 168

    np.savez_compressed(D / "features.npz", X=X.astype(np.float64), y=y, ids=np.array(ids),
                        names=np.array(names),
                        counts=np.array([[c.get(k, 0) for k in EVENT_TYPES + ["transient", "distortion"]]
                                         for c in counts]))
    chk = dict(
        n_subjects=len(ids), published_n_subjects=185, n_hr=int((y == "HR").sum()), published_n_hr=97,
        n_lr=int((y == "LR").sum()), published_n_lr=88,
        n_features=int(X.shape[1]), published_n_features=168,
        recording_lengths=dict(zip(*(a.tolist() for a in np.unique(lengths, return_counts=True)))),
        recording_seconds=[float(min(lengths) / HZ), float(max(lengths) / HZ)],
        events_per_subject={k: dict(median=float(np.median([c.get(k, 0) for c in counts])),
                                    min=int(min(c.get(k, 0) for c in counts)),
                                    max=int(max(c.get(k, 0) for c in counts)))
                            for k in EVENT_TYPES + ["transient", "distortion"]},
        subjects_missing_an_event_type={k: int(sum(c.get(k, 0) == 0 for c in counts))
                                        for k in EVENT_TYPES},
        n_nonfinite=int((~np.isfinite(X)).sum()),
        constant_features=[names[j] for j in range(X.shape[1]) if np.ptp(X[:, j]) == 0],
    )
    (D / "prepare_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1))
