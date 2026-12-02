"""
Extract audio from a stitched microscope image of vinyl grooves.

Pipeline
--------
1. Load the stitched grayscale image (bright groove lines on a dark background,
   grooves running horizontally, x = position along the groove).
2. Lock a "comb" (all grooves share one vertical drift + pitch) onto the lines
   block-by-block so that no single groove can jump onto its neighbour.
3. For every groove, refine the trajectory and measure the line centre in every
   pixel column with sub-pixel precision (half-max edges of the bright line).
4. Clean the displacement: drop dust / outlier columns, subtract the motion that
   is common to all grooves (stitching wobble, stage vibration), high-pass.
5. Displacement -> stylus velocity (derivative) -> RIAA de-emphasis -> low-pass
   -> resample to 44.1 kHz -> 16-bit WAV, one file per groove plus one file with
   all grooves back-to-back.

Sample rate along the groove = linear groove speed / pixel size:
    v = circumference * RPM / 60,  pixel = camera_mm / 640
Defaults match the constants used in main.py / track_grooves.py.

Usage:
    python extract_audio.py                       # uses artifacts/stitched_image.png
    python extract_audio.py path/to/stitched.png --out audio_out --lowpass 8000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.signal import (bilinear, butter, find_peaks, lfilter, resample,
                          sosfiltfilt)

# ----------------------------------------------------------------------------
# Geometry / calibration (same values as main.py)
# ----------------------------------------------------------------------------
RECORD_CIRCUMFERENCE_MM = 957.557   # 12" record, outer groove
RPM = 100.0 / 3.0                   # 33 1/3
CAMERA_FOV_MM = 1.5                 # field of view across 640 px
CAMERA_WIDTH_PX = 640
FRAME_HEIGHT_PX = 480


def groove_sample_rate(circumference_mm=RECORD_CIRCUMFERENCE_MM, rpm=RPM,
                       fov_mm=CAMERA_FOV_MM, width_px=CAMERA_WIDTH_PX) -> float:
    speed_mm_s = circumference_mm * rpm / 60.0
    return speed_mm_s / (fov_mm / width_px)


# ----------------------------------------------------------------------------
# 1. Band (image content) limits
# ----------------------------------------------------------------------------
def band_top(img: np.ndarray) -> np.ndarray:
    """First non-zero row per column, median-smoothed (the stitched content band)."""
    top = np.argmax(img > 0, axis=0)
    return median_filter(top, 301).astype(float)


# ----------------------------------------------------------------------------
# 2. Comb lock: common offset + pitch for all grooves, per block of columns
# ----------------------------------------------------------------------------
def comb_track(img, top, block=32, band_h=FRAME_HEIGHT_PX):
    H, W = img.shape
    nb = W // block
    P = img[:, :nb * block].reshape(H, nb, block).astype(np.float32).mean(2)
    P = gaussian_filter1d(P, 1.5, axis=0)
    rows = np.arange(H)

    # initialise from the first block
    t0 = int(top[0])
    prof = P[t0:t0 + band_h, 0]
    pk, _ = find_peaks(prof, distance=20, prominence=4)
    if len(pk) < 3:
        raise RuntimeError("Could not find groove lines in the first block")
    pitch = float(np.median(np.diff(pk)))
    y0 = float(t0 + pk[0])

    gidx = np.arange(-60, 80)
    c_off = np.arange(-3, 3.01, 0.25)
    c_pitch = np.arange(-0.3, 0.301, 0.1)
    v = 0.0
    Y0 = np.zeros(nb)
    PI = np.zeros(nb)
    for b in range(nb):
        t = top[b * block]
        pred = y0 + v
        best = -np.inf
        bo, bp = 0.0, pitch
        for dp in c_pitch:
            p = pitch + dp
            ys_all = pred + gidx * p
            for do in c_off:
                ys = ys_all + do
                m = (ys > t + 6) & (ys < t + band_h - 8)
                if not m.any():
                    continue
                s = np.interp(ys[m], rows, P[:, b]).mean()
                if s > best:
                    best, bo, bp = s, do, p
        ynew = pred + bo
        v = 0.95 * v + 0.05 * (ynew - y0)
        y0 = ynew
        pitch = 0.9 * pitch + 0.1 * bp
        Y0[b], PI[b] = y0, pitch
    return Y0, PI, P, block


# ----------------------------------------------------------------------------
# 3. Per-groove sub-pixel line centre
# ----------------------------------------------------------------------------
def measure_grooves(img, top, Y0, PI, P, block, band_h=FRAME_HEIGHT_PX,
                    min_len_px=40000, half_window=11):
    H, W = img.shape
    nb = len(Y0)
    xb = np.arange(nb) * block + block / 2
    X = np.arange(W)
    y0x = np.interp(X, xb, Y0)
    pix = np.interp(X, xb, PI)
    K = 2 * half_window + 1
    kk = np.arange(K)

    # which comb indices ever fall inside the band
    gmin = int(np.floor(((top - y0x) / pix).min())) - 1
    gmax = int(np.ceil(((top + band_h - y0x) / pix).max())) + 1

    grooves = {}
    for g in range(gmin, gmax + 1):
        yc = y0x + g * pix
        valid = (yc > top + 14) & (yc < top + band_h - 16)
        if valid.sum() < min_len_px:
            continue

        # coarse per-groove correction relative to the comb (block resolution)
        ycb = Y0 + g * PI
        corr = np.full(nb, np.nan)
        for b in range(nb):
            lo = int(ycb[b]) - 8
            if lo < 0 or lo + 17 > H:
                continue
            k = int(np.argmax(P[lo:lo + 17, b]))
            if 2 <= k <= 14:
                corr[b] = lo + k - ycb[b]
        ok = np.isfinite(corr)
        if ok.sum() < 10:
            continue
        corr = np.interp(np.arange(nb), np.where(ok)[0], corr[ok])
        corr = uniform_filter1d(median_filter(corr, 15), 9)
        yp = yc + np.interp(X, xb, corr)

        # strip around the predicted line, one column per sample
        base = np.clip(np.round(yp).astype(int) - half_window, 0, H - K)
        S = img[base[None, :] + kk[:, None], X[None, :]].astype(np.float32)
        Ss = gaussian_filter1d(S, 1.0, axis=0)
        bg = np.percentile(Ss, 15, axis=0)
        kmax = np.argmax(Ss[4:-4], axis=0) + 4
        pk = Ss[kmax, X]
        amp = pk - bg
        half = bg + 0.5 * amp
        idx = kk[:, None]
        below = Ss < half[None, :]
        tb = np.where(below & (idx < kmax[None, :]), idx, -1).max(0)
        bb = np.where(below & (idx > kmax[None, :]), idx, K).min(0)
        tbc = np.clip(tb, 0, K - 2)
        bbc = np.clip(bb, 1, K - 1)
        a0, a1 = Ss[tbc, X], Ss[tbc + 1, X]
        e_top = tbc + (half - a0) / np.where(a1 == a0, 1, a1 - a0)
        b0, b1 = Ss[bbc - 1, X], Ss[bbc, X]
        e_bot = bbc - 1 + (b0 - half) / np.where(b0 == b1, 1, b0 - b1)
        width = e_bot - e_top
        centre = (e_top + e_bot) / 2 + base

        good = (valid & (tb >= 0) & (bb < K) & (amp > 12)
                & (width > 2) & (width < 13) & (pk < 200))
        grooves[g] = dict(centre=np.where(good, centre, np.nan), valid=valid,
                          good=good, yp=yp)
    return grooves


# ----------------------------------------------------------------------------
# 4. Cleaning
# ----------------------------------------------------------------------------
def _fill_nan(s):
    s = s.copy()
    m = np.isfinite(s)
    x = np.arange(len(s))
    s[~m] = np.interp(x[~m], x[m], s[m])
    return s


def remove_outliers(s, win=15, k=4.0, dilate=3):
    """Mark points far from a running median (dust, scratches) as NaN."""
    f = _fill_nan(s)
    med = median_filter(f, win)
    dev = f - med
    mad = np.median(np.abs(dev[np.isfinite(s)])) * 1.4826 + 1e-6
    bad = (np.abs(dev) > k * mad) | ~np.isfinite(s)
    if dilate:
        bad = np.convolve(bad.astype(float), np.ones(2 * dilate + 1), "same") > 0
    out = s.copy()
    out[bad] = np.nan
    return out


def _longest_run(mask):
    """(start, stop) of the longest run of True values."""
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    starts, stops = np.where(d == 1)[0], np.where(d == -1)[0]
    i = int(np.argmax(stops - starts))
    return starts[i], stops[i]


def clean_displacements(grooves, fs, common_cut_hz=200.0, hp_hz=40.0, min_len_s=0.25):
    """Returns {g: (x_start, displacement_px)} for the valid span of each groove."""
    W = len(next(iter(grooves.values()))["centre"])
    names = sorted(grooves)
    filled = {}
    for g in names:
        c = remove_outliers(grooves[g]["centre"])
        a, b = _longest_run(grooves[g]["valid"])
        if (b - a) < min_len_s * fs:
            continue
        filled[g] = (a, b, c)
    names = sorted(filled)

    # common-mode (all grooves move together: stitching / stage wobble).
    # Use the slowly varying part only, so the music (independent per groove)
    # is not touched.
    lp = butter(4, common_cut_hz, "lp", fs=fs, output="sos")
    hi = np.full((len(names), W), np.nan)
    for i, g in enumerate(names):
        a, b, c = filled[g]
        seg = _fill_nan(c[a:b])
        trend = uniform_filter1d(seg, 4001, mode="nearest")
        hi[i, a:b] = sosfiltfilt(lp, seg - trend) if b - a > 100 else np.nan

    hp = butter(2, hp_hz, "hp", fs=fs, output="sos")
    out = {}
    for i, g in enumerate(names):
        a, b, c = filled[g]
        others = np.delete(hi, i, axis=0)[:, a:b]
        cnt = np.isfinite(others).sum(0)
        common = np.where(cnt >= 3, np.nanmedian(np.where(cnt >= 3, others, 0), 0), 0.0)
        d = _fill_nan(c[a:b]) - common
        d = sosfiltfilt(hp, d - d.mean())
        out[g] = (a, d)
    return out


# ----------------------------------------------------------------------------
# 5. Displacement -> audio
# ----------------------------------------------------------------------------
def riaa_deemphasis(fs):
    t1, t2, t3 = 3180e-6, 318e-6, 75e-6
    b_s = [t2, 1.0]
    a_s = np.polymul([t1, 1.0], [t3, 1.0])
    return bilinear(b_s, a_s, fs)


def displacement_to_audio(d_px, fs, lowpass_hz=8000.0, riaa=True,
                          out_fs=44100, reverse=False):
    v = np.gradient(d_px) * fs                     # stylus velocity [px/s]
    if riaa:
        b, a = riaa_deemphasis(fs)
        v = lfilter(b, a, v)
    v = sosfiltfilt(butter(2, 30, "hp", fs=fs, output="sos"), v)
    if lowpass_hz:
        v = sosfiltfilt(butter(6, lowpass_hz, "lp", fs=fs, output="sos"), v)
    n_out = int(round(len(v) * out_fs / fs))
    y = resample(v, n_out)
    if reverse:
        y = y[::-1]
    return y


def to_int16(y, peak=0.9, fade_ms=10, fs=44100):
    y = y - np.mean(y)
    nf = int(fs * fade_ms / 1000)
    if 2 * nf < len(y):
        ramp = np.linspace(0, 1, nf)
        y[:nf] *= ramp
        y[-nf:] *= ramp[::-1]
    lim = np.percentile(np.abs(y), 99.9) + 1e-12   # ignore rare clicks for gain
    y = np.clip(y / lim * peak, -1, 1)
    return (y * 32767).astype(np.int16)


# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------
def save_overlay(img, grooves, path, x0=70000, w=1500):
    H, W = img.shape
    x0 = min(x0, W - w)
    ys = [grooves[g]["yp"][x0] for g in grooves if grooves[g]["valid"][x0]]
    if not ys:
        return
    yc = int(np.median(ys))
    y0 = max(0, yc - 150)
    crop = np.clip(img[y0:y0 + 300, x0:x0 + w].astype(np.float32) * 3, 0, 255).astype(np.uint8)
    crop = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR), None, fx=1, fy=2,
                      interpolation=cv2.INTER_NEAREST)
    colours = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
    for i, g in enumerate(sorted(grooves)):
        c = grooves[g]["centre"][x0:x0 + w]
        for x in np.where(np.isfinite(c))[0]:
            yy = int(round((c[x] - y0) * 2))
            if 0 <= yy < crop.shape[0]:
                crop[yy, x] = colours[i % len(colours)]
    cv2.imwrite(str(path), crop)


def save_plots(disp, audio, fs, out_fs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import welch

    names = sorted(disp)
    fig, axes = plt.subplots(3, 1, figsize=(12, 11))
    ax = axes[0]
    for i, g in enumerate(names):
        a, d = disp[g]
        t = (a + np.arange(len(d))) / fs
        ax.plot(t, d + 6 * i, lw=0.4)
    ax.set_title("Groove lateral displacement (px, offset per groove)")
    ax.set_xlabel("time [s]")

    ax = axes[1]
    for g in names:
        f, p = welch(disp[g][1], fs, nperseg=16384)
        ax.loglog(f[1:], p[1:], lw=0.6, label=f"groove {g}")
    ax.set_xlim(20, fs / 2)
    ax.set_title("Displacement spectrum")
    ax.set_xlabel("Hz")
    ax.legend(fontsize=6, ncol=4)

    ax = axes[2]
    g = max(names, key=lambda k: (len(audio[k]), disp[k][1].std()))
    y = audio[g].astype(np.float32)
    ax.specgram(y, NFFT=2048, Fs=out_fs, noverlap=1792, cmap="magma")
    ax.set_ylim(0, 6000)
    ax.set_title(f"Spectrogram of groove {g} audio")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("Hz")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", default="artifacts/stitched_image.png")
    ap.add_argument("--out", default="audio_out")
    ap.add_argument("--lowpass", type=float, default=8000.0,
                    help="low-pass cutoff in Hz (0 = off); higher keeps more noise")
    ap.add_argument("--no-riaa", action="store_true", help="skip RIAA de-emphasis")
    ap.add_argument("--reverse", action="store_true",
                    help="reverse playback direction (if the scan ran backwards)")
    ap.add_argument("--circumference-mm", type=float, default=RECORD_CIRCUMFERENCE_MM,
                    help="groove circumference at the imaged radius (2*pi*r)")
    ap.add_argument("--fov-mm", type=float, default=CAMERA_FOV_MM,
                    help="camera field of view across 640 px")
    ap.add_argument("--rpm", type=float, default=RPM)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fs = groove_sample_rate(args.circumference_mm, args.rpm, args.fov_mm)
    out_fs = 44100
    print(f"groove sample rate: {fs:,.0f} samples/s")

    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(args.image)
    print(f"image {img.shape[1]} x {img.shape[0]} px -> {img.shape[1] / fs:.3f} s per groove")

    top = band_top(img)
    print("locking onto grooves ...")
    Y0, PI, P, block = comb_track(img, top)
    print("measuring line centres ...")
    grooves = measure_grooves(img, top, Y0, PI, P, block)
    print(f"found {len(grooves)} grooves")
    save_overlay(img, grooves, out / "tracking_overlay.png")

    disp = clean_displacements(grooves, fs)
    audio = {}
    gap = np.zeros(int(0.3 * out_fs), np.int16)
    chain = []
    for i, g in enumerate(sorted(disp)):
        a, d = disp[g]
        y = displacement_to_audio(d, fs, lowpass_hz=args.lowpass,
                                  riaa=not args.no_riaa, out_fs=out_fs,
                                  reverse=args.reverse)
        pcm = to_int16(y, fs=out_fs)
        audio[g] = pcm
        name = out / f"groove_{i:02d}.wav"
        wavfile.write(name, out_fs, pcm)
        print(f"  {name.name}: {len(pcm) / out_fs:.2f} s, "
              f"displacement rms {d.std():.2f} px ({d.std() * args.fov_mm / 0.640:.1f} um)")
        chain += [pcm, gap]
    wavfile.write(out / "all_grooves.wav", out_fs, np.concatenate(chain))
    np.savez_compressed(out / "displacements.npz",
                        **{f"groove_{i:02d}": disp[g][1] for i, g in enumerate(sorted(disp))},
                        fs=fs)
    save_plots(disp, audio, fs, out_fs, out / "analysis.png")
    print(f"done -> {out.resolve()}")


if __name__ == "__main__":
    main()
