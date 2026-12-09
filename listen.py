import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

RATE = 16000
FRAME = 640
HOP = 160
F0_LOW = 70.0
F0_HIGH = 400.0
YIN_LIMIT = 0.2
MAN_TOP = 155.0
WOMAN_BOTTOM = 175.0
QUIET_SHARE = 0.08
QUIET_FLOOR = 0.004
SHORTEST_RUN = 5
TONE_SHARE = 0.4
TONE_SPREAD = 0.022
TONE_SECONDS = 1.0
JUMP = 1.3
RELATIVE_LOW = 0.65
RELATIVE_HIGH = 1.55
MAN_STRICT = 135.0
WOMAN_STRICT = 185.0
REFERENCE_FRAMES = 30
QUIET_TRIGGER = 0.4
EAGER_LIMIT = 0.55
EAGER_SHORTEST = 8
BAND_LOW = 60.0
BAND_HIGH = 1000.0
EAGER_SHARE = 0.03
EAGER_TRIGGER = 0.2
GUARD = 25
LINE_GAP = 100
SHAPE_LOW = 300.0
SHAPE_HIGH = 7000.0
SHAPE_BANDS = 12
SHAPE_SMOOTH = 5
REPEAT_NEAR = 15
REPEAT_FAR = 300
REPEAT_SPAN = 15
BREATH_REPEAT = 0.5
BREATH_EDGE = 2
PATCH_PAD = 0.15
PATCH_JOIN = 0.5


@dataclass
class Voices:
    allowed: tuple = ()
    unknown: bool = False
    talk: float = 0.0
    reason: str = ""
    others: bool = False

    def bands(self):
        if self.unknown or "they" in self.allowed:
            return []
        return [g for g in ("he", "she") if g not in self.allowed]

    def eager(self):
        return not self.unknown and not self.allowed


@dataclass
class Voicing:
    loose: object
    strict: object
    breath: object


def mono_16k(wave, rate):
    import torchaudio.functional as AF
    mono = (wave[0].float().mean(0) if wave.ndim == 3 else wave.float().reshape(-1)).cpu()
    return AF.resample(mono, int(rate), RATE) if int(rate) != RATE else mono


def voice_band(mono):
    mono = mono.float()
    spec = torch.fft.rfft(mono)
    freqs = torch.fft.rfftfreq(mono.shape[0], 1 / RATE).clamp_min(1.0)
    gain = 1 / (1 + (BAND_LOW / freqs) ** 4) / (1 + (freqs / BAND_HIGH) ** 4)
    return torch.fft.irfft(spec * gain, n=mono.shape[0])


def pitch_track(mono, limit=None, share=None):
    limit = YIN_LIMIT if limit is None else limit
    share = QUIET_SHARE if share is None else share
    mono = voice_band(mono)
    tau_max = int(RATE / F0_LOW)
    tau_min = int(RATE / F0_HIGH)
    if mono.shape[0] < FRAME:
        return torch.zeros(0)
    frames = mono.float().unfold(0, FRAME, HOP)
    frames = frames - frames.mean(1, keepdim=True)
    count = frames.shape[0]
    rms = frames.pow(2).mean(1).sqrt()
    span = FRAME - tau_max
    size = 1 << (FRAME + span).bit_length()
    cross = torch.fft.irfft(torch.fft.rfft(frames, size) * torch.conj(torch.fft.rfft(frames[:, :span], size)),
                            size)[:, :tau_max + 1]
    sums = torch.cat([torch.zeros(count, 1), frames.pow(2).cumsum(1)], 1)
    lags = torch.arange(tau_max + 1)
    energy = sums[:, lags + span] - sums[:, lags]
    diff = (energy[:, :1] + energy - 2 * cross).clamp_min(0)
    diff[:, 0] = 0
    norm = torch.ones_like(diff)
    norm[:, 1:] = diff[:, 1:] * lags[1:] / diff[:, 1:].cumsum(1).clamp_min(1e-12)
    below = norm[:, tau_min:] < limit
    found = below.any(1)
    first = below.float().argmax(1) + tau_min
    window = (lags[None] >= first[:, None]) & (lags[None] <= (first.float() * 1.25)[:, None])
    lag = torch.where(window, norm, torch.full_like(norm, float("inf"))).argmin(1).clamp_min(1)
    loud = rms >= max(QUIET_FLOOR, share * float(torch.quantile(rms, 0.95)))
    voiced = found & loud & (norm.gather(1, lag[:, None])[:, 0] < limit)
    return torch.where(voiced, RATE / lag.float(), torch.zeros(count))


def steady_tone(pitches):
    none = torch.zeros_like(pitches, dtype=torch.bool)
    if pitches.numel() < SHORTEST_RUN * 4:
        return none
    ordered = pitches.sort().values
    low = torch.searchsorted(ordered, ordered * (1 - TONE_SPREAD))
    high = torch.searchsorted(ordered, ordered * (1 + TONE_SPREAD), right=True)
    counts = high - low
    best = int(counts.argmax())
    held = int(counts[best])
    if held >= TONE_SHARE * pitches.numel() or held * HOP / RATE >= TONE_SECONDS:
        return (pitches / ordered[best] - 1).abs() <= TONE_SPREAD
    return none


def band(track, sex):
    if sex == "he":
        return (track > 0) & (track < MAN_TOP)
    return track > WOMAN_BOTTOM


def runs(mask, shortest):
    out = torch.zeros_like(mask)
    start = None
    for i, flag in enumerate(mask.tolist() + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= shortest:
                out[start:i] = True
            start = None
    return out


def dilate(mask, width):
    if width <= 0 or not bool(mask.any()):
        return mask.clone()
    kernel = torch.ones(1, 1, 2 * width + 1)
    return F.conv1d(mask.float().view(1, 1, -1), kernel, padding=width).view(-1) > 0


def bridge(mask, gap):
    out = mask.clone()
    marks = torch.nonzero(mask).view(-1).tolist()
    for a, b in zip(marks, marks[1:]):
        if 1 < b - a <= gap:
            out[a:b] = True
    return out


def stretches(track):
    out, start = [], None
    values = track.tolist()
    for i, pitch in enumerate(values + [0.0]):
        if start is None:
            if pitch > 0:
                start = i
            continue
        last = values[i - 1]
        if pitch <= 0 or pitch / last > JUMP or last / pitch > JUMP:
            out.append((start, i))
            start = i if pitch > 0 else None
    return out


def unwanted_frames(track, voices, shortest=SHORTEST_RUN):
    none = torch.zeros(track.numel(), dtype=torch.bool)
    bands = voices.bands() if voices is not None else []
    if not bands or track.numel() == 0:
        return none
    voiced = track > 0
    tone = none.clone()
    if bool(voiced.any()):
        tone[voiced] = steady_tone(track[voiced])
    parts = []
    for a, b in stretches(track):
        pitches = track[a:b][~tone[a:b]]
        if b - a >= shortest and pitches.numel() >= (b - a) / 2:
            parts.append((a, b, float(pitches.median())))
    unwanted, allowed = none.clone(), none.clone()
    if len(bands) == 2:
        for a, b, _ in parts:
            unwanted[a:b] = True
        return unwanted & ~tone
    silent = bands[0]
    if silent == "he":
        clear = track[voiced & ~tone & (track > WOMAN_BOTTOM)]
        cutoff = min(MAN_TOP, RELATIVE_LOW * float(clear.median())) if clear.numel() >= REFERENCE_FRAMES else MAN_STRICT
        is_silent = lambda pitch: pitch < cutoff
    else:
        clear = track[voiced & ~tone & (track < MAN_TOP)]
        cutoff = (max(WOMAN_BOTTOM, RELATIVE_HIGH * float(clear.median())) if clear.numel() >= REFERENCE_FRAMES
                  else WOMAN_STRICT)
        is_silent = lambda pitch: pitch > cutoff
    for a, b, pitch in parts:
        if is_silent(pitch):
            unwanted[a:b] = True
        else:
            allowed[a:b] = True
    span = bridge(allowed, LINE_GAP)
    if voices.talk > 0 and bool(allowed.any()):
        first = int(torch.nonzero(allowed)[0])
        span[first:first + int(voices.talk * RATE / HOP)] = True
    guard = dilate(span, GUARD)
    return unwanted & ~tone & ~guard


def frame_spans(mask):
    out, start = [], None
    for i, on in enumerate(mask.tolist() + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            out.append((start * HOP / RATE, i * HOP / RATE + FRAME / RATE))
            start = None
    return out


def tidy_spans(spans, duration):
    padded = sorted((max(0.0, a - PATCH_PAD), min(duration, b + PATCH_PAD)) for a, b in spans)
    joined = []
    for a, b in padded:
        if joined and a - joined[-1][1] < PATCH_JOIN:
            joined[-1] = (joined[-1][0], max(joined[-1][1], b))
        else:
            joined.append((a, b))
    return [(a, b) for a, b in joined if b - a >= 0.05]


def sound_shape(mono):
    frames = mono.float().unfold(0, FRAME, HOP) * torch.hann_window(FRAME)
    power = torch.fft.rfft(frames).abs().pow(2)
    freqs = torch.fft.rfftfreq(FRAME, 1 / RATE)
    edges = torch.logspace(math.log10(SHAPE_LOW), math.log10(SHAPE_HIGH), SHAPE_BANDS + 1).tolist()
    bands = torch.stack([power[:, (freqs >= a) & (freqs < b)].sum(1) for a, b in zip(edges, edges[1:])], 1)
    level = torch.log(bands + 1e-10)
    shape = level - level.mean(1, keepdim=True)
    return F.avg_pool1d(shape.T.unsqueeze(0), SHAPE_SMOOTH, 1, SHAPE_SMOOTH // 2, count_include_pad=False)[0].T


def repeat_gaps(shape, sounding):
    n = shape.shape[0]
    best = torch.full((n,), float("inf"))
    for lag in range(REPEAT_NEAR, min(REPEAT_FAR, n - 1) + 1):
        gap = (shape[lag:] - shape[:-lag]).pow(2).mean(1).sqrt()
        gap = torch.where(sounding[lag:] & sounding[:-lag], gap, torch.full_like(gap, float("inf")))
        best[:-lag] = torch.minimum(best[:-lag], gap)
        best[lag:] = torch.minimum(best[lag:], gap)
    return best


def breath_frames(mono, strict):
    if mono.shape[0] < FRAME:
        return torch.zeros(0, dtype=torch.bool)
    rms = mono.float().unfold(0, FRAME, HOP).pow(2).mean(1).sqrt()
    sounding = rms >= max(QUIET_FLOOR, EAGER_SHARE * float(torch.quantile(rms, 0.95)))
    gaps = repeat_gaps(sound_shape(mono), sounding)
    gaps = torch.where(sounding & torch.isfinite(gaps), gaps, torch.full_like(gaps, float("nan")))
    padded = F.pad(gaps.view(1, 1, -1), (REPEAT_SPAN, REPEAT_SPAN), value=float("nan")).view(-1)
    typical = padded.unfold(0, 2 * REPEAT_SPAN + 1, 1).nanmedian(1).values
    return sounding & ~dilate(strict > 0, BREATH_EDGE) & (typical < BREATH_REPEAT)


def voicing(mono):
    strict = pitch_track(mono)
    return Voicing(pitch_track(mono, EAGER_LIMIT, EAGER_SHARE), strict, breath_frames(mono, strict))


def unwanted_spans(wave, rate, voices):
    bands = voices.bands() if voices is not None else []
    if not bands:
        return [], []
    mono = mono_16k(wave, rate)
    heard = voicing(mono)
    eager = voices.eager()
    track = heard.loose * ~heard.breath if eager else heard.strict
    unwanted = unwanted_frames(track, voices, EAGER_SHORTEST if eager else SHORTEST_RUN)
    seconds = float(unwanted.sum()) * HOP / RATE
    if seconds < (EAGER_TRIGGER if eager else QUIET_TRIGGER):
        return [], []
    names = " and ".join({"he": "a man's", "she": "a woman's"}[b] for b in bands)
    return tidy_spans(frame_spans(unwanted), mono.shape[0] / RATE), ["%s voice for %.1f s" % (names, seconds)]
