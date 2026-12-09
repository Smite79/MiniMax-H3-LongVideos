import json
import os
import time
import wave

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug")


def _plain(x):
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, float):
        return round(x, 3)
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    return str(x)


def active(seed):
    if seed is None or not os.path.isdir(ROOT):
        return False
    try:
        with open(os.path.join(ROOT, "seeds.txt"), encoding="utf-8") as handle:
            lines = handle.read().split()
    except OSError:
        return False
    for line in lines:
        low, _, high = line.partition("-")
        try:
            if int(low) <= seed <= int(high or low):
                return True
        except ValueError:
            continue
    return False


def override(name, seed):
    path = os.path.join(ROOT, name)
    if not active(seed) or not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return handle.read().strip()


class Record:
    def __init__(self, seed):
        self.folder = None
        if active(seed):
            self.folder = os.path.join(ROOT, "%s_seed%d" % (time.strftime("%Y%m%d-%H%M%S"), seed))
            os.makedirs(self.folder, exist_ok=True)

    def __bool__(self):
        return self.folder is not None

    def sound(self, name, wave_, rate):
        if not self:
            return
        data = wave_.detach().float().cpu()
        data = data[0] if data.ndim == 3 else data.reshape(1, -1)
        pcm = (data.clamp(-1, 1) * 32767).round().to(torch.int16).t().contiguous()
        with wave.open(os.path.join(self.folder, name + ".wav"), "wb") as w:
            w.setnchannels(pcm.shape[1])
            w.setsampwidth(2)
            w.setframerate(int(rate))
            w.writeframes(pcm.numpy().tobytes())

    def take(self, name, take, **extra):
        if not self:
            return
        self.sound(name, take.wave, take.rate)
        self.note(name, dict(extra))

    def note(self, name, data):
        if not self:
            return
        with open(os.path.join(self.folder, name + ".json"), "w", encoding="utf-8") as handle:
            json.dump(_plain(data), handle, indent=1)
