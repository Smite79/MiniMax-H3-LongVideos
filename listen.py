import copy
import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from . import story

MISSING = "You are missing files to run this node, let me get them for you."
AGENT = "H3-LongVideos-model-fetch"
MARK = ".h3-verified.json"
LARGE = 64 * 1024 * 1024
PIECE = 32 * 1024 * 1024
WORKERS = 8
TRIES = 6
PAUSE = 1.0
READ = 1024 * 1024
RATE = 16000
GPU_ROOM = 2.5 * 1024 ** 3
SPOKE_LOGPROB = -1.2
VOICE_LOGPROB = -0.35
MATCH_SHARE = 0.7
RETRIES = 2
SEED_STEP = 100
LATIN_END = 0x024F
CRY_CHARACTERS = set("啊阿哦噢喔嗯呜嗚唔哈呃嘿呀哎哼嘶呼嘤哇咿咦嗷喘噫呐吖嗬哟あぁいぃうぅえぇおぉんっーアァイィウゥエェオォンッはひふへほハヒフヘホ")
ANNOTATION = re.compile(r"\[[^\]]*\]|\([^)]*\)|(?<![\w*])\*(?=[^\s*])[^*]*(?<=[^\s*])\*(?![\w*])|♪+")
STRONG = re.compile(r"(?<![\w*])(\*{2,})(?=[^\s*])([^*]+?)(?<=[^\s*])\1(?![\w*])")
SPEECH_NOTE = re.compile(r"speak|speech|talk|mumbl|murmur|mutter|chatter|babbl|gibberish|foreign|language|inaudible|"
                         r"indistinct|unintelligible|incoherent|vocaliz|conversation|voices", re.I)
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
SUSTAINED = 25
BRIDGE_GAP = 2
PITCH_ANCHOR = 2
VOICE_FADE = 0.02
VOICE_FLOOR = 0.004
VOICE_TOP = 0.08
VOICE_SHARE = 0.5
BAND_LOW = 60.0
BAND_HIGH = 1000.0
EAGER_SHARE = 0.03
EAGER_TRIGGER = 0.2
GUARD = 25
LINE_GAP = 100
UNITS = {w: n for n, w in enumerate(("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                     "fourteen fifteen sixteen seventeen eighteen nineteen").split())}
TENS = {w: 10 * n for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
SCALES = {"thousand": 1000, "million": 1000 ** 2, "billion": 1000 ** 3}
MONEY = {"$": "dollars", "£": "pounds", "€": "euros"}
WORD = r"[^\W_](?:[^\W_]|\*)*(?:['’][^\W_]+)?"
AMOUNT = r"\d+(?:,\d{3})*(?:\.\d+)?(?![^\W_])"
TOKEN = re.compile(r"(?P<money>[$£€])\s?(?P<amount>%s)|(?P<number>%s)(?:\s?(?P<percent>%%))?|(?P<word>%s)"
                   % (AMOUNT, AMOUNT, WORD))
CONTRACTED = {"nt": "not", "ll": "will", "re": "are", "ve": "have", "d": "would", "m": "am", "s": "is"}
PERSONS = {"i", "you", "he", "she", "it", "we", "they", "that", "there", "here", "what", "where", "when", "why", "who",
           "how"}
UNMARKED = {"nt": {"do", "does", "did", "is", "are", "was", "were", "have", "has", "had", "would", "could", "should",
                   "must", "need", "might", "ca", "wo", "sha"},
            "ll": PERSONS, "re": PERSONS, "ve": PERSONS, "d": PERSONS, "m": {"i"},
            "s": {"he", "she", "it", "that", "there", "here", "what", "where", "when", "why", "who", "how", "let"}}
NEGATED = {"ca": "can", "wo": "will", "sha": "shall"}
WHOLE = {"ill", "hell", "shell", "well", "ire", "here", "were", "whore", "id", "shed", "wed", "its", "lets"}
SPOKEN = {"gonna": "going to", "wanna": "want to", "gotta": "got to", "cannot": "can not", "ok": "okay",
          "yeah": "yes", "yep": "yes"}
CRY_JOIN = 0.5
ONSET_SLACK = 0.2
WORD_LONGEST = 1.0
TALK_AFTER = 0.3
PACE_WORDS = 4
FIRST_WORD = 0.8
BEFORE_GAP = 0.1
PATCH_PAD = 0.15
PATCH_JOIN = 0.5
SCRIPT_MARGIN = 0.05
HEARD_SLACK = 0.2
LOCK = threading.Lock()
LOADED = {}


@dataclass(frozen=True)
class Bundle:
    name: str
    repo: str
    revision: str
    folder: str
    files: tuple
    address: str = ""


WHISPER = Bundle(
    name="Whisper large-v3-turbo",
    repo="openai/whisper-large-v3-turbo",
    revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
    folder="whisper-large-v3-turbo",
    files=(
        ("added_tokens.json", 34648, "3c51f66c4c21f9e126970078f11ae77a78c74aee8df606ee9daba86e467108e0"),
        ("config.json", 1256, "c5b526b3e3cd64cd8940dabb45e8ba726629e22d8ed389c29b552f9140daf04a"),
        ("generation_config.json", 3772, "cce11bfe3aaa6ae9e072ea2637caaec8795e68d9b67e655a5af16ee509681a4c"),
        ("merges.txt", 493869, "2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6"),
        ("normalizer.json", 52666, "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd"),
        ("preprocessor_config.json", 340, "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
        ("special_tokens_map.json", 2186, "baea4ea09372eb4fca86b4e4346139fd73cb807d5087e9de0948e971739c3e74"),
        ("tokenizer.json", 2710337, "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd"),
        ("tokenizer_config.json", 282843, "844b642c73a91359722f47b35705f7174686df33d252695d8572cf9ac03a6389"),
        ("vocab.json", 1036558, "e2aa043ef015641d363d8288e7c241c85e36a5c761fb303598e0710233344387"),
        ("model.safetensors", 1617824864, "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1"),
    ),
)


def root():
    import folder_paths
    return os.path.join(folder_paths.models_dir, "H3-LongVideos")


def where(bundle, base=None):
    return os.path.join(base or root(), bundle.folder)


SEPARATOR = Bundle(
    name="HDemucs voice separator",
    repo="",
    revision="",
    folder="hdemucs",
    files=(("hdemucs_high_trained.pt", 334697255, "a004b2790d73ffeaa535db458a1a79b539dfdbafbccc31f275d07e632ebd7816"),),
    address="https://download.pytorch.org/torchaudio/models/",
)


def url(bundle, name):
    if bundle.address:
        return bundle.address + name
    return "https://huggingface.co/%s/resolve/%s/%s" % (bundle.repo, bundle.revision, name)


def verified(folder):
    try:
        with open(os.path.join(folder, MARK), encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def missing(bundle, base=None):
    folder = where(bundle, base)
    marks = verified(folder)
    out = []
    for name, size, sha in bundle.files:
        path = os.path.join(folder, name)
        if marks.get(name) != sha or not os.path.isfile(path) or os.path.getsize(path) != size:
            out.append((name, size, sha))
    return out


def mark(folder, name, sha):
    with LOCK:
        marks = verified(folder)
        marks[name] = sha
        temp = os.path.join(folder, MARK + ".tmp")
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(marks, handle, indent=1)
        os.replace(temp, os.path.join(folder, MARK))


def size_text(count):
    return "%.1f GB" % (count / 1024 ** 3) if count >= 1024 ** 3 else "%.0f MB" % (count / 1024 ** 2)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(READ * 8), b""):
            digest.update(block)
    return digest.hexdigest()


def http_get(address, headers=None, stream=False):
    import requests
    sent = {"User-Agent": AGENT}
    sent.update(headers or {})
    return requests.get(address, headers=sent, stream=stream, timeout=60, allow_redirects=True)


def fetch_small(address, path, size, sha):
    problem = None
    for attempt in range(TRIES):
        try:
            reply = http_get(address)
            if reply.status_code != 200:
                raise IOError("the server answered %d" % reply.status_code)
            data = reply.content
            if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
                raise IOError("%s did not match its checksum" % os.path.basename(path))
            temp = path + ".tmp"
            with open(temp, "wb") as handle:
                handle.write(data)
            os.replace(temp, path)
            return
        except Exception as error:
            problem = error
            time.sleep(PAUSE * attempt)
    raise IOError("could not get %s: %s" % (os.path.basename(path), problem))


def fetch_large(address, path, size, sha, show):
    parts = path + ".parts"
    os.makedirs(parts, exist_ok=True)
    count = math.ceil(size / PIECE)

    def piece(i):
        return os.path.join(parts, "%05d" % i)

    def length(i):
        return min(PIECE, size - i * PIECE)

    todo = [i for i in range(count) if not (os.path.isfile(piece(i)) and os.path.getsize(piece(i)) == length(i))]
    progress = {"done": size - sum(length(i) for i in todo), "shown": -1}
    guard = threading.Lock()

    def report(added):
        with guard:
            progress["done"] += added
            percent = int(progress["done"] * 100 / size)
            if percent != progress["shown"]:
                progress["shown"] = percent
                show("Downloading %s: %d%% of %s" % (os.path.basename(path), percent, size_text(size)))

    def fetch(i):
        start = i * PIECE
        problem = None
        for attempt in range(TRIES):
            try:
                reply = http_get(address, {"Range": "bytes=%d-%d" % (start, start + length(i) - 1)}, stream=True)
                if reply.status_code != 206:
                    raise IOError("the server did not send a range (%d)" % reply.status_code)
                temp = piece(i) + ".tmp"
                with open(temp, "wb") as handle:
                    for block in reply.iter_content(READ):
                        handle.write(block)
                if os.path.getsize(temp) != length(i):
                    raise IOError("piece %d came back short" % i)
                os.replace(temp, piece(i))
                report(length(i))
                return
            except Exception as error:
                problem = error
                time.sleep(PAUSE * attempt)
        raise IOError("piece %d failed: %s" % (i, problem))

    report(0)
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(fetch, todo))
    temp = path + ".tmp"
    digest = hashlib.sha256()
    with open(temp, "wb") as out:
        for i in range(count):
            with open(piece(i), "rb") as handle:
                for block in iter(lambda: handle.read(READ * 8), b""):
                    digest.update(block)
                    out.write(block)
    if digest.hexdigest() != sha:
        os.remove(temp)
        shutil.rmtree(parts, ignore_errors=True)
        raise IOError("%s did not match its checksum, so it was thrown away" % os.path.basename(path))
    os.replace(temp, path)
    shutil.rmtree(parts, ignore_errors=True)


def ensure(bundle, base=None, say=None, show=None):
    say = say or (lambda text, severity="info", life=8000: None)
    show = show or (lambda text: None)
    need = missing(bundle, base)
    if not need:
        return []
    folder = where(bundle, base)
    os.makedirs(folder, exist_ok=True)
    say(MISSING, "info", 10000)
    show(MISSING)
    for name, size, sha in need:
        path = os.path.join(folder, name)
        if os.path.isfile(path) and os.path.getsize(path) == size and sha256_of(path) == sha:
            mark(folder, name, sha)
            continue
        if size >= LARGE:
            fetch_large(url(bundle, name), path, size, sha, show)
        else:
            fetch_small(url(bundle, name), path, size, sha)
        mark(folder, name, sha)
    say("%s is installed." % bundle.name, "success", 6000)
    return [bundle.name]


@dataclass
class Heard:
    text: str
    language: str = ""
    words: list = field(default_factory=list)
    times: list = field(default_factory=list)


@dataclass
class Verdict:
    """passed: the lines were heard as written and nothing else was said. lines_ok: the lines were heard (a shot is
    only made again from scratch when they were not). extra: unscripted words as (word, start, end) in seconds.
    scripted: (start, end) of the words that belong to the lines, which are never touched. marks: (start, end, kind)
    of each word heard, kind 'line' for a word the alignment gave to a line or one heard inside a line, 'extra' for
    an unscripted word, 'other' for the rest."""
    passed: bool
    score: float
    reason: str
    lines_ok: bool = True
    extra: list = field(default_factory=list)
    scripted: list = field(default_factory=list)
    marks: list = field(default_factory=list)


@dataclass
class Voices:
    """Who may make voice sounds in a shot, by sex ('he', 'she', 'they'), who must stay silent, and about how many
    seconds the written lines take (that stretch, from the first word, is never cut)."""
    allowed: tuple = ()
    silent: tuple = ()
    unknown: bool = False
    talk: float = 0.0
    reason: str = ""
    cast: tuple = ()
    others: bool = False

    def bands(self):
        """Voices to listen for: every sex nobody in the shot is allowed to voice, whether or not the paragraph names
        the person (someone carried over from the last shot can still babble)."""
        if self.unknown or "they" in self.allowed:
            return []
        return [g for g in ("he", "she") if g not in self.allowed]

    def eager(self):
        """Nobody may make a sound: listen harder, since any voice at all is wrong."""
        return not self.unknown and not self.allowed


@dataclass
class Take:
    number: int
    video: object
    wave: object
    rate: int
    heard: object = None
    verdict: object = None
    audio: object = None


@dataclass
class Outcome:
    chosen: Take
    takes: list
    checked: bool

    def summary(self):
        if not self.checked:
            return "not checked (Whisper is not available)"
        take = self.chosen
        text = take.heard.text.strip() if take.heard else ""
        heard = "\"%s\"" % story.short(text, 80) if text else "no words"
        if take.verdict.passed:
            return "passed on take %d of %d; heard %s" % (take.number, len(self.takes), heard)
        if take.verdict.lines_ok:
            return "lines right on take %d of %d, but %s; heard %s" % (take.number, len(self.takes),
                                                                       take.verdict.reason, heard)
        return ("no take passed in %d; kept take %d, the closest (%s); heard %s"
                % (len(self.takes), take.number, take.verdict.reason, heard))


def mono_16k(wave, rate):
    """The sound as one channel at 16 kHz on the CPU, from [1, channels, samples] or flat. It is resampled with
    torchaudio's band-limited resampler, so nothing above 8 kHz folds down into the voice band."""
    import torchaudio.functional as AF
    mono = (wave[0].float().mean(0) if wave.ndim == 3 else wave.float().reshape(-1)).cpu()
    return AF.resample(mono, int(rate), RATE) if int(rate) != RATE else mono


class Ears:
    def __init__(self, folder):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.processor = WhisperProcessor.from_pretrained(folder)
        self.model = WhisperForConditionalGeneration.from_pretrained(folder, dtype=torch.float16).eval()
        self.small = None
        config = self.model.generation_config
        self.end = config.eos_token_id
        self.languages = {v: k.strip("<|>") for k, v in config.lang_to_id.items()}

    def device(self):
        try:
            import comfy.model_management
            device = comfy.model_management.get_torch_device()
            if getattr(device, "type", "") != "cuda":
                return None
            room, _ = torch.cuda.mem_get_info(device)
        except Exception:
            return None
        return device if room >= GPU_ROOM else None

    def cpu_model(self):
        if self.small is None:
            model = copy.deepcopy(self.model).float()
            try:
                model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
            except Exception:
                pass
            self.small = model.eval()
        return self.small

    def hear(self, wave, rate):
        """What Whisper heard in a sound: the text, the language, each word with its mean logprob, and each word's
        (start, end) in seconds. Whisper pads every clip to 30 s, so the attention mask is passed along; without it
        the word times can land in the padding, past the end of the sound, where the voice check then finds no voice
        and lets the words go."""
        audio = mono_16k(wave, rate)
        duration = audio.shape[0] / RATE
        extracted = self.processor.feature_extractor(audio.numpy(), sampling_rate=RATE, return_tensors="pt",
                                                     return_attention_mask=True)
        features = extracted.input_features
        mask = extracted.get("attention_mask")
        device = self.device()
        if device is not None:
            model = self.model.to(device)
            features = features.to(device, torch.float16)
        else:
            model = self.cpu_model()
            features = features.float()
        masked = {"attention_mask": mask.to(features.device)} if mask is not None else {}
        try:
            with torch.inference_mode():
                try:
                    out = model.generate(input_features=features, task="transcribe", return_dict_in_generate=True,
                                         output_scores=True, return_token_timestamps=True, **masked)
                except Exception:
                    out = model.generate(input_features=features, task="transcribe", return_dict_in_generate=True,
                                         output_scores=True)
        finally:
            if device is not None:
                self.model.to("cpu")
        pick = (lambda key: out.get(key)) if isinstance(out, dict) else (lambda key: getattr(out, key, None))
        scores = pick("scores")
        steps = len(scores)
        sequence = pick("sequences")[0].tolist()
        stamps = pick("token_timestamps")
        stamps = [min(max(0.0, t), duration) for t in stamps[0].float().tolist()] if stamps is not None else []
        offset = len(sequence) - steps
        generated = sequence[-steps:] if steps else []
        language = next((self.languages[t] for t in sequence[:4] if t in self.languages), "")
        tokenizer = self.processor.tokenizer
        words = []
        for step, token in enumerate(generated):
            if token >= self.end:
                continue
            logprob = float(scores[step][0].float().log_softmax(-1)[token])
            piece = tokenizer.decode([token])
            at = offset + step
            start = stamps[at] if at < len(stamps) else None
            end = stamps[at + 1] if at + 1 < len(stamps) else start
            if piece.startswith(" ") or not words:
                words.append([piece.strip(), [logprob], start, end])
            else:
                words[-1][0] += piece
                words[-1][1].append(logprob)
                words[-1][3] = end
        kept = [w for w in words if w[0].strip()]
        if len(kept) > 1 and kept[0][2] is not None and kept[1][2] is not None and kept[0][2] <= 0.02 \
                and kept[1][2] > FIRST_WORD:
            kept[0][2] = kept[1][2] - FIRST_WORD
        text = tokenizer.decode([t for t in generated if t < self.end]).strip()
        times = [(w[2], w[3]) for w in kept] if stamps else []
        return Heard(text=text, language=language, words=[(w[0], sum(w[1]) / len(w[1])) for w in kept], times=times)

    def rest(self):
        self.model.to("cpu")


class Separator:
    """Splits the voice out of a sound (HDemucs, the four-stem music separator that comes with torchaudio; its
    'vocals' stem is any human voice, whispers included). Runs on the CPU, a second or two per shot, so it never
    competes with H3 for the graphics card."""
    RATE = 44100

    def __init__(self, folder):
        import torchaudio
        model = torchaudio.models.hdemucs_high(sources=["drums", "bass", "other", "vocals"])
        state = torch.load(os.path.join(folder, SEPARATOR.files[0][0]), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        self.model = model.eval()

    def voice(self, wave, rate):
        """The voice in a sound, in the same layout and rate as `wave` ([1, channels, samples] or flat)."""
        import torchaudio.functional as AF
        x = (wave[0] if wave.ndim == 3 else wave.reshape(1, -1)).detach().float().cpu()
        channels, n = x.shape
        stereo = x if channels == 2 else x.mean(0, keepdim=True).repeat(2, 1)
        wide = AF.resample(stereo, int(rate), self.RATE) if int(rate) != self.RATE else stereo
        ref = wide.mean(0)
        std = ref.std() + 1e-8
        with torch.inference_mode():
            voice = self.model(((wide - ref.mean()) / std).unsqueeze(0))[0][3] * std
        voice = AF.resample(voice, self.RATE, int(rate)) if int(rate) != self.RATE else voice
        voice = F.pad(voice, (0, max(0, n - voice.shape[-1])))[:, :n]
        if channels != 2:
            voice = voice.mean(0, keepdim=True).repeat(channels, 1)
        voice = voice.to(wave.device, wave.dtype)
        return voice.unsqueeze(0) if wave.ndim == 3 else voice.reshape(wave.shape)


def remove_voice(wave, rate, spans, separator, fade=VOICE_FADE):
    """The sound with the voice taken out inside `spans` (seconds), fading in and out over `fade` inside each span;
    everything else (steps, cloth, the room, the rest of the voice) stays exactly as it was. There is no fade where a
    span starts or ends with the sound itself."""
    voice = separator.voice(wave, rate)
    n = wave.shape[-1]
    gain = torch.zeros(n)
    ramp = max(1, int(fade * rate))
    for a, b in spans:
        ia, ib = max(0, int(a * rate)), min(n, int(b * rate))
        if ib - ia < 2:
            continue
        edge = min(ramp, (ib - ia) // 2)
        piece = torch.ones(ib - ia)
        if ia > 0:
            piece[:edge] = torch.linspace(0, 1, edge)
        if ib < n:
            piece[ib - ia - edge:] = torch.linspace(1, 0, edge)
        gain[ia:ib] = torch.maximum(gain[ia:ib], piece)
    gain = gain.to(wave.device, wave.dtype)
    return wave - voice * gain


SEPARATORS = {}


def separator(folder):
    if folder not in SEPARATORS:
        SEPARATORS[folder] = Separator(folder)
    return SEPARATORS[folder]


def ears(folder):
    if folder not in LOADED:
        LOADED[folder] = Ears(folder)
    return LOADED[folder]


def plain(text):
    """The text with its notes ('[music]', '(sighs)', '*sighs*', '♪') and its bold marks ('**Stop**') turned into
    spaces, one for each character, so every word keeps its place in the text. The asterisks of a note or of bold
    stand outside the words they wrap; asterisks inside or at the end of a word are letters Whisper hid ('f***ing')
    and stay with the word."""
    text = STRONG.sub(lambda m: " " * len(m.group(1)) + m.group(2) + " " * len(m.group(1)), text or "")
    return ANNOTATION.sub(lambda m: " " * len(m.group(0)), text)


def foreign(text):
    return sum(1 for c in text if c.isalpha() and ord(c) > LATIN_END and c not in CRY_CHARACTERS) >= 2


def opened(stem, tail, marked):
    """A contraction cut into stem and tail ('wo', 'nt'; 'she', 's') as the words it stands for (will, not; she, is),
    or None when it is not one. With its apostrophe written (`marked`) any stem goes, except that a tail 's only
    opens after the words in UNMARKED['s'] ("John's" stays one word); without it only the stems in UNMARKED do."""
    if not stem or tail not in CONTRACTED:
        return None
    if (not marked or tail == "s") and stem not in UNMARKED[tail]:
        return None
    if (stem, tail) == ("let", "s"):
        return ["let", "us"]
    return [NEGATED.get(stem, stem) if tail == "nt" else stem, CONTRACTED[tail]]


def normal_words(word):
    """One written word as the plain words it stands for, the same way for the script and for what Whisper heard, so
    the two line up however either of them spells it: a contraction is opened up ("I'll" -> i, will; "won't" ->
    will, not; "who's" -> who, is), also when written without its apostrophe ("dont") unless that spelling is a word
    of its own (WHOLE: "were", "its", "ill"), and spoken forms are written out ("gonna" -> going, to)."""
    word = word.lower().replace("’", "'")
    stem, mark, tail = word.rpartition("'")
    if mark:
        if tail == "t" and stem.endswith("n"):
            stem, tail = stem[:-1], "nt"
        found = opened(stem, tail, True)
    else:
        found = None if word in WHOLE else next(
            filter(None, (opened(word[:-len(end)], end, False) for end in CONTRACTED if word.endswith(end))), None)
    if found:
        return found
    word = word.replace("'", "")
    return SPOKEN.get(word, word).split()


def number_at(words, i):
    """Where the number words that start at words[i] end, and the number they make; (i, None) when words[i] is not
    a number word. Words are (word, start, end)."""
    total = part = 0
    last = ceiling = None
    j = i
    while j < len(words):
        word = words[j][0]
        after = words[j + 1][0] if j + 1 < len(words) else ""
        if word in UNITS and (last in (None, "hundred", "scale") or last == "tens" and 0 < UNITS[word] < 10):
            part, last = part + UNITS[word], "unit"
        elif word in TENS and last in (None, "hundred", "scale"):
            part, last = part + TENS[word], "tens"
        elif word == "hundred" and last in (None, "unit", "tens") and part < 100:
            part, last = (part or 1) * 100, "hundred"
        elif word in SCALES and last != "scale" and (ceiling is None or SCALES[word] < ceiling):
            total, part, last, ceiling = total + (part or 1) * SCALES[word], 0, "scale", SCALES[word]
        elif not (word == "and" and last in ("hundred", "scale") and (after in UNITS or after in TENS)):
            break
        j += 1
    return j, (total + part if j > i else None)


def numbers(words):
    """Runs of number words as one number in digits, the way Whisper mostly writes them: twenty, one -> 21; one,
    hundred, and, five -> 105; two, thousand -> 2000. Numbers said one after another stay apart (three, thirty ->
    3, 30; one, two -> 1, 2). Takes and gives (word, start, end)."""
    out, i = [], 0
    while i < len(words):
        j, value = number_at(words, i)
        out.append((str(value), words[i][1], words[j - 1][2]) if j > i else words[i])
        i = max(j, i + 1)
    return out


def spoken(text):
    """The words of a text as (word, start, end), start and end being where the word stands in the text: notes left
    out, each word in its plain form (normal_words), amounts as they are said ('$25' -> 25, dollars; '25%' -> 25,
    percent; '1,000' -> 1000; '2.5' -> 2, point, 5) and number words as digits (numbers)."""
    out = []
    for m in TOKEN.finditer(plain(text)):
        if m.group("word"):
            said = normal_words(m.group("word"))
        else:
            whole, point, part = (m.group("amount") or m.group("number")).replace(",", "").partition(".")
            said = [whole] + (["point", part] if point else [])
            said += [MONEY[m.group("money")]] if m.group("money") else ["percent"] if m.group("percent") else []
        out += [(w, m.start(), m.end()) for w in said]
    return numbers(out)


def words_of(text):
    """The words of a text in their plain form, as spoken() finds them."""
    return [w for w, _, _ in spoken(text)]


def is_cry(word):
    if all(c in CRY_CHARACTERS for c in word):
        return True
    if len(word) == 1 and word.isalpha() and word.isascii() and word != "i":
        return True
    return bool(story.CRY.match(word))


def heard_words(heard):
    """What Whisper heard as (word, logprob, start, end), notes in brackets left out; and the notes that say a voice
    was there ('(mumbling)') as (note, start, end). Notes and words are found in the whole text, so a note that runs
    over several of Whisper's words is one note, and a bracket or an asterisk that never closes hides nothing. A word
    has the times of the Whisper words it was written in and the mean of their logprobs. Times are None when Whisper
    gave none."""
    pieces = list(heard.words) if heard.words else [(heard.text or "", 0.0)]
    times = [heard.times[i] if heard.words and i < len(heard.times) else (None, None) for i in range(len(pieces))]
    text, ends = "", []
    for chunk, _ in pieces:
        text += (" " if text else "") + chunk
        ends.append(len(text))

    def piece(at):
        return next(i for i, end in enumerate(ends) if at < end)

    out = []
    for word, begin, finish in spoken(text):
        first, last = piece(begin), piece(finish - 1)
        logprob = sum(p[1] for p in pieces[first:last + 1]) / (last + 1 - first)
        out.append((word, logprob, times[first][0], times[last][1]))
    notes = [(m.group(0), times[piece(m.start())][0], times[piece(m.end() - 1)][1])
             for m in ANNOTATION.finditer(text) if SPEECH_NOTE.search(m.group(0))]
    return out, notes


def same_letter(x, y):
    return x == y or "*" in (x, y)


def close(a, b):
    """Whether a heard word is the script word: the same letter for letter, an asterisk standing for any one letter
    ('f***' is 'fuck', as Whisper hides swearing), or, in words of five letters or more that start alike, one letter
    added, dropped or changed (Whisper mishearing a name)."""
    if len(a) == len(b) and all(same_letter(x, y) for x, y in zip(a, b)):
        return True
    if min(len(a), len(b)) < 5 or abs(len(a) - len(b)) > 1 or not same_letter(a[0], b[0]):
        return False
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (not same_letter(ca, cb))))
        previous = row
    return previous[-1] <= 1


def align(lines, said):
    """Line the heard words up with the script (fewest changes). Returns how many words of each line were heard, and
    a label per heard word: ('match', line), ('sub', line) for a script word heard differently, or ('extra', None)."""
    flat = [(i, w) for i, line in enumerate(lines) for w in line]
    words = [s[0] for s in said]
    n, m = len(flat), len(words)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for a in range(n + 1):
        cost[a][m] = n - a
    for b in range(m + 1):
        cost[n][b] = m - b
    for a in range(n - 1, -1, -1):
        for b in range(m - 1, -1, -1):
            cost[a][b] = min(cost[a + 1][b + 1] + (0 if close(flat[a][1], words[b]) else 1), cost[a + 1][b] + 1,
                             cost[a][b + 1] + 1)
    matched, labels = [0] * len(lines), [("extra", None)] * m
    a = b = 0
    while a < n and b < m:
        same = close(flat[a][1], words[b])
        if same and cost[a][b] == cost[a + 1][b + 1]:
            labels[b] = ("match", flat[a][0])
            matched[flat[a][0]] += 1
            a, b = a + 1, b + 1
        elif not same and cost[a][b] == cost[a + 1][b + 1] + 1:
            labels[b] = ("sub", flat[a][0])
            a, b = a + 1, b + 1
        elif cost[a][b] == cost[a][b + 1] + 1:
            b += 1
        else:
            a += 1
    return matched, labels


def confident(heard):
    if not heard.words:
        return plain(heard.text)
    return " ".join(w for w, logprob in heard.words if logprob > SPOKE_LOGPROB)


def at(seconds):
    return "" if seconds is None else " (%.1f s)" % seconds


def judge(heard, lines):
    """Were the lines heard as written, and was anything else said? Every word outside the lines counts, whoever says
    it ('Oh fuck' from someone with no lines, or added by the speaker before or after her line). Words heard inside a
    line that differ from the script are taken as Whisper mishearing, not as extra speech."""
    said, notes = heard_words(heard)
    cries = [s for s in said if is_cry(s[0])]
    said = [s for s in said if not is_cry(s[0])]
    expected = [e for e in ([w for w in words_of(line) if not is_cry(w)] for line in lines) if e]
    extra = [(note, start, end) for note, start, end in notes]
    verdict, aligned = judge_words(said, expected, extra, lines)
    if verdict.extra:
        verdict.extra = with_cries(verdict.extra, cries, verdict.scripted)
        if verdict.lines_ok:
            head = "words where nobody speaks" if not expected else "%d unscripted word(s)" % len(verdict.extra)
            verdict.reason = "%s: %s" % (head, ", ".join(w + at(s) for w, s, _ in verdict.extra[:8]))
    flagged = {(w, s) for w, s, _ in verdict.extra}
    marks = [(s, e, "extra") for w, s, e in verdict.extra if s is not None]
    for (w, _, s, e), mine in zip(said + cries, aligned + [False] * len(cries)):
        if s is not None and (w, s) not in flagged:
            inside = mine or any(a <= s < b for a, b in verdict.scripted)
            marks.append((s, e, "line" if inside else "other"))
    verdict.marks = sorted(marks, key=lambda m: m[0])
    return verdict


def with_cries(extra, cries, scripted):
    """A cry right next to an unscripted word is part of the same outburst ('Oh' in 'Oh fuck'), so it goes too."""
    out = list(extra)
    for word, _, start, end in cries:
        if start is None or any(a <= start and end <= b for a, b in scripted):
            continue
        if any(s is not None and start - CRY_JOIN <= (e or s) and s <= (end or start) + CRY_JOIN for _, s, e in extra):
            out.append((word, start, end))
    return sorted(out, key=lambda x: (x[1] is None, x[1] or 0.0))


def repeated(said, labels):
    """Which unscripted words repeat what was just said ('so tired tired today', 'go home, go home'): a word next to
    the same word, or a run of unscripted words matching the words right before or right after it."""
    words = [s[0] for s in said]
    out = [False] * len(words)
    i = 0
    while i < len(words):
        if labels[i][0] != "extra":
            i += 1
            continue
        j = i
        while j < len(words) and labels[j][0] == "extra":
            j += 1
        run = words[i:j]
        k = len(run)
        if words[max(0, i - k):i] == run or words[j:j + k] == run:
            out[i:j] = [True] * k
        for n in range(i, j):
            if (n > 0 and words[n - 1] == words[n]) or (n + 1 < len(words) and words[n + 1] == words[n]):
                out[n] = True
        i = j
    return out


def judge_words(said, expected, extra, lines):
    """The verdict on the words heard (cries left out) against the words each line expects, and for each heard word
    whether the alignment gave it to a line."""
    if not expected:
        if any(logprob > VOICE_LOGPROB for _, logprob, _, _ in said):
            extra += [(w, s, e) for w, _, s, e in said]
        else:
            extra += [(w, s, e) for w, logprob, s, e in said if logprob > SPOKE_LOGPROB]
        if extra:
            verdict = Verdict(False, -float(len(extra)), "words where nobody speaks: %s" % ", ".join(
                w + at(s) for w, s, _ in extra[:8]), True, extra, [])
        else:
            verdict = Verdict(True, 0.0, "no words where nobody speaks", True, [], [])
        return verdict, [False] * len(said)
    matched, labels = align(expected, said)
    shares = [m / len(e) for m, e in zip(matched, expected)]
    total = sum(len(e) for e in expected)
    lines_ok = all(s >= MATCH_SHARE for s in shares)
    spans = {}
    for (w, logprob, start, end), (kind, line) in zip(said, labels):
        if kind != "extra" and start is not None:
            a, b = spans.get(line, (start, end))
            spans[line] = (min(a, start), max(b, end))
    scripted = sorted(spans.values())
    again = repeated(said, labels)
    stutter = []
    for (w, logprob, start, end), (kind, _), twice in zip(said, labels, again):
        if kind != "extra" or logprob <= SPOKE_LOGPROB:
            continue
        inside = start is not None and any(a <= start and end <= b for a, b in scripted)
        if inside and twice:
            stutter.append(w)
        elif not inside:
            extra.append((w, start, end))
    score = sum(shares) / len(shares) - (len(extra) + len(stutter)) / max(1, total)
    if not lines_ok:
        verdict = Verdict(False, score, "only %d%% of a line was heard" % int(min(shares) * 100), False, extra,
                          scripted)
    elif stutter:
        verdict = Verdict(False, score, "words said twice inside a line: %s" % " ".join(stutter[:8]), False, extra,
                          scripted)
    elif extra:
        verdict = Verdict(False, score, "%d unscripted word(s): %s" % (
            len(extra), ", ".join(w + at(s) for w, s, _ in extra[:8])), True, extra, scripted)
    else:
        verdict = Verdict(True, score, "the lines were heard as written", True, [], scripted)
    return verdict, [kind != "extra" for kind, _ in labels]


def voice_band(mono):
    """Keep the range voices live in (about 60-1000 Hz), dropping the hiss and rumble that hide a quiet voice."""
    mono = mono.float()
    spec = torch.fft.rfft(mono)
    freqs = torch.fft.rfftfreq(mono.shape[0], 1 / RATE).clamp_min(1.0)
    gain = 1 / (1 + (BAND_LOW / freqs) ** 4) / (1 + (freqs / BAND_HIGH) ** 4)
    return torch.fft.irfft(spec * gain, n=mono.shape[0])


def pitch_track(mono, limit=None, share=None):
    """Pitch (Hz, 0 where there is no voice) every 10 ms, by the YIN method. A higher `limit` also takes weak,
    breathy voicing such as mumbling; a lower `share` also takes quieter sounds."""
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
    """Frames belonging to one steady tone (a hum, a motor), which is not a voice: the densest narrow pitch band,
    when it holds a large share of the frames or a long stretch of time."""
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
    """Only the runs of True that last at least `shortest` frames."""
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


def pitch_frames(track, sex):
    """Frames of a man's ('he') or a woman's ('she') voice, leaving out steady tones and blips."""
    keep = band(track, sex)
    if bool(keep.any()):
        keep = keep.clone()
        picked = keep.clone()
        keep[picked] = ~steady_tone(track[picked])
    return runs(keep, SHORTEST_RUN)


def voice_seconds(mono):
    """Seconds of a man's voice and of a woman's voice in the audio, by pitch."""
    track = pitch_track(mono)
    return {sex: float(pitch_frames(track, sex).sum()) * HOP / RATE for sex in ("he", "she")}


def stretches(track):
    """Runs of voiced frames, split where the pitch jumps (a change of speaker)."""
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
    """Frames of voice from people who should stay silent, and the guard kept around voices that may speak.
    Each stretch of voice is judged by its typical pitch against the voice that is allowed to speak, so a woman's
    falling phrase ends are not taken for a man, nor a man's rising ones for a woman."""
    none = torch.zeros(track.numel(), dtype=torch.bool)
    bands = voices.bands() if voices is not None else []
    if not bands or track.numel() == 0:
        return none, none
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
        return unwanted & ~tone, none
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
    return unwanted & ~tone & ~guard, guard


def frame_spans(mask):
    """Runs of True frames as (start, end) seconds."""
    out, start = [], None
    for i, on in enumerate(mask.tolist() + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            out.append((start * HOP / RATE, i * HOP / RATE + FRAME / RATE))
            start = None
    return out


def tidy_spans(spans, keep, duration):
    """Pad, join and clip the stretches to remake, and cut the protected ones (the scripted words) out of them."""
    padded = sorted((max(0.0, a - PATCH_PAD), min(duration, b + PATCH_PAD)) for a, b in spans)
    joined = []
    for a, b in padded:
        if joined and a - joined[-1][1] < PATCH_JOIN:
            joined[-1] = (joined[-1][0], max(joined[-1][1], b))
        else:
            joined.append((a, b))
    for ka, kb in keep:
        cut = []
        for a, b in joined:
            if kb <= a or ka >= b:
                cut.append((a, b))
                continue
            if a < ka:
                cut.append((a, ka))
            if kb < b:
                cut.append((kb, b))
        joined = cut
    return [(a, b) for a, b in joined if b - a >= 0.05]


def voice_frames(wave, rate, separator):
    """The frames (10 ms, as the pitch track) where the voice split out by `separator` carries the sound: loud
    enough to hear and most of what is there. Whispers count; clinks, pours and room noise do not."""
    m = mono_16k(wave, rate)
    if m.shape[0] < FRAME:
        return torch.zeros(0, dtype=torch.bool)
    v = mono_16k(separator.voice(wave, rate), rate)
    fv = v.unfold(0, FRAME, HOP).pow(2).mean(1).sqrt()
    fm = m.unfold(0, FRAME, HOP).pow(2).mean(1).sqrt()
    floor = max(VOICE_FLOOR, VOICE_TOP * float(fm.quantile(0.95)))
    return (fv >= floor) & (fv >= VOICE_SHARE * fm)


def real_voice(mono, loose, voiced, vocal=None):
    """The frames that are surely a voice: a clear pitch (the strict tracker), loose voicing that goes on for a
    while (mumbling), or, given `vocal` (from voice_frames), the separated voice (whispers). The loose tracker alone
    also takes clinks, taps and pours as short bursts of 'voice', and Whisper, given those, makes up words for them
    ('Thank you.'), which are then not babble at all."""
    strict = pitch_track(mono)
    sure = torch.zeros(loose.numel(), dtype=torch.bool)
    n = min(strict.numel(), loose.numel())
    sure[:n] = (strict[:n] > 0) & voiced[:n]
    for a, b in stretches(loose * voiced):
        if b - a >= SUSTAINED:
            sure[a:b] = True
    bridged = voiced.clone()
    for a, b in stretches((~voiced).float()):
        if b - a <= BRIDGE_GAP and a > 0 and b < bridged.numel():
            bridged[a:b] = True
    for a, b in stretches(bridged.float()):
        if b - a >= SUSTAINED and int((strict[a:min(b, n)] > 0).sum()) >= PITCH_ANCHOR:
            sure[a:b] |= voiced[a:b]
    if vocal is not None:
        k = min(vocal.numel(), sure.numel())
        sure[:k] |= vocal[:k]
    return sure


def outside_lines(verdict):
    """Whisper times of the unscripted words heard before the first scripted word or after the last one. Words
    inside the lines are left out: there an 'unscripted' word is as likely Whisper mishearing a line as babble, and
    the lines are never touched."""
    marks = list(verdict.marks) if verdict is not None else []
    lines = [i for i, m in enumerate(marks) if m[2] == "line"]
    if not lines:
        return []
    return [(s, e) for i, (s, e, kind) in enumerate(marks) if kind == "extra" and (i < lines[0] or i > lines[-1])]


def heard_extras(times, is_voice):
    """Of unscripted words' Whisper times, (start, end), those where there is really a voice: run straight on from a
    line ('...love it. Yeah.'), such a word sits in the same stretch of voice as the line, and only Whisper's timing
    tells them apart."""
    out = []
    for s, e in times:
        if s is None:
            continue
        e = e if e is not None and e > s else s + WORD_LONGEST
        if is_voice(s, e):
            out.append((s, e))
    return out


def unwanted_spans(wave, rate, voices, verdict=None, quiet_before=False, forced=(), vocal=None):
    """Stretches of the sound, as (start, end) seconds, to make again because someone is heard who should not be:
    voices found by pitch from people with no lines, unscripted words Whisper heard (only where a voice is really
    there; Whisper's guesses over silence are left alone), and, with quiet_before, any voice at all before the first
    line, the speaker's own included. `forced` are (words, start, end) runs always taken, voice found or not: the
    video model reading its own prompt out. The scripted words are never inside a stretch. Returns the stretches and
    what was found, for the report."""
    mono = mono_16k(wave, rate)
    duration = mono.shape[0] / RATE
    found, why = [], []
    loose = pitch_track(mono, EAGER_LIMIT, EAGER_SHARE)
    voiced = loose > 0
    if bool(voiced.any()):
        voiced[voiced.clone()] = ~steady_tone(loose[voiced])
    times = torch.arange(loose.numel()) * HOP / RATE
    sure = real_voice(mono, loose, voiced, vocal)

    def is_voice(a, b):
        return int((sure & (times >= a) & (times < b)).sum()) >= SHORTEST_RUN

    owned = voice_owners(loose * voiced, verdict.marks if verdict else [])
    taken = [(a, b) for a, b, kind in owned if kind == "extra" and is_voice(a, b)]
    keep = [(a, b) for a, b, kind in owned if kind == "line"] or list(verdict.scripted if verdict else [])
    keep = [piece for a, b in keep for piece in cut_out((max(0.0, a - SCRIPT_MARGIN), b + SCRIPT_MARGIN), taken)]
    keep = [piece for a, b in keep for piece in cut_out((a, b), heard_extras(outside_lines(verdict), is_voice))]
    protected = torch.zeros(loose.numel(), dtype=torch.bool)
    for a, b in keep:
        protected |= (times >= a) & (times < b)
    found += taken
    lines = [a for a, _, kind in owned if kind == "line"]
    if quiet_before and lines:
        first = min(lines)
        early = [(a * HOP / RATE, b * HOP / RATE + FRAME / RATE) for a, b in stretches(loose * sure)
                 if b - a >= 3 and b * HOP / RATE + FRAME / RATE <= first - BEFORE_GAP]
        if sum(b - a for a, b in early) >= TALK_AFTER:
            found += early
            why.append("talk before the first line (%.1f-%.1f s)" % (early[0][0], early[-1][1]))
    if voices is not None and voices.bands():
        eager = voices.eager()
        track = loose if eager else pitch_track(mono)
        unwanted, _ = unwanted_frames(track, voices, EAGER_SHORTEST if eager else SHORTEST_RUN)
        unwanted &= ~protected
        seconds = float(unwanted.sum()) * HOP / RATE
        if seconds >= (EAGER_TRIGGER if eager else QUIET_TRIGGER):
            pieces = frame_spans(unwanted)
            found += pieces
            names = " and ".join({"he": "a man's", "she": "a woman's"}[b] for b in voices.bands())
            why.append("%s voice for %.1f s" % (names, seconds))
    for words, start, end in forced:
        found.append((start, end if end is not None else start + WORD_LONGEST))
        why.append("prompt words \"%s\" at %.1f s" % (words, start))
    for word, start, end in (verdict.extra if verdict else []):
        if start is None or any(fa <= start <= (fb if fb is not None else fa + WORD_LONGEST) for _, fa, fb in forced):
            continue
        near = (times >= start - HEARD_SLACK) & (times < (end or start) + HEARD_SLACK) & ~protected
        heard = torch.nonzero(sure & near).view(-1)
        if heard.numel() >= SHORTEST_RUN:
            a, b = float(times[heard[0]]), float(times[heard[-1]]) + FRAME / RATE
            mine = [(sa, sb) for sa, sb in taken if sb > start - HEARD_SLACK and sa < (end or start) + HEARD_SLACK]
            if mine:
                a = min(a, min(sa for sa, _ in mine))
            found.append((a, b))
            why.append("\"%s\" at %.1f s" % (word, a))
    return tidy_spans(found, keep, duration), why


def cut_out(span, holes):
    pieces = [span]
    for ha, hb in holes:
        pieces = [p for a, b in pieces for p in ((a, min(b, ha)), (max(a, hb), b)) if p[1] - p[0] > 0]
    return pieces


def clean_track(wave, rate):
    loose = pitch_track(mono_16k(wave, rate), EAGER_LIMIT, EAGER_SHARE)
    voiced = loose > 0
    if bool(voiced.any()):
        voiced[voiced.clone()] = ~steady_tone(loose[voiced])
    return loose * voiced


def line_pace(wave, rate, verdict, gap=0.3):
    """How fast the lines were actually spoken in a take, in words a second (from the first scripted word to the
    last, less the pauses between lines), or None when there is too little to tell."""
    if verdict is None or not verdict.lines_ok:
        return None
    words = sum(1 for _, _, kind in verdict.marks if kind == "line")
    owned = [(a, b) for a, b, kind in voice_owners(clean_track(wave, rate), verdict.marks) if kind == "line"]
    if words < PACE_WORDS or not owned:
        return None
    seconds = max(b for _, b in owned) - min(a for a, _ in owned) - gap * max(0, len(verdict.scripted) - 1)
    return words / seconds if seconds > 0.5 else None


def talk_after_lines(wave, rate, verdict, by_pitch=True, vocal=None):
    """When H3 keeps talking after the last scripted word (filling the rest of the shot): (end of the last scripted
    word, start of the talk after it) in seconds, else None. Talk is an unscripted word Whisper heard, or, with
    by_pitch (nobody in the shot has a described sound like a moan), any voice at all."""
    if verdict is None or not verdict.lines_ok or not any(kind == "line" for _, _, kind in verdict.marks):
        return None
    mono = mono_16k(wave, rate)
    loose = pitch_track(mono, EAGER_LIMIT, EAGER_SHARE)
    voiced = loose > 0
    if bool(voiced.any()):
        voiced[voiced.clone()] = ~steady_tone(loose[voiced])
    owned = voice_owners(loose * voiced, verdict.marks)
    sure = real_voice(mono, loose, voiced, vocal)
    track = loose * sure
    owned = [(a, b, kind) for a, b, kind in owned
             if kind != "extra" or int(sure[int(a * RATE / HOP):int(b * RATE / HOP) + 1].sum()) >= SHORTEST_RUN]
    lines = [b for _, b, kind in owned if kind == "line"]
    if lines:
        end = max(lines)
    else:
        end = max(min(e if e is not None and e > s else s + WORD_LONGEST, s + WORD_LONGEST)
                  for s, e, kind in verdict.marks if kind == "line")
    marks = list(verdict.marks)
    last = max(i for i, m in enumerate(marks) if m[2] == "line")
    times = torch.arange(sure.numel()) * HOP / RATE
    run_on = [s for s, _ in heard_extras([(s, e) for s, e, k in marks[last + 1:] if k == "extra"],
                                         lambda a, b: int((sure & (times >= a) & (times < b)).sum()) >= SHORTEST_RUN)]
    if run_on:
        end = min(end, max(marks[last][0], run_on[0]))
    later = [a for a, _, kind in owned if kind == "extra" and a >= end - SCRIPT_MARGIN] + run_on[:1]
    if by_pitch:
        rest = [(a * HOP / RATE, (b - a) * HOP / RATE) for a, b in stretches(track) if a * HOP / RATE > end]
        if sum(length for _, length in rest) >= TALK_AFTER:
            later.append(rest[0][0])
    return (end, min(later)) if later else None


def voice_owners(track, marks):
    """Each stretch of voice with the word Whisper heard being said when it began, as (start, end, kind): Whisper
    gives when each word starts (often a little late) but not when it ends, so the voice itself sets the edges."""
    out = []
    if not marks:
        return out
    for a, b in stretches(track):
        if b - a < 3:
            continue
        start, end = a * HOP / RATE, b * HOP / RATE + FRAME / RATE
        owner = None
        for s, e, kind in marks:
            if s > start + ONSET_SLACK:
                break
            last = min(e if e is not None and e > s else s + WORD_LONGEST, s + WORD_LONGEST)
            if start < last:
                owner = kind
        if owner is not None:
            out.append((start, end, owner))
    return out


def settle(first, hear, lines, again, retries=RETRIES):
    takes = []
    take = first
    for step in range(retries + 1):
        if step:
            take = again(step + 1, step * SEED_STEP)
        take.heard = hear(take.wave, take.rate)
        take.verdict = judge(take.heard, lines)
        takes.append(take)
        if take.verdict.lines_ok:
            return Outcome(take, takes, True)
    return Outcome(max(takes, key=lambda t: t.verdict.score), takes, True)


def unchecked(first):
    return Outcome(first, [first], False)
