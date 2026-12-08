import math
import re
import time
from dataclasses import dataclass, field, replace

import torch
import torch.nn.functional as F

from . import debug
from . import listen
from . import prompts
from . import story
from . import timing

FPS = 24
AUDIO_RATE = 40
SHORTEST = 2.0
LONGEST = 15.0
TALK_RATE = 2.6
LINE_RATE = TALK_RATE
LINE_PAD = 0.3
PLAN_RATE = 2.8
PACE_LOW = 2.2
PACE_HIGH = 4.5
BETWEEN_LINES = 0.3
DIALOGUE_SHORTEST = 1.5
SILENT_SHORTEST = 3.0
SETTLE = 1.0
LEAD_IN = 0.3
LINE_TAIL = 0.5
ROOM_SLACK = 0.25
TRIM_LEAST = 0.15
GRID = 32
NATIVE = 1.03
SMALLEST_SIDE = 256
FIRST_FRAME = "first frame"
RATIOS = {"16:9": (16, 9), "9:16": (9, 16), "4:3": (4, 3), "3:4": (3, 4), "3:2": (3, 2), "2:3": (2, 3), "1:1": (1, 1),
          "21:9": (21, 9), "9:21": (9, 21)}
CHOICES = list(RATIOS) + [FIRST_FRAME]
INSET_SEED = 1000
LEAD_SEED = 2000
LEAD_SECONDS = 2.0
SKIP_SECONDS = 1.0
LOOKS_LIKE = 0.6
LEAD_TRIES = 3
LIKENESS_GRID = 24
TAIL_SECONDS = 3.0
TAIL_MARGIN = 0.2
TAIL_RISE = 12
TAIL_RUN = 3
TAIL_TRIES = 2
TAIL_SEED = 3000
TAIL_LEAD = 0.1
PATCH_SEED = 4000
PORTRAIT_SEED = 5000
PORTRAIT_SECONDS = 2.0
PORTRAIT_RATIO = (9, 16)
PORTRAIT_STEP = 3
PATCH_TRIES = 3
SILENT_PATCH_TRIES = 1
REMOVE_PASSES = 2
TOKEN_FRAMES = (1, 4, 4, 4, 4)
TAIL_STRONG = 0.8
TAIL_GAP = 3
OPENING_SECONDS = 1.0
WORK_SIDE = 192
SMALLER = (0.8, 0.65)
FLAT = 1e-3
LOOK_BACK = 6
STEP_BACK_GAIN = 1.06
SAMPLE_FRAMES = 12
COLOR_STRENGTH = 0.5
RAISE_LIMIT = 0.10
CALM_LIMIT = 0.40
SAT_SLACK = 1.05
SHIFT_LIMIT = 0.05
CLIP_DARK = 0.01
CLIP_BRIGHT = 0.99
BURN_CLIP = 0.08
BURN_SAT = 0.5
SOFTER = 0.75
SHARPEN_LIMIT = 0.35
FACE_SPREAD = 1.7
FACE_LONGEST = 512
FACE_FILLS = 0.6
INSET_MARGIN = 0.03
INSET_BORDER = 2
LUMA = torch.tensor([0.299, 0.587, 0.114])
LAPLACE = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).reshape(1, 1, 3, 3)
GAUSS = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
TOAST_EVENT = "h3longvideos.toast"
OTHER_VOICES = re.compile(r"\b(?:radio|tv|television|telly|crowd|chatter|announcer|music|song|singing|sings|sang|choir|"
                          r"voices|podcast|phone call|on the phone|speakerphone|voicemail|intercom|loudspeaker)\b", re.I)
PLACES = ("top-left", "top-center", "top-right", "center", "bottom-left", "bottom-center", "bottom-right")
FONTS = {"Arial": "arial.ttf", "Arial Bold": "arialbd.ttf", "Segoe UI": "segoeui.ttf", "Segoe UI Bold": "segoeuib.ttf",
         "Impact": "impact.ttf", "Georgia": "georgia.ttf", "Times New Roman": "times.ttf", "Courier New": "cour.ttf",
         "Verdana": "verdana.ttf", "Calibri": "calibri.ttf", "DejaVu Sans": "DejaVuSans.ttf"}


@dataclass
class Request:
    model: object
    clip: object
    vae: object
    audio_vae: object
    prompt: str
    anchor: str = ""
    character_memory: str = ""
    megapixels: float = NATIVE
    aspect: str = "16:9"
    longest: float = 8.0
    seed: int = 0
    steps: int = 8
    cfg: float = 1.0
    sampler: str = "euler"
    scheduler: str = "simple"
    pictures: list = field(default_factory=list)
    place_picture: object = None
    first_frame: object = None
    node_id: object = None


@dataclass
class Settings:
    steps: int
    cfg: float
    sampler: str
    scheduler: str


@dataclass
class Planned:
    shot: object
    facts: object
    written: object
    frames: int
    fresh: bool


@dataclass
class Opening:
    frame: object
    index: int
    likeness: float
    tries: int
    passed: bool


@dataclass
class Look:
    mean: object
    std: object
    sharp: float
    sat: float = 0.0
    clip: float = 0.0


@dataclass
class ShotRecord:
    number: int
    made: int
    kept: int
    chained: bool
    present: list
    off: list
    speakers: list
    gagged: list
    view: str
    sound: str
    took: float
    back: int
    color: bool
    sharpen: float
    inset: bool
    pictures: list
    inside: list
    opening: str = ""
    inset_opening: str = ""
    hushed: str = ""
    ending: str = ""
    trimmed: str = ""
    restart: str = ""


@dataclass
class Report:
    width: int = 0
    height: int = 0
    canvas: str = ""
    pictures: str = ""
    hearing: str = ""
    notes: list = field(default_factory=list)
    shots: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    downloads: list = field(default_factory=list)


def whole(value):
    return int(math.floor(value + 0.5))


def snap(frames):
    return 17 * max(0, whole((frames - 5) / 17)) + 5


def frames_for(seconds):
    return max(snap(SHORTEST * FPS), snap(seconds * FPS))


def longest_frames(seconds):
    return frames_for(min(LONGEST, max(SHORTEST, seconds)))


def video_latent_length(frames):
    return 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2


def audio_latent_length(frames):
    return whole(frames / FPS * AUDIO_RATE)


def samples_for(frames, rate):
    return whole(frames * rate / FPS)


def word_count(text):
    return len(re.findall(r"[\w']+", text or ""))


def talk_seconds(lines, pace=PLAN_RATE):
    return sum(word_count(line) for line in lines) / pace + BETWEEN_LINES * (len(lines) - 1)


def needed_seconds(shot, written, pace=PLAN_RATE):
    """How long the shot's action and lines take to play out (timing.py gives each action its time: a nod is quick,
    a walk across the room is not). With lines: a moment's lead-in, the action before the first line, the lines at
    the speaking pace with any action between them, the action after the last line and a short tail. Without
    lines: the action with a little room at each end. Spare time beyond this is what H3 fills with talk nobody
    wrote, so the shot gets the time its action needs and no more."""
    before, between, after = timing.parts(shot.text, written.spoken)
    if not written.spoken:
        return max(SILENT_SHORTEST, before + SETTLE)
    lines = [line.words for line in written.spoken]
    return LEAD_IN + before + talk_seconds(lines, pace) + between + after + LINE_TAIL


def frames_of(shot, written, longest, pace=PLAN_RATE):
    if shot.seconds:
        return frames_for(min(LONGEST, max(SHORTEST, shot.seconds)))
    wanted = needed_seconds(shot, written, pace)
    if not written.spoken:
        return min(frames_for(wanted), longest_frames(longest))
    least = (wanted - LINE_TAIL + TRIM_LEAST) * FPS
    frames = 17 * max(0, int((wanted * FPS - 5) // 17)) + 5
    if frames < least:
        frames += 17
    return min(max(frames, snap(DIALOGUE_SHORTEST * FPS)), longest_frames(longest))


def action_after(item):
    """Seconds of action written after the shot's last spoken line (Mia nods, Jon waves)."""
    return timing.parts(item.shot.text, item.written.spoken)[2] if item.written.spoken else 0.0


def snap_side(value):
    return max(SMALLEST_SIDE, whole(value / GRID) * GRID)


def canvas_size(megapixels, ratio):
    w, h = ratio
    area = megapixels * 1e6
    width = math.sqrt(area * w / h)
    return snap_side(width), snap_side(area / width)


def choose_canvas(megapixels, aspect, first_frame, notes):
    if aspect == FIRST_FRAME:
        if first_frame is None:
            notes.append("aspect ratio is 'first frame' but no first frame is connected, so 16:9 was used")
            ratio, shape = RATIOS["16:9"], "16:9"
        else:
            ratio = (first_frame.shape[2], first_frame.shape[1])
            shape = "the first frame's shape (%dx%d)" % ratio
    else:
        ratio, shape = RATIOS.get(aspect, RATIOS["16:9"]), aspect
    width, height = canvas_size(megapixels, ratio)
    return width, height, shape


def first_picture(image):
    return None if image is None else image[:1, :, :, :3]


def resize(image, width, height):
    if image.shape[1] == height and image.shape[2] == width:
        return image[..., :3]
    samples = image[..., :3].movedim(-1, 1).float()
    samples = F.interpolate(samples, size=(height, width), mode="bicubic", antialias=True, align_corners=False)
    return samples.movedim(1, -1).clamp(0, 1)


def fit_reference(image, width, height):
    h, w = image.shape[1], image.shape[2]
    scale = min(1.0, math.sqrt((width * height) / (w * h)))
    tw = max(GRID, whole(w * scale / GRID) * GRID)
    th = max(GRID, whole(h * scale / GRID) * GRID)
    return resize(image[:1], tw, th)


def face_crop(image):
    if image is None:
        return None
    try:
        import cv2
    except ImportError:
        return None
    pixels = (image[0, :, :, :3].clamp(0, 1).cpu().numpy() * 255).astype("uint8")
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        return None
    least = max(24, min(gray.shape) // 12)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(least, least))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    height, width = gray.shape
    if w >= width * FACE_FILLS or h >= height * FACE_FILLS:
        return None
    side = min(int(max(w, h) * FACE_SPREAD), width, height)
    x0 = min(max(0, int(x + w / 2 - side / 2)), width - side)
    y0 = min(max(0, int(y + h / 2 - side / 2)), height - side)
    crop = image[:1, y0:y0 + side, x0:x0 + side, :3]
    if side > FACE_LONGEST:
        crop = resize(crop, FACE_LONGEST, FACE_LONGEST)
    return crop


def with_values(conditioning, values):
    return [[c[0], dict(c[1], **values)] for c in conditioning]


def sampler_seed(seed):
    """A seed the sampler can take: the run's seed plus a shot's, try's or picture's step, wrapped into 64 bits, so a
    seed typed near the top of the seed box still works for every later shot and try."""
    return seed % (1 << 64)


def comfy_sample(model, positive, negative, video_shape, audio_shape, settings, seed):
    import comfy.model_management
    import comfy.nested_tensor
    import nodes
    device = comfy.model_management.intermediate_device()
    packed = comfy.nested_tensor.NestedTensor((torch.zeros(video_shape, device=device),
                                               torch.zeros(audio_shape, device=device)))
    out = nodes.common_ksampler(model, sampler_seed(seed), settings.steps, settings.cfg, settings.sampler,
                                settings.scheduler, positive, negative, {"samples": packed})[0]["samples"]
    video, audio = out.unbind()[:2]
    return video, audio


def comfy_sample_patch(model, positive, negative, video, audio, video_mask, audio_mask, settings, seed):
    """Make a take again only where the masks are 1, picture and sound together; everything else is handed to H3 as
    it was made and kept exactly."""
    import comfy.model_management
    import comfy.nested_tensor
    import nodes
    device = comfy.model_management.intermediate_device()
    packed = comfy.nested_tensor.NestedTensor((video.to(device=device, dtype=torch.float32),
                                               audio.to(device=device, dtype=torch.float32)))
    mask = comfy.nested_tensor.NestedTensor((video_mask.to(device), audio_mask.to(device)))
    out = nodes.common_ksampler(model, sampler_seed(seed), settings.steps, settings.cfg, settings.sampler,
                                settings.scheduler, positive, negative, {"samples": packed, "noise_mask": mask})[0][
        "samples"]
    video, audio = out.unbind()[:2]
    return video, audio


def latent_starts(count):
    """Picture frame each video latent starts at (H3 packs 1, 4, 4, 4, 4 frames per latent), plus the end."""
    starts = [0]
    for k in range(count):
        starts.append(starts[-1] + TOKEN_FRAMES[k % len(TOKEN_FRAMES)])
    return starts


def patch_masks(video_shape, audio_shape, spans, audio_spans=None):
    """Masks that are 1 over the stretches to make again: video latents touching a stretch (never the first, the
    frame the shot opens on) and audio latents inside it."""
    count = video_shape[2]
    starts = latent_starts(count)
    video = torch.zeros([1, 1] + list(video_shape[2:]))
    for a, b in spans:
        for k in range(1, count):
            if starts[k + 1] > a * FPS and starts[k] < b * FPS:
                video[:, :, k] = 1.0
    audio = torch.zeros([1, 1] + list(audio_shape[2:]))
    length = audio_shape[-1]
    for a, b in (spans if audio_spans is None else audio_spans):
        audio[..., max(0, int(math.floor(a * AUDIO_RATE))):min(length, int(math.ceil(b * AUDIO_RATE)))] = 1.0
    return video, audio


class H3:
    def __init__(self, model, clip, vae, audio_vae, width, height, sampler=None, patcher=None):
        self.model = model
        self.clip = clip
        self.vae = vae
        self.audio_vae = audio_vae
        self.width = width
        self.height = height
        self.sampler = sampler or comfy_sample
        self.patcher = patcher or comfy_sample_patch
        self.references = {}

    def reference(self, picture):
        key = id(picture)
        if key not in self.references:
            sized = fit_reference(picture, self.width, self.height)
            self.references[key] = (picture, sized, self.vae.encode(sized))
        return self.references[key][1:]

    def text(self, words, pictures=()):
        items, blocks = [], []
        for picture in pictures:
            sized, latent = self.reference(picture)
            items.append({"type": "image", "data": sized})
            blocks.append({"kind": "image", "latent_h": sized.shape[1] // 16, "latent_w": sized.shape[2] // 16,
                           "latent": latent})
        tokens = self.clip.tokenize(words, minimax_ref_items=items) if items else self.clip.tokenize(words)
        conditioning = self.clip.encode_from_tokens_scheduled(tokens)
        return with_values(conditioning, {"minimax_refs": blocks}) if blocks else conditioning

    def keyframe(self, conditioning, image):
        frame = resize(image[:1], self.width, self.height).clamp(0, 1)
        return with_values(conditioning, {"minimax_keyframes": [{"resolved_frame_index": 0,
                                                                  "latent": self.vae.encode(frame)}]})

    def sample(self, positive, negative, frames, settings, seed):
        video_shape = [1, 24, video_latent_length(frames), self.height // 16, self.width // 16]
        audio_shape = [1, 32, 2, audio_latent_length(frames)]
        return self.sampler(self.model, positive, negative, video_shape, audio_shape, settings, seed)

    def sample_patch(self, positive, negative, settings, seed, take, spans, audio_spans=None):
        """Make `take` again only over `spans` (seconds), picture and sound together; returns new latents."""
        video_mask, audio_mask = patch_masks(take.video.shape, take.audio.shape, spans, audio_spans)
        return self.patcher(self.model, positive, negative, take.video, take.audio, video_mask, audio_mask, settings,
                            seed)

    def video(self, latent):
        images = self.vae.decode(latent)
        if images.ndim == 5:
            images = images.reshape(-1, *images.shape[-3:])
        return images[..., :3].float().clamp(0, 1).cpu()

    def audio(self, latent):
        wave = self.audio_vae.decode(latent).movedim(-1, 1).float()
        loud = torch.std(wave, dim=[1, 2], keepdim=True) * 5.0
        loud[loud < 1.0] = 1.0
        rate = getattr(self.audio_vae, "audio_sample_rate_output", getattr(self.audio_vae, "audio_sample_rate", 32000))
        return (wave / loud).cpu(), int(rate)


def luma(frames):
    return (frames[..., :3] * LUMA.to(frames.device)).sum(-1)


def sharpness(frames):
    y = luma(frames).unsqueeze(1).float()
    edges = F.conv2d(y, LAPLACE.to(y.device), padding=1)[..., 1:-1, 1:-1]
    return edges.flatten(1).var(dim=1).cpu()


def gray(images, size=LIKENESS_GRID):
    return F.interpolate(luma(images).unsqueeze(1).float(), size=(size, size), mode="area").flatten(1).cpu()


def correlation(seen, shown):
    a = seen - seen.mean(1, keepdim=True)
    b = shown - shown.mean(1, keepdim=True)
    na = a.norm(dim=1, keepdim=True)
    nb = b.norm(dim=1, keepdim=True)
    out = (a @ b.T) / (na * nb.T).clamp_min(1e-8)
    flat = FLAT * LIKENESS_GRID
    return out * (na > flat).float() * (nb.T > flat).float()


def fits(frame_h, frame_w, picture_h, picture_w):
    whole_frame = (0, frame_h, 0, frame_w)
    whole_picture = (0, picture_h, 0, picture_w)
    boxes = [(whole_frame, whole_picture)]
    frame_aspect, picture_aspect = frame_w / frame_h, picture_w / picture_h
    if picture_aspect > frame_aspect:
        cw = max(1, whole(picture_h * frame_aspect))
        cover = (0, picture_h, (picture_w - cw) // 2, (picture_w - cw) // 2 + cw)
        bh = max(1, whole(frame_w / picture_aspect))
        contain = ((frame_h - bh) // 2, (frame_h - bh) // 2 + bh, 0, frame_w)
    else:
        ch = max(1, whole(picture_w / frame_aspect))
        cover = ((picture_h - ch) // 2, (picture_h - ch) // 2 + ch, 0, picture_w)
        bw = max(1, whole(frame_h * picture_aspect))
        contain = (0, frame_h, (frame_w - bw) // 2, (frame_w - bw) // 2 + bw)
    boxes.append((whole_frame, cover))
    boxes.append((contain, whole_picture))
    return boxes


def likeness(frames, pictures):
    best = torch.zeros(frames.shape[0])
    height, width = frames.shape[1], frames.shape[2]
    for picture in pictures:
        for fb, pb in fits(height, width, picture.shape[1], picture.shape[2]):
            seen = gray(frames[:, fb[0]:fb[1], fb[2]:fb[3]])
            shown = gray(picture[:1, pb[0]:pb[1], pb[2]:pb[3]])
            best = torch.maximum(best, correlation(seen, shown)[:, 0])
    return best


def choose_frame(frames, pictures, skip):
    offset = skip if frames.shape[0] > skip else 0
    pool = frames[offset:]
    scores = likeness(pool, pictures)
    sharp = sharpness(pool)
    passing = scores < LOOKS_LIKE
    if bool(passing.any()):
        index = int(torch.where(passing, sharp, torch.full_like(sharp, -1.0)).argmax())
        return offset + index, float(scores[index]), True
    index = int(scores.argmin())
    return offset + index, float(scores[index]), False


def lead_in(h3, positive, negative, settings, seed, pictures, check):
    length = frames_for(LEAD_SECONDS)
    skip = whole(SKIP_SECONDS * FPS)
    best = None
    for attempt in range(LEAD_TRIES):
        check()
        video, _ = h3.sample(positive, negative, length, settings, seed + LEAD_SEED + attempt * 100)
        frames = h3.video(video)
        index, score, passed = choose_frame(frames, pictures, skip)
        found = Opening(frames[index:index + 1].clone(), index, score, attempt + 1, passed)
        if passed:
            return found
        if best is None or score < best.likeness:
            best = found
    return best


def picture_boxes(frame_h, frame_w, picture_h, picture_w):
    """The fits likeness uses, plus the whole picture shown smaller in the middle of the frame."""
    boxes = fits(frame_h, frame_w, picture_h, picture_w)
    (y0, y1, x0, x1), whole_picture = boxes[2]
    for s in SMALLER:
        h, w = max(1, whole((y1 - y0) * s)), max(1, whole((x1 - x0) * s))
        top, left = whole((y0 + y1 - h) / 2), whole((x0 + x1 - w) / 2)
        boxes.append(((top, top + h, left, left + w), whole_picture))
    return boxes


def reference_scores(frames, pictures, chunk=24):
    """How much each frame looks like the closest reference picture: filling the frame, cropped, letterboxed or shown
    smaller in the middle. Frames are shrunk once per chunk, so long full-size shots stay quick."""
    count, height, width = frames.shape[0], frames.shape[1], frames.shape[2]
    scale = min(1.0, WORK_SIDE / max(height, width))
    wh, ww = max(1, whole(height * scale)), max(1, whole(width * scale))
    plan = []
    for picture in pictures:
        for fb, pb in picture_boxes(height, width, picture.shape[1], picture.shape[2]):
            y0, x0 = min(wh - 1, int(fb[0] * wh / height)), min(ww - 1, int(fb[2] * ww / width))
            y1, x1 = max(y0 + 1, whole(fb[1] * wh / height)), max(x0 + 1, whole(fb[3] * ww / width))
            plan.append(((y0, y1, x0, x1), gray(picture[:1, pb[0]:pb[1], pb[2]:pb[3]])))
    best = torch.zeros(count)
    for a in range(0, count, chunk):
        small = F.interpolate(luma(frames[a:a + chunk]).unsqueeze(1).float(), size=(wh, ww), mode="area")
        for (y0, y1, x0, x1), shown in plan:
            seen = F.interpolate(small[..., y0:y1, x0:x1], size=(LIKENESS_GRID, LIKENESS_GRID), mode="area")
            best[a:a + chunk] = torch.maximum(best[a:a + chunk], correlation(seen.flatten(1).cpu(), shown)[:, 0])
    return best


def end_check(frames, pictures, seconds=TAIL_SECONDS):
    """Where H3 cut, faded or zoomed to one of the reference pictures at the end of a shot (like the product shot at
    the end of an advert), however long it holds it. Returns (first frame to drop or None, closest a frame in the
    last seconds came to a picture, how alike the opening was). Measured against the shot's own opening, so a scene
    that looks like a picture all along is left alone; a slow change only counts when the shot ends on a near-copy."""
    count = frames.shape[0]
    if not pictures or count < 8:
        return None, None, None
    scores = reference_scores(frames, pictures)
    opening = max(4, min(count // 4, whole(OPENING_SECONDS * FPS)))
    base = float(scores[:opening].median())
    late = max(opening, count - whole(seconds * FPS))
    closest = float(scores[late:].max())
    over = (scores >= max(LOOKS_LIKE, base + TAIL_MARGIN)).tolist()
    runs, i = [], 0
    while i < count:
        if not over[i]:
            i += 1
            continue
        j = i
        while j < count and over[j]:
            j += 1
        if runs and i - runs[-1][1] <= TAIL_GAP:
            runs[-1][1] = j
        else:
            runs.append([i, j])
        i = j
    for i, j in runs:
        ends = j == count
        if i < opening or not (ends or (j - i >= TAIL_RUN and i >= late)):
            continue
        level = float(scores[i:j].median())
        quarter, three_quarters = base + (level - base) * 0.25, base + (level - base) * 0.75
        top = i
        while top < j - 1 and float(scores[top]) < three_quarters:
            top += 1
        foot = top
        while foot > opening and float(scores[foot - 1]) >= quarter:
            foot -= 1
        sudden = top - foot <= TAIL_RISE
        if not (sudden or (ends and float(scores[i:j].max()) >= TAIL_STRONG)):
            continue
        start, floor = foot, max(opening, foot - TAIL_RISE)
        while start > floor and float(scores[start - 1]) >= base + TAIL_MARGIN / 2:
            start -= 1
        return start, closest, base
    return None, closest, base


def picture_tail(frames, pictures, seconds=TAIL_SECONDS):
    return end_check(frames, pictures, seconds)[0]


def heard_again(take, hear, lines, keep, before):
    """A remade take's own hearing, so every check after it judges the sound it has now: what Whisper hears in it and
    the verdict on that, with the words scripted before (`keep`) still counted as scripted. Without ears it keeps
    `before`'s hearing."""
    if hear is None:
        take.heard, take.verdict = before.heard, before.verdict
        return take
    take.heard = hear(take.wave, take.rate)
    take.verdict = listen.judge(take.heard, lines)
    take.verdict.scripted = sorted(set(keep) | set(take.verdict.scripted))
    return take


def clean_ending(h3, chosen, frames, pictures, positive, blank, settings, seed, host, label, hear, lines):
    """While the shot ends on a reference picture, make just its end again, picture and sound together (the scripted
    words keep their sound), so everything before stays exactly as made; if every try still does it, cut the shot
    just before the picture shows. `frames` may already be cut short (see trim_after_lines): a remade take is looked
    at, and kept, only that far. A remade take is heard again (see heard_again), since its end sounds new. Returns
    take, frames and a note."""
    bad, closest, base = end_check(frames, pictures)
    if closest is None:
        return chosen, frames, ""
    if bad is None:
        return chosen, frames, ("end check: ends on the scene (closest a late frame came to a reference picture %.2f, "
                                "the opening %.2f)" % (closest, base))
    keep = chosen.verdict.scripted if chosen.verdict is not None else []
    length = frames.shape[0]
    end = length / FPS
    best, best_frames, best_bad = chosen, frames, bad
    for attempt in range(TAIL_TRIES):
        host.check()
        host.status("%s: the shot ended on a reference picture; making the end again from %.1f s, picture and sound "
                    "together (try %d of %d)" % (label, best_bad / FPS, attempt + 1, TAIL_TRIES))
        tail = [(max(0.0, best_bad / FPS - TAIL_LEAD), end + 1.0)]
        video, audio = h3.sample_patch(positive, blank, settings, seed + TAIL_SEED + attempt * listen.SEED_STEP, best,
                                       tail, listen.tidy_spans(tail, keep, end + 1.0))
        wave, rate = h3.audio(audio)
        remade = listen.Take(number=chosen.number, video=video, wave=wave, rate=rate, audio=audio)
        made = h3.video(video)[:length]
        found = picture_tail(made, pictures)
        if found is None:
            return heard_again(remade, hear, lines, keep, chosen), made, (
                "the take ended on a reference picture, so the end (from %.1f s) was made again, picture and sound "
                "together (%d tr%s)" % (tail[0][0], attempt + 1, "y" if attempt == 0 else "ies"))
        if found > best_bad:
            best, best_frames, best_bad = remade, made, found
    cut = length - best_bad
    if best is not chosen:
        best = heard_again(best, hear, lines, keep, chosen)
    return best, best_frames[:best_bad], ("every take ended on a reference picture, so the last %d frame(s) (%.1f s, "
                                          "picture and sound) were cut off" % (cut, cut / FPS))


def opening_note(found):
    if found is None:
        return ""
    if found.passed:
        return "opened on frame %d of a lead-in (try %d, likeness %.2f)" % (found.index, found.tries, found.likeness)
    return ("every lead-in frame still looked like a reference picture after %d tries, so the shot opened on the least "
            "alike one (likeness %.2f)" % (found.tries, found.likeness))


def handoff(frames, look_back=LOOK_BACK):
    last = frames.shape[0] - 1
    low = max(0, last - look_back + 1)
    sharp = sharpness(frames[low:])
    best = last
    for i in range(last - 1, low - 1, -1):
        if sharp[i - low] > sharp[best - low] * STEP_BACK_GAIN:
            best = i
    return best


def sample_frames(frames):
    count = frames.shape[0]
    picks = torch.linspace(0, count - 1, min(SAMPLE_FRAMES, count)).round().long()
    return frames[picks]


def saturation(pixels):
    return float((pixels.max(-1).values - pixels.min(-1).values).mean())


def measure(frames):
    picked = sample_frames(frames).float().clamp(0, 1)
    pixels = picked.reshape(-1, picked.shape[-1])[:, :3]
    clipped = float(((pixels <= CLIP_DARK).all(-1) | (pixels >= CLIP_BRIGHT).all(-1)).float().mean())
    return Look(mean=pixels.mean(0).cpu(), std=pixels.std(0).cpu(), sharp=float(sharpness(picked).mean()),
                sat=saturation(pixels), clip=clipped)


def match_color(frames, reference, look):
    """Pull a shot's colour back toward shot 1. Extra contrast and saturation are taken out all the way (up to
    CALM_LIMIT), since each shot starts from the last one's final frame and an overdone look builds up shot after
    shot into burn-in; a flatter shot is only lifted a little (up to RAISE_LIMIT)."""
    ratio = reference.std / look.std.clamp_min(1e-4)
    gain = 1.0 + torch.where(ratio >= 1.0, ((ratio - 1.0) * COLOR_STRENGTH).clamp(0.0, RAISE_LIMIT),
                             (ratio - 1.0).clamp(-CALM_LIMIT, 0.0))
    shift = ((reference.mean - look.mean) * COLOR_STRENGTH).clamp(-SHIFT_LIMIT, SHIFT_LIMIT)
    mean = look.mean
    sample = sample_frames(frames).float().clamp(0, 1)[..., :3]
    sample = ((sample - mean) * gain + mean + shift).clamp(0, 1)
    vivid = saturation(sample.reshape(-1, 3))
    calm = min(1.0, max(1.0 - CALM_LIMIT, reference.sat / vivid)) if vivid > reference.sat * SAT_SLACK else 1.0
    if float((gain - 1.0).abs().max()) < 0.01 and float(shift.abs().max()) < 0.004 and calm > 0.99:
        return frames.clamp(0, 1), False
    out = (frames - mean.to(frames.device)) * gain.to(frames.device) + mean.to(frames.device) + shift.to(frames.device)
    if calm < 0.99:
        grey = (out * LUMA.to(out.device)).sum(-1, keepdim=True)
        out = grey + (out - grey) * calm
    return out.clamp(0, 1), True


def burn_note(look):
    """A word when shot 1 itself already looks overdone, since every later shot is matched to it."""
    if look.clip < BURN_CLIP and look.sat < BURN_SAT:
        return ""
    return ("shot 1 already looks overdone (%.0f%% of the picture is pure black or pure white, colour strength %.2f); "
            "every later shot is matched to shot 1, so if the video looks burnt or too contrasty, lower the LoRA "
            "strength or the CFG" % (look.clip * 100, look.sat))


def blur(frames):
    samples = frames.movedim(-1, 1).float()
    channels = samples.shape[1]
    kernel = GAUSS.to(samples.device)
    across = kernel.reshape(1, 1, 1, 5).repeat(channels, 1, 1, 1)
    down = kernel.reshape(1, 1, 5, 1).repeat(channels, 1, 1, 1)
    samples = F.conv2d(F.pad(samples, (2, 2, 0, 0), mode="replicate"), across, groups=channels)
    samples = F.conv2d(F.pad(samples, (0, 0, 2, 2), mode="replicate"), down, groups=channels)
    return samples.movedim(1, -1)


def match_sharpness(frames, reference, look, chunk=16):
    if look.sharp <= 0 or look.sharp >= reference.sharp * SOFTER:
        return frames, 0.0
    amount = min(SHARPEN_LIMIT, math.sqrt(reference.sharp / look.sharp) - 1.0)
    if amount <= 0.01:
        return frames, 0.0
    parts = []
    for i in range(0, frames.shape[0], chunk):
        piece = frames[i:i + chunk].float()
        parts.append((piece + amount * (piece - blur(piece))).clamp(0, 1))
    return torch.cat(parts, dim=0), amount


def inset_size(width, height):
    return max(64, whole(width / 3 / GRID) * GRID), max(64, whole(height / 3 / GRID) * GRID)


def inset_place(width, height, w, h, corner):
    margin = whole(min(width, height) * INSET_MARGIN)
    x = margin if "left" in corner else width - w - margin
    y = margin if "top" in corner else height - h - margin
    return x, y


def paste(frames, small, corner):
    count, height, width = frames.shape[0], frames.shape[1], frames.shape[2]
    h, w = small.shape[1], small.shape[2]
    x, y = inset_place(width, height, w, h, corner)
    out = frames.clone()
    b = INSET_BORDER
    out[:, max(0, y - b):min(height, y + h + b), max(0, x - b):min(width, x + w + b), :] = 1.0
    picks = torch.arange(count).clamp(max=small.shape[0] - 1)
    out[:, y:y + h, x:x + w, :] = small[picks].to(out.dtype)
    return out


def fit_samples(wave, count):
    have = wave.shape[-1]
    if have >= count:
        return wave[..., :count]
    return torch.cat([wave, wave.new_zeros(*wave.shape[:-1], count - have)], dim=-1)


def font_for(name, px):
    from PIL import ImageFont
    for candidate in (FONTS.get(name, name), "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, px)
        except OSError:
            continue
    return ImageFont.load_default(size=px)


def wrap(draw, text, font, limit, outline):
    lines = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        current = ""
        for word in words:
            trial = (current + " " + word).strip()
            box = draw.textbbox((0, 0), trial, font=font, stroke_width=outline)
            if box[2] - box[0] <= limit or not current:
                current = trial
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return "\n".join(lines)


def text_layer(width, height, text, place, size, margin, outline, font_name):
    from PIL import Image, ImageDraw
    px = max(8, whole(height * size / 100.0))
    font = font_for(font_name, px)
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    align = "left" if place.endswith("left") else ("right" if place.endswith("right") else "center")
    body = wrap(draw, text, font, width * 0.9, outline)
    box = draw.multiline_textbbox((0, 0), body, font=font, stroke_width=outline, align=align)
    tw, th = box[2] - box[0], box[3] - box[1]
    edge = whole(height * margin / 100.0)
    if place.endswith("left"):
        x = edge
    elif place.endswith("right"):
        x = width - tw - edge
    else:
        x = (width - tw) // 2
    if place.startswith("top"):
        y = edge
    elif place.startswith("bottom"):
        y = height - th - edge
    else:
        y = (height - th) // 2
    draw.multiline_text((x - box[0], y - box[1]), body, font=font, fill=(255, 255, 255, 255), stroke_width=outline,
                        stroke_fill=(0, 0, 0, 255), align=align)
    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(height, width, 4).float() / 255.0
    return pixels[..., :3], pixels[..., 3:]


def strengths(count, start, end, fade, opacity):
    out = []
    for i in range(count):
        t = i / FPS
        if t < start or t >= end:
            out.append(0.0)
            continue
        level = 1.0
        if fade > 0:
            level = min(level, (t - start) / fade, (end - t) / fade)
        out.append(max(0.0, min(1.0, level)) * opacity)
    return out


def overlay(images, marks, margin, outline, font_name):
    out = images.clone()
    count, height, width = out.shape[0], out.shape[1], out.shape[2]
    for text, place, size, levels in marks:
        if not text.strip() or not any(levels):
            continue
        color, alpha = text_layer(width, height, text, place, size, margin, outline, font_name)
        color, alpha = color.to(out.device), alpha.to(out.device)
        for level in sorted(set(levels)):
            if level <= 0:
                continue
            picks = [i for i in range(count) if levels[i] == level]
            a = alpha * level
            out[picks] = out[picks] * (1 - a) + color * a
    return out


class Host:
    def __init__(self, node_id=None):
        self.node_id = node_id

    def check(self):
        import comfy.model_management
        comfy.model_management.throw_exception_if_processing_interrupted()

    def server(self):
        try:
            from server import PromptServer
            return PromptServer.instance
        except Exception:
            return None

    def status(self, text):
        server = self.server()
        if server is not None and self.node_id is not None:
            server.send_progress_text(text, self.node_id)

    def toast(self, text, severity="info", life=8000):
        server = self.server()
        if server is not None:
            server.send_sync(TOAST_EVENT, {"text": text, "severity": severity, "life": life})


def picture_slots(pictures, cast):
    owners = {p.slot: "%s (person)" % p.name for p in cast.everyone if p.picture is not None}
    owners.update({t.slot: ("the logo on %s's %s" % (t.owner.name, t.garment)) if t.logo and t.owner else
                   "%s (item)" % t.name for t in cast.things if t.picture is not None})
    found = []
    for number, picture in enumerate(pictures, 1):
        if picture is None:
            continue
        if number in owners:
            found.append("picture_%d is %s" % (number, owners[number]))
        else:
            found.append("picture_%d is connected but no character memory line goes with it, so it is not used" % number)
    for entry in cast.entries:
        numbers = [entry.tag] + [c[2] for c in entry.carried] + [l[1] for l in entry.logos]
        for number in numbers:
            if number and (number > len(pictures) or pictures[number - 1] is None):
                found.append("%s names picture %d, but nothing is connected to picture_%d" % (entry.name, number, number))
    return "; ".join(found)


def names(people):
    return ", ".join(p.name for p in people) or "nobody"


def join_names(words):
    words = list(words) or ["someone"]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def shot_line(r):
    parts = ["Shot %d: %.1f s (%d frames made, %d kept)" % (r.number, r.made / FPS, r.made, r.kept)]
    parts.append(r.restart or ("continues from the last frame" if r.chained else "opens fresh"))
    parts.append("on screen: %s" % names(r.present))
    if r.off:
        parts.append("off screen: %s" % names(r.off))
    parts.append("speaking: %s" % names(r.speakers))
    if r.gagged:
        parts.append("gagged: %s" % names(r.gagged))
    if r.inside:
        parts.append("inside: %s" % "; ".join(r.inside))
    if r.view:
        parts.append("camera: %s" % r.view)
    parts.append("pictures: %s" % (", ".join(r.pictures) or "none"))
    if r.opening:
        parts.append(r.opening)
    if r.inset:
        parts.append("inset added" + (" (%s)" % r.inset_opening if r.inset_opening else ""))
    parts.append("sound: %s" % r.sound)
    if r.trimmed:
        parts.append(r.trimmed)
    if r.hushed:
        parts.append(r.hushed)
    if r.ending:
        parts.append(r.ending)
    if r.color:
        parts.append("color pulled toward shot 1")
    if r.sharpen:
        parts.append("sharpened by %.2f" % r.sharpen)
    if r.back:
        parts.append("handed off %d frame(s) before the end, at the sharpest" % r.back)
    parts.append("took %.0f s" % r.took)
    return "; ".join(parts)


def info(rep, elapsed, frames):
    out = ["H3 Long Videos: %d shot(s), %d frames (%.1f s) at %dx%d, %d fps, made in %.0f s"
           % (len(rep.shots), frames, frames / FPS, rep.width, rep.height, FPS, elapsed)]
    out.append("canvas: %dx%d from %s" % (rep.width, rep.height, rep.canvas))
    if rep.pictures:
        out.append("pictures: %s" % rep.pictures)
    if rep.hearing:
        out.append("sound check: %s" % rep.hearing)
    if rep.downloads:
        out.append("downloaded: %s" % ", ".join(rep.downloads))
    out += [shot_line(r) for r in rep.shots]
    if rep.notes:
        out.append("notes:")
        out += ["- " + n for n in dict.fromkeys(rep.notes)]
    return "\n".join(out)


def prompt_text(rep):
    return "\n\n".join("Shot %d:\n%s" % (i, t) for i, t in enumerate(rep.texts, 1))


def expected_voices(item):
    """Who may make voice sounds in a shot (speakers, people with described sounds, gagged people), by sex. Every
    other voice is unwanted, whoever it belongs to, named in the paragraph or not. Unnamed speakers or voices the story
    brings in (radio, crowd, music...) switch the pitch check off."""
    facts = item.facts
    allowed, reason = [], ""
    for line in facts.lines:
        if line.speaker is None:
            reason = "could not tell who says \"%s\"" % story.short(line.words, 30)
        else:
            allowed.append(line.speaker)
    allowed += list(facts.sounds) + list(item.written.gagged)
    other = OTHER_VOICES.search(story.masked(facts.shot.text))
    if other:
        reason = "the shot has %s in it" % other.group(0).lower()
    if any(p.gender == "they" for p in allowed):
        reason = "the sex of %s is not known" % join_names([p.name for p in allowed if p.gender == "they"])
    silent = [p for p in facts.present if p not in allowed]
    spoken = item.written.spoken
    talk = sum(word_count(line.words) for line in spoken) / LINE_RATE + LINE_PAD * len(spoken)
    return listen.Voices(allowed=tuple(sorted({p.gender for p in allowed})),
                         silent=tuple(sorted({p.gender for p in silent})), unknown=bool(reason), talk=talk,
                         reason=reason, cast=tuple(sorted({p.gender for p in facts.present})), others=bool(other))


def spans_text(spans):
    return ", ".join("%.1f-%.1f s" % (a, b) for a, b in spans)


ECHO_SMALL = {"a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "by", "for", "with", "from", "into",
              "as", "is", "are", "was", "be", "it", "its", "she", "he", "her", "his", "they", "their", "them", "this",
              "that", "so", "up", "out", "off", "over", "no", "not"}


def echo_words(text):
    """The words of a prompt, an anchor or a character memory that are description, not lines: dialogue blocks,
    voice tags and spoken quotes are left out; names and printed words in quote marks stay."""
    text = re.sub(r"<d>.*?</d>|\(S\d+\)", " ", text or "", flags=re.S)
    return listen.words_of(story.QUOTE.sub(lambda m: " " if story.quote_kind(text, m.start()) == "spoken"
                                           else (m.group(1) or m.group(2) or ""), text))


def prompt_echo(verdict, *texts):
    """Runs of two or more unscripted words heard that also stand, in that order, in the prompt's own text or in
    the anchor or character memory (their descriptions and actions, not the lines), with at least one word that is
    more than a small joining word: the video model reading its prompt out as speech. Returns (words, start, end) for
    each run; the times are None where Whisper gave none."""
    if verdict is None or not verdict.extra:
        return []
    heard = [(w, a, b) for w, a, b in verdict.extra if not w.startswith(("(", "["))]
    sources = [words for words in (echo_words(t) for t in texts) if words]
    found, i = [], 0
    while i < len(heard) - 1:
        best = 0
        for words in sources:
            for j in range(len(words)):
                k = 0
                while i + k < len(heard) and j + k < len(words) and heard[i + k][0] == words[j + k]:
                    k += 1
                best = max(best, k)
        run = heard[i:i + best]
        if best >= 2 and any(w not in ECHO_SMALL for w, _, _ in run):
            times = [t for _, a, b in run for t in (a, b) if t is not None]
            found.append((" ".join(w for w, _, _ in run), min(times) if times else None,
                          max(times) if times else None))
            i += best
        else:
            i += 1
    return found


def trim_after_lines(take, frames, item, remover=None):
    """A shot with lines ends shortly after its last scripted word when H3 keeps talking after it (it fills time
    left over in the shot): the talk is cut off rather than made again, since making it again leaves H3 the same
    empty time to fill. A shot with action written after its last line (Jon waves) is never cut: H3 does not always
    start that action right as the line ends, so a cut could take it out, and the voice step deals with the talk.
    Returns the frames and a line for the report."""
    if not item.written.spoken or action_after(item):
        return frames, ""
    vocal = listen.voice_frames(take.wave, take.rate, remover) if remover is not None else None
    found = listen.talk_after_lines(take.wave, take.rate, take.verdict, not item.facts.sounds, vocal)
    if found is None:
        return frames, ""
    end, talk = found
    stop = max(end + TRIM_LEAST, min(end + LINE_TAIL, talk - listen.SCRIPT_MARGIN))
    keep = min(frames.shape[0], int(math.ceil(stop * FPS)))
    if keep >= frames.shape[0]:
        return frames, ""
    return frames[:keep], ("H3 kept talking after the last line (from %.1f s), so the shot ends %.1f s after it "
                           "(%.1f s cut)" % (talk, stop - end, (frames.shape[0] - keep) / FPS))


def voice_step(h3, chosen, voices, item, positive, blank, settings, seed, host, label, hear=None, limit=None,
               echo_from=None, remover=None):
    """Find voices and words from anyone who should be quiet (by pitch, and the unscripted words Whisper heard) and
    have H3 make just those moments again, picture and sound together. The rest of the shot, its action and its
    sounds, stays exactly as made, and mouths are shut where the voice was. Words read out from the prompt, the
    anchor or the character memory (`echo_from`, the prompt alone by default) are always made again, even in a shot
    whose other voices cannot be checked. Where the voice is still there after the tries (H3 often talks again into
    the very moment it was asked to make again), `remover` (a listen.Separator) takes the voice out of just those
    moments and leaves the rest of the sound as it is. Returns the take and a report line."""
    texts = tuple(echo_from) if echo_from is not None else (item.written.text,)
    if voices.others and (chosen.verdict is None or not prompt_echo(chosen.verdict, *texts)):
        return chosen, "voice check off (%s)" % voices.reason
    lines = [line.words for line in item.written.spoken]
    keep = list(chosen.verdict.scripted) if chosen.verdict is not None else []
    bands = voices.bands()
    listened = []
    if voices.others:
        listened.append("prompt words read out (the rest of the voice check is off: %s)" % voices.reason)
    elif bands:
        listened.append(" and ".join({"he": "a man's", "she": "a woman's"}[b] for b in bands) + " voice")
    elif voices.unknown:
        listened.append("no pitch check (%s)" % voices.reason)
    if chosen.verdict is not None and not voices.others:
        listened.append("unscripted words")
    what = "listened for " + " and ".join(listened) if listened else "nothing to listen for"

    def within(found):
        spans, why = found
        return ([(a, b if limit is None else min(b, limit)) for a, b in spans if limit is None or a < limit - 0.05],
                why)

    quiet = bool(item.written.spoken) and not item.facts.sounds and not item.written.gagged

    def unwanted(wave, rate, verdict):
        echo = [(w, a, b) for w, a, b in prompt_echo(verdict, *texts) if a is not None] if verdict is not None else []
        if not voices.others:
            vocal = listen.voice_frames(wave, rate, remover) if remover is not None else None
            return within(listen.unwanted_spans(wave, rate, voices, verdict, quiet, forced=echo, vocal=vocal))
        duration = listen.mono_16k(wave, rate).shape[0] / listen.RATE
        scripted = list(verdict.scripted) if verdict is not None else []
        return within((listen.tidy_spans([(a, b) for _, a, b in echo], scripted, duration),
                       ["prompt words \"%s\" at %.1f s" % (w, a) for w, a, _ in echo]))

    spans, why = unwanted(chosen.wave, chosen.rate, chosen.verdict)
    tag = re.sub(r"\D+", "_", label).strip("_")
    RECORD.note("voicecheck_%s" % tag, {"listened": what, "spans": spans, "why": why, "quiet_before": quiet,
                                        "bands": bands, "others": voices.others, "unknown": voices.unknown})
    if not spans:
        return chosen, "voice check: %s; nothing heard from anyone who should be quiet" % what
    found = "; ".join(why)
    best, best_spans, best_why = chosen, spans, why
    take = chosen
    tries = PATCH_TRIES if item.written.spoken else SILENT_PATCH_TRIES
    for attempt in range(tries):
        host.check()
        host.status("%s: someone who should be quiet is heard (%s); making just %s again, picture and sound together "
                    "(try %d of %d)" % (label, "; ".join(why), spans_text(spans), attempt + 1, tries))
        video, audio = h3.sample_patch(positive, blank, settings, seed + PATCH_SEED + attempt * listen.SEED_STEP, take,
                                       spans)
        wave, rate = h3.audio(audio)
        new = heard_again(listen.Take(number=chosen.number, video=video, wave=wave, rate=rate, audio=audio), hear,
                          lines, keep, chosen)
        left, left_why = unwanted(wave, rate, new.verdict if hear is not None else None)
        RECORD.take("voicecheck_%s_patch%d" % (tag, attempt + 1), new, patched=spans, left=left, left_why=left_why)
        broken = hear is not None and not new.verdict.lines_ok
        if not left and not broken:
            return new, ("voice check: %s; heard %s, so %s was made again, picture and sound together (%d tr%s); the "
                         "rest of the shot is as first made" % (what, found, spans_text(spans), attempt + 1,
                                                                 "y" if attempt == 0 else "ies"))
        if not broken and sum(b - a for a, b in left) < sum(b - a for a, b in best_spans):
            best, best_spans, best_why = new, left, left_why
        take, spans, why = best, best_spans, best_why
    report = ("voice check: %s; heard %s; made those moments again %d time%s and kept the best, which still has %s (%s)"
              % (what, found, tries, "" if tries == 1 else "s", "; ".join(best_why), spans_text(best_spans)))
    if remover is None or not best_spans:
        return best, report
    cleaned, left, left_why = best, best_spans, best_why
    passes = []
    for attempt in range(REMOVE_PASSES):
        if not left:
            break
        host.check()
        host.status("%s: taking the voice out of %s" % (label, spans_text(left)))
        trial = heard_again(listen.Take(number=best.number, video=best.video, rate=best.rate, audio=best.audio,
                                        wave=listen.remove_voice(cleaned.wave, cleaned.rate, left, remover)),
                            hear, lines, keep, cleaned)
        if hear is not None and not trial.verdict.lines_ok:
            if not passes:
                return best, report + "; taking the voice out would have harmed the lines, so it was left in"
            break
        passes.append(left)
        cleaned = trial
        left, left_why = unwanted(cleaned.wave, cleaned.rate, cleaned.verdict if hear is not None else None)
        RECORD.take("voicecheck_%s_removed%d" % (tag, attempt + 1), cleaned, removed=passes[-1], left=left,
                    left_why=left_why)
    again = ("" if len(passes) < 2 else "; voice still heard after that (%s) was taken out once more"
             % spans_text(passes[1]))
    return cleaned, report + ("; then the voice was taken out of those moments (voice separation), keeping the rest of "
                              "the sound%s%s" % (again, "" if not left else "; still heard after that: %s"
                                                 % "; ".join(left_why)))


def open_hearing(rep, host):
    try:
        rep.downloads += listen.ensure(listen.WHISPER, say=host.toast, show=host.status)
    except Exception as error:
        message = "Could not download Whisper: %s" % error
        host.toast(message, "error", 15000)
        rep.notes.append(message)
    hush = ("; where someone who should be quiet is heard (a voice found by pitch, or a word that is not in the "
            "script), just those moments are made again, picture and sound together, so mouths stay shut and the rest "
            "of the shot keeps its own sound; a voice still there after that is taken out of those moments by voice "
            "separation, keeping every other sound")
    if listen.missing(listen.WHISPER):
        rep.hearing = "Whisper skipped (the Whisper files are not installed)" + hush
        return None
    try:
        ears = listen.ears(listen.where(listen.WHISPER))
    except Exception as error:
        rep.hearing = "Whisper skipped (Whisper could not load: %s)" % error + hush
        return None
    rep.hearing = ("Whisper heard every take; a shot whose lines are missing or wrong is made again, picture and sound "
                   "together, up to %d more takes" % listen.RETRIES + hush)
    return ears


def open_separator(rep, host):
    """The voice separator for taking babble out where making it again did not help; None (with a note) when it
    cannot be had."""
    try:
        rep.downloads += listen.ensure(listen.SEPARATOR, say=host.toast, show=host.status)
        return listen.separator(listen.where(listen.SEPARATOR))
    except Exception as error:
        message = "Voice separation is off (%s); babble that is still there after it is made again stays in" % error
        host.toast(message, "warning", 12000)
        rep.notes.append(message)
        return None


def portrait_prompt(person, facts):
    """What the picture made for a person without one shows: that person alone, head to feet, standing still against
    a plain wall, dressed as the story has them at the start of `facts`, the first shot they are in (nothing that shot
    does to them yet)."""
    still = replace(facts, shot=replace(facts.shot, text=""), end=facts.start, present=[person])
    return " ".join(["A full-length picture of %s alone, standing in the middle of the frame and facing the camera, "
                     "seen from head to feet in soft, even light against a plain light grey wall." % person.name]
                    + prompts.person_lines([person], {}, still)
                    + ["%s stands still and looks at the camera, and the camera does not move." % person.name,
                       prompts.ONLY])


def make_portrait(h3, person, facts, settings, seed, check):
    """A picture for a person character memory gives none: a short H3 shot of them alone (see portrait_prompt), and
    of its frames the sharpest one with a face in it. Used as their picture in every shot, it keeps them the same
    person in the same clothes from shot to shot, where words alone have H3 make them up afresh each time."""
    check()
    words = portrait_prompt(person, facts)
    video, _ = h3.sample(h3.text(words), h3.text(""), frames_for(PORTRAIT_SECONDS), settings, seed)
    frames = h3.video(video)
    frames = frames[min(whole(SKIP_SECONDS * FPS), frames.shape[0] - 1):]
    sharp = sharpness(frames)
    every = range(0, frames.shape[0], PORTRAIT_STEP)
    faced = [i for i in every if face_crop(frames[i:i + 1]) is not None]
    best = max(faced or every, key=lambda i: float(sharp[i]))
    return frames[best:best + 1].clone(), words


def portraits(request, cast, story_plan, settings, sampler, host, rep):
    """Give everyone the story shows who has no picture one made by make_portrait, in a tall frame that fits a whole
    standing person. Not with a first frame connected: the video opens on that frame, and a made picture of someone
    in it would show a different person."""
    first = {}
    for facts in story_plan.facts:
        for p in facts.present:
            first.setdefault(p, facts)
    wanted = [p for p in cast.everyone if p.picture is None and p in first]
    if not wanted:
        return
    if request.first_frame is not None:
        rep.notes.append("no picture for %s, and none was made: the first frame is connected, so the video opens on "
                         "it and %s as it shows" % (join_names(p.name for p in wanted), "they look" if len(wanted) > 1
                                                    else "%s looks" % wanted[0].word()))
        return
    width, height = canvas_size(request.megapixels, PORTRAIT_RATIO)
    painter = H3(request.model, request.clip, request.vae, request.audio_vae, width, height, sampler)
    for number, p in enumerate(wanted):
        host.status("Making a picture of %s from character memory, so %s looks the same in every shot"
                    % (p.name, p.word()))
        p.picture, words = make_portrait(painter, p, first[p], settings, request.seed + PORTRAIT_SEED + number,
                                         host.check)
        RECORD.note("portrait_%02d" % (number + 1), {"name": p.name, "text": words})
        rep.notes.append("no picture for %s, so H3 made one from character memory before the first shot and it is %s "
                         "picture in every shot" % (p.name, p.word("possessive")))


def plan_shots(request, cast, story_plan, rep):
    rep.notes.extend(story_plan.notes)
    if not story_plan.shots:
        raise ValueError("H3 Long Videos: the prompt has no shots. Write one paragraph per shot.")
    forms = story.name_forms(cast.everyone)
    planned = []
    numbered = []
    for index, (shot, facts) in enumerate(zip(story_plan.shots, story_plan.facts)):
        fresh = shot.fresh or (index == 0 and request.first_frame is None)
        written = prompts.compose(facts, story_plan.scene, cast.things, request.place_picture, fresh, forms,
                                  [] if fresh else numbered)
        numbered = written.order if fresh else numbered + [key for key in written.order if key not in numbered]
        if shot.seconds and not SHORTEST <= shot.seconds <= LONGEST:
            rep.notes.append("shot %d asks for %.1f s; shots run %.0f to %.0f s" % (shot.number, shot.seconds, SHORTEST,
                                                                                   LONGEST))
        needed = needed_seconds(shot, written)
        if not shot.seconds and needed > min(LONGEST, request.longest) + ROOM_SLACK:
            rep.notes.append("shot %d needs about %.1f s for its action and lines but longest_shot is %.1f s, so it may "
                             "look rushed; split the paragraph or raise longest_shot"
                             % (shot.number, needed, request.longest))
        planned.append(Planned(shot, facts, written, frames_of(shot, written, request.longest), fresh))
    unseen = [p.name for p in cast.everyone if not any(p in item.facts.present or p in item.facts.off
                                                       for item in planned)]
    if unseen:
        rep.notes.append("in character memory but never in a shot: %s" % ", ".join(unseen))
    return story_plan.scene, planned


def render_inset(request, h3, cast, item, settings, index, sampler, check, blank_cache):
    written = prompts.compose_inset(item.shot.inset, cast.everyone)
    w, h = inset_size(h3.width, h3.height)
    small = H3(request.model, request.clip, request.vae, request.audio_vae, w, h, sampler)
    small.references = blank_cache.setdefault("refs", {})
    positive = small.text(written.text, written.pictures)
    if "blank" not in blank_cache:
        blank_cache["blank"] = small.text("")
    negative = blank_cache["blank"]
    seed = request.seed + INSET_SEED + index
    found = None
    if written.pictures:
        found = lead_in(small, positive, negative, settings, seed, written.pictures, check)
        positive = small.keyframe(positive, found.frame)
    video, _ = small.sample(positive, negative, item.frames, settings, seed)
    frames = small.video(video)
    bad = picture_tail(frames, written.pictures)
    best, best_bad, ending = None, bad, ""
    for attempt in range(TAIL_TRIES if bad is not None else 0):
        check()
        video, _ = small.sample(positive, negative, item.frames, settings, seed + TAIL_SEED + attempt * 100)
        made = small.video(video)
        tail = picture_tail(made, written.pictures)
        if tail is None:
            return made, written, found, "the inset was remade because it ended on a reference picture"
        if tail > best_bad:
            best, best_bad = made, tail
        made = None
    if bad is not None:
        frames = (best if best is not None else frames)[:best_bad]
        ending = "every inset take ended on a reference picture, so the inset holds its last good frame from there"
    return frames, written, found, ending


RECORD = debug.Record(None)
WORDLESS_TEXT = prompts.WORDLESS


def run(request, sampler=None, host=None, hearing=None, separating=None):
    global RECORD
    started = time.time()
    RECORD = debug.Record(request.seed)
    prompts.WORDLESS = debug.override("wordless.txt", request.seed) or WORDLESS_TEXT
    no_patch = debug.override("nopatch", request.seed) is not None
    host = host or Host(request.node_id)
    rep = Report()
    width, height, rep.canvas = choose_canvas(request.megapixels, request.aspect, request.first_frame, rep.notes)
    rep.width, rep.height = width, height
    pictures = [first_picture(p) for p in request.pictures]
    cast = story.read_memory(request.character_memory, pictures)
    rep.pictures = picture_slots(pictures, cast)
    story_plan = story.read(request.prompt, request.anchor, cast)
    settings = Settings(steps=request.steps, cfg=request.cfg, sampler=request.sampler, scheduler=request.scheduler)
    portraits(request, cast, story_plan, settings, sampler, host, rep)
    for person in cast.everyone:
        person.face = face_crop(person.picture)
    scene, planned = plan_shots(request, cast, story_plan, rep)
    for i, item in enumerate(planned, 1):
        RECORD.note("shot%02d_plan" % i, {"text": item.written.text, "frames": item.frames,
                                          "lines": [line.words for line in item.written.spoken],
                                          "story": item.shot.text,
                                          "action": timing.parts(item.shot.text, item.written.spoken)})
    ears = (hearing or open_hearing)(rep, host)
    remover = (separating or open_separator)(rep, host)
    h3 = H3(request.model, request.clip, request.vae, request.audio_vae, width, height, sampler)
    blank = h3.text("")
    inset_cache = {}
    kept_frames, kept_sound = [], []
    total = 0
    rate = None
    reference = None
    handed = None
    anchor, anchor_shot, previous = None, 0, None
    count = len(planned)
    paces = []
    try:
        for index, item in enumerate(planned):
            host.check()
            began = time.time()
            number = index + 1
            if item.written.spoken and not item.shot.seconds and paces:
                pace = min(PACE_HIGH, max(PACE_LOW, sorted(paces)[len(paces) // 2]))
                item.frames = frames_of(item.shot, item.written, request.longest, pace)
            host.status("Shot %d of %d: making picture and sound" % (number, count))
            positive = h3.text(item.written.text, item.written.pictures)
            seed = request.seed + index
            chained = handed is not None and not item.shot.fresh
            if not chained:
                anchor = None
            pinned = index == 0 and request.first_frame is not None
            found = None
            restart = ""
            if chained:
                start_frame = handed
                if previous is not None and previous[0] and anchor is not None and anchor_shot < index and (
                        not item.facts.close or item.facts.close_on is not previous[1]):
                    start_frame = anchor
                    restart = ("continues from the end of shot %d, the last shot that showed everyone, not from the "
                               "close-up, so the camera can find the next person and everyone keeps their own face"
                               % anchor_shot)
                positive = h3.keyframe(positive, start_frame)
            elif pinned:
                positive = h3.keyframe(positive, request.first_frame)
            elif item.written.pictures:
                host.status("Shot %d of %d: making a short lead-in so the shot opens on the scene, not on a reference "
                            "picture" % (number, count))
                found = lead_in(h3, positive, blank, settings, seed, item.written.pictures, host.check)
                positive = h3.keyframe(positive, found.frame)
                host.status("Shot %d of %d: making picture and sound" % (number, count))

            def shoot(take, step, positive=positive, seed=seed, length=item.frames):
                video, audio = h3.sample(positive, blank, length, settings, seed + step)
                wave, sound_rate = h3.audio(audio)
                return listen.Take(number=take, video=video, wave=wave, rate=sound_rate, audio=audio)

            def again(take, step, number=number, shoot=shoot):
                host.check()
                host.status("Shot %d of %d: Whisper did not hear the lines as written, so the whole shot is made "
                            "again, picture and sound together (take %d)" % (number, count, take))
                return shoot(take, step)

            first = shoot(1, 0)
            host.check()
            if ears is not None:
                host.status("Shot %d of %d: listening" % (number, count))
                outcome = listen.settle(first, ears.hear, [line.words for line in item.written.spoken], again)
            else:
                outcome = listen.unchecked(first)
            host.check()
            label = "Shot %d of %d" % (number, count)
            chosen = outcome.chosen
            for t in outcome.takes:
                RECORD.take("shot%02d_take%d" % (number, t.number), t, chosen=t is chosen)
            if item.written.spoken:
                pace = listen.line_pace(chosen.wave, chosen.rate, chosen.verdict, BETWEEN_LINES)
                if pace is not None:
                    if not paces:
                        rep.notes.append("H3 spoke at %.1f words a second in shot %d; later dialogue shots give their "
                                         "lines the time that pace needs (their action keeps its own time)"
                                         % (pace, number))
                    paces.append(pace)
            echo_from = (item.written.text, request.anchor, request.character_memory)
            for words, at, _ in prompt_echo(chosen.verdict, *echo_from):
                rep.notes.append("shot %d: H3 read words from the prompt, anchor or character memory out loud "
                                 "(\"%s\"%s); the voice check makes those moments again"
                                 % (number, words, " at %.1f s" % at if at is not None else ""))
            frames = h3.video(chosen.video)
            made = frames.shape[0]
            frames, trimmed = trim_after_lines(chosen, frames, item, remover)
            ended, frames, ending = clean_ending(h3, chosen, frames, item.written.pictures, positive, blank, settings,
                                                 seed, host, label, ears.hear if ears is not None else None,
                                                 [line.words for line in item.written.spoken])
            if ended is not chosen:
                chosen = ended
                frames, again = trim_after_lines(chosen, frames, item, remover)
                trimmed = "; ".join(t for t in (trimmed, again) if t)
            if no_patch:
                hushed_take, hushed = chosen, "voice check skipped (test switch)"
            else:
                hushed_take, hushed = voice_step(h3, chosen, expected_voices(item), item, positive, blank, settings,
                                                 seed, host, label, ears.hear if ears is not None else None,
                                                 frames.shape[0] / FPS, echo_from, remover)
            if hushed_take is not chosen:
                length = frames.shape[0]
                chosen = hushed_take
                frames = h3.video(chosen.video)[:length]
                frames, again = trim_after_lines(chosen, frames, item, remover)
                trimmed = "; ".join(t for t in (trimmed, again) if t)
            wave, rate = chosen.wave, chosen.rate
            RECORD.take("shot%02d_kept" % number, chosen, trimmed=trimmed, ending=ending, hushed=hushed,
                        seconds=frames.shape[0] / FPS)
            text = item.written.text
            small = None
            inset_found = None
            inset_ending = ""
            if item.shot.inset:
                host.check()
                host.status("Shot %d of %d: making the inset" % (number, count))
                small, inset_written, inset_found, inset_ending = render_inset(request, h3, cast, item, settings, index,
                                                                               sampler, host.check, inset_cache)
                text += "\n[inset] " + inset_written.text
            rep.texts.append(text)
            look = measure(frames)
            recolored, sharpened = False, 0.0
            if reference is None:
                reference = look
                note = burn_note(look)
                if note:
                    rep.notes.append(note)
            else:
                frames, recolored = match_color(frames, reference, look)
            last = frames.shape[0] - 1
            end = last
            if index + 1 < count and not planned[index + 1].shot.fresh:
                end = handoff(frames)
            handed = frames[end:end + 1].clone()
            previous = (item.facts.close, item.facts.close_on)
            if not item.facts.close:
                anchor, anchor_shot = handed, number
            if reference is not look:
                frames, sharpened = match_sharpness(frames, reference, measure(frames))
            if small is not None:
                frames = paste(frames, small, item.shot.corner)
            start = min(1 if chained else 0, end)
            kept = frames[start:end + 1]
            before = samples_for(total, rate)
            total += kept.shape[0]
            after = samples_for(total, rate)
            sound = fit_samples(wave[..., samples_for(start, rate):], after - before)
            kept_frames.append(kept.to(torch.float16))
            kept_sound.append(sound)
            speakers = []
            for line in item.written.spoken:
                if line.speaker is not None and line.speaker not in speakers:
                    speakers.append(line.speaker)
            rep.shots.append(ShotRecord(
                number=number, made=made, kept=kept.shape[0], chained=chained, present=item.facts.present,
                off=item.facts.off, speakers=speakers, gagged=item.written.gagged, view=item.facts.view,
                sound=outcome.summary(), took=time.time() - began, back=last - end, color=recolored,
                sharpen=sharpened, inset=bool(item.shot.inset), pictures=item.written.names,
                inside=item.written.inside, opening=opening_note(found),
                inset_opening="; ".join(n for n in (opening_note(inset_found), inset_ending) if n), hushed=hushed,
                ending=ending, trimmed=trimmed, restart=restart))
            host.status("Shot %d of %d: done" % (number, count))
    finally:
        if ears is not None and hasattr(ears, "rest"):
            ears.rest()
    images = torch.empty((total,) + tuple(kept_frames[0].shape[1:]), dtype=torch.float32)
    at = 0
    while kept_frames:
        piece = kept_frames.pop(0)
        images[at:at + piece.shape[0]] = piece
        at += piece.shape[0]
    audio = {"waveform": torch.cat(kept_sound, dim=-1), "sample_rate": rate}
    report = info(rep, time.time() - started, total)
    RECORD.sound("final", audio["waveform"], rate)
    RECORD.note("info", {"info": report.splitlines()})
    return images, audio, report, prompt_text(rep), total
