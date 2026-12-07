import re
from dataclasses import dataclass, field

from . import story
from . import timing

ONLY = ("Show only what this prompt describes: the people, objects, places, actions and sounds it names, each exactly "
        "as and where it says, in one continuous take, with every sound coming from something happening in the scene.")
KEEP = "Everyone and everything shown in a picture keeps exactly the look, shape, colors and details of that picture."
CLOTHES_EXCEPTION = ("Clothing is the one exception: each person wears only what this prompt describes, and anything this "
                     "prompt says has come off stays off, even where a picture shows it.")
OPENS = "The video opens directly on the scene itself, already in motion: "
WORDLESS = ("Every voice in this shot is wordless and no word of this prompt is said aloud; the soundtrack holds breathing, "
            "movement, the sounds of the place and the sounds this prompt describes.")
STARTS_TALKING = "The first <d> line starts right as the shot begins, with no talking before it."
TALKS_AFTER_ACTION = ("The action written before the first <d> line plays out in full first, without a word, and the "
                      "first <d> line starts as soon as it is done.")
SPOKEN_ONLY = ("Only the words inside <d> blocks are said aloud; every other word of this prompt describes the picture and "
               "the sound and is never spoken.")
LANGUAGE = "English"
SPEECH_BLOCK = re.compile(r"<d>.*?</d>", re.S)
EMPTY ="The place stands empty; the soundtrack holds only the sounds of the place and the sounds this prompt describes."
VIEWS = {
    "rear": "The camera films from behind, so the characters' backs face the camera.",
    "side": "The camera films from the side, showing the characters in profile.",
    "front": "The camera films from the front, facing the characters.",
    "close": "The camera holds a close-up.",
    "wide": "The camera holds a wide shot showing the whole scene.",
}
REMOVAL_CUE = re.compile(r"\b(?:off|down|out\s+of|remov\w*|drops?|dropped|falls?|fell|slides?|slid|slips?|slipped|"
                         r"strips?|stripped|undress\w*|unbutton\w*|unzip\w*|peels?|peeled|shimm\w*|wiggl\w*|wriggl\w*|"
                         r"kicks?|kicked)\b", re.I)
THIN = r"petite|slim|slender|skinny|thin|lean|slight|delicate|willowy|lithe|lanky|wiry"
HEAVY = r"chubby|plump|heavyset|overweight|fat|stocky|thick|heavy|portly|pudgy|stout|bulky"
SHAPED = r"curvy|curvaceous|hourglass|voluptuous"
FIT = r"athletic|muscular|toned|fit|ripped|buff|sporty|brawny"
SIZES = r"tall|short|tiny|small|little|big|large|huge|broad|burly|hulking|giant"
PARTS = (r"breasts?|bust|chest|waist|hips?|butt|buttocks|thighs?|legs?|shoulders?|arms?|belly|stomach|abs|calves|"
         r"biceps|torso|neck|hands|feet")
WHOLE = r"frame|build|figure|body|physique|stature"
HEIGHT = (r"\b\d\s?(?:'|’|ft\b|feet\b|foot\b)\s?(?:\d{1,2})?(?:\"|”|''|\s?in\b|\s?inches\b)?|\b\d{3}\s?cm\b|"
          r"\b[12][.,]\d{1,2}\s?m\b")
WEIGHT = r"\b\d{2,3}\s?(?:lbs?|pounds|kg|kilos?)\b"
MEASURES = r"\b\d{2}[A-G]{0,3}\s?-\s?\d{2}\s?-\s?\d{2}\b"
BODY = re.compile(r"\b(?:%s|%s|%s|%s|%s|%s|%s)\b|%s|%s|%s" % (THIN, HEAVY, SHAPED, FIT, SIZES, PARTS, WHOLE, HEIGHT,
                                                            WEIGHT, MEASURES), re.I)
NOT_BODY = re.compile(r"\b(?:hair|eyes?|eyebrows?|skin|face|nails?|lips|beard|moustache|mustache|freckles|tattoos?|"
                      r"makeup|smile|voice|wearing|wears|dressed|years? old|age)\b|%s" % story.ANY_GARMENT.pattern, re.I)
ON_A_PART = re.compile(r"\b(?:%s|%s|%s|%s|%s)\s+(?:[a-z-]+\s+)?(?:%s)\b" % (THIN, HEAVY, SHAPED, FIT, SIZES, PARTS), re.I)
SMALL = re.compile(r"\b(?:petite|tiny|slight|short|little|small\s+(?:frame|build|body|stature))\b", re.I)
LARGE = re.compile(r"\b(?:tall|big|large|huge|giant|muscular|stocky|heavyset|burly|hulking|brawny)\b", re.I)
FILLER = re.compile(r"^(?:(?:a|an|the|very|quite|rather)\s+)+|\s+(?:woman|man|girl|boy|lady|guy|person)$", re.I)


@dataclass
class Picture:
    image: object
    role: str
    owner: object


@dataclass
class Written:
    text: str
    pictures: list
    names: list
    spoken: list = field(default_factory=list)
    gagged: list = field(default_factory=list)
    quiet: list = field(default_factory=list)
    inside: list = field(default_factory=list)
    order: list = field(default_factory=list)


def sentence(text):
    text = text.strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".!?\"”" else text + "."


def join(names):
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def height_cm(text):
    m = re.search(r"\b(\d)\s?(?:'|’|ft|feet|foot)\s?(\d{1,2})?", text)
    if m:
        return int(m.group(1)) * 30.48 + int(m.group(2) or 0) * 2.54
    m = re.search(r"\b(\d{3})\s?cm\b", text)
    if m:
        return float(m.group(1))
    m = re.search(r"\b([12])[.,](\d{1,2})\s?m\b", text)
    if m:
        return float(m.group(1)) * 100 + float(m.group(2).ljust(2, "0"))
    return 0.0


def weight_kg(text):
    m = re.search(r"\b(\d{2,3})\s?(lbs?|pounds|kg|kilos?)\b", text, re.I)
    if not m:
        return 0.0
    value = float(m.group(1))
    return value * 0.4536 if m.group(2).lower().startswith(("lb", "pound")) else value


def features(person):
    found = []
    for piece in (person.description or "").split(","):
        piece = " ".join(s for s in re.split(r"(?<=[.;!?])\s+", piece.strip()) if s.strip() and not story.layered(s))
        if not piece or not BODY.search(piece) or NOT_BODY.search(piece):
            continue
        piece = FILLER.sub("", piece).strip()
        if piece and piece.lower() not in ("woman", "man", "girl", "boy", "lady", "guy"):
            found.append(piece)
    return found


def size_of(person):
    whole = " ".join(ON_A_PART.sub(" ", f) for f in features(person))
    tall = height_cm(whole)
    heavy = weight_kg(whole)
    if (tall and tall <= 165) or SMALL.search(whole):
        return "small"
    if tall >= 183 or heavy >= 95 or LARGE.search(whole):
        return "large"
    return ""


def body_lines(present, labels):
    out = []
    for p in present:
        found = features(p)
        label = labels.get((p, "person"))
        his = p.word("possessive")
        if found:
            out.append("%s's body stays exactly the same from the first frame to the last: %s." % (p.name, ", ".join(found)))
            if label:
                out.append("%s face and the rest of %s body match %s." % (his.capitalize(), his, label))
        elif label:
            out.append("%s's face and body stay exactly as in %s from the first frame to the last." % (p.name, label))
    small = [p for p in present if size_of(p) == "small"]
    large = [p for p in present if size_of(p) == "large"]
    for a in small:
        for b in large:
            out.append("%s is much smaller than %s." % (a.name, b.name))
    return out


def wrist_words(p, kind, where):
    how = {"handcuffs": "held together in handcuffs", "rope": "tied together with rope", "tape": "taped together",
           "zip ties": "held together with zip ties", "chains": "chained together",
           "leather cuffs": "buckled together in leather cuffs"}.get(kind, "tied together with rope")
    place = {"back": " behind %s back" % p.word("possessive"), "front": " in front of %s" % p.word("object"),
             "head": " above %s head" % p.word("possessive")}.get(where, "")
    return "%s's wrists are %s%s" % (p.name, how, place)


def ankle_words(p, kind):
    how = {"rope": "tied together with rope", "tape": "taped together", "zip ties": "held together with zip ties",
           "chains": "held in shackles", "ankle cuffs": "held together in ankle cuffs",
           "leather cuffs": "buckled together in leather cuffs"}.get(kind, "tied together with rope")
    return "%s's ankles are %s" % (p.name, how)


def gag_words(p, kind):
    if kind == "tape":
        return "%s's mouth is taped shut" % p.name
    return "%s is gagged with a %s, filling %s mouth" % (p.name, kind, p.word("possessive"))


def leash_words(p, holder, present):
    names = {q.name: q for q in present}
    if holder in names:
        return "A leash runs from the ring on %s's collar to %s's hand" % (p.name, holder)
    if holder.startswith("the "):
        return "A leash runs from the ring on %s's collar to %s" % (p.name, holder)
    return "A leash hangs from the ring on %s's collar" % p.name


def belt_design(her, label):
    """A woman's chastity belt with a rear chain. With a picture, the picture sets the material and colors."""
    if label:
        look = "; from the front it looks exactly like %s" % label
        body = ("a band around %s waist and a shield that runs from the front of the band down between %s legs, "
                "fitting closely over %s crotch" % (her, her, her))
        chain = "a thin chain"
    else:
        look = ""
        body = ("a polished steel band fits snugly around %s waist, and a smooth, curved steel shield runs from the "
                "front of the band down between %s legs, fitting closely over %s crotch" % (her, her, her))
        chain = "a thin steel chain"
    back = ("At the back%s, %s runs from the bottom of the shield up between %s buttocks, pulled tight, to the center "
            "of the band, where a small padlock locks the chain to the band"
            % (", which the picture does not show" if label else "", chain, her))
    return look, body, back


def belt_words(p, label):
    look, body, back = belt_design(p.word("possessive"), label)
    return "%s wears a locked chastity belt that is made for a woman's body%s: %s. %s" % (p.name, look, body, back)


def belt_going_on(p, label):
    look, body, back = belt_design(p.word("possessive"), label)
    return "The chastity belt locked onto %s in this shot is made for a woman's body%s: %s. %s." % (p.name, look, body,
                                                                                                  back)


def belt_lines(facts, belt_label):
    """Design of a belt going on in this shot, or of a chastity belt the shot only mentions by name ('chastity belt' or
    'chastity device'; the word 'chastity' alone is not a belt)."""
    out = []
    for p in facts.present:
        start, end = facts.start[p], facts.end[p]
        if end.belt and not start.belt and not story.belt_cover(p, end):
            out.append(belt_going_on(p, belt_label))
    belted = any(facts.start[p].belt or facts.end[p].belt for p in facts.present)
    if not out and not belted and story.CHASTITY.search(story.masked(facts.shot.text)):
        look, body, back = belt_design("the wearer's", belt_label)
        out.append("The chastity belt in this shot is made for a woman's body%s: %s. %s." % (look, body, back))
    return out



def chain_look(p, pictured):
    """What a crotch chain is, spelled out: worn under clothing, locked on, only described where it shows."""
    his = p.word("possessive")
    shaped = "shaped like its picture: " if pictured else ""
    return ("%s's crotch chain is %sa thick, mirror-polished steel chain locked tightly around %s waist, with a length "
            "of the same chain pulled very tight between %s legs so it bites deep into %s vagina, running up to the "
            "back of the waist chain, where a padlock secures it so it cannot be removed; it stays locked on the whole "
            "time." % (p.name, shaped, his, his, his))



def printed_lines(texts):
    """Words printed on clothes or things: spelled exactly, and printed, not said."""
    return ["The printed words \"%s\" appear exactly as written, letter for letter, with the same spelling, spacing "
            "and capitals, crisp and fully legible; they are printed, not spoken." % words
            for words in dict.fromkeys(texts)]


def held_words(p, place, how):
    return "%s is %s to %s" % (p.name, how, place)


def state_parts(p, s, present, belt_label):
    parts = []
    if s.inside:
        parts.append(("inside", "%s stays inside %s, behind its bars" % (p.name, s.inside)))
    if s.held:
        parts.append(("held", held_words(p, s.held, s.held_how)))
    if s.wrists:
        parts.append(("wrists", wrist_words(p, s.wrists, s.wrists_where)))
    if s.ankles:
        parts.append(("ankles", ankle_words(p, s.ankles)))
    if s.gag:
        parts.append(("gag", gag_words(p, s.gag)))
    if s.blindfold:
        parts.append(("blindfold", "A blindfold covers %s's eyes" % p.name))
    if s.collar:
        parts.append(("collar", "%s wears a collar around %s neck" % (p.name, p.word("possessive"))))
    if s.leash:
        parts.append(("leash", leash_words(p, s.leash, present)))
    if s.belt:
        parts.append(("belt", belt_words(p, belt_label)))
    if s.naked:
        kept = [w for w, on in (("the chastity belt", s.belt), ("the crotch chain", story.has_chain(p, s))) if on]
        parts.append(("naked", "%s is naked apart from %s" % (p.name, " and ".join(kept)) if kept
                      else "%s is naked" % p.name))
    return parts


def kept(start, end, key):
    keys = {"inside": "inside", "held": "held", "wrists": "wrists", "ankles": "ankles", "gag": "gag",
            "blindfold": "blindfold", "collar": "collar", "leash": "leash", "belt": "belt", "naked": "naked"}
    return bool(getattr(end, keys[key]))


POSE_WORDS = {"sitting": "seated", "standing": "standing", "lying": "lying", "kneeling": "kneeling", "bent over": "bent over"}
POSE_HOLD = {"sitting": "does not stand up", "standing": "does not sit or lie down", "lying": "does not get up",
             "kneeling": "does not get up", "bent over": "does not stand up"}


def pose_words(pose):
    kind, _, where = pose.partition(" ")
    return POSE_WORDS.get(kind, kind) + (" " + where if where else "")


def pose_lines(p, start, end):
    """Keep a pose from earlier in the story: a person sitting stays seated until the story has them stand up."""
    if not start.pose:
        return []
    if start.pose == end.pose:
        kind = start.pose.split(" ")[0]
        return ["%s stays %s the whole shot and %s." % (p.name, pose_words(start.pose), POSE_HOLD.get(kind, "")
                                                        or "keeps that pose")]
    return ["At the start of the shot, %s is %s." % (p.name, pose_words(start.pose))]


def state_lines(facts, belt_label):
    out = []
    for p in facts.present:
        start, end = facts.start[p], facts.end[p]
        out += pose_lines(p, start, end)
        for key, words in state_parts(p, start, facts.present, belt_label):
            if key == "belt":
                hidden_start, hidden_end = story.belt_cover(p, start), story.belt_cover(p, end)
                if hidden_start and hidden_end:
                    continue
                if hidden_start:
                    plural = hidden_start.endswith("s") and not hidden_start.endswith("ss")
                    out.append("%s's chastity belt is hidden under %s %s at the start of the shot and shows once the "
                               "%s %s off. %s." % (p.name, p.word("possessive"), hidden_start, hidden_start,
                                                   "come" if plural else "comes", words))
                    continue
            if kept(start, end, key):
                out.append(words + (" the whole shot." if key not in ("belt", "naked", "collar") else "."))
            else:
                lead = words[0].lower() + words[1:] if words.startswith("A ") else words
                out.append("At the start of the shot, " + lead + ".")
        if start.inside and end.inside and same_place(start.inside, end.inside) and not facts.opened:
            out.append("The door of %s stays shut." % start.inside)
    return out


def same_place(a, b):
    return story.same_place(a, b)


def gather(facts, things, place_picture):
    found = []
    if place_picture is not None:
        found.append(Picture(place_picture, "place", None))
    for p in facts.present:
        if p.picture is not None:
            found.append(Picture(p.picture, "person", p))
        if p.face is not None:
            found.append(Picture(p.face, "face", p))
    seen_on = {p: seen_layers(p, facts) for p in facts.present}
    items = list(facts.items)
    items += [t for t in things if t.owner in seen_on and not t.logo and t not in items
              and any(names_garment(l, t.name.split()[-1]) for l in seen_on[t.owner])]
    belted = [p for p in facts.present if facts.start[p].belt or facts.end[p].belt]
    showing = [p for p in belted if (facts.start[p].belt and not story.belt_cover(p, facts.start[p]))
               or (facts.end[p].belt and not story.belt_cover(p, facts.end[p]))]
    if showing:
        items += [t for t in things if is_belt(t) and t not in items and (t.owner is None or t.owner in showing)]
    hidden = {}
    for p in facts.present:
        still = {l.thing for l in story.hidden_under(p, facts.end[p])} - {l.thing for l in seen_on[p]}
        hidden[p] = {l.noun() for l in story.hidden_under(p, facts.start[p]) if l.thing in still}
    seen = set()
    for t in things:
        if t.logo and t.picture is not None and t.owner in facts.present and logo_shows(t, facts):
            seen.add(id(t))
            found.append(Picture(t.picture, "logo", t))
    for t in items:
        if t.picture is None or id(t) in seen or t.logo:
            continue
        if is_belt(t) and belted and not showing:
            continue
        if t.owner in hidden and any(n == t.name.lower() or n.endswith(t.name.lower().split()[-1])
                                     for n in hidden[t.owner]):
            continue
        seen.add(id(t))
        found.append(Picture(t.picture, "item", t))
    return found


HANGS = {"skirt": "hangs from %s waist", "dress": "has a skirt that hangs from %s waist",
         "robe": "hangs loose past %s hips"}


def hem_line(p, cover):
    """A skirt, dress or robe with underwear hidden under it, said so the video model keeps it hanging with the hem
    down: one open piece of fabric around both legs. Saying what it covers (hips, thighs) reads as shorts."""
    hangs = HANGS.get(story.garment_kind(cover), HANGS["dress"]) % p.word("possessive")
    return ("%s's %s %s as one open piece of fabric around both legs together; its hem sits at mid-thigh or lower and "
            "stays down through every movement." % (p.name, cover, hangs))


COLOR = re.compile(r"\b(?:white|black|pink|red|blue|green|yellow|purple|orange|gr[ae]y|brown|beige|cream|ivory|navy|"
                   r"teal|turquoise|lilac|lavender|violet|gold(?:en)?|silver|tan|peach|mint|maroon|burgundy|khaki|"
                   r"olive|coral|magenta|cyan|clear|transparent)\b", re.I)
REVEAL = {
    "lift": "Once %(name)s's %(cover)s is lifted, the %(noun)s underneath %(is)s in plain view.",
    "show": "To show %(it)s, %(name)s lifts the hem of %(his)s %(cover)s and the %(noun)s underneath %(is)s in plain view.",
    "bend": "As %(name)s bends over, %(his)s %(cover)s rides up and the %(noun)s underneath %(is)s in plain view.",
    "peek": "The %(noun)s %(peeks)s out below the hem of %(name)s's %(cover)s.",
}


def color_of(p, garment):
    """The color a garment is given, in its own words ('pink sundress') or in p's description ('pink pleated
    skirt'), or ''."""
    near = r"(?:(?!(?:and|with|over|under)\b)[\w-]+\s+){0,3}%s\b" % re.escape(garment.split()[-1])
    for text in (garment, p.description or ""):
        m = re.search(near, text, re.I)
        color = COLOR.search(m.group(0)) if m else None
        if color:
            return color.group(0).lower()
    return ""


def diaper_look(p, layer, over=""):
    """The look of a diaper, for a shot that shows one. Asked only for 'a diaper', a video model draws panties in the
    color of the skirt over it, or shorts; so it gets the shape, and a color (white unless the description gives one)
    set against that of the garment `over` it."""
    if not story.DIAPER.search(layer.thing):
        return ""
    her = p.word("possessive")
    color = color_of(p, layer.thing) or "white"
    cloth = re.search(r"\bcloth\b", layer.thing, re.I)
    line = (" It is a %s, wrapped snugly around %s hips and between %s legs, thickly padded and puffy at the crotch and "
            "seat, with high-cut leg openings at the very tops of %s thighs, %s." % (
                ("thick %s cloth diaper" if cloth else "bulky %s disposable diaper with a crinkly plastic cover") % color,
                her, her, her, "pinned at each hip" if cloth else "a wide tab taped across each hip"))
    shade = color_of(p, over) if over else ""
    if shade and shade != color:
        line += " Its %s stands out against %s %s %s." % (color, her, shade, over.split()[-1])
    return line


def peek_line(p, layer, how):
    """A layer this shot shows under p's skirt or dress: what it is, and how it comes into view."""
    his, noun = p.word("possessive"), layer.noun()
    plural = noun.endswith("s") and not noun.endswith("ss")
    words = {"name": p.name, "his": his, "cover": layer.cover, "noun": noun, "is": "are" if plural else "is",
             "it": "them" if plural else "it", "peeks": "peek" if plural else "peeks"}
    return "Under %s %s, %s wears %s.%s %s" % (his, layer.cover, p.name, layer.thing,
                                               diaper_look(p, layer, layer.cover), REVEAL[how] % words)


def own_clothes(p, facts):
    """Does p's clothing come from this prompt rather than p's picture? Only once the story has changed p's outfit
    (something came off or went on). Until then p's picture shows what p wears, and telling H3 otherwise has it
    dress p anew from a few words in every shot, so p's clothes, and with them p's look, drift from shot to shot.
    Underwear under p's clothes stays out of sight by going unnamed (see layer_lines), not by setting the picture
    aside."""
    return story.outfit_changed(facts.start[p]) or story.outfit_changed(facts.end[p])


def names_garment(layer, word):
    """Is this layer the garment `word` ('diaper', 'panties', 'dresses') names?"""
    word = word.lower()
    stem = word[:-1] if word.endswith("s") and not word.endswith("ss") else word
    return bool(re.search(r"\b%s(?:e?s)?\b" % re.escape(stem), layer.thing, re.I))


def peeks(p, facts):
    """p's layers that this shot shows under a skirt or dress, as (layer, how); see story.peeked."""
    return story.peeked(p, facts.start[p], facts.shot.text, facts.present)


def seen_layers(p, facts):
    """p's layers under clothes that are on screen in this shot: shown under the skirt, uncovered in this shot, or
    uncovered earlier and still on."""
    start, end = facts.start[p], facts.end[p]
    return ([l for l, _ in peeks(p, facts)] + story.revealed(p, start, end) + story.bared(p, start)
            + story.bared(p, end))


def diaper_sound(p, facts):
    """The sound p's diaper makes as p moves, when p has it on the whole shot: a crinkly plastic scrunch, or a
    padded rustle for a cloth one. A diaper the shot does not show is heard but not named, since a video model draws
    what a prompt names: the sound comes from under the clothes over it."""
    start, end = facts.start[p], facts.end[p]
    kept = {l.thing for l in story.diapers(p, end)}
    worn = [l for l in story.diapers(p, start) if l.thing in kept]
    if not worn:
        return ""
    his = p.word("possessive")
    seen = {l.thing for l in seen_layers(p, facts)}
    still = {l.thing for l in story.hidden_under(p, end)}
    cover = next((l.cover for l in story.hidden_under(p, start) if l.thing in still and l.thing not in seen
                  and story.DIAPER.search(l.thing) and l.cover), "")
    sound = ("soft, padded rustling sound" if re.search(r"\bcloth\b", worn[0].thing, re.I)
             else "soft, crinkly plastic scrunching sound")
    if any(story.DIAPER.search(t) for t in seen):
        heard = "%s diaper makes a %s" % (his, sound)
    else:
        heard = "a %s comes from %s" % (sound, "under %s %s" % (his, cover) if cover else "around %s hips" % his)
    return ("Every time %s moves, %s, in time with each step, shift and bend, falling quiet the moment the movement "
            "stops." % (p.name, heard))


def logo_shows(t, facts):
    """A logo shows while the garment it is printed on does. On a layer under other clothes that is only where the
    shot shows the layer: a logo picture sent to H3 at any other time lands on the clothes on top."""
    p, holder = t.owner, t.holder()
    states = (facts.start[p], facts.end[p])
    if any(names_garment(l, holder) for l in seen_layers(p, facts)):
        return True
    if any(names_garment(l, holder) for s in states for l in story.hidden_under(p, s)):
        return False
    return any(re.search(r"\b%ss?\b" % re.escape(holder), story.dressed(p, s), re.I) for s in states)


def logo_lines(ordered, labels):
    """How each logo looks and where it sits. Only logos whose garment shows in the shot get here (see logo_shows)."""
    out = []
    for x in ordered:
        if x.role != "logo":
            continue
        t = x.owner
        picture = labels[(t, "logo")]
        only = " alone" if story.UNDERWEAR_WORD.search(t.holder()) else ""
        out.append("The logo on the %s of %s's %s looks exactly like %s, with the same shapes, colors and lettering, "
                   "printed flat on the %s%s and moving with it; %s shows only this logo, never the whole %s or "
                   "anything else in the scene." % (t.where or "front", t.owner.name, t.garment, picture, t.holder(),
                                                     only, picture, t.holder()))
    return out


def is_belt(thing):
    """Is a character memory thing a chastity belt? Only when its name says so ('chastity belt', 'Mia's chastity
    device'); a 'brown leather belt' is a belt worn with jeans."""
    return "chastity" in thing.name.lower()


def steady_rank(x):
    """Where a picture the shot's chain has not numbered yet goes: the place, then each person's picture with their
    face right after it in character memory order, then items, then logos."""
    if x.role == "place":
        return -1
    slot = getattr(x.owner, "slot", None) or 0
    if x.role == "logo":
        return 2000 + slot
    return slot if x.role in ("person", "face") else 1000 + slot


def arrange(found, numbered=()):
    """The order a shot's pictures are numbered in: the order the shot's chain has numbered them in so far
    (`numbered`, keys as in label_map, empty for a shot that starts fresh), then the pictures new to the chain in
    steady_rank order. A person keeps the same picture numbers from shot to shot, their own picture and face sit
    next to each other, and the prompt describes people in this order too (see in_picture_order), so H3 is never
    left to match the first person it reads about to someone else's picture."""
    roles = {"place": 0, "person": 1, "face": 2, "item": 1, "logo": 3}
    first = {key: i for i, key in enumerate(numbered)}
    return sorted(found, key=lambda x: (first.get((x.owner, x.role), len(first)), steady_rank(x), roles[x.role]))


def in_picture_order(people, ordered):
    """People in the order their pictures are numbered, those without a picture after them in the order given."""
    first = {}
    for number, x in enumerate(ordered):
        if x.role in ("person", "face"):
            first.setdefault(x.owner, number)
    return sorted(people, key=lambda p: first.get(p, len(ordered)))


def label_map(ordered):
    labels = {}
    for number, x in enumerate(ordered, 1):
        labels[(x.owner, x.role)] = "<Picture %d>" % number
    return labels


def picture_names(ordered):
    out = []
    for number, x in enumerate(ordered, 1):
        if x.role == "place":
            out.append("<Picture %d> the place" % number)
        elif x.role == "face":
            out.append("<Picture %d> %s (face)" % (number, x.owner.name))
        elif x.role == "logo":
            out.append("<Picture %d> logo on %s's %s" % (number, x.owner.owner.name, x.owner.garment))
        else:
            out.append("<Picture %d> %s" % (number, x.owner.name))
    return out


def about(name, description):
    """A description as a plain sentence about someone ('Mia is a woman, 28...'), never as 'Mia: ...', which is how
    scripts write a line of dialogue, so a video model could take the description for something Mia says."""
    text = story.keep_printed(description).strip().rstrip(".").strip()
    if re.match(r"(?:is|are|was|has|have|had|wears|wore|looks|seems|stands|sits|lives|works|likes|loves|carries|keeps|"
                r"always|never|often|usually|still)\b", text, re.I):
        return "%s %s." % (name, text)
    if re.match(r"(?:her|his|their|its)\b", text, re.I):
        return "%s, %s." % (name, text)
    return "%s is %s." % (name, text)


def layer_lines(p, facts):
    """What the shot says about what p wears under p's clothes. Underwear is named only where the shot shows it:
    covered, it goes unnamed, because a video model draws what a prompt names, and a skirt or dress over it hangs
    with its hem down instead. Anything else hidden under clothes is said to stay hidden."""
    start, end = facts.start[p], facts.end[p]
    his = p.word("possessive")
    out = ["%s wears %s under %s %s; when the %s %s off, the %s shows and stays on %s.%s" % (
        p.name, l.thing, his, l.cover, l.garment, "come" if l.plural() else "comes", l.noun(), p.word("object"),
        diaper_look(p, l)) for l in story.revealed(p, start, end) if "chastity" not in l.noun()]
    still_shown = {l.thing for l in story.shown_layers(p, end)}
    out += ["%s keeps the %s on the whole shot." % (p.name, l.noun()) for l in story.shown_layers(p, start)
            if not l.underwear and l.thing in still_shown]
    still_bare = {l.thing for l in story.bared(p, end)}
    out += ["%s wears %s in plain view the whole shot.%s" % (p.name, l.thing, diaper_look(p, l))
            for l in story.bared(p, start) if l.thing in still_bare]
    still = {l.thing for l in story.hidden_under(p, end)}
    hidden = [l for l in story.hidden_under(p, start) if l.thing in still and l.cover]
    shown = {l.thing: how for l, how in peeks(p, facts)}
    action = story.masked(facts.shot.text)
    for layer in hidden:
        if layer.thing in shown:
            out.append(peek_line(p, layer, shown[layer.thing]))
        elif not layer.underwear:
            named = re.search(r"\b%ss?\b" % re.escape(layer.noun()), action, re.I)
            out.append("The %s stays %shidden under %s's %s for the whole shot; the %s is thick and opaque and nothing "
                       "shows through, not even the outline or color." % (layer.noun(), "completely " if named else "",
                                                                         p.name, layer.cover, layer.cover))
    lifted = {l.cover for l in hidden if l.thing in shown}
    hems = dict.fromkeys(l.cover for l in hidden if l.underwear and l.thing not in shown and l.cover not in lifted
                         and story.OPEN_COVER.search(l.cover))
    return out + [hem_line(p, cover) for cover in hems]


def picture_line(p, labels, own):
    """Which pictures show p, said first in everything about p and with p's name each time, never 'her', so with two
    women in a shot H3 cannot tie one's picture to the other. `own`: p's clothing comes from the prompt, not the
    picture."""
    full, face = labels.get((p, "person")), labels.get((p, "face"))
    if not full:
        return "%s's face matches %s." % (p.name, face) if face else ""
    line = ("%s's face, hair and body look exactly like %s" if own else "%s looks exactly like %s") % (p.name, full)
    if face:
        line += ", and %s's face matches %s" % (p.name, face)
    if own:
        line += ", but %s's clothing follows this prompt, not the %s" % (p.name, "pictures" if face else "picture")
    return line + "."


def person_lines(present, labels, facts):
    out = []
    for p in present:
        start, end = facts.start[p], facts.end[p]
        out.append(picture_line(p, labels, own_clothes(p, facts)))
        description = story.dressed(p, start)
        if description:
            out.append(about(p.name, description))
        still_off = story.off_garments(p, end)
        stay_off = [w for w in story.off_garments(p, start) if w in still_off]
        if stay_off:
            plural = len(stay_off) > 1 or stay_off[0] in ("clothes", "clothing") or (
                stay_off[0].endswith("s") and not stay_off[0].endswith("ss"))
            out.append("%s's %s %s off the whole shot." % (p.name, join(stay_off), "stay" if plural else "stays"))
        out += layer_lines(p, facts)
        sound = diaper_sound(p, facts)
        if sound:
            out.append(sound)
    return [x for x in out if x]


def item_lines(ordered, labels):
    out = []
    for x in ordered:
        if x.role != "item":
            continue
        t = x.owner
        if t.description and story.item_name(t.description).lower() != t.name.lower():
            out.append(about(sentence(t.label()).rstrip("."), t.description))
        if is_belt(t):
            out.append("From the front, %s looks exactly like %s." % (t.label(), labels[(t, "item")]))
        else:
            out.append("%s looks exactly like %s." % (sentence(t.label()).rstrip("."), labels[(t, "item")]))
    return out


def muffle(text, lines, offset=0):
    for line in sorted(lines, key=lambda l: -l.start):
        if not line.muffled:
            continue
        her = line.speaker.word("possessive")
        text = (text[:line.start - offset] + "(muffled, wordless sounds through %s gag)" % her
                + text[line.end - offset:])
    return text


def speech_marks(text, lines):
    """The paragraph with each line in its spoken form: a gagged line becomes muffled sound, and a line said aloud
    becomes H3's own dialogue block, <d>[English] words</d>, in place of its quote marks. H3 learned that only what
    stands inside <d> is said, so the scene, the people and the actions around it read as description, never as words
    to say. Wordless cries keep their quote marks."""
    for line in sorted(lines, key=lambda l: -l.start):
        if line.muffled:
            her = line.speaker.word("possessive")
            said = "(muffled, wordless sounds through %s gag)" % her
        elif line.sound:
            continue
        else:
            said = "<d>[%s] %s</d>" % (LANGUAGE, text[line.start + 1:line.end - 1].strip())
        text = text[:line.start] + said + text[line.end:]
    return text


def speaker_ids(lines):
    """H3's voice tags, (S1), (S2)..., for the people who speak, in the order they first speak."""
    ids = {}
    for line in lines:
        if line.speaker is not None and line.speaker not in ids:
            ids[line.speaker] = "(S%d)" % (len(ids) + 1)
    return ids


def tag_speakers(text, spoken, ids, names):
    """Each speaker's voice tag after the name that goes with their first line: the last time the paragraph names
    them before it ('Mia (S1) smiles and says <d>...</d>'), else the first time after it ('<d>...</d> Mia (S1)
    says'). Never inside a dialogue block, and never between a name and its 's. `spoken` are the lines said aloud, in
    the order their <d> blocks stand in the text."""
    for person, tag in ids.items():
        blocks = [(m.start(), m.end()) for m in SPEECH_BLOCK.finditer(text)]
        first = next((blocks[i][0] for i, line in enumerate(spoken[:len(blocks)]) if line.speaker is person), None)
        if first is None:
            continue
        forms = sorted(names.get(person) or [person.name], key=len, reverse=True)
        pattern = re.compile(r"\b(?:%s)\b(?!['’]s\b)" % "|".join(re.escape(f) for f in forms))
        mentions = [m for m in pattern.finditer(text) if not any(a <= m.start() < b for a, b in blocks)]
        before = [m for m in mentions if m.end() <= first]
        after = [m for m in mentions if m.start() > first]
        m = before[-1] if before else (after[0] if after else None)
        if m is not None:
            text = text[:m.end()] + " " + tag + text[m.end():]
    return text


def speech_lines(facts, gagged, ids=None):
    spoken = [l for l in facts.lines if not l.muffled and not l.sound]
    ids = ids or {}
    out = []
    if spoken:
        speakers = []
        for line in spoken:
            if line.speaker is not None and line.speaker not in speakers:
                speakers.append(line.speaker)
        called = [("%s %s" % (p.name, ids[p])) if p in ids else p.name for p in speakers]
        if len(speakers) == 1:
            out.append("Only %s speaks, saying only the words inside %s <d> blocks, exactly once each and nothing "
                       "else; every other voice in the shot is wordless." % (called[0],
                                                                             speakers[0].word("possessive")))
        elif speakers:
            out.append("Only %s speak, each saying only the words inside their own <d> blocks, exactly once each and "
                       "nothing else; every other voice in the shot is wordless." % join(called))
        else:
            out.append("Only one voice speaks, saying only the words inside the <d> blocks, exactly once each and "
                       "nothing else; every other voice in the shot is wordless.")
        out.append(SPOKEN_ONLY)
        lead = timing.parts(facts.shot.text, spoken)[0]
        out.append(TALKS_AFTER_ACTION if lead >= timing.MOVE else STARTS_TALKING)
        for p in speakers:
            if p in facts.off:
                out.append("%s stays off screen in this shot; only %s voice is heard." % (p.name, p.word("possessive")))
        quiet = [p for p in facts.present if p not in speakers and p not in gagged]
        for p in quiet:
            if p in facts.sounds:
                out.append("%s's only sounds are the wordless ones this prompt describes." % p.name)
            else:
                out.append("%s stays silent the whole time, %s lips closed." % (p.name, p.word("possessive")))
        return out, spoken, quiet
    if facts.present:
        return [WORDLESS], [], []
    return [EMPTY], [], []


def compose(facts, scene, things, place_picture, opens_fresh, names=None, numbered=()):
    """The prompt and pictures for one shot. `numbered` is the order the shot's chain has numbered pictures in so
    far (see arrange); the result's `order` is this shot's, for the next shot of the chain."""
    names = names or story.name_forms(facts.present)
    text = facts.shot.text
    ordered = arrange(gather(facts, things, place_picture), numbered)
    labels = label_map(ordered)
    people = in_picture_order(facts.present, ordered)
    belt_label = next((labels[(x.owner, "item")] for x in ordered if x.role == "item" and is_belt(x.owner)), None)
    gagged = [p for p in facts.present if facts.start[p].gag and facts.end[p].gag]
    parts = []
    if scene:
        parts.append(sentence(scene))
    if labels.get((None, "place")):
        parts.append("The place looks exactly like %s." % labels[(None, "place")])
    if facts.view in VIEWS:
        parts.append(VIEWS[facts.view])
    parts += person_lines(people, labels, facts)
    parts += body_lines(people, labels)
    parts += item_lines(ordered, labels)
    parts += logo_lines(ordered, labels)
    parts += state_lines(facts, belt_label)
    parts += belt_lines(facts, belt_label)
    parts += facts.moves
    if ordered:
        parts.append(KEEP)
        if any(labels.get((p, "person")) and own_clothes(p, facts) for p in facts.present):
            parts.append(CLOTHES_EXCEPTION)
    parts = [story.keep_printed(x) for x in parts]
    aloud = sorted((l for l in facts.lines if not l.muffled and not l.sound), key=lambda l: l.start)
    ids = speaker_ids(aloud)
    action = story.unquote_written(speech_marks(text, facts.lines))
    action = tag_speakers(action, aloud, ids, names)
    parts += printed_lines([w for x in parts + [action] for w in story.printed_words(x)])
    parts.append(OPENS + action if opens_fresh else action)
    said, spoken, quiet = speech_lines(facts, gagged, ids)
    parts += said
    parts.append(ONLY)
    inside = ["%s inside %s" % (p.name, facts.end[p].inside or facts.start[p].inside) for p in facts.present
              if facts.start[p].inside or facts.end[p].inside]
    return Written(text=" ".join(x for x in parts if x), pictures=[x.image for x in ordered],
                   names=picture_names(ordered), spoken=spoken, gagged=gagged, quiet=quiet, inside=inside,
                   order=[(x.owner, x.role) for x in ordered])


def compose_inset(text, everyone):
    present = story.Names(everyone).named(text)
    found = []
    for p in present:
        if p.picture is not None:
            found.append(Picture(p.picture, "person", p))
        if p.face is not None:
            found.append(Picture(p.face, "face", p))
    ordered = arrange(found)
    labels = label_map(ordered)
    parts = []
    for p in in_picture_order(present, ordered):
        parts.append(picture_line(p, labels, False))
        description = story.dressed(p, story.Status())
        if description:
            parts.append(about(p.name, description))
    parts = [x for x in parts if x]
    if ordered:
        parts.append(KEEP)
    parts = [story.keep_printed(x) for x in parts]
    action = story.keep_printed(text)
    parts += printed_lines([w for x in parts + [action] for w in story.printed_words(x)])
    parts.append(OPENS + sentence(action))
    parts.append(ONLY)
    return Written(text=" ".join(parts), pictures=[x.image for x in ordered], names=picture_names(ordered))
