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
EMPTY = "The place stands empty; the soundtrack holds only the sounds of the place and the sounds this prompt describes."
STARTS_TALKING = "The first <d> line starts right as the shot begins, with no talking before it."
TALKS_AFTER_ACTION = ("The action written before the first <d> line plays out in full first, without a word, and the "
                      "first <d> line starts as soon as it is done.")
SPOKEN_ONLY = ("Only the words inside <d> blocks are said aloud; every other word of this prompt describes the picture and "
               "the sound and is never spoken.")
LANGUAGE = "English"
SPEECH_BLOCK = re.compile(r"<d>.*?</d>", re.S)
VIEWS = {"rear": "The camera films from behind, so the characters' backs face the camera.",
         "side": "The camera films from the side, showing the characters in profile.",
         "front": "The camera films from the front, facing the characters.",
         "close": "The camera holds a close-up.",
         "wide": "The camera holds a wide shot showing the whole scene."}
THIN = r"petite|slim|slender|skinny|thin|lean|slight|delicate|willowy|lithe|lanky|wiry"
HEAVY = r"chubby|plump|heavyset|overweight|fat|stocky|thick|heavy|portly|pudgy|stout|bulky"
SHAPED = r"curvy|curvaceous|hourglass|voluptuous"
FIT = r"athletic|muscular|toned|fit|ripped|buff|sporty|brawny"
SIZES = r"tall|short|tiny|small|little|big|large|huge|broad|burly|hulking|giant"
PARTS = (r"breasts?|bust|chest|waist|hips?|butt|buttocks|thighs?|legs?|shoulders?|arms?|belly|stomach|abs|calves|"
         r"biceps|torso|neck|hands|feet")
BODY = re.compile(r"\b(?:%s|%s|%s|%s|%s|%s|frame|build|figure|body|physique|stature)\b|\b\d\s?(?:'|’|ft\b|feet\b|foot\b)"
                  r"\s?(?:\d{1,2})?|\b\d{3}\s?cm\b|\b[12][.,]\d{1,2}\s?m\b|\b\d{2,3}\s?(?:lbs?|pounds|kg|kilos?)\b|"
                  r"\b\d{2}[A-G]{0,3}\s?-\s?\d{2}\s?-\s?\d{2}\b" % (THIN, HEAVY, SHAPED, FIT, SIZES, PARTS), re.I)
NOT_BODY = re.compile(r"\b(?:hair|eyes?|eyebrows?|skin|face|nails?|lips|beard|moustache|mustache|freckles|tattoos?|"
                      r"makeup|smile|voice|wearing|wears|dressed|years? old|age|chains?|necklaces?|bracelets?|anklets?|"
                      r"rings?|earrings?|watch|cords?|pendants?|lockets?|chokers?|piercings?|bangles?)\b|%s"
                      % story.ANY_GARMENT.pattern, re.I)
ON_A_PART = re.compile(r"\b(?:%s|%s|%s|%s|%s)\s+(?:[a-z-]+\s+)?(?:%s)\b" % (THIN, HEAVY, SHAPED, FIT, SIZES, PARTS), re.I)
SMALL = re.compile(r"\b(?:petite|tiny|slight|short|little|small\s+(?:frame|build|body|stature))\b", re.I)
LARGE = re.compile(r"\b(?:tall|big|large|huge|giant|muscular|stocky|heavyset|burly|hulking|brawny)\b", re.I)
FILLER = re.compile(r"^(?:(?:a|an|the|very|quite|rather)\s+)+|\s+(?:woman|man|girl|boy|lady|guy|person)$", re.I)
COLOR = re.compile(r"\b(?:white|black|pink|red|blue|green|yellow|purple|orange|gr[ae]y|brown|beige|cream|ivory|navy|"
                   r"teal|turquoise|lilac|lavender|violet|gold(?:en)?|silver|tan|peach|mint|maroon|burgundy|khaki|"
                   r"olive|coral|magenta|cyan|clear|transparent)\b", re.I)
REVEAL = {"lift": "Once %(name)s's %(cover)s is lifted, the %(noun)s underneath %(is)s in plain view.",
          "show": "To show %(it)s, %(name)s lifts the hem of %(his)s %(cover)s and the %(noun)s underneath %(is)s in "
                  "plain view.",
          "bend": "As %(name)s bends over, %(his)s %(cover)s rides up and the %(noun)s underneath %(is)s in plain view.",
          "peek": "The %(noun)s %(peeks)s out below the hem of %(name)s's %(cover)s."}
HANGS = {"skirt": "hangs from %s waist", "dress": "has a skirt that hangs from %s waist",
         "robe": "hangs loose past %s hips"}
WRISTS = {"handcuffs": "held together in handcuffs", "rope": "tied together with rope", "tape": "taped together",
          "zip ties": "held together with zip ties", "chains": "chained together",
          "leather cuffs": "buckled together in leather cuffs"}
ANKLES = dict(WRISTS, chains="held in shackles", handcuffs="held together in ankle cuffs")
POSES = {"sitting": ("seated", "does not stand up"), "standing": ("standing", "does not sit or lie down"),
         "lying": ("lying", "does not get up"), "kneeling": ("kneeling", "does not get up")}
IDLE = (("dancing", r"danc\w*"), ("swaying", r"sway\w*"), ("rocking", r"rock(?:s|ed|ing)?"), ("bouncing", r"bounc\w*"))
MUSIC = re.compile(r"\b(?:music\w*|songs?|sings?|sang|sung|singing|melod(?:y|ies)|tunes?|radio|stereo|playlist|"
                   r"danc\w*)\b", re.I)
NO_MUSIC = "No music plays."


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
    return "".join(names) if len(names) <= 1 else ", ".join(names[:-1]) + " and " + names[-1]


def plural(word):
    return word in story.WHOLE_OUTFIT or (word.endswith("s") and not word.endswith("ss"))


def features(person):
    """The parts of a description about the person's body: build, height, weight, figure."""
    found = []
    for piece in story.chunks(person.description):
        if story.layered(piece) or not BODY.search(piece) or NOT_BODY.search(piece):
            continue
        piece = FILLER.sub("", piece).strip()
        if piece and piece.lower() not in ("woman", "man", "girl", "boy", "lady", "guy"):
            found.append(piece)
    return found


def size_of(person):
    whole = " ".join(ON_A_PART.sub(" ", f) for f in features(person))
    tall = re.search(r"\b(\d)\s?(?:'|’|ft|feet|foot)\s?(\d{1,2})?", whole)
    cm = int(tall.group(1)) * 30.48 + int(tall.group(2) or 0) * 2.54 if tall else 0.0
    cm = cm or float((re.search(r"\b(\d{3})\s?cm\b", whole) or re.search("()", "")).group(1) or 0)
    weight = re.search(r"\b(\d{2,3})\s?(lbs?|pounds|kg|kilos?)\b", whole, re.I)
    kg = float(weight.group(1)) * (0.4536 if weight.group(2).lower().startswith(("lb", "pound")) else 1) if weight else 0
    if (cm and cm <= 165) or SMALL.search(whole):
        return "small"
    return "large" if cm >= 183 or kg >= 95 or LARGE.search(whole) else ""


def body_lines(present, labels):
    out = []
    for p in present:
        found, label, his = features(p), labels.get((p, "person")), p.word("possessive")
        if found:
            out.append("%s's body stays exactly the same from the first frame to the last: %s." % (p.name,
                                                                                                  ", ".join(found)))
            if label:
                out.append("%s face and the rest of %s body match %s." % (his.capitalize(), his, label))
        elif label:
            out.append("%s's face and body stay exactly as in %s from the first frame to the last." % (p.name, label))
    small = [p for p in present if size_of(p) == "small"]
    large = [p for p in present if size_of(p) == "large"]
    return out + ["%s is much smaller than %s." % (a.name, b.name) for a in small for b in large]


def belt_design(her, label):
    """A woman's chastity belt with a rear chain; with a picture, the picture sets its material and colors."""
    body = ("a band around %s waist and a shield that runs from the front of the band down between %s legs, fitting "
            "closely over %s crotch" % (her, her, her)) if label else (
        "a polished steel band fits snugly around %s waist, and a smooth, curved steel shield runs from the front of the "
        "band down between %s legs, fitting closely over %s crotch" % (her, her, her))
    back = ("At the back%s, %s runs from the bottom of the shield up between %s buttocks, pulled tight, to the center of "
            "the band, where a small padlock locks the chain to the band" % (
                ", which the picture does not show" if label else "", "a thin chain" if label else
                "a thin steel chain", her))
    return ("; from the front it looks exactly like %s" % label) if label else "", body, back


def state_words(p, s, present, belt_label):
    """Each restraint p is in, as (key, words)."""
    his = p.word("possessive")
    out = []
    if s.inside:
        bars = ", behind its bars" if re.search(r"\b(?:cage|kennel|cell|crate)\b", s.inside) else ""
        out.append(("inside", "%s stays inside %s%s" % (p.name, s.inside, bars)))
    if s.held:
        out.append(("held", "%s is %s" % (p.name, s.held)))
    if s.wrists:
        place = {"back": " behind %s back" % his, "front": " in front of %s" % p.word("object"),
                 "head": " above %s head" % his}.get(s.wrists_where, "")
        out.append(("wrists", "%s's wrists are %s%s" % (p.name, WRISTS.get(s.wrists, WRISTS["rope"]), place)))
    if s.ankles:
        out.append(("ankles", "%s's ankles are %s" % (p.name, ANKLES.get(s.ankles, ANKLES["rope"]))))
    if s.gag:
        out.append(("gag", "%s's mouth is taped shut" % p.name if s.gag == "tape"
                    else "%s is gagged with a %s, filling %s mouth" % (p.name, s.gag, his)))
    if s.blindfold:
        out.append(("blindfold", "A blindfold covers %s's eyes" % p.name))
    if s.collar:
        out.append(("collar", "%s wears a collar around %s neck" % (p.name, his)))
    if s.leash:
        holder = next((q for q in present if q.name == s.leash), None)
        out.append(("leash", "A leash runs from the ring on %s's collar to %s" % (p.name, "%s's hand" % holder.name)
                    if holder else "A leash runs from the ring on %s's collar to %s" % (p.name, s.leash)
                    if s.leash.startswith("the ") else "A leash hangs from the ring on %s's collar" % p.name))
    if s.belt:
        look, body, back = belt_design(his, belt_label)
        out.append(("belt", "%s wears a locked chastity belt that is made for a woman's body%s: %s. %s" % (
            p.name, look, body, back)))
    if s.naked:
        kept = [w for w, worn in (("the chastity belt", s.belt), ("the crotch chain", story.has_chain(p, s))) if worn]
        out.append(("naked", "%s is naked apart from %s" % (p.name, " and ".join(kept)) if kept else "%s is naked"
                    % p.name))
    return out


def state_lines(facts, belt_label):
    """Poses and restraints: kept the whole shot, or held at the start of a shot that changes them."""
    out = []
    for p in facts.present:
        start, end = facts.start[p], facts.end[p]
        if start.pose:
            kind = start.pose.split()[0]
            words, hold = POSES.get(kind, (kind, "keeps that pose"))
            pose = words + start.pose[len(kind):]
            out.append("%s stays %s the whole shot and %s." % (p.name, pose, hold) if start.pose == end.pose
                       else "At the start of the shot, %s is %s." % (p.name, pose))
        for key, words in state_words(p, start, facts.present, belt_label):
            if key == "belt":
                hidden_start, hidden_end = story.belt_cover(p, start), story.belt_cover(p, end)
                if hidden_start and hidden_end:
                    continue
                if hidden_start:
                    out.append("%s's chastity belt is hidden under %s %s at the start of the shot and shows once the "
                               "%s %s off. %s." % (p.name, p.word("possessive"), hidden_start, hidden_start,
                                                   "come" if plural(hidden_start) else "comes", words))
                    continue
            if getattr(end, key):
                out.append(words + ("." if key in ("belt", "naked", "collar") else " the whole shot."))
            else:
                out.append("At the start of the shot, %s." % (words[0].lower() + words[1:] if words.startswith("A ")
                                                              else words))
        if start.inside and start.inside == end.inside:
            out.append("The door of %s stays shut." % start.inside)
    return out


def belt_lines(facts, belt_label):
    """The design of a chastity belt locked on in this shot, or of one the shot only names."""
    out = []
    for p in facts.present:
        start, end = facts.start[p], facts.end[p]
        if end.belt and not start.belt and not story.belt_cover(p, end):
            look, body, back = belt_design(p.word("possessive"), belt_label)
            out.append("The chastity belt locked onto %s in this shot is made for a woman's body%s: %s. %s." % (
                p.name, look, body, back))
    belted = any(facts.start[p].belt or facts.end[p].belt for p in facts.present)
    if not out and not belted and story.CHASTITY.search(story.masked(facts.shot.text)):
        look, body, back = belt_design("the wearer's", belt_label)
        out.append("The chastity belt in this shot is made for a woman's body%s: %s. %s." % (look, body, back))
    return out


def printed_lines(texts):
    return ["The printed words \"%s\" appear exactly as written, letter for letter, with the same spelling, spacing "
            "and capitals, crisp and fully legible; they are printed, not spoken." % words
            for words in dict.fromkeys(texts)]


def names_garment(layer, word):
    word = word.lower()
    stem = word[:-1] if plural(word) else word
    return bool(re.search(r"\b%s(?:e?s)?\b" % re.escape(stem), layer.thing, re.I))


def peeks(p, facts):
    return story.peeked(p, facts.start[p], facts.shot.text, facts.present)


def seen_layers(p, facts):
    """p's layers that are on screen: shown under the skirt, uncovered in this shot, or uncovered before and on."""
    start, end = facts.start[p], facts.end[p]
    return ([l for l, _ in peeks(p, facts)] + story.revealed(p, start, end) + story.bared(p, start)
            + story.bared(p, end))


def is_belt(thing):
    return "chastity" in thing.name.lower()


def logo_shows(t, facts):
    """A logo shows while its garment does; on underwear under clothes, only where the shot shows it."""
    p, holder = t.owner, t.holder()
    if not holder:
        return True
    if any(names_garment(l, holder) for l in seen_layers(p, facts)):
        return True
    states = (facts.start[p], facts.end[p])
    if any(names_garment(l, holder) for s in states for l in story.hidden_under(p, s)):
        return False
    return any(re.search(r"\b%ss?\b" % re.escape(holder), story.dressed(p, s), re.I) for s in states)


def gather(facts, things, place_picture):
    found = [Picture(place_picture, "place", None)] if place_picture is not None else []
    for p in facts.present:
        found += [Picture(p.picture, "person", p)] if p.picture is not None else []
    seen_on = {p: seen_layers(p, facts) for p in facts.present}
    items = list(facts.items) + [t for t in things if t.owner in seen_on and not t.logo and t not in facts.items
                                 and any(names_garment(l, t.name.split()[-1]) for l in seen_on[t.owner])]
    belted = [p for p in facts.present if facts.start[p].belt or facts.end[p].belt]
    showing = [p for p in belted if any(s.belt and not story.belt_cover(p, s) for s in (facts.start[p], facts.end[p]))]
    items += [t for t in things if is_belt(t) and t not in items and showing and (t.owner is None or t.owner in showing)]
    hidden = {}
    for p in facts.present:
        still = {l.thing for l in story.hidden_under(p, facts.end[p])} - {l.thing for l in seen_on[p]}
        hidden[p] = {l.noun() for l in story.hidden_under(p, facts.start[p]) if l.thing in still}
    for t in things:
        if t.logo and t.picture is not None and t.owner in facts.present and logo_shows(t, facts):
            found.append(Picture(t.picture, "logo", t))
    for t in dict.fromkeys(items):
        last = t.name.lower().split()[-1]
        if t.picture is None or t.logo or (is_belt(t) and belted and not showing) or (
                t.owner in hidden and any(n == t.name.lower() or n.endswith(last) for n in hidden[t.owner])):
            continue
        found.append(Picture(t.picture, "item", t))
    return found


def arrange(found, numbered=()):
    """The order a shot's pictures are numbered in: as the shot's chain has numbered them so far, then new ones (the
    place, each person's picture, items, logos), so a person keeps the same number from shot to shot."""
    first = {key: i for i, key in enumerate(numbered)}
    roles = {"place": 0, "person": 1, "item": 1, "logo": 3}

    def rank(x):
        slot = getattr(x.owner, "slot", 0) or 0
        return -1 if x.role == "place" else 2000 + slot if x.role == "logo" else slot if x.role == "person" \
            else 1000 + slot

    return sorted(found, key=lambda x: (first.get((x.owner, x.role), len(first)), rank(x), roles[x.role]))


def in_picture_order(people, ordered):
    first = {}
    for number, x in enumerate(ordered):
        if x.role == "person":
            first.setdefault(x.owner, number)
    return sorted(people, key=lambda p: first.get(p, len(ordered)))


def picture_names(ordered):
    out = []
    for number, x in enumerate(ordered, 1):
        name = ("the place" if x.role == "place" else "logo on %s's %s" % (x.owner.owner.name, x.owner.garment)
                if x.role == "logo" else x.owner.name)
        out.append("<Picture %d> %s" % (number, name))
    return out


def about(name, description):
    """A description as a sentence about someone ('Mia is a woman, 28...'), never 'Mia: ...', which scripts use for a
    line of dialogue."""
    text = story.keep_printed(description).strip().rstrip(".").strip()
    if re.match(r"(?:is|are|was|has|have|had|wears|wore|looks|seems|stands|sits|lives|works|likes|loves|carries|keeps|"
                r"always|never|often|usually|still)\b", text, re.I):
        return "%s %s." % (name, text)
    if re.match(r"(?:her|his|their|its)\b", text, re.I):
        return "%s, %s." % (name, text)
    return "%s is %s." % (name, text)


def hem_line(p, cover):
    """A skirt or dress with underwear hidden under it, said so it keeps hanging with its hem down."""
    hangs = HANGS.get(story.garment_kind(cover), HANGS["dress"]) % p.word("possessive")
    return ("%s's %s %s as one open piece of fabric around both legs together; its hem sits at mid-thigh or lower and "
            "stays down through every movement." % (p.name, cover, hangs))


def color_of(p, garment):
    near = r"(?:(?!(?:and|with|over|under)\b)[\w-]+\s+){0,3}%s\b" % re.escape(garment.split()[-1])
    for text in (garment, p.description or ""):
        m = re.search(near, text, re.I)
        color = COLOR.search(m.group(0)) if m else None
        if color:
            return color.group(0).lower()
    return ""


def diaper_look(p, layer, over=""):
    """The shape and color of a diaper the shot shows: asked only for 'a diaper', a video model draws panties or
    shorts in the color of the skirt over it."""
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
    return line + (" Its %s stands out against %s %s %s." % (color, her, shade, over.split()[-1])
                   if shade and shade != color else "")


def peek_line(p, layer, how):
    his, noun = p.word("possessive"), layer.noun()
    many = plural(noun)
    words = {"name": p.name, "his": his, "cover": layer.cover, "noun": noun, "is": "are" if many else "is",
             "it": "them" if many else "it", "peeks": "peek" if many else "peeks"}
    return "Under %s %s, %s wears %s.%s %s" % (his, layer.cover, p.name, layer.thing, diaper_look(p, layer, layer.cover),
                                               REVEAL[how] % words)


def diaper_sound(p, facts):
    """The sound p's diaper makes as p moves, when p has it on the whole shot. A diaper the shot does not show is
    heard, not named: the sound comes from under the clothes over it."""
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
    return "Every time %s moves, %s, falling quiet the moment the movement stops." % (p.name, heard)


def layer_lines(p, facts):
    """What p wears under p's clothes, said only where the shot shows it: a video model draws what a prompt names, so
    covered underwear goes unnamed and the skirt or dress over it keeps its hem down instead."""
    start, end = facts.start[p], facts.end[p]
    his = p.word("possessive")
    out = ["%s wears %s under %s %s; when the %s %s off, the %s shows and stays on %s.%s" % (
        p.name, l.thing, his, l.cover, l.garment, "come" if l.plural() else "comes", l.noun(), p.word("object"),
        diaper_look(p, l)) for l in story.revealed(p, start, end) if not story.CHASTITY.search(l.thing)]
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
                         and story.OPEN_WORD.search(l.cover))
    return out + [hem_line(p, cover) for cover in hems]


def own_clothes(p, facts):
    """p's clothing comes from the prompt, not p's picture, once the story has changed p's outfit."""
    return story.outfit_changed(facts.start[p]) or story.outfit_changed(facts.end[p])


def picture_line(p, labels, own):
    """Which picture shows p, with p's name, so with two women in a shot H3 cannot tie one's picture to the other.
    `own`: p's clothing follows the prompt, not the picture."""
    full = labels.get((p, "person"))
    if not full:
        return ""
    if own:
        return "%s's face, hair and body look exactly like %s, but %s's clothing follows this prompt, not the picture." \
            % (p.name, full, p.name)
    return "%s looks exactly like %s." % (p.name, full)


def still_line(present, action):
    """Everyone moves only as the prompt says: given time to fill, a video model has people dance, sway, rock or bounce
    in place. Any of those the shot itself describes is left out of the list."""
    if not present:
        return ""
    banned = [word for word, pattern in IDLE if not re.search(r"\b%s\b" % pattern, action, re.I)]
    line = "%s %s only as this prompt describes and otherwise %s still in place" % (
        join(p.name for p in present), "move" if len(present) > 1 else "moves", "hold" if len(present) > 1 else "holds")
    if not banned:
        return line + "."
    return line + ", with no %s." % (banned[0] if len(banned) == 1 else ", ".join(banned[:-1]) + " or " + banned[-1])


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
            many = len(stay_off) > 1 or plural(stay_off[0])
            out.append("%s's %s %s off the whole shot." % (p.name, join(stay_off), "stay" if many else "stays"))
        out += layer_lines(p, facts)
        out.append(diaper_sound(p, facts))
    return [x for x in out if x]


def item_lines(ordered, labels):
    out = []
    for x in ordered:
        if x.role != "item":
            continue
        t = x.owner
        name = sentence(t.label()).rstrip(".")
        if t.description and story.thing_name(story.MEMORY_TAG.sub(" ", t.description)).lower() != t.name.lower():
            out.append(about(name, t.description))
        out.append(("From the front, %s looks exactly like %s." if is_belt(t) else "%s looks exactly like %s.")
                   % (t.label() if is_belt(t) else name, labels[(t, "item")]))
    return out


def logo_lines(ordered, labels):
    out = []
    for x in ordered:
        if x.role == "logo":
            t = x.owner
            picture, holder = labels[(t, "logo")], t.holder() or "clothes"
            only = " alone" if story.UNDERWEAR_WORD.search(holder) else ""
            out.append("The logo on the %s of %s's %s looks exactly like %s, with the same shapes, colors and "
                       "lettering, printed flat on the %s%s and moving with it; %s shows only this logo, never the "
                       "whole %s or anything else in the scene." % (t.where or "front", t.owner.name,
                                                                    t.garment or "clothes", picture, holder, only,
                                                                    picture, holder))
    return out


def speech_marks(text, lines):
    """The paragraph with each line in its spoken form: a gagged line as muffled sound, a line said aloud as H3's own
    dialogue block, <d>[English] words</d>, in place of its quote marks (H3 says only what stands inside <d>). Wordless
    cries keep their quote marks."""
    for line in sorted(lines, key=lambda l: -l.start):
        if line.muffled:
            said = "(muffled, wordless sounds through %s gag)" % line.speaker.word("possessive")
        elif line.sound:
            continue
        else:
            said = "<d>[%s] %s</d>" % (LANGUAGE, text[line.start + 1:line.end - 1].strip())
        text = text[:line.start] + said + text[line.end:]
    return text


def speaker_ids(lines):
    ids = {}
    for line in lines:
        if line.speaker is not None and line.speaker not in ids:
            ids[line.speaker] = "(S%d)" % (len(ids) + 1)
    return ids


def tag_speakers(text, spoken, ids, names):
    """Each speaker's voice tag, (S1), (S2)..., after the name that goes with their first line: the last mention
    before it, else the first after it; never inside a dialogue block or between a name and its 's."""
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


def speech_lines(facts, gagged, ids):
    spoken = [l for l in facts.lines if not l.muffled and not l.sound]
    if not spoken:
        return ([WORDLESS] if facts.present else [EMPTY]), [], []
    speakers = list(dict.fromkeys(l.speaker for l in spoken if l.speaker is not None))
    called = ["%s %s" % (p.name, ids[p]) if p in ids else p.name for p in speakers]
    if len(speakers) == 1:
        out = ["Only %s speaks, saying only the words inside %s <d> blocks, exactly once each and nothing else; every "
               "other voice in the shot is wordless." % (called[0], speakers[0].word("possessive"))]
    elif speakers:
        out = ["Only %s speak, each saying only the words inside their own <d> blocks, exactly once each and nothing "
               "else; every other voice in the shot is wordless." % join(called)]
    else:
        out = ["Only one voice speaks, saying only the words inside the <d> blocks, exactly once each and nothing "
               "else; every other voice in the shot is wordless."]
    out.append(SPOKEN_ONLY)
    out.append(TALKS_AFTER_ACTION if timing.parts(facts.shot.text, spoken)[0] >= timing.MOVE else STARTS_TALKING)
    out += ["%s stays off screen in this shot; only %s voice is heard." % (p.name, p.word("possessive"))
            for p in speakers if p in facts.off]
    quiet = [p for p in facts.present if p not in speakers and p not in gagged]
    out += ["%s's only sounds are the wordless ones this prompt describes." % p.name if p in facts.sounds
            else "%s stays silent the whole time, %s lips closed." % (p.name, p.word("possessive")) for p in quiet]
    return out, spoken, quiet


def compose(facts, scene, things, place_picture, opens_fresh, names=None, numbered=()):
    """The prompt and pictures for one shot. `numbered` is the order the shot's chain has numbered pictures in so
    far; the result's `order` is this shot's, for the next shot of the chain."""
    names = names or story.name_forms(facts.present)
    ordered = arrange(gather(facts, things, place_picture), numbered)
    labels = {(x.owner, x.role): "<Picture %d>" % n for n, x in enumerate(ordered, 1)}
    people = in_picture_order(facts.present, ordered)
    belt_label = next((labels[(x.owner, "item")] for x in ordered if x.role == "item" and is_belt(x.owner)), None)
    gagged = [p for p in facts.present if facts.start[p].gag and facts.end[p].gag]
    parts = [sentence(scene)] if scene else []
    if (None, "place") in labels:
        parts.append("The place looks exactly like %s." % labels[(None, "place")])
    parts.append(VIEWS.get(facts.view, ""))
    parts += person_lines(people, labels, facts)
    parts += body_lines(people, labels)
    parts += item_lines(ordered, labels)
    parts += logo_lines(ordered, labels)
    parts += state_lines(facts, belt_label)
    parts += belt_lines(facts, belt_label)
    parts += facts.moves
    if ordered:
        parts.append(KEEP)
        if any((p, "person") in labels and own_clothes(p, facts) for p in facts.present):
            parts.append(CLOTHES_EXCEPTION)
    parts = [story.keep_printed(x) for x in parts if x]
    aloud = sorted((l for l in facts.lines if not l.muffled and not l.sound), key=lambda l: l.start)
    ids = speaker_ids(aloud)
    action = tag_speakers(story.unquote_written(speech_marks(facts.shot.text, facts.lines)), aloud, ids, names)
    parts += printed_lines([w for x in parts + [action] for w in story.printed_words(x)])
    parts.append(OPENS + action if opens_fresh else action)
    plain = story.masked(facts.shot.text)
    parts.append(still_line(people, plain))
    said, spoken, quiet = speech_lines(facts, gagged, ids)
    parts += said + ([] if MUSIC.search("%s %s" % (scene, plain)) else [NO_MUSIC]) + [ONLY]
    inside = ["%s inside %s" % (p.name, facts.end[p].inside or facts.start[p].inside) for p in facts.present
              if facts.start[p].inside or facts.end[p].inside]
    return Written(text=" ".join(x for x in parts if x), pictures=[x.image for x in ordered],
                   names=picture_names(ordered), spoken=spoken, gagged=gagged, quiet=quiet, inside=inside,
                   order=[(x.owner, x.role) for x in ordered])


def compose_inset(text, everyone):
    present = story.named_in(text, everyone)
    found = [Picture(p.picture, "person", p) for p in present if p.picture is not None]
    ordered = arrange(found)
    labels = {(x.owner, x.role): "<Picture %d>" % n for n, x in enumerate(ordered, 1)}
    parts = []
    for p in in_picture_order(present, ordered):
        parts.append(picture_line(p, labels, False))
        description = story.dressed(p, story.Status())
        if description:
            parts.append(about(p.name, description))
    if ordered:
        parts.append(KEEP)
    parts = [story.keep_printed(x) for x in parts if x]
    action = story.keep_printed(text)
    parts += printed_lines([w for x in parts + [action] for w in story.printed_words(x)])
    parts += [OPENS + sentence(action), still_line(in_picture_order(present, ordered), story.masked(text)), ONLY]
    return Written(text=" ".join(x for x in parts if x), pictures=[x.image for x in ordered],
                   names=picture_names(ordered))
