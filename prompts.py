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
DIAPER = re.compile(r"\b(?:diapers?|diapered|nappy|nappies|pull-?ups?)\b", re.I)
DIAPER_COLOUR = re.compile(r"\b(?:white|pink|blue|purple|lilac|lavender|yellow|green|red|black|grey|gray|clear|"
                           r"transparent|printed|patterned|pastel|colou?red|cloth|with)\b", re.I)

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
                      r"glasses|makeup|smile|voice|wearing|wears|dressed|shirt|dress|jacket|coat|suit|jeans|skirt|boots|"
                      r"shoes|uniform|years? old|age|shorts|pants|trousers|leggings|tights|stockings|socks|blouse|"
                      r"sweater|hoodie|cardigan|bra|panties|underwear|lingerie|diaper|nappy|onesie|pajamas|pyjamas|"
                      r"gown|robe|vest|corset|apron|heels|sneakers|sandals|gloves|hat|cap|scarf|clothes|clothing|"
                      r"outfit)\b", re.I)
ON_A_PART = re.compile(r"\b(?:%s|%s|%s|%s|%s)\s+(?:[a-z-]+\s+)?(?:%s)\b" % (THIN, HEAVY, SHAPED, FIT, SIZES, PARTS), re.I)
SMALL = re.compile(r"\b(?:petite|tiny|slight|short|little|small\s+(?:frame|build|body|stature))\b", re.I)
LARGE = re.compile(r"\b(?:tall|big|large|huge|giant|muscular|stocky|heavyset|burly|hulking|brawny)\b", re.I)
FILLER = re.compile(r"^(?:(?:a|an|the|very|quite|rather)\s+)+|\s+(?:woman|man|girl|boy|lady|guy|person)$", re.I)


@dataclass
class Picture:
    image: object
    role: str
    owner: object
    at: int


@dataclass
class Written:
    text: str
    pictures: list
    names: list
    spoken: list = field(default_factory=list)
    gagged: list = field(default_factory=list)
    quiet: list = field(default_factory=list)
    inside: list = field(default_factory=list)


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
    """Design of a belt going on in this shot, or of a belt the shot only mentions."""
    out = []
    for p in facts.present:
        start, end = facts.start[p], facts.end[p]
        if end.belt and not start.belt and not story.belt_cover(p, end):
            out.append(belt_going_on(p, belt_label))
    belted = any(facts.start[p].belt or facts.end[p].belt for p in facts.present)
    if not out and not belted and re.search(r"\bchastity\b", story.masked(facts.shot.text), re.I):
        look, body, back = belt_design("the wearer's", belt_label)
        out.append("The chastity belt in this shot is made for a woman's body%s: %s. %s." % (look, body, back))
    return out


def diaper_look(p, thing, pictured):
    """What a diaper looks like, spelled out, so the video model draws a diaper and not a thong or briefs: full cover
    of the crotch and bottom, wide padded panels front and back, leg cuffs, fastenings, thick and puffy. The
    person's own words (colour, print, cloth, pull-up) are kept."""
    his, she = p.word("possessive"), p.word("subject")
    m = DIAPER.search(thing)
    word = m.group(0).lower()
    pull, cloth = word.startswith("pull"), bool(re.search(r"\bcloth\b", thing, re.I))
    if pictured:
        kind = "diaper"
    else:
        pre = re.sub(r"^(?:(?:a|an|the|her|his|their|some|wearing|wears|in|with)\b\s*)+", "", thing[:m.start()].strip(),
                     flags=re.I)
        pre = re.sub(r"\b(?:thick|thicker|puffy|bulky|padded)\b,?\s*", "", pre, flags=re.I).strip(" ,")
        base = "pull-up diaper" if pull else ("diaper" if cloth else "disposable diaper")
        colour = "" if DIAPER_COLOUR.search(thing) else "white "
        kind = " ".join(x for x in (pre, colour + base, thing[m.end():].strip(" ,")) if x)
    fasten = ("an elastic waistband all the way around %s waist" % his if pull
              else "pins or snaps at each hip" if cloth else "wide fastening tabs at each hip")
    return ("%s's diaper is unmistakably a diaper: a thick, puffy %s that covers %s whole crotch and bottom, with a "
            "wide padded front panel reaching up to just below %s navel, a wide padded back panel that covers both of "
            "%s buttocks completely, snug padded leg cuffs around the tops of %s thighs and %s; it bulges between %s "
            "legs and crinkles as %s moves." % (p.name, kind, his, his, his, his, fasten, his, she))


def chain_look(p, pictured):
    """What a crotch chain is, spelled out: worn under clothing, locked on, only described where it shows."""
    his = p.word("possessive")
    shaped = "shaped like its picture: " if pictured else ""
    return ("%s's crotch chain is %sa thick, mirror-polished steel chain locked tightly around %s waist, with a length "
            "of the same chain pulled very tight between %s legs so it bites deep into %s vagina, running up to the "
            "back of the waist chain, where a padlock secures it so it cannot be removed; it stays locked on the whole "
            "time." % (p.name, shaped, his, his, his))


def diaper_lines(facts, ordered):
    """The look of every diaper or crotch chain that shows in this shot: worn openly, or shown when the clothes over
    it come off."""
    out = []
    for p in facts.present:
        start, end = facts.start[p], facts.end[p]
        found = ([l.thing for l in story.revealed(p, start, end)] + [l.thing for l in story.shown_layers(p, start)]
                 + [l.thing for l in story.shown_layers(p, end)] + [l.thing for l, _ in peeking(p, facts)])
        showing = [t for t in dict.fromkeys(found) if story.thing_worn(t, start) or story.thing_worn(t, end)]
        nappies = [t for t in showing if DIAPER.search(t)]
        if nappies:
            pictured = any(x.role == "item" and DIAPER.search(x.owner.name) and x.owner.owner in (None, p)
                           for x in ordered)
            out.append(diaper_look(p, nappies[0], pictured))
        if any(story.CROTCH_CHAIN.search(t) for t in showing):
            pictured = any(x.role == "item" and story.CROTCH_CHAIN.search(x.owner.name)
                           and x.owner.owner in (None, p) for x in ordered)
            out.append(chain_look(p, pictured))
    return out


def reveal_inline(action, facts):
    """Put what shows underneath into the very sentence where the clothes come off ('Mia takes off her shorts,
    revealing the diaper she is wearing underneath, which stays on her'), since the action sentence is what the
    video model follows most closely; a bare 'takes off her shorts' reads as baring herself."""
    reveals = [(p, l) for p in facts.present for l in story.revealed(p, facts.start[p], facts.end[p])
               if "chastity" not in l.noun()]
    if not reveals:
        return action
    plain = story.masked(action)
    spans = story.sentences(action)
    placed = {}
    for p, layer in reveals:
        covers = [w for w in [layer.garment] + story.cover_words(layer.cover) if w]
        at = None
        for i, (a, b) in enumerate(spans):
            part = plain[a:b]
            if REMOVAL_CUE.search(part) and any(re.search(r"\b%s\b" % re.escape(c), part, re.I) for c in covers):
                at = i
                break
        placed.setdefault(at, []).append((p, layer))
    for at in sorted((k for k in placed if k is not None), reverse=True):
        a, b = spans[at]
        end = len(action[:b].rstrip())
        stop = end - 1 if action[end - 1:end] in ".!?" else end
        action = action[:stop] + revealing(placed[at]) + action[stop:]
    if None in placed:
        action = action.rstrip() + " " + shows_now(placed[None])
    return action


def shows_now(found):
    """What shows once the clothes are off, when no sentence names the garment coming off ('Mia strips naked.')."""
    if len(found) == 1:
        p, layer = found[0]
        noun = layer.noun()
        many = noun.endswith("s") and not noun.endswith("ss")
        return "%s's %s now %s and %s on %s." % (p.name, noun, "show" if many else "shows",
                                                  "stay" if many else "stays", p.word("object"))
    return "%s now show and stay on them." % join("%s's %s" % (p.name, l.noun()) for p, l in found)


def revealing(found):
    if len(found) == 1:
        p, layer = found[0]
        noun = layer.noun()
        many = noun.endswith("s") and not noun.endswith("ss")
        return ", revealing the %s %s is wearing underneath, which %s on %s" % (
            noun, p.word("subject"), "stay" if many else "stays", p.word("object"))
    return ", revealing %s underneath, which stay on them" % join("%s's %s" % (p.name, l.noun()) for p, l in found)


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


POSE_WORDS = {"sitting": "seated", "standing": "standing", "lying": "lying", "kneeling": "kneeling"}
POSE_HOLD = {"sitting": "does not stand up", "standing": "does not sit or lie down", "lying": "does not get up",
             "kneeling": "does not get up"}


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


def first_sentence(text):
    spans = story.sentences(text)
    if not spans:
        return text, ""
    a, b = spans[0]
    return text[:b], text[b:]


def mention_at(text, names, thing):
    low = story.masked(text)
    if isinstance(thing, story.Person):
        hits = [m.start() for f in names.get(thing, [thing.name]) for m in re.finditer(r"\b%s\b" % re.escape(f), low)]
    else:
        words = thing.name.lower().split()
        hits = [m.start() for f in {thing.name.lower(), words[-1]}
                for m in re.finditer(r"\b%s\b" % re.escape(f), low.lower())]
    return min(hits) if hits else 10 ** 6


def gather(facts, things, place_picture, text, names):
    found = []
    if place_picture is not None:
        found.append(Picture(place_picture, "place", None, -1))
    for order, p in enumerate(facts.present):
        at = mention_at(text, names, p)
        at = at if at < 10 ** 6 else 10 ** 5 + order
        if p.picture is not None:
            found.append(Picture(p.picture, "person", p, at))
        if p.face is not None:
            found.append(Picture(p.face, "face", p, at))
    items = list(facts.items)
    belted = [p for p in facts.present if facts.start[p].belt or facts.end[p].belt]
    showing = [p for p in belted if (facts.start[p].belt and not story.belt_cover(p, facts.start[p]))
               or (facts.end[p].belt and not story.belt_cover(p, facts.end[p]))]
    if showing:
        items += [t for t in things if is_belt(t)]
    hidden = {}
    for p in facts.present:
        still = {l.thing for l in story.hidden_under(p, facts.end[p])}
        hidden[p] = {l.noun() for l in story.hidden_under(p, facts.start[p]) if l.thing in still}
    seen = set()
    for t in things:
        if t.logo and t.picture is not None and t.owner in facts.present and (
                logo_shows(t, facts.start[t.owner]) or logo_shows(t, facts.end[t.owner])):
            seen.add(id(t))
            found.append(Picture(t.picture, "logo", t, mention_at(text, names, t.owner)))
    for t in items:
        if t.picture is None or id(t) in seen or t.logo:
            continue
        if is_belt(t) and belted and not showing:
            continue
        if t.owner in hidden and any(n == t.name.lower() or n.endswith(t.name.lower().split()[-1])
                                     for n in hidden[t.owner]):
            continue
        seen.add(id(t))
        found.append(Picture(t.picture, "item", t, mention_at(text, names, t)))
    return found


def logo_shows(t, status):
    """A logo is on screen while its owner still wears the garment it is printed on."""
    return bool(re.search(r"\b%ss?\b" % re.escape(t.holder()), story.dressed(t.owner, status), re.I))


def logo_lines(ordered, labels):
    out = []
    for x in ordered:
        if x.role != "logo":
            continue
        t = x.owner
        picture = labels[(t, "logo")]
        out.append("The logo on the %s of %s's %s looks exactly like %s, with the same shapes, colors and lettering, "
                   "printed flat on the %s and moving with it; %s shows only this logo, never the whole %s or "
                   "anything else in the scene." % (t.where or "front", t.owner.name, t.garment, picture, t.holder(),
                                                    picture, t.holder()))
    return out


def is_belt(thing):
    name = thing.name.lower()
    return "chastity" in name or name.endswith("belt")


def steady_rank(x):
    """Continuing shots number their pictures in the same order every time (the place, then people and items in
    character memory order), so a person keeps the same picture number from shot to shot and the model does not swap
    faces between people."""
    if x.role == "place":
        return -1
    slot = getattr(x.owner, "slot", None) or 0
    if x.role == "logo":
        return 2000 + slot
    return slot if x.role in ("person", "face") else 1000 + slot


def arrange(found, fresh, text, names):
    roles = {"place": 0, "person": 1, "face": 2, "item": 1, "logo": 3}
    ordered = sorted(found, key=lambda x: (x.at, roles[x.role]))
    if not fresh:
        return sorted(found, key=lambda x: (steady_rank(x), roles[x.role]))
    opening, _ = first_sentence(text)
    faces = [x for x in ordered if x.role == "face"]
    logos = [x for x in ordered if x.role == "logo"]
    rest = [x for x in ordered if x.role not in ("face", "logo")]
    lead = None
    named = [x for x in rest if x.role in ("person", "item") and x.at < len(opening)]
    if named:
        lead = min(named, key=lambda x: x.at)
    elif any(x.role == "place" for x in rest):
        lead = next(x for x in rest if x.role == "place")
    elif any(x.role == "person" for x in rest):
        lead = next(x for x in rest if x.role == "person")
    if lead is not None:
        return faces + [x for x in rest if x is not lead] + logos + [lead]
    return faces + rest + logos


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


def peeking(p, facts):
    """Layers under a skirt or dress that this shot shows with the skirt or dress still on (story.peeked), the
    chastity belt aside (it has its own wording). When someone else here also has something covered, the layer has to
    be named as hers (story.peeked)."""
    rivals = tuple(q.name for q in facts.present if q is not p and story.hidden_under(q, facts.end[q]))
    return [(l, how) for l, how in story.peeked(p, facts.end[p], facts.shot.text, rivals) if "chastity" not in l.noun()]


def peek_words(p, layer, how):
    """How a layer under a skirt or dress shows while the skirt or dress stays on: beneath its hem as it rides up when
    she bends over, or where it is lifted."""
    his, she = p.word("possessive"), p.word("subject")
    noun, cover = layer.noun(), story.bare_cover(layer.cover)
    keep = "%s keeps %s %s on over %s %s the whole shot, and the %s stays on %s" % (
        p.name, his, cover, his, noun, noun, p.word("object"))
    shows = {"bend": "as %s bends over, the %s rides up at the back and the %s shows clearly beneath its hem"
                     % (she, cover, noun),
             "lift": "where the %s is lifted, the %s shows clearly beneath it" % (cover, noun)
             }.get(how, "the %s shows clearly beneath the hem of %s %s" % (noun, his, cover))
    return "%s; %s." % (keep, shows)


def person_lines(present, labels, facts):
    out = []
    for p in present:
        start, end = facts.start[p], facts.end[p]
        his = p.word("possessive")
        description = story.dressed(p, start)
        if description:
            out.append(about(p.name, description))
        for layer in story.revealed(p, start, end):
            if "chastity" in layer.noun():
                continue
            out.append("%s wears %s under %s %s; when the %s %s off, the %s shows and stays on %s." % (
                p.name, layer.thing, his, layer.cover, layer.garment, "come" if layer.plural() else "comes",
                layer.noun(), p.word("object")))
        still_shown = {l.thing for l in story.shown_layers(p, end)}
        for layer in story.shown_layers(p, start):
            if layer.thing in still_shown and "chastity" not in layer.noun():
                out.append("%s keeps the %s on the whole shot." % (p.name, layer.noun()))
        still_off = story.off_garments(p, end)
        stay_off = [w for w in story.off_garments(p, start) if w in still_off]
        if stay_off:
            plural = len(stay_off) > 1 or stay_off[0] in ("clothes", "clothing") or (
                stay_off[0].endswith("s") and not stay_off[0].endswith("ss"))
            out.append("%s's %s %s off the whole shot." % (p.name, join(stay_off), "stay" if plural else "stays"))
        action = story.masked(facts.shot.text)
        still = {l.thing for l in story.hidden_under(p, end)}
        peeks = {l.thing: how for l, how in peeking(p, facts)}
        for layer in story.hidden_under(p, start):
            if layer.thing in still and layer.thing in peeks and layer.cover:
                out.append(peek_words(p, layer, peeks[layer.thing]))
                continue
            if layer.thing in still and layer.cover and re.search(r"\b%ss?\b" % re.escape(layer.noun()), action, re.I):
                out.append("The %s stays completely hidden under %s's %s for the whole shot; no part of it shows." % (
                    layer.noun(), p.name, layer.cover))
        full, face = labels.get((p, "person")), labels.get((p, "face"))
        if full and (story.outfit_changed(start) or story.outfit_changed(end)):
            out.append("%s's face, hair and body look exactly like %s, but %s clothing follows this prompt, not the "
                       "picture." % (p.name, full, his))
            if face:
                out.append("%s face matches %s." % (his.capitalize(), face))
        elif full and face:
            out.append("%s looks exactly like %s, and %s face matches %s." % (p.name, full, p.word("possessive"), face))
        elif full:
            out.append("%s looks exactly like %s." % (p.name, full))
        elif face:
            out.append("%s's face matches %s." % (p.name, face))
    return out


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


def compose(facts, scene, things, place_picture, opens_fresh, names=None):
    names = names or story.name_forms(facts.present)
    text = facts.shot.text
    found = gather(facts, things, place_picture, text, names)
    ordered = arrange(found, opens_fresh, text, names)
    labels = label_map(ordered)
    belt_label = next((labels[(x.owner, "item")] for x in ordered if x.role == "item"
                       and ("chastity" in x.owner.name.lower() or x.owner.name.lower().endswith("belt"))), None)
    gagged = [p for p in facts.present if facts.start[p].gag and facts.end[p].gag]
    parts = []
    if scene:
        parts.append(sentence(scene))
    if labels.get((None, "place")):
        parts.append("The place looks exactly like %s." % labels[(None, "place")])
    if facts.view in VIEWS:
        parts.append(VIEWS[facts.view])
    parts += person_lines(facts.present, labels, facts)
    parts += body_lines(facts.present, labels)
    parts += item_lines(ordered, labels)
    parts += logo_lines(ordered, labels)
    parts += state_lines(facts, belt_label)
    parts += belt_lines(facts, belt_label)
    parts += diaper_lines(facts, ordered)
    parts += facts.moves
    if ordered:
        parts.append(KEEP)
        if any(labels.get((p, "person")) and (story.outfit_changed(facts.start[p]) or story.outfit_changed(facts.end[p]))
               for p in facts.present):
            parts.append(CLOTHES_EXCEPTION)
    parts = [story.keep_printed(x) for x in parts]
    aloud = sorted((l for l in facts.lines if not l.muffled and not l.sound), key=lambda l: l.start)
    ids = speaker_ids(aloud)
    action = reveal_inline(story.unquote_written(speech_marks(text, facts.lines)), facts)
    action = tag_speakers(action, aloud, ids, names)
    parts += printed_lines([w for x in parts + [action] for w in story.printed_words(x)])
    parts.append(OPENS + action if opens_fresh else action)
    said, spoken, quiet = speech_lines(facts, gagged, ids)
    parts += said
    parts.append(ONLY)
    inside = ["%s inside %s" % (p.name, facts.end[p].inside or facts.start[p].inside) for p in facts.present
              if facts.start[p].inside or facts.end[p].inside]
    return Written(text=" ".join(x for x in parts if x), pictures=[x.image for x in ordered],
                   names=picture_names(ordered), spoken=spoken, gagged=gagged, quiet=quiet, inside=inside)


def compose_inset(text, everyone):
    reader = story.Names(everyone)
    present = reader.named(text)
    names = story.name_forms(everyone)
    found = []
    for p in present:
        at = mention_at(text, names, p)
        if p.picture is not None:
            found.append(Picture(p.picture, "person", p, at))
        if p.face is not None:
            found.append(Picture(p.face, "face", p, at))
    ordered = arrange(found, True, text, names)
    labels = label_map(ordered)
    parts = []
    for p in present:
        description = story.dressed(p, story.Status())
        if description:
            parts.append(about(p.name, description))
        full, face = labels.get((p, "person")), labels.get((p, "face"))
        if full:
            parts.append("%s looks exactly like %s." % (p.name, full))
        if face:
            parts.append("%s's face matches %s." % (p.name, face))
    if ordered:
        parts.append(KEEP)
    parts = [story.keep_printed(x) for x in parts]
    action = story.keep_printed(text)
    parts += printed_lines([w for x in parts + [action] for w in story.printed_words(x)])
    parts.append(OPENS + sentence(action))
    parts.append(ONLY)
    return Written(text=" ".join(parts), pictures=[x.image for x in ordered], names=picture_names(ordered))
