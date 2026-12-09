import re
from dataclasses import dataclass, field

from . import story
from . import timing

ONLY = ("Show only what this prompt describes: the people, objects, places, actions and sounds it names, each exactly "
        "as and where it says, in one continuous take, with every sound coming from something happening in the scene.")
KEEP = "Everyone and everything shown in a picture keeps exactly the look, shape, colors and details of that picture."
CLOTHES_EXCEPTION = ("Clothing is the one exception: each person wears only what this prompt describes, and anything this "
                     "prompt says has come off stays off, even where a picture shows it.")
OPENS = "The video opens directly on the scene itself, and the action starts right away: "
SOUNDS = "The only sounds are breathing, movement, the sounds of the place and the sounds this prompt describes."
SOUNDS_SAID = ("The only sounds are the <d> lines, breathing, movement, the sounds of the place and the sounds this prompt "
               "describes.")
EMPTY = "The place stands empty; the only sounds are the sounds of the place and the sounds this prompt describes."
STARTS_TALKING = "The first <d> line starts right as the shot begins."
TALKS_AFTER_ACTION = ("The action written before the first <d> line plays out in full first, and the first <d> line starts "
                      "as soon as it is done.")
SPOKEN_ONLY = ("Only the words inside <d> blocks are said aloud; every other word of this prompt describes the picture and "
               "the sound.")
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
THONG = re.compile(r"\b(?:thongs?|g-?strings?|string\s+panties)\b", re.I)
FABRIC = re.compile(r"\b(?:lace|satin|silk|cotton|mesh|leather|latex|vinyl|pvc|lycra|spandex|nylon|velvet)\b", re.I)
REVEAL = {"lift": "Once %(name)s's %(cover)s is lifted, the %(noun)s underneath %(is)s in plain view.",
          "show": "To show %(it)s, %(name)s lifts the hem of %(his)s %(cover)s and the %(noun)s underneath %(is)s in "
                  "plain view.",
          "bend": "As %(name)s bends over, %(his)s %(cover)s rides up and the %(noun)s underneath %(is)s in plain view.",
          "peek": "The %(noun)s %(peeks)s out below the hem of %(name)s's %(cover)s."}
GEAR_PEEK = {"lift": "%(name)s's %(cover)s %(stays)s; once its hem is lifted, %(seen)s.",
             "show": "To show it, %(name)s lifts the hem of %(his)s %(cover)s, which %(stays)s, and %(seen)s.",
             "bend": "As %(name)s bends over, the back of %(his)s %(cover)s rides up while it %(stays)s, and %(seen)s.",
             "peek": "%(name)s's %(cover)s %(stays)s, and %(seen)s."}
HANGS = {"skirt": "hangs from %s waist", "dress": "has a skirt that hangs from %s waist",
         "robe": "hangs loose past %s hips"}
WRISTS = {"handcuffs": "held together in handcuffs", "rope": "tied together with rope", "tape": "taped together",
          "zip ties": "held together with zip ties", "chains": "chained together",
          "leather cuffs": "buckled together in leather cuffs"}
ANKLES = dict(WRISTS, chains="held in shackles", handcuffs="held together in ankle cuffs")
LINKED = {"handcuffs": "the handcuffs on %s wrists", "leather cuffs": "the leather cuffs on %s wrists",
          "chains": "the chain between %s wrists"}
REAR_CHAIN = ("a rigid chain of thick, solid, mirrored steel links, as stiff and unbending as solid steel and always the "
              "same length")
BARE = {"chest": "bare from the waist up", "hips": "bare from the waist down", "legs": "bare-legged", "feet": "barefoot"}
POSES = {"sitting": "seated", "crouching": "crouched", "bending": "bent", "all-fours": "on all fours"}
STILL = {"standing": "%s stands still in one spot, upright and steady",
         "sitting": "%s stays seated in one spot, upright and steady",
         "kneeling": "%s stays kneeling in one spot, upright and steady",
         "squatting": "%s stays squatting in one spot, low and steady",
         "crouching": "%s stays crouched in one spot, low and steady",
         "bending": "%s stays bent over in one spot, steady",
         "all-fours": "%s stays on all fours in one spot, steady",
         "lying": "%s lies still in one spot",
         "": "%s stays still in one spot"}
MOUTH_ACTION = re.compile(r"\b(?:kiss\w*|lick\w*|suck\w*|eat|eats|eating|ate|bites?|biting|bit|drinks?|drinking|drank|"
                          r"sips?|sipping|swallow\w*|chew\w*|yawn\w*|tongue|pacifier|dummy|bottle|mouth\w*|lips|"
                          r"blows?|blowing|smok\w*|feeds?|feeding|fed|spits?|spitting)\b", re.I)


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


def facing(p, facts):
    if facts.view == "rear":
        return ("rear",)
    sides = ["rear" if facts.start[p].turned_away else "front"]
    for _, away in facts.turns.get(p, ()):
        side = "rear" if away else "front"
        if side != sides[-1]:
            sides.append(side)
    return tuple(sides)


def turn_words(p, side):
    return "once %s %s %s" % (p.word("subject"), "turn" if p.gender == "they" else "turns",
                              "around" if side == "rear" else "to face the camera")


def belt_parts(label):
    return ("a band", "a solid shield") if label else ("a polished steel band", "a smooth, solid, curved steel shield")


def loose_belt(label):
    band, shield = belt_parts(label)
    look = (" and looks exactly like the chastity belt in %s, with the same shape, design, material, color and finish"
            % label if label else "")
    return ("%s: %s and %s that hangs from the front of the band. At the back of the band, opposite the shield, the rear "
            "chain, %s, runs from a small padlock at the middle of the band down to the lower end of the shield"
            % (look, band, shield, REAR_CHAIN))


def belt_design(p, label, sides):
    band, shield = belt_parts(label)
    her = p.word("possessive")
    part = {"front": "%s hangs from the front of the band over %s crotch" % (shield, her),
            "rear": "the rear chain, %s, is locked taut from a small padlock at the middle of the band at the small of "
                    "%s back straight down between %s buttocks, so tight that it digs deep into %s ass"
                    % (REAR_CHAIN, her, her, her)}
    turns = "".join(", and %s, %s" % (turn_words(p, side), part[side]) for side in sides[1:])
    parts = list(dict.fromkeys(["the band"] + ["the shield" if side == "front" else "the rear chain" for side in sides]))
    look = (". %s look exactly like those of the chastity belt in %s, with the same shape, design, material, color and "
            "finish" % ((", ".join(parts[:-1]) + " and " + parts[-1]).capitalize(), label) if label else "")
    return ": %s fits snugly around %s waist, and %s%s%s" % (band, her, part[sides[0]], turns, look)


def chain_design(p, thing, sides):
    her = p.word("possessive")
    part = {"front": "from the front of the waist chain down between %s legs, pulled very tight so it bites deep into %s"
                     % (her, crotch_word(p)),
            "rear": "up between %s buttocks, pulled very tight, to the back of the waist chain, where it is tightly "
                    "padlocked to the waist chain so it cannot be removed" % her}
    turns = "".join(", and %s, that chain runs %s" % (turn_words(p, side), part[side]) for side in sides[1:])
    return ("a super tight crotch chain of thick, mirrored %s links, made only of chain with no shield or plate: one "
            "chain is pulled tight around %s waist, and a second chain runs %s%s"
            % (color_of(p, thing) or "steel", her, part[sides[0]], turns))


def crotch_word(p):
    return "%s %s" % (p.word("possessive"), "crotch" if p.gender == "he" else "vagina")


def chain_lines(facts):
    out = []
    for p in facts.present:
        start, end = facts.start[p], facts.end[p]
        before, after = story.worn_chain(p, start), story.worn_chain(p, end)
        if after and not before:
            out.append("The crotch chain locked onto %s in this shot is %s." % (p.name, chain_design(p, after,
                                                                                                   facing(p, facts))))
        elif before and not after:
            out.append("At the start of the shot, %s wears %s." % (p.name, chain_design(p, before, facing(p, facts))))
    return out


def leash_design(p):
    return ("has a small padlock at one end, locked through the ring at the front of %s slave collar, and a leather grip "
            "at the other end" % p.word("possessive"))


def leash_lines(facts):
    out = []
    for p in facts.present:
        start, end = facts.start[p], facts.end[p]
        if not p.chain_leash or start.leash:
            continue
        if story.leash_worn(p, start):
            out.append("%s's chain leash %s." % (p.name, leash_design(p)))
        elif end.leash:
            out.append("Whenever %s's chain leash is on %s, it %s." % (p.name, p.word("object"), leash_design(p)))
        holder = next((q for q in facts.present if q.name == end.leash), None)
        if holder:
            out.append("Once %s has hold of the leash, %s %s it by its leather grip." % (
                holder.name, holder.word("subject"), "hold" if holder.gender == "they" else "holds"))
    return out


def state_words(p, s, present, belt_label, sides):
    his = p.word("possessive")
    out = []
    if s.inside:
        bars = ", behind its bars" if re.search(r"\b(?:cage|kennel|cell|crate)\b", s.inside) else ""
        out.append(("inside", "%s stays inside %s%s" % (p.name, s.inside, bars)))
    if s.wrists:
        place = {"back": " behind %s back" % his, "front": " in front of %s" % p.word("object"),
                 "head": " above %s head" % his}.get(s.wrists_where, "")
        out.append(("wrists", "%s's wrists are %s%s" % (p.name, WRISTS.get(s.wrists, WRISTS["rope"]), place)))
    if s.ankles:
        out.append(("ankles", "%s's ankles are %s" % (p.name, ANKLES.get(s.ankles, ANKLES["rope"]))))
    if s.held and story.chained_to_wrists(s):
        out.append(("held", "A chain from %s is locked to %s" % (s.held.split(" to ", 1)[1],
                                                                  LINKED[s.wrists] % ("%s's" % p.name))))
    elif s.held:
        out.append(("held", "%s is %s" % (p.name, s.held)))
    if s.gag:
        out.append(("gag", "%s's mouth is taped shut" % p.name if s.gag == "tape"
                    else "%s is gagged with a %s, filling %s mouth" % (p.name, s.gag, his)))
    if s.blindfold:
        out.append(("blindfold", "A blindfold covers %s's eyes" % p.name))
    if s.collar:
        out.append(("collar", "%s wears a %s around %s neck" % (p.name, "slave collar" if p.chain_leash else "collar",
                                                                 his)))
    if s.leash:
        holder = next((q for q in present if q.name == s.leash), None)
        if p.chain_leash:
            grip = ("which %s holds in %s hand" % (holder.name, holder.word("possessive")) if holder else "fastened to %s"
                    % s.leash if s.leash.startswith("the ") else "and the chain hangs down from the collar")
            out.append(("leash", "%s's chain leash %s, %s" % (p.name, leash_design(p), grip)))
        else:
            end = "%s's hand" % holder.name if holder else s.leash if s.leash.startswith("the ") else ""
            out.append(("leash", "A leash runs from the ring on %s's collar to %s" % (p.name, end) if end
                        else "A leash hangs from the ring on %s's collar" % p.name))
    if s.belt:
        out.append(("belt", "%s wears a locked chastity belt that is made for a woman's body%s" % (
            p.name, belt_design(p, belt_label, sides))))
    if s.naked:
        chain = story.worn_chain(p, s)
        kept = (["the chastity belt"] if s.belt else []) + ([chain_design(p, chain, sides)] if chain else [])
        out.append(("naked", "%s is naked apart from %s" % (p.name, " and ".join(kept)) if kept else "%s is naked"
                    % p.name))
    return out


def state_lines(facts, belt_label):
    out = []
    for p in facts.present:
        start, end = facts.start[p], facts.end[p]
        if start.pose:
            kind = start.pose.split()[0]
            pose = POSES.get(kind, kind) + start.pose[len(kind):]
            out.append("%s stays %s from the first frame to the last." % (p.name, pose) if start.pose == end.pose
                       else "At the start of the shot, %s is %s." % (p.name, pose))
        sides = facing(p, facts)
        kept = dict(state_words(p, end, facts.present, belt_label, sides))
        for key, words in state_words(p, start, facts.present, belt_label, sides):
            if key == "belt":
                hidden_start, hidden_end = story.belt_cover(p, start), story.belt_cover(p, end)
                if hidden_start and hidden_end:
                    continue
                if hidden_start:
                    out.append("%s's chastity belt is hidden under %s %s at the start of the shot and shows once the "
                               "%s %s off. %s." % (p.name, p.word("possessive"), hidden_start, hidden_start,
                                                   "come" if plural(hidden_start) else "comes", words))
                    continue
            if kept.get(key) == words:
                out.append(words + (", where they stay the whole shot." if key == "wrists" and start.wrists_where else
                                    "." if key in ("belt", "naked", "collar") else " the whole shot."))
            else:
                out.append("At the start of the shot, %s." % (words[0].lower() + words[1:] if words.startswith("A ")
                                                              else words))
        if start.inside and start.inside == end.inside:
            out.append("The door of %s stays shut." % start.inside)
    return out


def belt_peeked(p, facts):
    return any(story.CHASTITY.search(k.layer.thing) for k in peeks(p, facts))


def belt_lines(facts, belt_label):
    out = []
    for p in facts.present:
        start, end = facts.start[p], facts.end[p]
        if end.belt and not start.belt:
            out.append("The chastity belt locked onto %s in this shot is made for a woman's body%s." % (
                p.name, belt_design(p, belt_label, facing(p, facts))))
    belted = any(facts.start[p].belt or facts.end[p].belt for p in facts.present)
    if not out and not belted and story.CHASTITY.search(story.masked(facts.shot.text)):
        out.append("The chastity belt in this shot is made for a woman's body%s." % loose_belt(belt_label))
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
    return story.peeked(p, facts.start, facts.shot.text, facts.present, facts.turns.get(p, ()), facts.view == "rear")


def seen_layers(p, facts):
    start, end = facts.start[p], facts.end[p]
    return ([k.layer for k in peeks(p, facts)] + story.revealed(p, start, end) + story.bared(p, start)
            + story.bared(p, end))


def is_belt(thing):
    return "chastity" in thing.name.lower()


def logo_shows(t, facts):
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
    showing = [p for p in belted if facts.start[p].belt != facts.end[p].belt or belt_peeked(p, facts)
               or any(s.belt and not story.belt_cover(p, s) for s in (facts.start[p], facts.end[p]))]
    items += [t for t in things if is_belt(t) and t not in items and showing and (t.owner is None or t.owner in showing)]
    leashed = any(facts.start[p].leash or facts.end[p].leash for p in facts.present)
    items += [t for t in things if leashed and story.LEASH.search(t.name) and t not in items
              and (t.owner is None or t.owner in facts.present)]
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
    text = story.keep_printed(description).strip().rstrip(".").strip()
    if re.match(r"(?:is|are|was|has|have|had|wears|wore|looks|seems|stands|sits|lives|works|likes|loves|carries|keeps|"
                r"always|never|often|usually|still)\b", text, re.I):
        return "%s %s." % (name, text)
    if re.match(r"(?:her|his|their|its)\b", text, re.I):
        return "%s, %s." % (name, text)
    return "%s is %s." % (name, text)


def hem_line(p, cover):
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


def stands_out(p, color, over):
    shade = color_of(p, over) if color and over else ""
    if not shade or shade == color:
        return ""
    return " Its %s stands out against %s %s %s." % (color, p.word("possessive"), shade, over.split()[-1])


def diaper_look(p, layer, over=""):
    if not story.DIAPER.search(layer.thing):
        return ""
    her = p.word("possessive")
    color = color_of(p, layer.thing) or "white"
    cloth = re.search(r"\bcloth\b", layer.thing, re.I)
    line = (" It is a %s, wrapped snugly around %s hips and between %s legs, thickly padded and puffy at the crotch and "
            "seat, with high-cut leg openings at the very tops of %s thighs, %s." % (
                ("thick %s cloth diaper" if cloth else "bulky %s disposable diaper with a crinkly plastic cover") % color,
                her, her, her, "pinned at each hip" if cloth else "a wide tab taped across each hip"))
    return line + stands_out(p, color, over)


def thong_look(p, layer, sides, over=""):
    her = p.word("possessive")
    color = color_of(p, layer.thing)
    fabric = FABRIC.search(layer.thing)
    shade = color + " " if color else ""
    cloth = shade + (fabric.group(0).lower() if fabric else "fabric")
    part = {"front": "a small triangle of %s covers %s crotch" % (cloth, her),
            "rear": "a single thin %sstring runs up between %s buttocks, leaving %s buttocks bare" % (shade, her, her)}
    turns = "".join(", and %s, %s" % (turn_words(p, side), part[side]) for side in sides[1:])
    return (" It is a tiny thong: thin %sstrings sit high on %s hips, and %s%s." % (shade, her, part[sides[0]], turns)
            + stands_out(p, color, over))


def underwear_look(p, layer, sides, over=""):
    if story.CROTCH_CHAIN.search(layer.thing):
        return " It is %s." % chain_design(p, layer.thing, sides)
    if THONG.search(layer.thing):
        return thong_look(p, layer, sides, over)
    return diaper_look(p, layer, over)


def gear_seen(p, thing, side, belt_label):
    her = p.word("possessive")
    if story.CHASTITY.search(thing):
        if side == "rear":
            return ("the rear chain of %s chastity belt shows, %s, locked taut straight down between %s buttocks and "
                    "digging deep into %s ass" % (her, REAR_CHAIN, her, her))
        return "the %s shield of %s chastity belt shows below the hem, over %s crotch" % (
            "solid" if belt_label else "smooth, solid, curved steel", her, her)
    links = "thick, mirrored %s chain" % (color_of(p, thing) or "steel")
    if side == "rear":
        return "the %s of %s crotch chain shows, pulled tight up between %s buttocks" % (links, her, her)
    return ("the %s of %s crotch chain shows below the hem, pulled tight between %s legs and biting deep into %s"
            % (links, her, her, crotch_word(p)))


def gear_peek_line(p, peek, belt_label):
    her, layer = p.word("possessive"), peek.layer
    seen = gear_seen(p, layer.thing, peek.sides[0], belt_label) + "".join(
        ", and %s, %s" % (turn_words(p, side), gear_seen(p, layer.thing, side, belt_label)) for side in peek.sides[1:])
    parts = " and the ".join("rear chain" if side == "rear" else "shield" for side in peek.sides)
    look = (" The %s %s exactly like the %s of the chastity belt in %s." % (
        parts, "look" if len(peek.sides) > 1 else "looks", parts, belt_label)
        if belt_label and story.CHASTITY.search(layer.thing) else "")
    stays = "stays on at %s waist" % her if story.garment_kind(layer.cover) == "skirt" else "stays on"
    words = {"name": p.name, "his": her, "cover": layer.cover, "stays": stays, "seen": seen}
    return "Under %s %s, %s wears %s. %s%s" % (her, layer.cover, p.name, layer.thing, GEAR_PEEK[peek.how] % words,
                                                look)


def peek_line(p, peek):
    layer, his, noun = peek.layer, p.word("possessive"), peek.layer.noun()
    many = plural(noun)
    words = {"name": p.name, "his": his, "cover": layer.cover, "noun": noun, "is": "are" if many else "is",
             "it": "them" if many else "it", "peeks": "peek" if many else "peeks"}
    return "Under %s %s, %s wears %s.%s %s" % (his, layer.cover, p.name, layer.thing,
                                               underwear_look(p, layer, peek.sides, layer.cover), REVEAL[peek.how] % words)


def diaper_sound(p, facts):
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
    return "Whenever %s moves as this prompt describes, %s; while %s %s still, it is silent." % (
        p.name, heard, p.word("subject"), "hold" if p.gender == "they" else "holds")


def layer_lines(p, facts, belt_label=None):
    start, end, sides = facts.start[p], facts.end[p], facing(p, facts)
    his = p.word("possessive")
    out = ["%s wears %s under %s %s; when the %s %s off, the %s %s on %s.%s" % (
        p.name, l.thing, his, l.cover, l.garment, "come" if plural(l.garment) else "comes", l.noun(),
        "show and stay" if plural(l.noun()) else "shows and stays", p.word("object"), underwear_look(p, l, sides))
        for l in story.revealed(p, start, end) if not story.CHASTITY.search(l.thing)]
    still_shown = {l.thing for l in story.shown_layers(p, end)}
    out += ["%s keeps the %s on the whole shot." % (p.name, l.noun()) for l in story.shown_layers(p, start)
            if not l.underwear and l.thing in still_shown]
    still_bare = {l.thing for l in story.bared(p, end)}
    out += ["%s wears %s in plain view the whole shot.%s" % (p.name, l.thing, underwear_look(p, l, sides))
            for l in story.bared(p, start) if l.thing in still_bare]
    still = {l.thing for l in story.hidden_under(p, end)}
    hidden = [l for l in story.hidden_under(p, start) if l.thing in still and l.cover]
    shown = {k.layer.thing: k for k in peeks(p, facts)}
    action = story.masked(facts.shot.text)
    for layer in hidden:
        if layer.thing in shown and (story.CHASTITY.search(layer.thing) or story.CROTCH_CHAIN.search(layer.thing)):
            out.append(gear_peek_line(p, shown[layer.thing], belt_label))
        elif layer.thing in shown:
            out.append(peek_line(p, shown[layer.thing]))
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
    return story.outfit_changed(facts.start[p]) or story.outfit_changed(facts.end[p])


def picture_line(p, labels, own):
    full = labels.get((p, "person"))
    if not full:
        return ""
    if own:
        return "%s's face, hair and body look exactly like %s, but %s's clothing follows this prompt, not the picture." \
            % (p.name, full, p.name)
    return "%s looks exactly like %s." % (p.name, full)


def still_lines(present, facts=None):
    out = []
    for p in present:
        verb = "move" if p.gender == "they" else "moves"
        if facts is not None and p in facts.moving:
            out.append("%s %s only as this prompt describes and %s still between those movements." % (
                p.name, verb, "hold" if p.gender == "they" else "holds"))
            continue
        pose = facts.end[p].pose.split()[0] if facts is not None and facts.end[p].pose else ""
        out.append("%s, and %s %s only as this prompt describes." % (
            STILL.get(pose, STILL[""]) % p.name, p.word("subject"), verb))
    return out


def regions(word):
    if story.KIND.get(word) == "shoes":
        return {"feet"}
    under = {story.UNDER_REGION[word]} if word in story.UNDER_REGION else set()
    return (set(story.COVERS.get(word, ())) - {"diaper"}) | under


def held_regions(p, status):
    held = set().union(*[regions(w) for w in story.worn(p, status)])
    return held | {"hips" if story.cover_for(l) == "diaper" else story.cover_for(l) for l in story.all_layers(p, status)
                   if l.underwear and story.thing_worn(l.thing, status)}


def bare_line(p, facts, gone):
    held = held_regions(p, facts.start[p]) | held_regions(p, facts.end[p])
    opened = set().union(*[regions(w) for w in gone]) - held
    bare = [r for r in BARE if r in opened and not (r == "legs" and "hips" in opened)
            and not (r == "hips" and "legs" in held)]
    return "%s stays %s the whole shot." % (p.name, join([BARE[r] for r in bare])) if bare else ""


def person_lines(present, labels, facts, belt_label=None):
    out = []
    for p in present:
        start, end = facts.start[p], facts.end[p]
        out.append(picture_line(p, labels, own_clothes(p, facts)))
        description = story.dressed(p, start)
        if description:
            out.append(about(p.name, description))
        still_off = story.off_garments(p, end)
        out.append(bare_line(p, facts, [w for w in story.off_garments(p, start) if w in still_off]))
        out += layer_lines(p, facts, belt_label)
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
        if not is_belt(t):
            out.append("%s looks exactly like %s." % (name, labels[(t, "item")]))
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


def mouth_line(p, facts, speaks):
    his = p.word("possessive")
    free = not (facts.start[p].gag or facts.end[p].gag) and not MOUTH_ACTION.search(story.masked(facts.shot.text))
    if speaks and p in facts.sounds:
        return "%s's only sounds are %s <d> lines and the sounds this prompt describes for %s." % (p.name, his,
                                                                                               p.word("object"))
    if speaks and free:
        return "%s opens %s mouth only to say %s <d> lines, and keeps it closed before, between and after them." % (
            p.name, his, his)
    if speaks:
        return "%s speaks only %s <d> lines and stays silent before, between and after them." % (p.name, his)
    if p in facts.sounds:
        return "%s's only sounds are the ones this prompt describes." % p.name
    if free:
        return "%s's lips stay pressed together the whole time, and %s %s quietly through %s nose." % (
            p.name, p.word("subject"), "breathe" if p.gender == "they" else "breathes", his)
    return "%s stays silent the whole time." % p.name


def speech_lines(facts, gagged, ids):
    spoken = [l for l in facts.lines if not l.muffled and not l.sound]
    if not facts.present and not spoken:
        return [EMPTY], []
    speakers = list(dict.fromkeys(l.speaker for l in spoken if l.speaker is not None))
    called = ["%s %s" % (p.name, ids[p]) if p in ids else p.name for p in speakers]
    out = []
    if len(speakers) == 1:
        out.append("Only %s speaks, saying only the words inside %s <d> blocks, exactly once each and nothing else."
                   % (called[0], speakers[0].word("possessive")))
    elif speakers:
        out.append("Only %s speak, each saying only the words inside their own <d> blocks, exactly once each and "
                   "nothing else." % join(called))
    elif spoken:
        out.append("Only one voice speaks, saying only the words inside the <d> blocks, exactly once each and nothing "
                   "else.")
    if spoken:
        out.append(SPOKEN_ONLY)
        out.append(TALKS_AFTER_ACTION if timing.parts(facts.shot.text, spoken)[0] >= timing.MOVE else STARTS_TALKING)
    out += ["%s stays off screen in this shot; only %s voice is heard." % (p.name, p.word("possessive"))
            for p in speakers if p in facts.off]
    out += [mouth_line(p, facts, p in speakers) for p in facts.present if p not in gagged]
    out.append(SOUNDS_SAID if spoken else SOUNDS)
    return out, spoken


def compose(facts, scene, things, place_picture, opens_fresh, names=None, numbered=()):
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
    parts += person_lines(people, labels, facts, belt_label)
    parts += body_lines(people, labels)
    parts += item_lines(ordered, labels)
    parts += logo_lines(ordered, labels)
    parts += state_lines(facts, belt_label)
    parts += belt_lines(facts, belt_label)
    parts += chain_lines(facts)
    parts += leash_lines(facts)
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
    parts += still_lines(people, facts)
    said, spoken = speech_lines(facts, gagged, ids)
    parts += said + [ONLY]
    inside = ["%s inside %s" % (p.name, facts.end[p].inside or facts.start[p].inside) for p in facts.present
              if facts.start[p].inside or facts.end[p].inside]
    return Written(text=" ".join(x for x in parts if x), pictures=[x.image for x in ordered],
                   names=picture_names(ordered), spoken=spoken, gagged=gagged, inside=inside,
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
    parts += [OPENS + sentence(action)] + still_lines(in_picture_order(present, ordered)) + [ONLY]
    return Written(text=" ".join(x for x in parts if x), pictures=[x.image for x in ordered],
                   names=picture_names(ordered))
