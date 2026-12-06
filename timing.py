"""How long the action written in a shot takes to play out on screen, so the shot leaves time to finish it: a walk
across the room needs more time than a nod, and someone sitting at a table needs none at all."""
import re

from . import story

QUICK = 0.8
MOVE = 1.8
LONG = 3.0
OTHER = 1.5
HOLD = 0.0


def forms(words):
    """A pattern for every form of each verb: 'walk' -> walk, walks, walked, walking. A trailing + doubles the last
    letter (nod+ -> nodded, nodding); irregular forms follow a slash (sit+/sat)."""
    out = []
    for word in words.split():
        base, *extra = word.split("/")
        out.extend(extra)
        double = base.endswith("+")
        base = base.rstrip("+")
        if base.endswith("y") and base[-2] not in "aeiou":
            out += [base, base[:-1] + "ies", base[:-1] + "ied", base + "ing"]
        elif base.endswith("e") and not base.endswith(("ee", "ye", "oe")):
            out += [base, base + "s", base + "d", base[:-1] + "ing"]
        else:
            stem = base + base[-1] if double else base
            out += [base, base + ("es" if base.endswith(("s", "sh", "ch", "x", "z", "o")) else "s"), stem + "ed",
                    stem + "ing"]
    return r"\b(?:%s)\b" % "|".join(sorted(set(out), key=len, reverse=True))


def then(verbs, tail):
    return r"%s\s+(?:%s)\b" % (forms(verbs), tail)


OWN = r"(?:her|his|their)"
DRESSING = re.compile(r"%s|%s|%s|%s" % (
    then("take/took pull slip+ peel shrug+ put+ tug+ wriggle step+ kick", r"(?:[\w'-]+\s+){0,4}?(?:off|on|out\s+of|into)"),
    forms("remove unbutton unzip+ undo/undid/undoes"),
    then("zip+ button", "up"),
    then("change", r"clothes|into|out\s+of")), re.I)
UNDRESSING = re.compile(r"%s|%s" % (forms("undress strip+"), then("get+/got", "dressed|undressed|changed")), re.I)

KINDS = [(seconds, re.compile(pattern, re.I)) for seconds, pattern in (
    (QUICK, "|".join((
        r"%s\s+%s\s+(?:eyes|mouth)\b" % (forms("close open shut+"), OWN),
        r"%s\s+(?:an|%s)\s+eyebrows?\b" % (forms("raise"), OWN),
        r"%s\s+%s\s+heads?\b" % (forms("shake/shook"), OWN),
        r"%s\s+%s\s+eyes\b" % (forms("roll"), OWN),
        r"%s\s+%s\s+lips?\b" % (forms("bite/bit"), OWN),
        r"%s\s+%s\s+(?:arms|legs)\b" % (forms("cross"), OWN),
        then("look", "at|up|down|over|away|back|around|round|into|out|toward|towards|to"),
        then("turn", "to|toward|towards")))),
    (HOLD, "|".join((then("lean", "against|on"), r"%s(?!\s+(?:up|out)\b)" % forms("hold/held"), forms("look")))),
    (MOVE, "|".join((
        then("sit+/sat", "down|back|up"), then("stand/stood get+/got", "up"),
        then("lean", "back|forward|forwards|in|over|closer|down|toward|towards"),
        then("turn", "around|away|round|back|on|off"), then("lie/lay/lays/lying lay", "down|back"),
        then("pick", "up"), then("hold/held", "up|out"), then("take/took", r"a\s+(?:seat|sip|bite|drink|step)"),
        then("shake/shook", "hands"), r"%s\s+%s\s+(?:fingers|hands?)\b" % (forms("run+/ran"), OWN),
        r"(?<!her )(?<!his )(?<!their )(?<!the )(?<!both )(?<!two )\bhand(?:s|ed|ing)?\s+(?=(?:it|him|her|them|"
        r"the|a|an|over|(?-i:[A-Z])\w*)\b)"))),
    (LONG, "|".join((
        forms("walk stroll wander run+/ran jog+ march stride/strode hurry rush enter exit leave cross approach return "
              "arrive climb dance pour cook stir+ wash clean fold pack unpack chop+ bake fry write/wrote type search "
              "carry drag+ sweep/swept mop+ vacuum"),
        then("come/came go/went head", "in|into|inside|out|outside|over|back|down|up|upstairs|downstairs|to|toward|"
                                       "towards|through|home|across|for"),
        then("make/made", r"(?:a\s+|the\s+|some\s+)?(?:coffee|tea|breakfast|lunch|dinner|bed|sandwich|drink)")))),
    (MOVE, forms("rise/rose kneel/knelt crouch squat+ step+ jump put+ place set+ give/gave take/took grab+ reach hug+ "
                 "embrace kiss cuddle drink/drank eat/ate bite/bit lift raise show open close shut+ throw/threw toss "
                 "catch/caught push pull rub+ stroke touch pat+ caress adjust fix straighten brush tuck stretch "
                 "hang/hung drop+ knock spin+/spun move slide/slid")),
    (QUICK, forms("nod+ smile grin+ laugh giggle chuckle smirk sigh shrug+ wink blink glance wave point frown gasp "
                  "tilt clap+ yawn blush cheer turn wince flinch pout")),
    (HOLD, r"%s|\b(?:is|are|was|were|has|have|had)\b" % forms(
        "sit+/sat stand/stood watch listen wait sleep/slept lie/lies/lying stay remain rest relax wear/wore stare gaze "
        "seem feel/felt")),
)]
CLAUSE = re.compile(r"[.!?;:\x01]+|,|\b(?:and|then|but)\b")
ALONGSIDE = re.compile(r"\bwhile\b[^.!?;\x01]*", re.I)
QUOTED = "\x01"
SAYS_BEFORE = re.compile(r"\b%s(?=(?:\s+[\w'-]+){0,4}[\s,:;.—-]*\x01)" % story.SAY, re.I)
SAYS_AFTER = re.compile(r"(?<=\x01)([\s,.!?]*(?:[\w'-]+\s+){0,2}?(?:\w+ly\s+)?)%s\b" % story.SAY, re.I)
UNKNOWN_ACTION = re.compile(r"^(?:[A-Z][\w'-]*\s+)?(?:\w+ly\s+)?(?!(?:his|hers|its|this|has|was|is|as|us|yes|ours|"
                            r"yours|theirs|less|across|towards|always|perhaps|sometimes|jeans|shorts|pants|clothes|"
                            r"glasses|eyes|hands)\b)[a-z]\w+(?:s|ed)\b\s+\S")


def beats(text):
    """The actions in `text` as (words, seconds), in order, with quotes and the speaking verbs that go with them left
    out (the spoken words get their own time; a laugh or a sigh on its own still counts). A QUOTED mark stands for a
    quote cut off at the edge of `text`. An action this list doesn't know still gets a little time when its clause
    reads like someone doing something; things done while something else happens get none of their own."""
    text = story.TAG.sub(" ", text or "")
    text = story.QUOTE.sub(QUOTED, text)
    text = SAYS_BEFORE.sub(" ", text)
    text = SAYS_AFTER.sub(r"\1 ", text)
    text = ALONGSIDE.sub(" ", text)
    found = []
    for clause in CLAUSE.split(text):
        clause = re.sub(r"\s+", " ", clause).strip()
        if not clause:
            continue
        taken = []

        def take(m, seconds):
            if not any(a < m.end() and m.start() < b for a, b, _, _ in taken):
                taken.append((m.start(), m.end(), m.group(0), seconds))

        for m in UNDRESSING.finditer(clause):
            take(m, LONG)
        if story.GARMENT_WORD.search(clause):
            for m in DRESSING.finditer(clause):
                take(m, LONG)
        for seconds, pattern in KINDS:
            for m in pattern.finditer(clause):
                take(m, seconds)
        if taken:
            found.extend((words, seconds) for _, _, words, seconds in sorted(taken) if seconds)
        elif UNKNOWN_ACTION.match(clause):
            found.append((clause, OTHER))
    return found


def seconds(text):
    return sum(s for _, s in beats(text))


def parts(text, lines):
    """Seconds of action before the first spoken line, between the lines and after the last one. `lines` are
    story.Line objects (their start and end are places in `text`); without lines everything counts as before."""
    lines = sorted(lines, key=lambda line: line.start)
    if not lines:
        return seconds(text), 0.0, 0.0
    between = sum(seconds(QUOTED + text[a.end:b.start] + QUOTED) for a, b in zip(lines, lines[1:]))
    return seconds(text[:lines[0].start] + QUOTED), between, seconds(QUOTED + text[lines[-1].end:])
