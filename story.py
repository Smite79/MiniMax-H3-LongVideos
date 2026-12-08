import re
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import count

PRONOUNS = {"she": ("she", "her", "her"), "he": ("he", "him", "his"), "they": ("they", "them", "their")}
CASES = {"subject": 0, "object": 1, "possessive": 2}

GARMENTS = (
    ("skirt", "hips open", "skirt, miniskirt, microskirt, overskirt, petticoat, kilt, tutu, sarong"),
    ("dress", "hips chest open", "dress, sundress, minidress, maxidress, nightdress, shirtdress, gown, nightgown, "
                                 "ballgown, nightie, negligee, chemise, babydoll, pinafore, frock, cheongsam, qipao, "
                                 "sari, saree"),
    ("robe", "hips chest open", "robe, bathrobe, housecoat, kimono, kaftan, caftan, muumuu, abaya, tunic, nightshirt, "
                                "smock, cloak"),
    ("bottoms", "hips", "shorts, hot pants, skort, culottes"),
    ("bottoms", "hips legs", "pants, trousers, jeans, slacks, chinos, khakis, capris, leggings, jeggings, joggers, "
                             "sweatpants, track pants"),
    ("one-piece", "hips chest", "romper, playsuit, bodysuit, leotard, swimsuit, bathing suit, bikini"),
    ("one-piece", "hips chest legs", "jumpsuit, onesie, catsuit, unitard, wetsuit, tracksuit, pajamas, pyjamas, "
                                     "overalls, dungarees, coveralls, boilersuit, snowsuit, sleepsuit, sleeper"),
    ("top", "chest", "shirt, t-shirt, tee, blouse, top, tank top, crop top, tube top, camisole, cami, sweater, jumper, "
                     "sweatshirt, hoodie, cardigan, jacket, blazer, vest, waistcoat, polo, jersey, turtleneck, halter, "
                     "bustier, bodice, corset, shrug, bolero, poncho, cape, parka"),
    ("coat", "hips chest", "coat, overcoat, raincoat, trenchcoat"),
    ("outfit", "hips chest", "uniform, suit, costume"),
    ("outfit", "hips chest legs", "outfit, clothes, clothing, attire"),
    ("shoes", "", "shoes, boots, heels, sneakers, sandals, slippers, flats, pumps, loafers, trainers, socks"),
    ("accessory", "", "hat, cap, beanie, bonnet, glasses, sunglasses, scarf, tie, bowtie, gloves, mittens, mask, "
                      "apron, bib, belt"),
)
UNDERWEAR_ON = (
    ("hips", "", "chastity belt, crotch chain, diaper, nappy, pull-up, briefs, panties, knickers, undies, thong, "
                 "g-string, boyshorts, hipsters, bikini briefs, tangas, microkini briefs, cheekies, string panties, "
                 "cheeky briefs, lingerie, boxers, underwear"),
    ("hips", "diaper", "plastic pants, rubber pants, diaper cover, bloomers"),
    ("chest", "", "bra, bralette"),
    ("legs", "", "stockings, tights, pantyhose"),
)


def word_list(words):
    return [w.strip() for w in words.split(",") if w.strip()]


def joint_free(word):
    return re.sub(r"[- ]", "", word.lower())


def word_forms(words):
    """A regex group for each word as written, with or without its hyphen or space ('t-shirt', 't shirt', 'tshirt')
    and in the plural, longest first so 'tank top' wins over 'top'."""
    out = []
    for w in sorted(words, key=len, reverse=True):
        stem = "[- ]?".join(re.escape(part) for part in re.split(r"[- ]", w))
        out.append(stem[:-1] + "(?:y|ies)" if w.endswith("y") and w[-2:-1] not in "aeiou" else stem + "(?:e?s)?")
    return "(?:%s)" % "|".join(out)


KIND = {w: kind for kind, _, words in GARMENTS for w in word_list(words)}
COVERS = {w: set(regions.split()) - {"open"} for _, regions, words in GARMENTS for w in word_list(words)}
COVERS.update({w: set(covers.split()) for _, covers, words in UNDERWEAR_ON for w in word_list(words)})
OPEN = {w for _, regions, words in GARMENTS if "open" in regions.split() for w in word_list(words)}
UNDER_REGION = {w: region for region, _, words in UNDERWEAR_ON for w in word_list(words)}
CANON = {joint_free(w): w for w in list(KIND) + list(UNDER_REGION)}
CLOTHING = set(CANON.values())
WHOLE_OUTFIT = ("outfit", "clothes", "clothing", "attire")
OUTER = word_forms(KIND)
UNDERWEAR = word_forms(UNDER_REGION)
ANY_GARMENT = re.compile(r"\b%s\b" % word_forms(list(KIND) + list(UNDER_REGION)), re.I)
GARMENT_WORD = ANY_GARMENT
OUTER_WORD = re.compile(r"\b%s\b" % OUTER, re.I)
UNDERWEAR_WORD = re.compile(r"\b%s\b" % UNDERWEAR, re.I)
OPEN_WORD = re.compile(r"\b%s\b" % word_forms(OPEN), re.I)
DIAPER = re.compile(r"\b%s\b(?![- ]?covers?\b)" % word_forms(["diaper", "nappy"]), re.I)
CHASTITY = re.compile(r"\bchastity\s+(?:belts?|devices?)\b", re.I)
CROTCH_CHAIN = re.compile(r"\bcrotch[- ]?chains?\b", re.I)
LOCKED_ON = ("chastity belt", "crotch chain")

SHE = re.compile(r"\b(?:she|her|hers|herself|woman|women|girl|female|lady|wife|mother|mom|daughter|sister|girlfriend|"
                 r"bride|queen|princess|actress|waitress|heroine|aunt|grandmother|niece|widow|nun|duchess|empress)\b", re.I)
HE = re.compile(r"\b(?:he|him|his|himself|man|men|boy|male|guy|gentleman|husband|father|dad|son|brother|boyfriend|"
                r"groom|king|prince|actor|waiter|hero|uncle|grandfather|nephew|widower|monk|duke|emperor|beard|bearded|"
                r"moustache|mustache|goatee|stubble|sideburns)\b", re.I)
NAMED_PERSON = re.compile(r"\b(?:a|an|the)\s+(?:[\w-]+\s+)?(woman|man|guy|girl|boy|lady|gentleman)\s+(?:named|called)\s+"
                          r"([A-Z][\w'-]*)", re.I)
PERSON_WORD = re.compile(r"\b(?:woman|women|man|men|girl|boy|lady|guy|person)\b", re.I)
PERSON_SIGN = re.compile(r"\b(?:woman|man|girl|boy|lady|guy)\b|(?:^|,)\s*\d{1,2}\s*(?:,|$)|\b\d{1,2}\s*(?:years?|yrs?|"
                         r"y/?o)\b|\byears?\s+old\b", re.I)
THING = re.compile(
    r"\b(?:helmet|hood|veil|crown|tiara|necklace|pendant|locket|bracelet|ring|earrings?|watch|bag|handbag|purse|"
    r"backpack|briefcase|suitcase|wallet|phone|laptop|camera|book|notebook|letter|envelope|map|keys?|knife|dagger|"
    r"sword|axe|gun|pistol|revolver|rifle|shotgun|umbrella|cane|stick|staff|wand|bottle|glass|cup|mug|box|chest|crate|"
    r"cage|kennel|car|truck|van|bike|bicycle|motorcycle|boat|chair|table|bed|couch|sofa|lamp|candle|lantern|torch|"
    r"collar|leash|gag|blindfold|handcuffs|cuffs|rope|chain|flowers?|bouquet|doll|teddy|toy|ball|guitar|piano|violin|"
    r"microphone|radio|clock|mirror|painting|photo|device|machine|robot|drone|shield|armou?r|badge|medal|ticket|"
    r"card|coin|jewel|gem|crystal|amulet|charm|bow|arrow|whip|harness|muzzle)s?\b", re.I)
LOGO_NOUN = re.compile(r"\b(?:logos?|emblems?|insignias?|crests?|badges?|patch(?:es)?|decals?|graphics?|prints?|"
                       r"designs?)\b", re.I)
LOGO = re.compile(r"%s|\b(?:printed|embroidered|stitched|screen-?printed)\b" % LOGO_NOUN.pattern, re.I)
LOGO_WHERE = re.compile(r"\bon\s+(?:the\s+|its\s+|her\s+|his\s+|their\s+)?((?:left\s+|right\s+|upper\s+|lower\s+)?"
                        r"(?:front|back|chest|breast|sleeve|arm|shoulder|pocket|hood|collar|waistband|seat|leg|hip|"
                        r"thigh|brim|side))\b", re.I)
NOT_A_LAYER = re.compile(r"\b(?:legs?|thighs?|hips?|waist|butt|chest|breasts?|belly|stomach|arms?|shoulders?|skin|body|"
                         r"figure|curves|muscles|abs|eyes?|hair|face|mouth|lips|head|neck|ears?|nose|hands?|feet|foot|"
                         r"toes|knees?|crotch(?![- ]?chain)|groin|bottom|backside)\b", re.I)
SHOWS_ANYWAY = re.compile(r"\b(?:shirt|t-shirt|blouse|top|sweater|hoodie|cardigan|vest|dress|turtleneck|polo|jersey|"
                          r"leggings|tights|stockings|socks|jeans|pants|trousers)\b", re.I)
HIDING = re.compile(r"\b(?:hidden|concealed|tucked|secretly)\b", re.I)

MEMORY_TAG = re.compile(r"[<\[(]\s*picture[\s_#-]*(\d+)\s*[>\])]|\bpicture_(\d+)\b|\bpicture\s*#?\s*(\d+)\b", re.I)
STORY_TAG = re.compile(r"[<\[(]\s*picture[\s_#-]*(\d+)\s*[>\])]|\bpicture_(\d+)\b", re.I)
TAG = re.compile(r"\[([^\[\]]*)\]")
EDGES = " ,;:-–—."
LIST_MARK = re.compile(r"^(?:[-*•·]+\s*|(?:\(?\d{1,2}[.):]|#\s?\d{1,2}[.):]?)\s+)")
FIELD = re.compile(r"^(?:(?:her|his|their|[A-Z][\w-]*['’]s)\s+)?(?:(hair|eyes?|skin|build|body|figure|lips|nails|"
                   r"make-?up)(?:\s+(?:colou?r|tone|type|style|shape|length))?|age|height|weight|looks?|appearance|"
                   r"description|details?|features?|notes?|outfit|clothes|clothing|wearing|wears|attire|style|underwear|"
                   r"accessories|shoes|footwear|top|bottoms?|personality|traits?|voice|gender|sex|occupation|job|"
                   r"ethnicity|nationality|relationship|species)$", re.I)
NAME_FIELD = re.compile(r"^(?:full\s+)?name$|^(?:main\s+)?(?:character|person|char|cast\s+member|subject)\s*#?\s*\d*$",
                        re.I)
GOES_ON = re.compile(r"^(?:she|he|they|her|his|their|it|its|and|with|wearing|wears|also|plus|under|underneath|beneath|"
                     r"below|over)\b", re.I)
NOT_TITLE = r"(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bSt\.)(?<!\bProf\.)"
NEXT_ENTRY = re.compile(r"(?<=[.;,])%s\s*(?=[A-Z][\w'-]*(?: [A-Z][\w'-]*){0,2}\s*:)" % NOT_TITLE)
NAMED_LINE = re.compile(r"^([A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*){0,2})\s*(?:,|\s[-–—]\s|$)\s*(.*)$", re.S)
PHRASE_WORDS = (r"(?<![\w'’-])(?:(?!(?:a|an|the|her|his|their|with|and|in|on|over|under|underneath|beneath|wears?|"
                r"wearing)\b)[\w-]+\s+){0,2}")
GARMENT_PHRASE = re.compile(PHRASE_WORDS + ANY_GARMENT.pattern, re.I)
THING_PHRASE = re.compile(PHRASE_WORDS + THING.pattern, re.I)
SAID_ON = re.compile(r"^[^,;.]*?\bon\s+(?:(?:the|her|his|their|its)\s+)?(?:(?:front|back|side|seat)\s+of\s+(?:the|her|"
                     r"his|their|its)\s+)?$", re.I)
LOGO_BEFORE = re.compile(r"(?:%s)(?:\W+[\w'’-]+){0,2}\W*$" % LOGO.pattern, re.I)
LOGO_AFTER = re.compile(r"\W*(?:[\w'’-]+\W+){0,2}?(?:%s)" % LOGO.pattern, re.I)
TAGGED_THING = re.compile(r"(?:%s|%s)\W*$" % (ANY_GARMENT.pattern, THING.pattern), re.I)

QUOTE = re.compile(r"\"([^\"]*)\"|“([^”]*)”")
SINGLE = re.compile(r"(?<![\w'‘’])['‘]([^'‘’\n]*?[^\s'‘’])['’](?![\w])")
SAY = (r"(?:says?|said|saying|asks?|asked|asking|whispers?|whispered|whispering|shouts?|shouted|shouting|yells?|yelled|"
       r"screams?|screamed|cries|cried|calls?|called|murmurs?|murmured|mutters?|muttered|replies|replied|answers?|"
       r"answered|tells?|told|growls?|growled|snaps?|snapped|hisses?|hissed|begs?|begged|pleads?|pleaded|orders?|"
       r"ordered|commands?|commanded|demands?|demanded|adds?|added|continues?|continued|laughs?|laughed|sobs?|sobbed|"
       r"gasps?|gasped|moans?|moaned|breathes?|breathed|sighs?|sighed|teases?|teased|warns?|warned|insists?|insisted|"
       r"announces?|announced|exclaims?|exclaimed|admits?|admitted|repeats?|repeated|sings?|sang|speaks?|spoke|"
       r"blurts?|blurted|stammers?|stammered|purrs?|purred|groans?|groaned|calls? out|goes on)")
SAY_WORD = re.compile(r"\b%s\b" % SAY, re.I)
CRY = re.compile(r"^(?:a+h*|o+h*|u+h*|e+h+|m+h*|h+m+|n+g*h*|h+n+g*|m+p+h+|u+g+h+|o+w+|ouch|oof|huh|u+m+|(?:ha)+h?|(?:he)+h?|"
                 r"mhm+|sh+|psst|w+h+o+a+|ga+h+|a+r+g+h+|ng+h+|ee+k|ye+s+s+|o+o+h+)$", re.I)
SOUNDS = re.compile(r"\b(?:moans?|moaning|groans?|groaning|gasps?|gasping|whimpers?|whimpering|sobs?|sobbing|cries|crying|"
                    r"screams?|screaming|laughs?|laughing|giggles?|giggling|sighs?|sighing|pants?|panting|grunts?|grunting|"
                    r"yelps?|squeals?|shrieks?|whines?|whining|hums?|humming|mumbles?|squeaks?|wails?|wailing)\b", re.I)
PRINTED_BEFORE = re.compile(
    r"\b(?:sign|shirt|t-shirt|top|hoodie|sweater|jacket|cap|hat|note|card|screen|display|monitor|phone|message|text|"
    r"letter|label|tag|poster|banner|tattoo|mug|cup|book|cover|door|plate|badge|board|wall|sticker|collar|bracelet|"
    r"necklace|pendant|caption|headline|page|paper)s?\s+(?:that\s+|which\s+)?(?:says|said|reads|read|shows|showed|"
    r"displays|displayed)\s*[,:]?\s*$|\b(?:reads?|reading|written|writes?|wrote|printed|prints?|spells?|spelled|"
    r"labell?ed|signed|stamped|engraved|embroidered|stitched|tattooed|painted|scrawled|typed|types?|texts?|texted|"
    r"captioned|slogan|motto|password|words?|letters|message)\s*[,:]?\s*$", re.I)
PRINTED_AFTER = re.compile(r"\s*,?\s*(?:printed|written|engraved|stitched|embroidered|stamped|painted|scrawled|tattooed|"
                           r"carved|etched|spelled\s+out|in\s+(?:[\w-]+\s+){0,2}(?:letters|writing|print|font|ink|"
                           r"lettering)|on\s+(?:it|them)\b|(?:sign|label|logo|banner|poster|sticker|slogan|caption|"
                           r"decal|patch|tag|tattoo|print|t-shirt|shirt|tee|hoodie|cap|mug)s?\b)", re.I)
TITLE_BEFORE = re.compile(r"\b(?:watch(?:es|ed|ing)?|listens?\s+to|listened\s+to|listening\s+to|(?:song|film|movie|show|"
                          r"series|book|novel|album|track|episode|poem|tune|play|magazine|game|record)s?|(?:looks?|"
                          r"glances?|smiles?|smirks?|expressions?|face|stares?|grins?|nods?|shrugs?|frowns?|winks?)\s+"
                          r"(?:that|which)\s+(?:says|said|seems\s+to\s+say))\s*[,:]?\s*$", re.I)
TITLE_AFTER = re.compile(r"\s*,?\s*(?:plays|is\s+playing|comes\s+on|starts\s+playing|blares|on\s+(?:the\s+)?(?:tv|"
                         r"television|radio|screen|stereo|speakers?))\b", re.I)
CALLED = re.compile(r"(?:\b([\w'-]+)\s+)?\b(?:called|named|nicknamed|titled|entitled|known\s+as)\s*[,:]?\s*$", re.I)
ARTICLE_BEFORE = re.compile(r"\b(?:a|an|the|her|his|their|its|my|your|our|this|that|some|[A-Z][\w-]*'s)\s*$")


@dataclass(eq=False)
class Person:
    name: str
    description: str = ""
    gender: str = "they"
    slot: int = 0
    picture: object = None
    face: object = None

    def word(self, case="subject"):
        return PRONOUNS[self.gender][CASES[case]]


@dataclass(eq=False)
class Item:
    name: str
    description: str = ""
    slot: int = 0
    picture: object = None
    owner: object = None
    logo: bool = False
    garment: str = ""
    where: str = ""

    def label(self):
        return "the " + self.name

    def holder(self):
        return self.garment.split()[-1] if self.garment else ""


@dataclass
class Entry:
    name: str
    description: str = ""
    tag: int = 0
    item: bool = False
    owner: str = ""
    carried: list = field(default_factory=list)
    logos: list = field(default_factory=list)


@dataclass
class Cast:
    everyone: list
    things: list
    entries: list
    notes: list = field(default_factory=list)


@dataclass
class Shot:
    number: int
    text: str = ""
    seconds: float = 0.0
    fresh: bool = False
    view: str = ""
    inset: str = ""
    corner: str = "top-right"


@dataclass
class Line:
    words: str
    speaker: object
    start: int
    end: int
    muffled: bool = False
    sound: bool = False


@dataclass
class Ref:
    start: int
    end: int
    person: object
    kind: str


@dataclass(frozen=True)
class Status:
    removed: tuple = ()
    added: tuple = ()
    naked: bool = False
    belt: bool = False
    gag: str = ""
    wrists: str = ""
    wrists_where: str = ""
    ankles: str = ""
    held: str = ""
    blindfold: bool = False
    collar: bool = False
    leash: str = ""
    inside: str = ""
    pose: str = ""


@dataclass
class Layer:
    thing: str
    cover: str
    garment: str
    underwear: bool = False

    def plural(self):
        return self.garment in WHOLE_OUTFIT or (self.garment.endswith("s") and not self.garment.endswith("ss"))

    def noun(self):
        m = UNDERWEAR_WORD.search(self.thing)
        return m.group(0).lower() if m else self.thing.split()[-1].lower()


@dataclass
class Facts:
    shot: Shot
    present: list
    off: list
    lines: list
    items: list
    start: dict
    end: dict
    view: str
    sounds: list
    moves: list = field(default_factory=list)
    close: bool = False
    close_on: object = None


@dataclass
class Plan:
    shots: list
    scene: str
    facts: list
    notes: list


def tidy(text):
    text = re.sub(r"\s*,\s*(?:,\s*)+", ", ", text or "")
    return re.sub(r"\s{2,}", " ", text).strip(EDGES)


def short(text, size=40):
    return text if len(text) <= size else text[:size - 3].rstrip() + "..."


def tag_number(m):
    return int(next(g for g in m.groups() if g))


def singular(word):
    """A garment word as the garment table names it ('shirts' -> 'shirt', 'nappies' -> 'nappy', 'T shirt' ->
    't-shirt'); any other word lowercased."""
    word = word.lower()
    for cut, add in (("", ""), ("ies", "y"), ("es", ""), ("s", "")):
        if word.endswith(cut):
            name = CANON.get(joint_free(word[:len(word) - len(cut)] + add))
            if name:
                return name
    return word


def garment_names(phrase):
    return [singular(m.group(0)) for m in ANY_GARMENT.finditer(phrase or "")]


def garment_kind(phrase):
    names = [singular(m.group(0)) for m in OUTER_WORD.finditer(phrase or "")]
    return KIND.get(names[-1], "") if names else ""


def garment_phrase(text):
    """A garment the text names (else a thing), with up to two words before it ('white diaper'). With a logo in the
    text, the one the logo is on: a garment it is said to be on ('logo P on the diaper'), else the nearest one before
    it ('pink skirt over a white diaper with the logo' is the diaper's), else the first one."""
    text = text or ""
    found = list(GARMENT_PHRASE.finditer(text)) or list(THING_PHRASE.finditer(text))
    logo = LOGO.search(text)
    if logo and found:
        said_on = [m for m in found if m.start() >= logo.end() and SAID_ON.search(text[logo.end():m.start()])]
        before = [m for m in found if m.end() <= logo.start()]
        found = said_on[:1] or before[-1:] or found
    return found[0].group(0).strip().lower() if found else ""


def with_article(thing):
    thing = thing.strip(EDGES)
    low = thing.lower()
    if re.match(r"(?:a|an|the|her|his|their|some|one|two|\d+)\b", low) or re.search(r"\b(?:lingerie|underwear|clothing|"
                                                                                    r"padding)$", low) \
            or (low.endswith("s") and not low.endswith("ss")):
        return thing
    return ("an " if low[:1] in "aeiou" else "a ") + thing


DIAPERED = re.compile(r"\b(?:(a|an)\s+)?(?:(\w+ly)\s+)?diapered\b(?:\s+((?:[\w-]+\s+){0,2}?(?:woman|man|girl|boy|lady|"
                      r"guy|person|adult)\b))?", re.I)
DIAPER_ADVERB = {"thickly": "thick", "heavily": "heavy", "bulkily": "bulky", "doubly": "double", "triply": "triple",
                 "freshly": "fresh"}


def diaper_worn(m):
    """'diapered' as the diaper it means: 'thickly diapered' -> 'wearing a thick diaper', 'a diapered woman' -> 'a
    woman in a diaper'."""
    article, adverb, person = m.groups()
    look = DIAPER_ADVERB.get((adverb or "").lower())
    how = "" if look or not adverb else adverb + " "
    diaper = "a %s diaper" % look if look else "a diaper"
    if person:
        text = "%s %sin %s" % (person, how, diaper)
        return with_article(text) if article else text
    return "%swearing %s" % (how, diaper)


def polish(description):
    """A description in plain words: 'she' -> 'a woman', a bare age -> '30 years old', 'diapered' -> 'wearing a
    diaper'."""
    pieces = [p.strip() for p in DIAPERED.sub(diaper_worn, description).split(",")]
    named = any(PERSON_WORD.search(p) for p in pieces)
    out = []
    for piece in pieces:
        low = piece.lower()
        if low in ("she", "he"):
            piece = "" if named else ("a woman" if low == "she" else "a man")
        elif re.fullmatch(r"\d{1,2}", piece):
            piece += " years old"
        if piece:
            out.append(piece)
    return ", ".join(out)


def gender_of(description):
    """'she' or 'he' by the words a description uses, leaving out the other people it names ('her friend is a man
    named Jon')."""
    own = NAMED_PERSON.sub(" ", description)
    she, he = len(SHE.findall(own)), len(HE.findall(own))
    return "they" if she == he else ("she" if she > he else "he")


def named_gender(name, descriptions):
    """A person's gender from another description that names them ('a man named Jon')."""
    for text in descriptions:
        for m in NAMED_PERSON.finditer(text):
            if m.group(2) == name.split()[0]:
                return "she" if SHE.match(m.group(1)) else "he"
    return "they"


def describes_person(text):
    return bool(PERSON_SIGN.search(text) or SHE.search(text) or HE.search(text))


def entry_head(chunk):
    """(name, rest) when a piece of a character memory line starts an entry: 'Mia: a woman', 'red umbrella: ...',
    'Mia - a woman', 'Mia, a woman, 30', 'Mia <picture 1>', and 'Name: Mia' or 'Character 1: Mia, a woman'. None for a
    field ('Hair: red') or anything else, which goes on describing the entry before it."""
    m = re.match(r"\s*([^:]{1,60}?)\s*:\s*(.*)$", chunk, re.S)
    if m:
        head = tidy(MEMORY_TAG.sub(" ", m.group(1)))
        if NAME_FIELD.match(head):
            named = NAMED_LINE.match(m.group(2).strip())
            return (named.group(1), named.group(2)) if named else (m.group(2).strip(EDGES), "")
        if not head or FIELD.match(head) or GOES_ON.match(head) or len(head.split()) > 4:
            return None
        return m.group(1), m.group(2)
    bare = MEMORY_TAG.sub(" ", chunk).strip()
    named = NAMED_LINE.match(bare)
    if named and not GOES_ON.match(named.group(1)) and not FIELD.match(named.group(1)) \
            and (not named.group(2).strip(EDGES) and MEMORY_TAG.search(chunk) or describes_person(named.group(2))):
        tags = " ".join(t.group(0) for t in MEMORY_TAG.finditer(chunk))
        return named.group(1), (named.group(2) + " " + tags).strip()
    return None


def field_text(chunk):
    """A field as plain words: 'Hair: short brown' -> 'short brown hair', 'Outfit: pink skirt' -> 'pink skirt'."""
    m = re.match(r"\s*([^:]{1,40}?)\s*:\s*(.*)$", chunk, re.S)
    label = FIELD.match(tidy(m.group(1))) if m else None
    if label is None:
        return chunk.strip(EDGES)
    value, noun = m.group(2).strip(EDGES), (label.group(1) or "").lower()
    if not noun or re.search(r"\b%s" % noun.rstrip("s"), value, re.I):
        return value
    return "%s %s" % (value, "eyes" if noun == "eye" else noun)


def thing_name(text):
    text = re.sub(r"^(?:(?:and|also|she|he|they|carries|carrying|holds|holding|has|with|wears|wearing|in)\s+)*", "",
                  tidy(text), flags=re.I)
    return re.sub(r"^(?:a|an|the|her|his|their|some)\s+", "", text, flags=re.I)


def parse_entry(head, rest):
    name = tidy(MEMORY_TAG.sub(" ", head))
    owner = ""
    own = re.match(r"([A-Z][\w-]*)['’]s\s+(.+)$", name)
    if own:
        owner, name = own.group(1), own.group(2)
    item = bool(owner) or ((not name[:1].isupper() or bool(re.match(r"(?:the|a|an)\s", name, re.I)))
                           and not describes_person(rest))
    if item:
        name = re.sub(r"^(?:the|a|an)\s+", "", name, flags=re.I)
    else:
        name = " ".join(w.capitalize() if w.isupper() and len(w) > 2 else w for w in name.split())
        name = name[:1].upper() + name[1:]
    entry = Entry(name=name, item=item, owner=owner, description=tidy(MEMORY_TAG.sub(" ", rest)))
    own = [tag_number(t) for t in MEMORY_TAG.finditer(head)]
    others, things, last = [], [], -1
    for t in MEMORY_TAG.finditer(rest):
        number = tag_number(t)
        a = max(rest.rfind(c, 0, t.start()) for c in ",;.") + 1
        ends = [i for i in (rest.find(c, t.end()) for c in ",;.") if i >= 0]
        b = min(ends) if ends else len(rest)
        piece = tidy(MEMORY_TAG.sub(" ", rest[a:b]))
        before, after = tidy(MEMORY_TAG.sub(" ", rest[a:t.start()])), MEMORY_TAG.sub(" ", rest[t.end():b])
        stacked, last = last >= 0 and not rest[last:t.start()].strip(), t.end()
        if item or stacked:
            others.append(number)
        elif TAGGED_THING.search(before) and not PERSON_WORD.search(before):
            things.append((number, before, piece))
        elif LOGO_BEFORE.search(before) or LOGO_AFTER.match(after):
            where = LOGO_WHERE.search(piece)
            entry.logos.append((piece, number, garment_phrase(piece), where.group(1).lower() if where else "front"))
        else:
            others.append(number)
    worn = [n for n, before, _ in things if ANY_GARMENT.search(before)]
    entry.tag = (own + others + worn + [n for n, _, _ in things] + [0])[0]
    entry.carried = [(thing_name(before) or "item", piece, n) for n, before, piece in things if n != entry.tag]
    return entry


def entries(text):
    """Character memory as entries: a line, or a 'Name:' inside one, starts an entry when it begins with a name (see
    entry_head); any other line goes on describing the entry above it, so a description can run over several lines
    and use fields ('Hair: red')."""
    blocks = []
    for line in (text or "").splitlines():
        line = LIST_MARK.sub("", line.strip(), count=1).strip()
        for chunk in NEXT_ENTRY.split(line):
            if not chunk.strip(EDGES):
                continue
            head = entry_head(chunk)
            if head is not None or not blocks:
                blocks.append(list(head) if head is not None else [chunk, ""])
            else:
                more = field_text(chunk)
                blocks[-1][1] = "%s, %s" % (blocks[-1][1].rstrip(EDGES), more) if blocks[-1][1].strip(EDGES) else more
    return [e for e in (parse_entry(h, r) for h, r in blocks) if e.name]


def wearers_of(t, entry, everyone):
    """Who wears a logo from a line of its own: the person the line names ('Jon's logo', 'on Jon's hoodie'), else
    everyone whose outfit mentions a logo; with the garment it is on and where."""
    named = [p for p in everyone if p.name == entry.owner or re.search(r"\b%s['’]s\b" % re.escape(p.name),
                                                                       t.description)]
    found = []
    for p in named or everyone:
        piece = next((c for c in chunks(p.description) if LOGO_NOUN.search(c)), "")
        if piece or p in named:
            source = piece or t.description
            where = LOGO_WHERE.search(source)
            found.append((p, garment_phrase(source) or garment_phrase(p.description),
                          where.group(1).lower() if where else "front"))
    return found


def read_memory(text, pictures):
    """The people and things in character memory, with their pictures: an entry's picture is the one its tag names;
    an entry without a tag takes the first picture no tag names, in line order."""
    listed = entries(text)
    held = {c[0].lower() for e in listed for c in e.carried}
    described = {e.name.lower(): e.description for e in listed if e.item and not e.tag and e.name.lower() in held}
    claimed = {n for e in listed for n in [e.tag] + [c[2] for c in e.carried] + [l[1] for l in e.logos]}
    free = (n for n in count(1) if n not in claimed)
    everyone, things, loose = [], [], []

    def picture(number):
        return pictures[number - 1] if 0 < number <= len(pictures) else None

    for entry in listed:
        if entry.item and entry.name.lower() in described:
            continue
        slot = entry.tag or next(free)
        if entry.item:
            logo = bool(LOGO_NOUN.search(entry.name))
            t = Item(entry.name, entry.description, slot, picture(slot), logo=logo)
            things.append(t)
            if logo or entry.owner:
                loose.append((t, entry))
            continue
        person = Person(entry.name, polish(entry.description), gender_of(entry.description), slot, picture(slot))
        everyone.append(person)
        for name, phrase, number in entry.carried:
            things.append(Item(name, described.get(name.lower(), phrase), number, picture(number), owner=person))
        for phrase, number, garment, where in entry.logos:
            things.append(Item("logo", phrase, number, picture(number), owner=person, logo=True, garment=garment,
                               where=where))
    for t, entry in loose:
        if not t.logo:
            t.owner = next((p for p in everyone if p.name == entry.owner), None)
            continue
        found = wearers_of(t, entry, everyone)
        if not found:
            t.logo = False
        for i, (p, garment, where) in enumerate(found):
            x = t if i == 0 else Item(t.name, t.description, t.slot, t.picture, logo=True)
            x.owner, x.garment, x.where = p, garment, where
            if i:
                things.append(x)
    for p in everyone:
        if p.gender == "they":
            p.gender = named_gender(p.name, [q.description for q in everyone if q is not p])
    return Cast(everyone, things, listed)


def masked(text):
    """The text with the words inside quote marks blanked out (same length), so nothing said or printed counts as an
    action or a name."""
    return QUOTE.sub(lambda m: m.group(0)[0] + " " * (len(m.group(0)) - 2) + m.group(0)[-1], text or "")


def double_quoted(text):
    """Dialogue written in single quotes, in double quotes, when the text has no double quotes of its own."""
    return text if QUOTE.search(text or "") else SINGLE.sub(lambda m: "\"%s\"" % m.group(1), text or "")


def quote_kind(text, start):
    """What the quote starting at `start` is: 'spoken' (words someone says), 'printed' (words on something: 'her
    shirt says "Bad Girl"', 'a "Closed" sign') or 'other' (a name, a title or a phrase in quote marks)."""
    a = max([0] + [m.end() for m in re.finditer(r"[.!?;]\s|\n", text[:start])])
    before = text[a:start]
    closing = QUOTE.match(text, start)
    after = closing.end() if closing else start
    if PRINTED_BEFORE.search(before) or PRINTED_AFTER.match(text, after):
        return "printed"
    if TITLE_BEFORE.search(before) or TITLE_AFTER.match(text, after):
        return "other"
    called = CALLED.search(before)
    if called:
        return "spoken" if re.match(r"(?:she|he|they|i|we|you|[A-Z][\w'-]*)$", called.group(1) or "") else "other"
    if SAY_WORD.search(before):
        return "spoken"
    return "other" if ARTICLE_BEFORE.search(before) else "spoken"


def unquote(text, keep=None):
    return QUOTE.sub(lambda m: m.group(0) if keep is not None and keep(m) else (m.group(1) if m.group(1) is not None
                                                                              else m.group(2)), text or "")


def keep_printed(text):
    return unquote(text, lambda m: quote_kind(text, m.start()) == "printed")


def unquote_written(text):
    return unquote(text, lambda m: quote_kind(text, m.start()) != "other")


def printed_words(text):
    return [m.group(1) if m.group(1) is not None else m.group(2) for m in QUOTE.finditer(text or "")
            if quote_kind(text, m.start()) == "printed"]


OPENERS = set("a an the her his their its some one two three over under underneath beneath below with in of on wearing "
              "wears wear has have had hiding hides hide concealing conceals covering covers and or plus but".split())
OPENING = re.compile(r"(?:%s|she|he|they|it|is|are|was|were)\b" % "|".join(sorted(OPENERS)), re.I)
DESCRIBING = re.compile(r"white|black|pink|red|blue|green|yellow|purple|orange|gr[ae]y|brown|beige|cream|ivory|navy|teal|"
                        r"turquoise|lilac|lavender|violet|gold(?:en)?|silver|tan|peach|mint|maroon|burgundy|khaki|light|"
                        r"dark|pale|pastel|bright|neon|thick|thin|big|small|large|huge|massive|tiny|little|short|long|tight|"
                        r"loose|snug|soft|smooth|warm|heavy|full|wet|damp|dry|clean|fresh|new|old|double|triple|extra|"
                        r"super|ultra|very|adult|cute|plain|sheer|[\w-]*(?:(?<![aeou])y|ed|ful|ous|ive|ish|ic|al|able|ible|"
                        r"less|(?<!m)ent|ant)", re.I)
NOUN_WORD = re.compile(r"%s|%s|%s|%s|%s" % (ANY_GARMENT.pattern, NOT_A_LAYER.pattern, THING.pattern, PERSON_WORD.pattern,
                                            LOGO_NOUN.pattern), re.I)
BUILD = re.compile(r"slim|slender|skinny|thin|tall|short|petite|curvy|curvaceous|voluptuous|athletic|muscular|toned|fit|"
                   r"chubby|plump|overweight|fat|stocky|heavyset|busty|buxom|lanky|pretty|beautiful|gorgeous|attractive|"
                   r"young|old|elderly", re.I)
LEAD_IN = re.compile(r"(?:(?:and|but|then)\s+)?(?:(?:worn|hidden|tucked|kept|secretly)\s+)?(?:under|underneath|beneath|"
                     r"below)\b", re.I)
PLACED = re.compile(r"\b(?:under|underneath|beneath|below|over)\b", re.I)


def comma_parts(sentence):
    """A sentence cut at its commas, never inside brackets ('white diaper (thick, puffy)')."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(sentence):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and not depth:
            parts.append(sentence[start:i])
            start = i + 1
    parts.append(sentence[start:])
    return [p.strip() for p in parts if p.strip()]


def runs_on(part):
    """Does a comma after this part cut it off from the noun it describes? It does when the part ends in describing
    words after an article, a possessive or a preposition ('a thick', 'pink skirt over a thick', 'hiding her thick'),
    or is one describing word alone ('puffy'), unless that word is about the person's build ('slim', 'tall')."""
    words = re.findall(r"[\w'-]+", part)
    tail = []
    for w in reversed(words):
        if w.lower() in OPENERS:
            break
        tail.append(w)
    if not tail or not all(DESCRIBING.fullmatch(w) and not NOUN_WORD.fullmatch(w) for w in tail):
        return False
    return len(tail) < len(words) or (len(tail) == 1 and not BUILD.fullmatch(tail[0]))


def joins(unit, size, last, part):
    """Does `part`, after a comma, belong to the piece `unit` (made of `size` parts, the last one `last`)? It finishes
    a phrase the comma cut ('a thick' + 'puffy diaper'), follows a lead-in ('Underneath' + 'a diaper', 'Under her
    dress' + 'she wears a diaper'), or says where the unit's underwear is ('a diaper' + 'under her skirt')."""
    if runs_on(last) and not OPENING.match(part):
        return True
    if size == 1 and LEAD_IN.match(unit) and not UNDERWEAR_WORD.search(unit):
        return True
    return bool(LEAD_IN.match(part) and UNDERWEAR_WORD.search(unit) and not PLACED.search(unit))


def chunks(description):
    """A description cut into the things it lists, one piece each: at sentence ends, and at the commas between one
    thing and the next, never at a comma inside a thing (see joins)."""
    out = []
    for sentence in re.split(r"(?<=[.;!?])\s+", (description or "").strip()):
        unit, last, size = "", "", 0
        for part in comma_parts(sentence):
            if unit and joins(unit, size, last, part):
                unit, size = unit + ", " + part, size + 1
            else:
                if unit:
                    out.append(unit)
                unit, size = part, 1
            last = part
        if unit:
            out.append(unit)
    return out


def joined(pieces):
    text = ""
    for p in pieces:
        if not text:
            text = p
        elif text[-1] in ".;!?":
            text += " " + p[:1].upper() + p[1:]
        else:
            text += ", " + p
    return text.rstrip(" ,;:")


LEAD = (r"((?:(?:she|he|they)\s+)?(?:(?:secretly|also|always|still|usually)\s+)*(?:(?:wears|wearing|is wearing|has on|"
        r"has|with|and|in)\s+)?)")
WEARS_IT = r"(?:she|he|they|[A-Z][\w'-]*)\s+(?:(?:also|secretly|always|still)\s+)?(?:wears|has on|is wearing|has)\s+"
LAYER_SHAPES = (
    (re.compile(r"^(?:under|underneath|beneath)\s+(.+?)\s*,?\s+%s(.+)$" % WEARS_IT, re.I), "ct"),
    (re.compile(r"^(?:under|underneath|beneath|below)(?:\s+([^,]+?))?\s*,\s*(?:%s)?(.+)$" % WEARS_IT, re.I), "ct"),
    (re.compile(r"^%s(.+?)\s+with\s+(.+?)\s+(?:(hidden|concealed|worn)\s+)?(?:on\s+)?(?:underneath|under(?:neath)?\s+"
                r"(?:it|them)|beneath(?:\s+(?:it|them))?)$" % LEAD, re.I), "lcth"),
    (re.compile(r"^%s(.+?)\s+(?:(hidden|tucked|worn|kept|concealed|secretly|on|right)\s+)?(?:under|underneath|beneath)"
                r"\s+(.+)$" % LEAD, re.I), "lthc"),
    (re.compile(r"^%s(.+?)\s+(?:that\s+|which\s+)?(?:(?:\w+ly|just|only|almost|still|always)\s+)*(?:hiding|hides|hide|"
                r"concealing|conceals|covering|covers)\s+(.+)$" % LEAD, re.I), "lct"),
    (re.compile(r"^%s(.+?)\s+(?:(?:worn|pulled|kept)\s+)?over\s+(.+)$" % LEAD, re.I), "lco"),
)
PRONOUN_COVER = re.compile(r"^(?:it|them|those|these|that|this)?$", re.I)
NP_GLUE = (r"(?:and|or|with|over|under|underneath|beneath|in|on|plus|but|wearing|wears|wear|she|he|they|is|are|has|have|"
           r"her|his|their|a|an|the|some|that|which|who)")
UNDER_NP = re.compile(r"(?:\b(?:a|an|the|her|his|their|some)\s+)?(?:\b(?!%s\b)(?!%s\b)[\w'-]+,?\s+){0,5}%s\b"
                      r"(?:\s*\([^()]*\))?(?:\s+(?:on\s+)?(?:underneath|beneath|under\s+(?:it|them)))?"
                      % (NP_GLUE, OUTER, UNDERWEAR), re.I)
UNDER_TRAIL = re.compile(r"\s*,?\s*(?:with|which\s+(?:has|have|bears?)|that\s+(?:has|have|bears?)|having|bearing|"
                         r"featuring)\s+(?:(?!\b(?:and|under|underneath|beneath|over)\b)[^,;.!?])*", re.I)
HEAD_LEAD = re.compile(r"^\s*(?i:(?:(?:and|but|then)\s+)?(?:(?:under|underneath|beneath|below)(?:\s+(?:it|them|that|this|"
                       r"those|these))?\s*,?\s+)?)(?:(?:[Ss]he|[Hh]e|[Tt]hey|[A-Z][\w'-]*)\s+)?(?i:(?:(?:also|always|"
                       r"usually|secretly|still|now)\s+)*(?:(?:wears?|wearing|is wearing|has on|has|in|with|and|plus)\s+)?"
                       r"(?:(?:only|just|nothing\s+but)\s+)?)$")
TRAILING_GLUE = re.compile(r"\s+(?:and|or|with|plus|over|under|underneath|beneath|in|on|wearing|wears|wear)\s*"
                           r"(?=[.;!?]?$)", re.I)


def bare_cover(cover):
    return re.sub(r"^(?:(?:her|his|their|its|the|a|an)\s+)+", "", (cover or "").strip(EDGES), flags=re.I)


def cover_words(text):
    """The garments a text names that can go over something: every garment but underwear, and the underwear made to
    go over a diaper ('plastic pants')."""
    return [n for n in garment_names(text) if n in KIND or COVERS.get(n)]


def over_diaper(thing):
    """Underwear made to go over a diaper ('plastic pants', 'bloomers'): with nothing over it, it is part of the
    outfit, like any garment."""
    return any(n in UNDER_REGION and COVERS.get(n) for n in garment_names(thing))


def layer_cover(cover, underwear):
    """What a layer is said to be under: a garment the cover names, else, for underwear, the cover's own last word
    (a garment the table lacks still covers it). None for a body part, a thing nobody wears or a long phrase."""
    words = cover_words(cover)
    if words:
        return words
    bare = bare_cover(cover)
    if not underwear or not bare or NOT_A_LAYER.search(bare) or len(bare.split()) > 4 \
            or any(re.fullmatch(NP_GLUE, w, re.I) for w in bare.split()):
        return None
    under = UNDERWEAR_WORD.search(bare)
    if under:
        return [singular(under.group(0))]
    head = bare.split()[-1].lower()
    return None if THING.search(head) or not re.fullmatch(r"[a-z][\w-]*", head) else [head]


def hidden_layer(piece):
    """The layer a piece of description puts under something ('a diaper under her nightdress', 'a tunic over a
    diaper', 'Underneath, a diaper'), as a Layer; None when it puts nothing under anything."""
    s = piece.strip().strip(EDGES)
    for pattern, order in LAYER_SHAPES:
        m = pattern.match(s)
        if m:
            parts = dict(zip(order.replace("o", "t"), m.groups()))
            over = order == "lco"
            break
    else:
        return None
    thing, cover = (parts.get("t") or "").strip(EDGES), parts.get("c") or ""
    underwear = bool(UNDERWEAR_WORD.search(thing))
    if not thing or NOT_A_LAYER.search(thing) or (over and not underwear):
        return None
    if underwear and PRONOUN_COVER.match(bare_cover(cover)):
        return Layer(with_article(thing), "", "", True)
    words = layer_cover(cover, underwear)
    if not words or (SHOWS_ANYWAY.search(thing) and not underwear
                     and not HIDING.search("%s %s" % (parts.get("l") or "", parts.get("h") or ""))):
        return None
    return Layer(with_article(thing), bare_cover(cover), words[-1], underwear)


def layered(piece):
    return hidden_layer(piece) is not None or bool(UNDERWEAR_WORD.search(piece))


def np_things(piece):
    return [with_article(re.sub(r"\s+(?:on\s+)?(?:underneath|beneath|under\s+(?:it|them))$", "", m.group(0), flags=re.I))
            for m in UNDER_NP.finditer(piece)]


def tidy_cut(text):
    for _ in range(3):
        text = re.sub(r"\b(and|or|with|plus)\s+(?:and|or|with|plus)\b", r"\1", text, flags=re.I)
        text = re.sub(r"\b(wearing|wears|wear|in|with)\s+(?:and|or|plus)\s+", r"\1 ", text, flags=re.I)
        text = re.sub(r"^\s*(?:and|or|plus|with)\s+", "", text, flags=re.I)
        text = re.sub(r"\s+([.,;:!?])", r"\1", text)
        text = TRAILING_GLUE.sub("", re.sub(r"\s{2,}", " ", text).strip())
    return text.strip()


def cut_underwear(piece):
    """The piece without its underwear and all it says about it: 'pink skirt and a white diaper with the logo on the
    front' -> 'pink skirt'; '' when no garment is left."""
    for _ in range(4):
        m = UNDER_NP.search(piece)
        if not m:
            break
        before, after = piece[:m.start()], piece[m.end():]
        trail = UNDER_TRAIL.match(after)
        if trail and not cover_words(trail.group(0)):
            after = after[trail.end():]
        if HEAD_LEAD.match(before) and not cover_words(after):
            return ""
        piece = tidy_cut(before + " " + after)
    return "" if LOGO.search(piece) and not cover_words(piece) else piece


def layers(person):
    found = []
    for piece in chunks(person.description):
        layer = hidden_layer(piece)
        if layer is not None:
            found.append(layer)
        elif UNDERWEAR_WORD.search(piece):
            found += [Layer(t, "", "", True) for t in np_things(piece)]
    return found


def added_layers(status):
    return [Layer(a if re.match(r"(?:a|an|the|her|his|their)\b", a) else with_article(a), "", "", True)
            for a in status.added if UNDERWEAR_WORD.search(a)]


@lru_cache(maxsize=None)
def word_regex(word):
    """A garment in any of its written forms (see word_forms); any other word as itself."""
    return re.compile(r"\b%s\b" % (word_forms([word]) if word in CLOTHING else re.escape(word)), re.I)


def names_any(text, words):
    return any(word_regex(w).search(text or "") for w in words)


def named_at(text, word):
    m = word_regex(word).search(text or "")
    return m.start() if m else len(text or "")


def thing_worn(thing, status):
    if CHASTITY.search(thing):
        return status.belt
    return not status.naked and not names_any(thing, status.removed)


def worn(person, status):
    """The garments the person has on now that can cover something, by their table names."""
    if status.naked:
        return set()
    found = []
    for piece in chunks(person.description):
        layer = hidden_layer(piece)
        if layer is None:
            found += cover_words(piece)
        elif layer.garment:
            found += cover_words(layer.cover) or [layer.garment]
    for a in status.added:
        found += cover_words(a)
    return {w for w in found if w not in status.removed}


def cover_for(layer):
    if DIAPER.search(layer.thing):
        return "diaper"
    return UNDER_REGION.get(singular(layer.noun()), "hips")


def covers_part(word, region):
    covers = COVERS.get(word, ())
    return region in covers or (region == "diaper" and "hips" in covers)


def covered(layer, on, known=()):
    """Underwear is covered by a garment over the part of the body it is on (a diaper also by plastic pants); a
    whole-outfit word ('clothes') counts only when no garment is named. Anything else is covered by the garment it is
    said to be under."""
    if layer.underwear:
        region = cover_for(layer)
        specific = any(covers_part(w, region) and w not in WHOLE_OUTFIT for w in known)
        if any(covers_part(w, region) and not (specific and w in WHOLE_OUTFIT) for w in on):
            return True
        if specific and not layer.garment:
            return False
    return bool(layer.garment) and layer.garment in on


def with_cover(layer, on, gone=()):
    pool = sorted(gone) if gone else sorted(on)
    if layer.garment and (layer.garment in pool or not pool):
        return layer
    picks = [w for w in pool if covers_part(w, cover_for(layer))] if layer.underwear else []
    picks = sorted([w for w in picks if w not in WHOLE_OUTFIT] or picks, key=lambda w: w in UNDER_REGION)
    return Layer(layer.thing, picks[0], picks[0], layer.underwear) if picks else layer


def all_layers(person, status):
    return layers(person) + added_layers(status)


def hidden_under(person, status):
    on, known = worn(person, status), worn(person, Status())
    return [with_cover(l, on) for l in all_layers(person, status) if thing_worn(l.thing, status) and covered(l, on, known)]


def shown_layers(person, status):
    on, known = worn(person, status), worn(person, Status())
    return [l for l in all_layers(person, status) if thing_worn(l.thing, status) and not covered(l, on, known)]


def bared(person, status):
    """Underwear in plain view now: nothing over it, or what was over it came off. A diaper cover in plain view is
    part of the outfit instead."""
    return [] if status.naked else [l for l in shown_layers(person, status) if l.underwear
                                    and not CHASTITY.search(l.thing) and not over_diaper(l.thing)]


def revealed(person, start, end):
    """Underwear covered at the start of a shot and showing by its end, because the clothes over it came off."""
    if end.naked:
        return []
    on_start, on_end, known = worn(person, start), worn(person, end), worn(person, Status())
    return [with_cover(l, on_start, [w for w in on_start if w not in on_end]) for l in all_layers(person, start)
            if thing_worn(l.thing, start) and thing_worn(l.thing, end) and covered(l, on_start, known)
            and not covered(l, on_end, known)]


def diapers(person, status):
    return [l for l in all_layers(person, status) if DIAPER.search(l.thing) and thing_worn(l.thing, status)]


def belt_cover(person, status):
    """The garment hiding the person's chastity belt now; '' when it shows or is not worn."""
    if not status.belt:
        return ""
    on = worn(person, status)
    belt = Layer("a chastity belt", "", "", True)
    return (with_cover(belt, on).cover or "clothes") if covered(belt, on, worn(person, Status())) else ""


def has_chain(person, status):
    return any(CROTCH_CHAIN.search(l.thing) and thing_worn(l.thing, status) for l in all_layers(person, status))


def off_garments(person, status):
    """Garments from the description (or put on later) that are off now, in the order they are described."""
    if status.naked:
        return []
    text = (person.description or "") + " " + " ".join(status.added)
    gone = [w for w in status.removed if names_any(text, [w])]
    gone = [w for w in gone if not any(o != w and re.search(r"\b%s\b" % re.escape(w), o) for o in gone)]
    return sorted(gone, key=lambda w: named_at(text, w))


def outfit_changed(status):
    return bool(status.removed or status.added or status.naked)


def dress_part(piece, status, on, known, plain_text):
    """One piece of the description as it goes into the outfit now. Underwear never does: a layer under clothes leaves
    only the clothes over it ('a diaper under her pink sundress' -> 'pink sundress')."""
    layer = hidden_layer(piece)
    if layer is not None:
        if thing_worn(layer.thing, status) and not covered(layer, on, known):
            return "wearing " + layer.thing if not layer.underwear or over_diaper(layer.thing) else ""
        if not layer.garment or layer.garment not in on or layer.cover.lower() in WHOLE_OUTFIT \
                or names_any(plain_text, [layer.garment]):
            return ""
        if UNDERWEAR_WORD.search(layer.cover):
            cover = Layer(layer.cover, "", "", True)
            return "" if covered(cover, on, known) else "wearing " + with_article(layer.cover)
        return layer.cover
    if not UNDERWEAR_WORD.search(piece):
        return "" if (status.naked and ANY_GARMENT.search(piece)) or names_any(piece, status.removed) else piece
    rest = cut_underwear(piece)
    if (status.naked and ANY_GARMENT.search(rest)) or names_any(rest, status.removed):
        rest = ""
    return joined([t for t in [rest] + ["wearing " + t for t in np_things(piece) if in_view(t, status, on, known)] if t])


def in_view(thing, status, on, known):
    """A diaper cover worn now with nothing over it."""
    return not status.naked and over_diaper(thing) and thing_worn(thing, status) \
        and not covered(Layer(thing, "", "", True), on, known)


def dressed(person, status):
    """The person's description as it stands now: what they have on, nothing that is off, and no underwear but a
    diaper cover in plain view."""
    on, known = worn(person, status), worn(person, Status())
    pieces = chunks(person.description)
    plain_text = " ".join(p for p in pieces if hidden_layer(p) is None)
    keep = [t for t in (dress_part(p, status, on, known, plain_text) for p in pieces) if t]
    if not status.naked:
        keep += ["wearing " + a for a in status.added if not UNDERWEAR_WORD.search(a) or in_view(a, status, on, known)]
    return joined(keep)


PEEK = re.compile(r"\b(?:show(?:s|ing|ed|n)?|flash(?:es|ing|ed)?|reveal(?:s|ing|ed)?|peek(?:s|ing|ed)?|pok(?:es|ing|ed)\s+"
                  r"out|stick(?:s|ing)?\s+out|stuck\s+out|visible|can\s+be\s+seen|on\s+display|display(?:s|ing|ed)?)\b",
                  re.I)
PEEK_SHOW = re.compile(r"\b(?:flash(?:es|ing|ed)?|show(?:s|ing|ed)?|reveal(?:s|ing|ed)?|display(?:s|ing|ed)?|"
                       r"expos(?:es|ing|ed))\b", re.I)
PEEK_BEND = re.compile(r"\bbend(?:s|ing)?\s+(?:all\s+the\s+way\s+|right\s+|far\s+)?(?:over|down)\b|\bbent\s+over\b|"
                       r"\btouch(?:es|ing)?\s+(?:her|his|their)\s+toes\b", re.I)
PEEK_PART = r"(?:the\s+(?:back|hem|front)\s+of\s+)?(?:her|his|their|the)\s+(?:[\w-]+\s+)?"
PEEK_SKIRT = r"(?:%s|hem)" % word_forms(OPEN)
PEEK_LIFT = re.compile(r"\b(?:lift|rais|hik|hitch|flip)\w*\s+(?:up\s+)?%s%s\b|\b(?:pull|tug|hold|bunch|gather)\w*\s+(?:up\s+"
                       r"%s%s\b|%s%s\s+up\b)" % (PEEK_PART, PEEK_SKIRT, PEEK_PART, PEEK_SKIRT, PEEK_PART, PEEK_SKIRT),
                       re.I)
PEEK_HIDE = re.compile(r"\b(?:hid(?:e|es|ing|den)|conceal\w*|nobody|no\s+one|careful|unnoticed|discreet\w*|(?:does\s+not|"
                       r"doesn't|don't|do\s+not|never|without)\s+(?:\w+\s+){0,2}?(?:show|reveal|flash)\w*|not\s+to\s+"
                       r"(?:show|reveal|flash))\b", re.I)


def peeked(person, status, text, people=()):
    """Layers under a skirt or dress that the shot shows with it kept on, as (layer, how): 'lift' (it is lifted),
    'bend' (she bends over), 'show' (she flashes it) or 'peek' (it peeks out; never a diaper, too thick to). Under
    pants a layer stays hidden, and so does a diaper under plastic pants."""
    plain = masked(text)
    people = list(people) or [person]
    forms = name_forms(people)
    shielded = any(w in UNDER_REGION and covers_part(w, "diaper") for w in worn(person, status))
    found = []
    for layer in hidden_under(person, status):
        if not OPEN_WORD.search(layer.cover or "") or (shielded and DIAPER.search(layer.thing)):
            continue
        word = re.compile(r"\b%s\b" % word_forms([singular(layer.noun())]), re.I)
        for a, b in sentences(plain):
            part = plain[a:b]
            lift, named = PEEK_LIFT.search(part), word.search(part)
            if not (lift or named) or PEEK_HIDE.search(part):
                continue
            at = (lift or named).start()
            his = re.search(r"\b(her|his|their)\b", lift.group(0)) if lift else re.search(
                r"\b(her|his|their)\s+(?:[\w-]+\s+){0,3}$", part[:named.start()])
            if whose(plain, a + at, people, forms, his.group(1).lower() if his else "") is not person:
                continue
            how = ("lift" if lift else "bend" if PEEK_BEND.search(part) else "show" if PEEK_SHOW.search(part[:at])
                   else ("bend" if PEEK_BEND.search(plain) else "peek") if PEEK.search(part) else "")
            if how and not (how == "peek" and DIAPER.search(layer.thing)):
                found.append((layer, how))
                break
    return found


def whose(plain, at, people, forms, his=""):
    fits = [p for p in people if his not in ("her", "his") or p.word("possessive") == his]
    named = [(m.start(), p) for p in fits for f in forms[p] for m in re.finditer(r"\b%s\b" % re.escape(f), plain[:at])]
    if named:
        return max(named, key=lambda x: x[0])[1]
    return fits[0] if len(fits) == 1 else None


TITLES = re.compile(r"^(?:mr|mrs|ms|miss|dr|prof|sir|madam|lady|lord|aunt|uncle)\.?$", re.I)


def name_forms(people):
    """The ways the story may name each person: the full name, and a first (or, after a title, last) name no one
    else shares."""
    people = list(people)
    shorts = {}
    for p in people:
        words = p.name.split()
        shorts[p] = words[-1] if len(words) > 1 and TITLES.match(words[0]) else words[0]
    taken = [shorts[p] for p in people]
    return {p: [p.name] + ([shorts[p]] if shorts[p] != p.name and taken.count(shorts[p]) == 1 else []) for p in people}


def named_in(text, people):
    """The people a text names, in the order it first names them."""
    forms = name_forms(people)
    plain = masked(text)
    hits = [(m.start(), p) for p in people for f in forms[p] for m in re.finditer(r"\b%s\b" % re.escape(f), plain)]
    return list(dict.fromkeys(p for _, p in sorted(hits, key=lambda h: h[0])))


SECONDS = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?$", re.I)
INSET = re.compile(r"^inset(?:\s+(top-left|top-right|bottom-left|bottom-right))?\s*:\s*(.+)$", re.I | re.S)
FRESH = {"new shot", "cut", "fresh", "fresh start", "new scene"}
VIEW_TAGS = {"from behind": "rear", "behind": "rear", "rear": "rear", "back": "rear", "from the back": "rear",
             "side": "side", "profile": "side", "from the side": "side", "front": "front", "from the front": "front",
             "close-up": "close", "closeup": "close", "close up": "close", "wide": "wide", "wide shot": "wide"}
REAR = re.compile(r"\b(?:seen|filmed|shot|viewed|framed) from behind\b|\b(?:her|his|their) back (?:is )?(?:to|towards|"
                  r"toward) the camera\b|\b(?:faces?|facing|faced|turned|turns) away from the camera\b|\brear view\b",
                  re.I)
SIDE = re.compile(r"\bin profile\b|\b(?:seen|filmed|shot|viewed) from the side\b|\bside view\b", re.I)
CLOSE_UP = re.compile(r"\b(?:close[- ]?ups?|extreme\s+close|fills?\s+the\s+(?:frame|screen)|tight\s+shot)", re.I)
CAMERA_IN = re.compile(r"\bcamera\s+(?:\w+ly\s+)?(?:zooms?|pushes|moves|closes|focuses)\s+(?:in\s+)?(?:on|to)\b", re.I)


def make_shot(number, text, notes):
    shot = Shot(number)
    for m in TAG.finditer(text):
        tag = re.sub(r"\s+", " ", m.group(1)).strip()
        low = tag.lower()
        seconds, inset = SECONDS.match(tag), INSET.match(tag)
        if seconds:
            shot.seconds = float(seconds.group(1))
        elif low in FRESH:
            shot.fresh = True
        elif low in VIEW_TAGS:
            shot.view = VIEW_TAGS[low]
        elif inset:
            shot.inset, shot.corner = inset.group(2).strip(), (inset.group(1) or "top-right").lower()
        else:
            notes.append("shot %d: the tag [%s] means nothing to the node and was left out" % (number, tag))
    shot.text = re.sub(r"\s{2,}", " ", TAG.sub(" ", text)).strip()
    return shot


def split_shots(prompt, notes):
    shots = []
    for block in re.split(r"\n\s*\n", (prompt or "").strip()):
        text = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if text:
            shot = make_shot(len(shots) + 1, text, notes)
            if shot.text or shot.inset:
                shots.append(shot)
    return shots


def name_tags(text, cast, notes):
    """Picture tags in the story swapped for the name of whoever or whatever has that picture."""
    owners = {p.slot: p.name for p in cast.everyone}
    owners.update({t.slot: t.label() for t in cast.things if t.slot not in owners})

    def swap(m):
        number = tag_number(m)
        if number not in owners:
            notes.append("picture %d is named in the story, but no character memory line goes with it, so the tag "
                         "was taken out" % number)
            return ""
        name = owners[number]
        bare = name[4:] if name.startswith("the ") else name
        return "" if text[:m.start()].rstrip().lower().endswith(bare.lower()) else name

    text = STORY_TAG.sub(swap, text or "")
    return re.sub(r"[ \t]+([.,;:!?])", r"\1", re.sub(r"[ \t]{2,}", " ", text))


SENTENCE = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|St|Prof|Jr|Sr)\.|[^.!?;])+[.!?;]*")
PRONOUN = re.compile(r"\b(she|her|hers|herself|he|him|his|himself|they|them|their|themselves)\b", re.I)
GROUP = re.compile(r"\b(?:both(?:\s+of\s+them)?|the\s+two\s+of\s+them|(?:all|each)\s+of\s+them|everyone|everybody|"
                   r"(?:the\s+two|the\s+three|all\s+the|both|the)\s+(women|girls|ladies|men|boys|guys)|the\s+(?:pair|"
                   r"couple))\b", re.I)
CLAUSE_START = re.compile(r"(?:^|[.!?;:\"”]\s*|,\s*|\b(?:and|then|but|while|as|when|so|because|before|after|until|once|"
                          r"who)\s+)(?:(?:\w+ly|then|also|just|now|finally|still|both|all|again)\s+)*$", re.I)
OBJECT_HER = re.compile(r"\s*(?:[.,;:!?\"”)]|$|(?:to|and|in|on|at|up|down|off|out|back|from|with|by|for|into|onto|over|"
                        r"close|closer|tight|tightly|gently|softly|again|away|around|through|while|as|so|because|until|"
                        r"before|after|but|or|then|now|here|there|too|once|a|an|the|some|one)\b)", re.I)
ADVERBS = re.compile(r"\s+(?:(?:\w+ly|also|then|just|finally|still|now|both|all|again|quickly|slowly)\s+)*", re.I)
RELATIVE = re.compile(r",\s*who\s+(?:(?:\w+ly|then|also|just)\s+)*", re.I)
SCENE_CHANGE = re.compile(r"\b(?:the\s+(?:next|following)\s+(?:morning|day|evening|night|week)|(?:minutes?|hours?|days?|"
                          r"weeks?)\s+later|later\s+that\s+(?:day|morning|evening|night)|that\s+(?:evening|night|"
                          r"afternoon)|meanwhile)\b|\b(?:is|are)\s+(?:now\s+)?at\s+(?:the|her|his|their|a)\s+\w+", re.I)
TOGETHER = re.compile(r"\s*(?:,\s*(?:and\s+)?|and\s+|&\s*)", re.I)
TALKED_ABOUT = re.compile(
    r"\b(?:texts?|texted|messages?|messaged|emails?|emailed|phones?|phoned|calls?|called|misses|missed|miss|remembers?|"
    r"remembered|about|(?:thinks?|thought|dreams?|dreamed|dreamt)\s+(?:of|about)|(?:writes?|wrote)\s+to|(?:waits?|"
    r"waited|longs?|longed|looks?|looked|searches|searched)\s+for|(?:hears?|heard)\s+from|(?:letters?|messages?|texts?|"
    r"calls?|emails?|postcards?|notes?|gifts?|news)\s+from|(?:photos?|pictures?|portraits?|paintings?|drawings?|videos?|"
    r"memories|thoughts)\s+of)\s+(?:(?-i:[A-Z][\w'-]*)\s*(?:,\s*(?:and\s+)?|and\s+))*$", re.I)
OFF_CAMERA = re.compile(r"\b(?:off[- ]?screen|off[- ]camera|out of (?:frame|shot|view|sight)|unseen|(?:in|from) the next "
                        r"room|(?:in|from) (?:another|the other) room|behind the (?:closed )?door|from the hallway|"
                        r"(?:on|over) the phone)\b", re.I)
ALONE = re.compile(r"\b(?:alone|by (?:her|him|them)sel(?:f|ves)|on (?:her|his|their) own)\b", re.I)

LIST_SPLIT = re.compile(r"\s*(?:,\s*(?:and\s+|then\s+)?|\band\b|\bthen\b|\bplus\b)\s*", re.I)
OFF_VERB = re.compile(r"\b(?:(?:takes?|took|taking|pulls?|pulled|pulling|slips?|slipped|slipping|peels?|peeled|strips?|"
                      r"stripped|tugs?|tugged|kicks?|kicked|shrugs?|shrugged|wriggles?|wriggled|shimm(?:ies|ied|y))\s+off|"
                      r"(?:pulls?|pulled|pulling|tugs?|tugged|yanks?|yanked)\s+down|removes?|removed|removing|"
                      r"unbuttons?\s+and\s+removes?|(?:slips?|slipped|steps?|stepped|wriggles?|wriggled|climbs?|climbed)"
                      r"\s+out\s+of)\b", re.I)
OFF_AFTER = re.compile(r"\b(?:takes?|took|taking|pulls?|pulled|slips?|slipped|peels?|peeled|tugs?|tugged|kicks?|kicked|"
                       r"gets?|got)\s+((?:[\w'’-]+\s+){1,5}?)(?:off|down)\b", re.I)
FALLS_OFF = re.compile(r"\b(%s)\s+(?:comes?|came|falls?|fell|slides?|slid|drops?|dropped|slips?|slipped)\s+(?:off|down|"
                       r"away|to\s+the\s+floor)\b" % word_forms(list(KIND) + list(UNDER_REGION)), re.I)
NAKED = re.compile(r"\b(?:strips?|stripped|stripping)(?:\s+(?:naked|down|bare|nude))?\b(?!\s+(?:off\b|to\b|(?:her|his|"
                   r"their|the|a|an)\s+(?:[\w-]+\s+){0,2}?%s))|\bundress(?:es|ed|ing)?\b|\b(?:gets?|got|is|are|stands?|"
                   r"stood)\s+(?:completely\s+|fully\s+|stark\s+)?(?:naked|nude)\b" % ANY_GARMENT.pattern, re.I)
ON_VERB = re.compile(r"\b(?:(?:puts?|putting|pulls?|pulled|pulling|slips?|slipped|slipping|tugs?|tugged)\s+on|(?:slips?|"
                     r"slipped|steps?|stepped|changes?|changed|gets?|got)\s+(?:back\s+)?into|dresses\s+(?:herself\s+|"
                     r"himself\s+)?in|(?:pulls?|pulled|tugs?|tugged)\s+up|wears|is\s+wearing|has\s+on|dressed\s+in)\b",
                     re.I)
ON_TO = re.compile(r"\b(?:puts?|put|putting|slips?|slipped|tapes?|taped|straps?|strapped|pulls?|pulled)\s+((?:[\w'’-]+\s+)"
                   r"{1,5}?)(?:back\s+)?on(?:to)?\b", re.I)
DRESSED = re.compile(r"\b(?:gets?|got)\s+dressed\b|\bdresses\b(?!\s+in)", re.I)
ONLY = re.compile(r"\b(?:wearing|wears|in|down\s+to|strips?\s+(?:down\s+)?to)\s+(?:only|nothing\s+but|just)\s+", re.I)
BODY_PART = r"(?:wrists?|hands?|arms?|ankles?|feet|legs?|mouth|lips|eyes|head|face|neck)"
BONDS = r"(?:(?:hand)?cuffs|shackles|manacles|chains|ropes?|restraints|bonds|zip[- ]?ties|straps|tape)"
BIND = re.compile(r"\b(?:ties|tie|tied|tying|binds?|bound|binding|tapes?|taped|taping|cuffs?|cuffed|cuffing|handcuffs?|"
                  r"handcuffed|chains?|chained|shackles?|shackled|zip[- ]?ties|zip[- ]?tied|straps?|strapped|ropes?|roped|"
                  r"manacles?|manacled)\b", re.I)
AS_NOUN = re.compile(r"\b(?:a|an|the|her|his|their|its|some|of|with|[\w-]+['’]s)\s+(?:(?!(?:and|then|but|or|while|as|so|"
                     r"is|"
                     r"are|was|were|be|been|being|gets?|got|stays?|stayed|remains?|remained|now|still)\b)[\w-]+\s+){0,2}$",
                     re.I)
PART_BEFORE = re.compile(r"(?:\b(?:her|his|their)|\b[A-Z][\w-]*['’]s)\s+(?:[\w-]+\s+)?%s\s+(?:(?:are|is|were|was|get|got|"
                         r"stay|stayed|remain|remained)\s+)?(?:(?:\w+ly|still|now)\s+)?$" % BODY_PART, re.I)
PARTICIPLES = (r"(?:(?:bound|tied|cuffed|handcuffed|chained|shackled|taped|strapped|gagged|blindfolded|collared)(?:\s+up)?"
               r"(?:,\s+|\s+and\s+))*")
PASSIVE = re.compile(r"\b(?:is|are|was|were|gets?|got|being|been|stays?|stayed|remains?|remained|sits?|sat|lies|lay|"
                     r"stands?|stood|kneels?|knelt|hangs?|hung|struggles?|struggled|squirms?|squirmed|wriggles?|"
                     r"wriggled)\s+(?:(?:\w+ly|still|now|already|left|all)\s+)*%s$|,\s+%s$" % (PARTICIPLES, PARTICIPLES),
                     re.I)
IDIOM_AFTER = re.compile(r"\s+(?:up\s+(?:in|with)\b|for\b|to\s+(?!(?:a|an|the|her|his|their)\s))", re.I)
CLAUSE_END = re.compile(r"[;:]|,?\s+then\b|\s+(?:and|but|while|before|after|as)\s+(?=(?:she|he|they|it)\b|(?!%s\b)"
                        r"[a-z]+s\b)" % BODY_PART, re.I)
ONE_PART = re.compile(r"\s+(?:\S+\s+){0,2}?(?:wrist|ankle|hand|arm|leg|knee|finger|toe|foot)\b", re.I)
WRIST_PART = re.compile(r"\b(?:wrists?|hands?|arms)\b", re.I)
ANKLE_PART = re.compile(r"\b(?:ankles?|feet|legs)\b", re.I)
MOUTH = re.compile(r"\s+(?:\S+\s+){0,2}?(?:mouth|lips)\b", re.I)
HELD_TO = re.compile(r"\b(?:to|onto)\s+(?:a|an|the|her|his|their)\s+((?:[\w-]+\s+){0,2}?)(chair|bed|bedpost|headboard|"
                     r"post|pole|pillar|wall|bars|radiator|table|tree|cross|frame|hook|ring|stocks|bench|railing|"
                     r"banister|pipe|door|couch|sofa)(?:e?s)?\b", re.I)
HELD_ANY = re.compile(r"\b(?:to|into|onto)\s+(?:a|an|the|her|his|their)\s+((?:[\w-]+\s+){0,2}?)([\w-]+)", re.I)
PUT = (r"(?:puts?|putting|snaps?|snapped|locks?|locked|clicks?|clicked|fastens?|fastened|slips?|slipped|straps?|strapped|"
       r"buckles?|buckled|ties?|tied|wraps?|wrapped|pushes?|pushed|stuffs?|stuffed|shoves?|shoved|forces?|forced|"
       r"places?|placed|clips?|clipped|clamps?|clamped|pulls?|pulled)")
GAG_GEAR = r"(?:(?:ball|bit|ring|cloth|panty|tape|bridle)[- ])?gags?"
NOT_A_COLLAR = re.compile(r"\b(?:shirt|coat|jacket|blouse|polo|sweater|dress|lace|fur)\b", re.I)


def gear_on(gear):
    """Gear put on someone: 'snaps the handcuffs on Mia', 'pushes a ball gag into her mouth'."""
    return re.compile(r"\b%s\s+(?:(?:a|an|the|some|her|his|their|[\w-]+['’]s)\s+)?(?:pair\s+of\s+)?(?:[\w-]+\s+){0,2}?(%s)"
                      r"\s+(?:back\s+)?(?:on(?:to)?|around|over|in(?:to)?|between|across)\b" % (PUT, gear), re.I)


def gear_worn(gear):
    """Gear the subject has on: 'Mia wears a ball gag', 'Mia is in handcuffs'."""
    return re.compile(r"\b(?:wears?|wearing|wore|(?:is|are|was|were|sits?|sat|stands?|stood|lies|lay)\s+in)\s+(?:(?:a|an|"
                      r"the|some|her|his|their)\s+)?(?:pair\s+of\s+)?(?:[\w-]+\s+){0,2}?(%s)\b" % gear, re.I)


CUFFS_ON = gear_on(r"(?:leather\s+)?(?:hand)?cuffs|shackles|manacles|zip[- ]?ties|restraints|chains|ropes?|tape|straps")
CUFFS_WORN = gear_worn(r"(?:hand)?cuffs|shackles|manacles|restraints|chains")
GAG_VERB = re.compile(r"\b(?:gags?|gagged|gagging)\b", re.I)
GAG_ON, GAG_WORN = gear_on(GAG_GEAR), gear_worn(GAG_GEAR)
GAG_OFF = re.compile(r"\bungags?\b|\bungagged\b|\b(?:removes?|removed|takes?\s+out|took\s+out|takes?\s+off|took\s+off|"
                     r"pulls?\s+out|pulled\s+out|unbuckles?|unbuckled|unties?|untied|spits?\s+out|spat\s+out)\s+"
                     r"(?:\w+['’]s\s+|her\s+|his\s+|their\s+|the\s+)?(?:[\w-]+\s+)?gag\b", re.I)
BLINDFOLD_VERB = re.compile(r"\bblindfold(?:s|ed|ing)\b", re.I)
BLINDFOLD_ON, BLINDFOLD_WORN = gear_on("blindfolds?"), gear_worn("blindfolds?")
BLINDFOLD_OFF = re.compile(r"\b(?:removes?|removed|takes?\s+off|took\s+off|pulls?\s+off|pulled\s+off|unties?|untied|"
                           r"lifts?|lifted)\s+(?:\w+['’]s\s+|her\s+|his\s+|their\s+|the\s+)?blindfold\b", re.I)
COLLAR_VERB = re.compile(r"\bcollar(?:s|ed)\b", re.I)
COLLAR_ON, COLLAR_WORN = gear_on("collars?"), gear_worn("collars?")
COLLAR_OFF = re.compile(r"\b(?:removes?|removed|unbuckles?|unbuckled|unlocks?|unlocked|takes?\s+off|took\s+off)\s+"
                        r"(?:\w+['’]s\s+|her\s+|his\s+|their\s+|the\s+)?collar\b", re.I)
LEASH_ON = re.compile(r"\b(?:clips?|clipped|attaches?|attached|hooks?|hooked|fastens?|fastened|snaps?|snapped)\s+(?:a|the)"
                      r"\s+(?:[\w-]+\s+)?leash\s+(?:on)?to\b|\bleads?\s+(?=\S+\s+(?:\S+\s+)?(?:by|on)\s+(?:a|the|her|his)"
                      r"\s+leash)", re.I)
LEASH_TIED = re.compile(r"\b(?:ties?|tied|hooks?|hooked|clips?|clipped|loops?|looped)\s+(?:the|her|his|their)\s+leash\s+"
                        r"(?:to|around)\s+(the\s+(?:[\w-]+\s+)?[\w-]+)", re.I)
LEASH_OFF = re.compile(r"\b(?:unclips?|unclipped|unhooks?|unhooked|detaches?|detached|removes?|removed|takes?\s+off|drops?|"
                       r"dropped|releases?|released|lets?\s+go\s+of)\s+(?:the\s+|her\s+|his\s+)?leash\b", re.I)
PEN = r"(the\s+(?:[\w-]+\s+){0,2}?(?:cage|kennel|cell|crate|pen|closet|stocks))\b"
OWN_PEN = r"(the\s+(?:[\w-]+\s+){0,2}?(?:cage|kennel|cell|crate|stocks))\b"
CAGE_IN = re.compile(r"\b(?:puts?|put|locks?|locked|shuts?|shut|places?|placed|pushes?|pushed|shoves?|shoved|leads?|led|"
                     r"carries|carried|closes?|closed)\s+((?:[\w'’-]+\s+){1,2}?)(?:back\s+)?(?:in|into|inside)\s+%s" % PEN,
                     re.I)
CAGE_SELF = re.compile(r"\b(?:crawls?|crawled|climbs?|climbed|steps?|stepped|walks?|walked|gets?|got|goes|went|kneels?|"
                       r"sits?|sat|curls?\s+up|is|stays?)\s+(?:back\s+)?(?:in|into|inside)\s+%s" % OWN_PEN, re.I)
CAGE_OUT = re.compile(r"\b(?:lets?|let|takes?|took|pulls?|pulled|releases?|released|crawls?|crawled|climbs?|climbed|"
                      r"steps?|stepped|gets?|got|comes?|came)\s+(?:(?:[\w'’-]+\s+){0,2}?)out(?:\s+of\s+%s)?" % PEN, re.I)
RELEASE = re.compile(r"\b(?:unties?|untied|untying|unbinds?|unbound|frees?|freed|releases?|released|uncuffs?|uncuffed|"
                     r"unchains?|unchained|unshackles?|unshackled|unstraps?|unstrapped|unlocks?|unlocked)\b", re.I)
SET_FREE = re.compile(r"\b(?:cuts?|sets?)\s+((?:\S+\s+){1,2}?)(?:loose|free)\b", re.I)
BELT_ON = re.compile(r"\b(?:locks?|locked|puts?|put|fastens?|fastened|snaps?|snapped|clicks?|clicked|straps?|strapped|"
                     r"wears?|wearing|is\s+in)\b", re.I)
BELT_OFF = re.compile(r"\b(?:unlocks?|unlocked|removes?|removed|takes?\s+off|took\s+off|unfastens?|unfastened)\b", re.I)
SIT = re.compile(r"\b(?:sits?|sat|sitting)\b(?:\s+(?:back\s+)?(?:down|up))?(?:\s+((?:on|in|at)\s+the\s+(?:[\w-]+\s+)?"
                 r"[\w-]+))?", re.I)
STAND = re.compile(r"\b(?:stands?\s+up|stood\s+up|gets?\s+up|got\s+up|jumps?\s+up|jumped\s+up|gets?\s+to\s+(?:her|his|"
                   r"their)\s+feet)\b|\b(?:rises|(?-i:rose))(?=\s+(?:up|from|to|and|slowly|quickly)\b|\s*[.,;!?])", re.I)
LIE = re.compile(r"\b(?:lies|lay|lays|lying)\s+(?:back\s+)?down\b(?:\s+((?:on|in)\s+the\s+(?:[\w-]+\s+)?[\w-]+))?", re.I)
KNEEL = re.compile(r"\b(?:kneels?|knelt|kneeling|gets?\s+on\s+(?:her|his|their)\s+knees|drops?\s+to\s+(?:her|his|their)\s+"
                   r"knees)\b", re.I)
MOVING = re.compile(r"\b(?:walks?|walked|walking|(?:runs?|ran|running)(?!\s+(?:her|his|their|a)\b)|cross(?:es|ed)\s+"
                    r"(?=the|to|over)|goes|went|heads?\s+(?=to|for|back|out|in|into|over|toward|down|up|home|off)|"
                    r"headed|paces?|paced|strolls?|strolled|wanders?|wandered|hurries|hurried|rushes|rushed)\b", re.I)
PLACE = (r"(?:room|house|home|kitchen|bedroom|bathroom|office|building|apartment|flat|shop|store|hall|hallway|nursery|"
         r"lounge|study|garage|party|club|bar|restaurant|cafe|classroom|class|porch|yard|garden|park)")
LEAVES = re.compile(r"\b(?:leaves|left|exits|exited)\b(?=\s*(?:[.,;!?]|$)|\s+(?:the\s+(?:[\w-]+\s+)?%s|for|without|and|then|"
                    r"quickly|slowly|silently|quietly|again)\b)|\b(?:walks|walked|goes|went|steps|stepped|storms|stormed|"
                    r"heads|headed|runs|ran|hurries|hurried|slips|slipped|rushes|rushed)\s+(?:back\s+)?out(?:side)?\b(?="
                    r"\s*(?:[.,;!?]|$)|\s+(?:of\s+the\s+(?:[\w-]+\s+)?%s|(?:the|a)\s+(?:front\s+|back\s+)?door|to|into|"
                    r"onto|through)\b)|\b(?:goes|went|heads|headed|drives|drove|walks|walked)\s+(?:back\s+)?home\b|"
                    r"\b(?:disappears|disappeared|vanishes|vanished|is\s+gone)\b" % (PLACE, PLACE), re.I)


def sentences(plain):
    return [(m.start(), m.end()) for m in SENTENCE.finditer(plain) if m.group(0).strip()]


def bound_kind(words):
    low = words.lower()
    for key, kind in (("zip", "zip ties"), ("leather", "leather cuffs"), ("handcuff", "handcuffs"), ("cuff", "handcuffs"),
                      ("tape", "tape"), ("chain", "chains"), ("shackle", "chains"), ("manacle", "chains"),
                      ("strap", "leather cuffs")):
        if key in low:
            return kind
    return "rope"


def gag_kind(words):
    low = words.lower()
    for key in ("ball", "bit", "ring", "cloth", "panty", "bridle"):
        if re.search(r"\b%s[- ]gag\b" % key, low):
            return key + " gag"
    return "tape" if re.search(r"\btap(?:e|ed|es|ing)\b", low) else "ball gag"


def setting(**values):
    return lambda s, p: replace(s, **values)


def off(names):
    def change(s, p):
        whole = any(n in WHOLE_OUTFIT for n in names)
        gone = tuple(n for n in names if n not in s.removed and n not in WHOLE_OUTFIT)
        added = tuple(a for a in s.added if not any(n in garment_names(a) for n in names))
        return replace(s, removed=s.removed + gone, added=added, naked=s.naked or whole)
    return change


def on(phrases):
    def change(s, p):
        names = {n for x in phrases for n in garment_names(x)}
        new = tuple(x for x in phrases if x not in s.added and not names_any(p.description, garment_names(x)))
        return replace(s, removed=tuple(r for r in s.removed if r not in names), added=s.added + new, naked=False)
    return change


def only(names):
    def change(s, p):
        have = set(garment_names(p.description)) | {n for a in s.added for n in garment_names(a)}
        gone = tuple(w for w in sorted(have) if w not in names and w not in s.removed and w not in LOCKED_ON)
        return replace(s, removed=s.removed + gone, naked=False)
    return change


def released(span):
    wrists, ankles = WRIST_PART.search(span[:30]), ANKLE_PART.search(span[:30])
    caged = re.search(r"\b(?:cage|kennel|cell|crate|pen)\b", span)

    def change(s, p):
        if wrists or ankles:
            return replace(s, wrists="" if wrists else s.wrists, wrists_where="" if wrists else s.wrists_where,
                           ankles="" if ankles else s.ankles)
        return replace(s, wrists="", wrists_where="", ankles="", held="", inside="" if caged else s.inside)
    return change


class Reader:
    def __init__(self, cast):
        self.cast = cast
        self.people = list(cast.everyone)
        self.forms = name_forms(self.people)
        self.states = {p: Status(belt=any(CHASTITY.search(l.thing) for l in layers(p))) for p in self.people}
        self.on_screen = []
        self.shots = 0
        self.seen = []
        self.subjects = []

    def refs(self, plain):
        """Every mention of a person, in order, each pronoun read as the person it most likely means: 'she' as the
        last woman who was doing something, 'her skirt' as the woman the clause is about, 'Jon ties her' as the last
        other woman named. A name after words like 'texts' or 'misses' is only talked about, and a name that is also a
        word is the word when 'you', 'I' or 'we' follows it ('Will you come?')."""
        found = []
        for p in self.people:
            for f in self.forms[p]:
                for m in re.finditer(r"\b%s\b(?!\s+(?:you|I|we)\b)(['’]s\b)?" % re.escape(f), plain):
                    found.append(Ref(m.start(), m.end(), p, "possessive" if m.group(1) else "name"))
        found.sort(key=lambda r: (r.start, -r.end))
        kept = []
        for r in found:
            if not kept or r.start >= kept[-1].end:
                kept.append(r)
        taken = [(r.start, r.end) for r in kept]
        for m in list(PRONOUN.finditer(plain)) + list(GROUP.finditer(plain)):
            if not any(a < m.end() and m.start() < b for a, b in taken):
                kept.append(Ref(m.start(), m.end(), None, m.group(0).lower() if m.re is PRONOUN else "group"))
                taken.append((m.start(), m.end()))
        kept.sort(key=lambda r: r.start)
        starts = [a for a, _ in sentences(plain)]
        subject, sentence = None, -1
        for r in kept:
            here = len([s for s in starts if s <= r.start])
            if here != sentence:
                subject, sentence = None, here
            lead = bool(CLAUSE_START.search(plain[:r.start]))
            if r.person is not None:
                if TALKED_ABOUT.search(plain[max(0, r.start - 80):r.start]):
                    r.kind = "talked"
                    continue
                if lead and r.kind == "name":
                    r.kind, subject = "subject", r.person
                self.mention(r)
                continue
            if r.kind == "group":
                subject = None if lead else subject
                continue
            self.resolve(r, plain, subject, lead)
            if r.kind == "subject" and lead:
                subject = r.person
            self.mention(r)
        self.seen, self.subjects = self.seen[-30:], self.subjects[-30:]
        return [r for r in kept if r.person is not None or r.kind == "group"]

    def resolve(self, r, plain, subject, lead):
        word = r.kind
        gender = {"she": "she", "her": "she", "hers": "she", "herself": "she", "he": "he", "him": "he", "his": "he",
                  "himself": "he"}.get(word, "they")
        same = [p for p in self.seen if p.gender == gender]
        mine = subject if subject is not None and subject.gender == gender else None
        if gender == "they" and not same:
            r.kind = "group"
        elif word in ("she", "he", "they"):
            pool = [p for p in self.subjects if p.gender == gender] or same
            r.person, r.kind = (pool[-1] if pool else None), "subject"
        elif word in ("herself", "himself", "themselves"):
            r.person, r.kind = mine or (same[-1] if same else None), "object"
        elif word in ("his", "their", "hers") or (word == "her" and not OBJECT_HER.match(plain, r.end)):
            r.person, r.kind = mine or (same[-1] if same else None), "possessive"
        else:
            others = [p for p in same if p is not subject]
            r.person, r.kind = (others or same or [None])[-1], "object"

    def mention(self, r):
        if r.person is not None:
            self.seen.append(r.person)
            if r.kind == "subject":
                self.subjects.append(r.person)

    def doers(self, plain, refs, a, pos, crowd):
        """Who does what the verb at `pos` says: the people named right before it ('Mia and Jon walk in', 'smiles at
        Ava, who laughs'), else whoever the sentence is about ('Ava kisses Mia and leaves' -> Ava)."""
        near = [r for r in refs if a <= r.start and r.end <= pos and r.kind in ("name", "subject", "group")]
        gap = plain[near[-1].end:pos] if near else ""
        if near and (ADVERBS.fullmatch(gap or " ") is not None or RELATIVE.fullmatch(gap)):
            group = [near[-1]]
            for r in reversed(near[:-1]):
                if not TOGETHER.fullmatch(plain[r.end:group[0].start]):
                    break
                group.insert(0, r)
            return list(dict.fromkeys(p for r in group for p in ([r.person] if r.person else crowd)))
        lead = [r for r in refs if a <= r.start < pos and r.kind in ("subject", "group")]
        if lead:
            return [lead[-1].person] if lead[-1].person else list(crowd)
        return [self.subjects[-1]] if self.subjects else list(crowd)[:1]

    def actor(self, plain, refs, a, pos, crowd):
        """Who comes or goes by the verb at `pos`: the people named right before it ('Mia leaves', 'she slowly walks
        out'), or whoever the sentence is about when the verb follows 'and' or 'then' ('Ava waves and leaves');
        nobody when a thing does it ('her smile disappears', 'the pain is gone')."""
        near = [r for r in refs if a <= r.start and r.end <= pos and r.kind in ("name", "subject", "group")]
        named = near and ADVERBS.fullmatch(plain[near[-1].end:pos] or " ") is not None
        if named or re.search(r"\b(?:and|then)\s+(?:(?:\w+ly|then)\s+)?$", plain[a:pos], re.I):
            return self.doers(plain, refs, a, pos, crowd)
        return []

    def target(self, refs, a, b, crowd, skip=()):
        for r in refs:
            if a <= r.start < b and r.person not in skip:
                return [r.person] if r.person is not None else [p for p in crowd if p not in skip]
        return []

    def events(self, plain, refs, crowd):
        """What happens to whom in the shot, in order, as (place in the text, person, change)."""
        found = []

        def add(pos, people, change):
            found.extend((pos, p, change) for p in people if p is not None)

        def now(p):
            return self.status_at(p, found, len(plain) + 1)

        for a, b in sentences(plain):
            for m in OFF_VERB.finditer(plain, a, b):
                names, owner = self.listed(plain, refs, m.end(), b)
                if names and not (re.search(r"\bdown$", m.group(0), re.I) and all(n in OPEN for n in names)):
                    add(m.start(), owner or self.doers(plain, refs, a, m.start(), crowd), off(names))
            for m in OFF_AFTER.finditer(plain, a, b):
                names = [n for n in garment_names(m.group(1)) if n not in LOCKED_ON]
                if names and not (m.group(0).lower().endswith("down") and all(n in OPEN for n in names)):
                    who = self.target(refs, m.start(1), m.end(1), crowd) or self.doers(plain, refs, a, m.start(), crowd)
                    add(m.start(), who, off(names))
            for m in FALLS_OFF.finditer(plain, a, b):
                who = self.target(refs, max(a, m.start() - 30), m.start(), crowd)
                add(m.start(), who or self.doers(plain, refs, a, m.start(), crowd), off([singular(m.group(1))]))
            for m in NAKED.finditer(plain, a, b):
                who = self.target(refs, m.end(), min(b, m.end() + 12), crowd)
                add(m.start(), who or self.doers(plain, refs, a, m.start(), crowd), setting(naked=True))
            for m in ONLY.finditer(plain, a, b):
                names, _ = self.listed(plain, refs, m.end(), b)
                if names:
                    add(m.start(), self.doers(plain, refs, a, m.start(), crowd), only(names))
            for m in DRESSED.finditer(plain, a, b):
                add(m.start(), self.doers(plain, refs, a, m.start(), crowd), setting(removed=(), naked=False))
            for m in ON_VERB.finditer(plain, a, b):
                phrases = self.phrases(plain, m.end(), b)
                lifted = m.group(0).lower().endswith("up")
                if phrases and not (lifted and all(garment_names(x)[0] in OPEN for x in phrases)):
                    who = self.target(refs, m.end(), min(b, m.end() + 40), crowd) if lifted else []
                    add(m.start(), who or self.doers(plain, refs, a, m.start(), crowd), on(phrases))
            for m in ON_TO.finditer(plain, a, b):
                phrases = [x for x in self.phrases(plain, m.start(1), m.end(1)) if not CHASTITY.search(x)]
                if phrases:
                    doer = self.doers(plain, refs, a, m.start(), crowd)
                    add(m.start(), self.target(refs, m.end(), b, crowd, doer) or doer, on(phrases))
            self.restraints(plain, refs, a, b, crowd, add, now)
            self.locked(plain, refs, a, b, crowd, add, now)
            self.poses(plain, refs, a, b, crowd, add)
        return sorted(found, key=lambda e: e[0])

    def listed(self, plain, refs, pos, end):
        """The garments listed from `pos` ('her skirt, shirt and panties'), and whose they are when a name or 'her'
        says so."""
        names, stop, at = [], pos, pos
        for sep in list(LIST_SPLIT.finditer(plain, pos, end)) + [None]:
            piece = plain[at:sep.start() if sep else end]
            found = [n for n in garment_names(piece) if n not in LOCKED_ON]
            if not found and piece.strip():
                break
            names, stop = names + found, (sep.start() if sep else end)
            if sep is None:
                break
            at = sep.end()
        return names, [r.person for r in refs if pos <= r.start < stop and r.kind in ("possessive", "name")][:1]

    def phrases(self, plain, pos, end):
        out = []
        for piece in LIST_SPLIT.split(plain[pos:end]):
            m = re.search(r"(?:(?:a|an|the|some|her|his|their|[A-Z][\w-]*['’]s)\s+)?(?:[\w-]+\s+){0,3}?%s"
                          % ANY_GARMENT.pattern, piece, re.I)
            if m is None:
                if piece.strip():
                    break
                continue
            out.append(re.sub(r"^(?:her|his|their|[A-Z][\w-]*['’]s)\s+", "", m.group(0)).strip())
        return out

    def objects(self, plain, refs, pos, b, crowd, doer=(), parts=BODY_PART):
        """The people the words right after `pos` name as the ones something is done to: 'Mia', 'her', 'them', 'Mia
        and Ava', or a part of them ('Mia's wrists', 'her mouth'); nobody when they name anything else ('the rope',
        'her cuffs')."""
        at = pos + re.match(r"\s*(?:(?:up|back)\s+)?", plain[pos:b]).end()
        out, last = [], None
        for r in refs:
            if r.start < at or r.kind == "talked":
                continue
            if (r.start != at) if last is None else not TOGETHER.fullmatch(plain[last.end:r.start]):
                break
            if r.kind == "possessive" and not re.match(r"\s+(?:[\w-]+\s+)?%s\b" % parts, plain[r.end:b], re.I):
                break
            out += [r.person] if r.person else [p for p in crowd if p not in doer]
            last = r
        return list(dict.fromkeys(out))

    def done_to(self, plain, refs, a, b, m, crowd, parts=BODY_PART):
        """Who the verb `m` is done to, and whether it is said in the passive: the people named right after it ('ties
        Mia', 'cuffs her wrists'), else the ones it is said of ('Mia is tied', 'her hands tied', 'Mia, bound and
        gagged,'); nobody for a noun ('her cuffs', 'a gag gift') or anything else ('ties the rope')."""
        before = plain[a:m.start()]
        past = bool(re.search(r"(?:ed|bound)$", m.group(0), re.I))
        part = PART_BEFORE.search(before)
        if part and past:
            return [r.person for r in refs if r.start == a + part.start() and r.person is not None][:1], True
        if AS_NOUN.search(before):
            return [], False
        doer = self.doers(plain, refs, a, m.start(), crowd)
        after = self.objects(plain, refs, m.end(), b, crowd, doer, parts)
        if after:
            return after, False
        passive = PASSIVE.search(before)
        if passive is None or (passive.group(0).startswith(",") and not past):
            return [], False
        stop = a + passive.start()
        said = [r for r in refs if a <= r.start and r.end <= stop and r.kind not in ("talked", "possessive")]
        if not said or plain[said[-1].end:stop].strip():
            return [], False
        group = [said[-1]]
        for r in reversed(said[:-1]):
            if not TOGETHER.fullmatch(plain[r.end:group[0].start]):
                break
            group.insert(0, r)
        return list(dict.fromkeys(p for r in group for p in ([r.person] if r.person else crowd))), True

    def clause(self, plain, pos, b):
        end = CLAUSE_END.search(plain, pos, b)
        return plain[pos:end.start() if end else b]

    def bind(self, pos, who, kind, clause, held, add):
        wrists, ankles = WRIST_PART.search(clause), ANKLE_PART.search(clause)
        where = ("back" if re.search(r"\bbehind\s+(?:her|his|their)\s+backs?\b", clause, re.I) else
                 "head" if re.search(r"\b(?:above|over)\s+(?:her|his|their)\s+heads?\b", clause, re.I) else
                 "front" if re.search(r"\bin\s+front\s+of\s+(?:her|him|them)", clause, re.I) else "")
        if wrists or not (ankles or held):
            add(pos, who, lambda s, p: replace(s, wrists=kind, wrists_where=where or s.wrists_where))
        if ankles:
            add(pos, who, setting(ankles=kind))
        if held:
            verb = {"rope": "tied", "handcuffs": "cuffed", "chains": "chained", "tape": "taped",
                    "leather cuffs": "strapped", "zip ties": "tied"}[kind]
            add(pos, who, setting(held="%s to the %s%s" % (verb, held.group(1).lower(), held.group(2).lower())))

    def restraints(self, plain, refs, a, b, crowd, add, now):
        """Restraints going on or off: only on people the words do it to ('Jon ties Mia to the chair', 'Mia is
        gagged', 'snaps the cuffs on her wrists', 'Mia wears a collar'), never from the same words used for things
        ('ties the rope to the railing', 'rolls up her cuffs', 'a running gag', 'a collar for her dog')."""
        for m in BIND.finditer(plain, a, b):
            who, passive = self.done_to(plain, refs, a, b, m, crowd)
            clause = self.clause(plain, m.end(), b)
            if not who or (passive and IDIOM_AFTER.match(clause)):
                continue
            if m.group(0).lower().startswith("tap") and MOUTH.match(clause):
                add(m.start(), who, setting(gag="tape"))
                continue
            held = HELD_TO.search(clause) or (None if passive else HELD_ANY.search(clause))
            if ONE_PART.match(clause) and not held and not re.search(r"\btogether\b", clause, re.I):
                continue
            if passive and not held and re.match(r"\s+(?:\w+ly\s+)?(?:to|into|onto)\b", clause, re.I):
                continue
            self.bind(m.start(), who, bound_kind(m.group(0) + " " + clause[:60]), clause, held, add)
        for m in CUFFS_ON.finditer(plain, a, b):
            who = self.objects(plain, refs, m.end(), b, crowd, self.doers(plain, refs, a, m.start(), crowd))
            clause = self.clause(plain, m.end(), b)
            self.bind(m.start(), who, bound_kind(m.group(1)), clause, HELD_ANY.search(clause), add)
        for m in CUFFS_WORN.finditer(plain, a, b):
            self.bind(m.start(), self.doers(plain, refs, a, m.start(), crowd), bound_kind(m.group(1)),
                      self.clause(plain, m.end(), b), None, add)
        for m in list(RELEASE.finditer(plain, a, b)) + list(SET_FREE.finditer(plain, a, b)):
            setting_free = m.re is SET_FREE
            if setting_free:
                who = self.objects(plain, refs, m.start(1), b, crowd)
            else:
                who, _ = self.done_to(plain, refs, a, b, m, crowd, "(?:%s|%s)" % (BODY_PART, BONDS))
            if not who and not setting_free and re.match(r"\s+(?:the|her|his|their)\s+(?:[\w-]+\s+)?%s\b" % BONDS,
                                                         plain[m.end():b], re.I):
                who = [p for p in crowd if now(p).wrists or now(p).ankles or now(p).held]
            add(m.start(), who, released(self.clause(plain, m.end(), b)))
        ungag = [(g.start(), g.end()) for g in GAG_OFF.finditer(plain, a, b)]
        for m in GAG_VERB.finditer(plain, a, b):
            if not any(x <= m.start() < y for x, y in ungag):
                who, _ = self.done_to(plain, refs, a, b, m, crowd)
                add(m.start(), who, setting(gag=gag_kind(m.group(0) + self.clause(plain, m.end(), b))))
        for x, y in ungag:
            add(x, self.owner(plain, refs, a, b, x, y, crowd), setting(gag=""))
        for m in BLINDFOLD_VERB.finditer(plain, a, b):
            add(m.start(), self.done_to(plain, refs, a, b, m, crowd)[0], setting(blindfold=True))
        for m in BLINDFOLD_OFF.finditer(plain, a, b):
            add(m.start(), self.owner(plain, refs, a, b, m.start(), m.end(), crowd), setting(blindfold=False))
        for m in COLLAR_VERB.finditer(plain, a, b):
            add(m.start(), self.done_to(plain, refs, a, b, m, crowd)[0], setting(collar=True))
        for m in COLLAR_OFF.finditer(plain, a, b):
            add(m.start(), self.owner(plain, refs, a, b, m.start(), m.end(), crowd), setting(collar=False, leash=""))
        for pattern, change in ((GAG_ON, lambda m: setting(gag=gag_kind(m.group(1)))),
                                (BLINDFOLD_ON, lambda m: setting(blindfold=True)),
                                (COLLAR_ON, lambda m: setting(collar=True))):
            for m in pattern.finditer(plain, a, b):
                if pattern is not COLLAR_ON or not NOT_A_COLLAR.search(m.group(0)):
                    doer = self.doers(plain, refs, a, m.start(), crowd)
                    add(m.start(), self.objects(plain, refs, m.end(), b, crowd, doer), change(m))
        for pattern, change in ((GAG_WORN, lambda m: setting(gag=gag_kind(m.group(1)))),
                                (BLINDFOLD_WORN, lambda m: setting(blindfold=True)),
                                (COLLAR_WORN, lambda m: setting(collar=True))):
            for m in pattern.finditer(plain, a, b):
                if pattern is not COLLAR_WORN or not NOT_A_COLLAR.search(m.group(0)):
                    add(m.start(), self.doers(plain, refs, a, m.start(), crowd), change(m))
        for m in LEASH_ON.finditer(plain, a, b):
            doer = self.doers(plain, refs, a, m.start(), crowd)
            add(m.start(), self.objects(plain, refs, m.end(), b, crowd, doer, r"(?:collar|neck)"),
                setting(collar=True, leash=doer[0].name if doer else ""))
        for m in LEASH_TIED.finditer(plain, a, b):
            add(m.start(), self.leashed(plain, refs, a, m, crowd, now), setting(leash=m.group(1).lower()))
        for m in LEASH_OFF.finditer(plain, a, b):
            add(m.start(), self.leashed(plain, refs, a, m, crowd, now), setting(leash=""))
        for m in CAGE_IN.finditer(plain, a, b):
            doer = self.doers(plain, refs, a, m.start(), crowd)
            add(m.start(), self.objects(plain, refs, m.start(1), b, crowd, doer), setting(inside=m.group(2).lower()))
        for m in CAGE_SELF.finditer(plain, a, b):
            add(m.start(), self.doers(plain, refs, a, m.start(), crowd), setting(inside=m.group(1).lower()))
        for m in CAGE_OUT.finditer(plain, a, b):
            doer = self.doers(plain, refs, a, m.start(), crowd)
            who = self.target(refs, m.start(), m.end(), crowd, doer) or doer
            add(m.start(), [p for p in who if now(p).inside], setting(inside=""))

    def locked(self, plain, refs, a, b, crowd, add, now):
        """A chastity belt or crotch chain going on or off: only where the story names one and puts it on someone
        ('locks a chastity belt on Mia', 'locks Mia into a chastity belt', 'Mia puts on her chastity belt', 'Mia is
        locked in a chastity belt') or takes it off them, never from one merely lying in the scene."""
        for chain in (CHASTITY, CROTCH_CHAIN):
            for m in chain.finditer(plain, a, b):
                verbs = list(BELT_ON.finditer(plain, a, m.start())) + list(BELT_OFF.finditer(plain, a, m.start()))
                if not verbs:
                    continue
                last = max(verbs, key=lambda v: v.start())
                going = last.re is BELT_ON
                doer = self.doers(plain, refs, a, last.start(), crowd)
                who = self.objects(plain, refs, last.end(), b, crowd, doer)
                onto = re.match(r"\s+(?:back\s+)?(?:on|onto|around)\s+", plain[m.end():b], re.I)
                if not who and onto:
                    who = self.objects(plain, refs, m.end() + onto.end(), b, crowd, doer, r"(?:waist|hips|crotch)")
                own = re.match(r"(?:wears?|wearing|is\s+in)", last.group(0), re.I) or re.match(
                    r"\s+(?:back\s+)?on\b", plain[last.end():m.start()], re.I) or PASSIVE.search(plain[a:last.start()])
                if not who and own:
                    who = doer
                if not who and not going:
                    named = [r.person for r in refs if last.end() <= r.start < m.start() and r.kind == "possessive"]
                    who = [p for p in named if p is not None] or [p for p in crowd if now(p).belt]
                if chain is CHASTITY:
                    add(m.start(), who[:1], setting(belt=going))
                else:
                    add(m.start(), who[:1], on(["crotch chain"]) if going else off(["crotch chain"]))

    def owner(self, plain, refs, a, b, x, y, crowd):
        inside = [r.person for r in refs if x <= r.start < y and r.person is not None]
        return inside[:1] or self.target(refs, y, b, crowd) or self.doers(plain, refs, a, x, crowd)

    def leashed(self, plain, refs, a, m, crowd, now):
        """Whose leash: the one whose leash the doer holds, else the collared one named with it ('Mia's leash')."""
        holders = {p.name for p in self.doers(plain, refs, a, m.start(), crowd)}
        held = [p for p in crowd if now(p).leash and now(p).leash in holders]
        named = [r.person for r in refs if m.start() <= r.start < m.end() and r.kind == "possessive"]
        return held or [p for p in named if p is not None and (now(p).collar or now(p).leash)]

    def poses(self, plain, refs, a, b, crowd, add):
        for pattern, kind in ((SIT, "sitting"), (STAND, "standing"), (LIE, "lying"), (KNEEL, "kneeling")):
            for m in pattern.finditer(plain, a, b):
                place = m.group(1).lower() if pattern.groups and m.group(1) else ""
                add(m.start(), self.doers(plain, refs, a, m.start(), crowd),
                    setting(pose=("%s %s" % (kind, place)).strip()))
        for m in MOVING.finditer(plain, a, b):
            add(m.start(), self.doers(plain, refs, a, m.start(), crowd), setting(pose=""))

    def speaker(self, plain, refs, m, before, crowd):
        """Who says the quote `m`: the one a speaking word leads it in with ('Ava says to Mia, "Hi."'), else the one a
        speaking word names next to it ('"Hi," Mia says', 'she whispers'), else whoever the sentence holding it is
        about, else, for a reply straight after another line between two people, the other one, else whoever was last
        doing something."""
        lead = max([q.end() for q in QUOTE.finditer(plain, 0, m.start())] + [s for s, _ in sentences(plain)
                                                                             if s <= m.start()] + [0])
        said = list(SAY_WORD.finditer(plain, lead, m.start()))
        if said and re.search(r"[,:]\s*$", plain[lead:m.start()]):
            who = self.doers(plain, refs, lead, said[-1].start(), crowd)
            if len(who) == 1:
                return who[0]
        after = re.match(r"\s*[,.!?]?\s*(?:(\S+?)(?:['’]s)?\s+(?:\w+ly\s+)?%s\b|%s\s+(\S+))" % (SAY, SAY),
                         plain[m.end():], re.I)
        if after:
            at = m.end() + after.start(1 if after.group(1) else 2)
            hit = [r.person for r in refs if r.start == at and r.person is not None]
            if hit:
                return hit[0]
        spans = sentences(plain)
        a = max([s for s, _ in spans if s <= m.start()] or [0])
        b = next((e for s, e in spans if s <= m.start() < e), len(plain))
        said = list(SAY_WORD.finditer(plain, a, m.start()))
        if said:
            who = self.doers(plain, refs, a, said[-1].start(), crowd)
            if len(who) == 1:
                return who[0]
        inside = [r.person for r in refs if a <= r.start < b and r.person is not None and r.kind in ("subject", "name")]
        if inside:
            return inside[0]
        if before is not None and before.speaker is not None and len(crowd) == 2 \
                and not plain[before.end:m.start()].strip(" ,.!?\t"):
            return next(p for p in crowd if p is not before.speaker)
        if self.subjects and self.subjects[-1] in crowd:
            return self.subjects[-1]
        return crowd[0] if len(crowd) == 1 else None

    def status_at(self, person, events, pos):
        status = self.states[person]
        for at, p, change in events:
            if p is person and at < pos:
                status = change(status, p)
        return status

    def framing(self, plain, refs, view, present):
        """The camera: close-up from a [close-up] tag or close-up words ('the camera zooms in on Ava'), and on whom
        (the first person named after those words, else the only one there); else the view from the tags or words."""
        m = CLOSE_UP.search(plain) or CAMERA_IN.search(plain)
        if view != "close" and m is None:
            return False, None, view or ("rear" if REAR.search(plain) else "side" if SIDE.search(plain) else "")
        if m is not None:
            b = next((e for s, e in sentences(plain) if s <= m.start() < e), len(plain))
            after = [r.person for r in refs if m.start() <= r.start < b and r.person in present]
            if after:
                return True, after[0], "close"
        return True, present[0] if len(present) == 1 else None, "close"

    def read_shot(self, shot):
        text = shot.text
        plain = masked(text)
        before = list(self.on_screen)
        refs = self.refs(plain)
        named = list(dict.fromkeys(r.person for r in refs if r.person is not None and r.kind != "talked"))
        away = {r.person for r in refs if r.person is not None and OFF_CAMERA.search(plain[r.start:r.start + 80])}
        if named and (shot.fresh or ALONE.search(plain)):
            crowd = [p for p in named if p not in away] or named
        else:
            crowd = before + [p for p in named if p not in before and p not in away]
        if not crowd and len(self.people) == 1:
            crowd = list(self.people)
        if SCENE_CHANGE.search(plain):
            self.states = {p: replace(s, pose="") for p, s in self.states.items()}
        events = self.events(plain, refs, crowd)
        lines, last = [], None
        for m in QUOTE.finditer(text):
            words = (m.group(1) if m.group(1) is not None else m.group(2)).strip()
            if not words or quote_kind(text, m.start()) != "spoken":
                continue
            who = self.speaker(plain, refs, m, last, crowd)
            cries = re.findall(r"[\w']+", words)
            last = Line(words, who, m.start(), m.end(),
                        muffled=who is not None and bool(self.status_at(who, events, m.start()).gag),
                        sound=bool(cries) and all(CRY.match(w) for w in cries))
            lines.append(last)
            if who is not None:
                self.seen.append(who)
        leaving = list(dict.fromkeys(p for a, b in sentences(plain) for m in LEAVES.finditer(plain, a, b)
                                     for p in self.actor(plain, refs, a, m.start(), crowd) if p in crowd))
        start = dict(self.states)
        end = {p: self.status_at(p, events, len(text) + 1) for p in self.people}
        for p in leaving:
            end[p] = replace(end[p], pose="")
        close, close_on, view = self.framing(plain, refs, shot.view, crowd)
        present = [close_on] if close and close_on is not None else crowd
        speakers = list(dict.fromkeys(l.speaker for l in lines if l.speaker is not None))
        chained = self.shots > 0 and not shot.fresh
        moves = ["%s is not in view as the shot opens and comes into view partway through." % p.name
                 for p in present if chained and p not in before]
        moves += ["%s leaves partway through the shot and is out of view by its end." % p.name
                  for p in leaving if p in present]
        sounds = list(dict.fromkeys([l.speaker for l in lines if l.speaker in present and (l.sound or l.muffled)]
                                    + [p for a, b in sentences(plain) for m in SOUNDS.finditer(plain, a, b)
                                       for p in self.doers(plain, refs, a, m.start(), present) if p in present]))
        low = plain.lower()
        items = [t for t in self.cast.things if not t.logo and (t.owner is None or t.owner in present)
                 and any(re.search(r"\b%ss?\b" % re.escape(f), low) for f in {t.name.lower(), t.name.lower().split()[-1]})]
        self.on_screen = [p for p in crowd if p not in leaving]
        self.states = end
        self.shots += 1
        return Facts(shot=shot, present=present, off=[p for p in speakers if p not in present], lines=lines, items=items,
                     start=start, end=end, view=view, sounds=sounds, moves=moves, close=close, close_on=close_on)


def read(prompt, anchor, cast):
    notes = list(cast.notes)
    prompt = double_quoted(name_tags(prompt, cast, notes))
    scene = re.sub(r"\s{2,}", " ", TAG.sub(" ", name_tags(anchor, cast, notes))).strip()
    shots = split_shots(prompt, notes)
    reader = Reader(cast)
    return Plan(shots=shots, scene=scene, facts=[reader.read_shot(shot) for shot in shots], notes=notes)
