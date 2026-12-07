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
LOCKED_ON = ("chastity belt", "crotch chain")
DIAPER_KIND = ("diaper", "nappy", "pull-up", "plastic pants", "rubber pants", "diaper cover", "bloomers")


def word_list(words):
    return [w.strip() for w in words.split(",") if w.strip()]


def joint_free(word):
    return re.sub(r"[- ]", "", word.lower())


def word_forms(words):
    """A regex group matching each word as written, with or without its hyphen or space ('t-shirt', 't shirt',
    'tshirt') and in the plural, longest first so 'tank top' wins over 'top'."""
    out = []
    for w in sorted(words, key=len, reverse=True):
        stem = "[- ]?".join(re.escape(part) for part in re.split(r"[- ]", w))
        if w.endswith("y") and w[-2:-1] not in "aeiou":
            out.append(stem[:-1] + "(?:y|ies)")
        else:
            out.append(stem + "(?:e?s)?")
    return "(?:%s)" % "|".join(out)


KIND = {w: kind for kind, _, words in GARMENTS for w in word_list(words)}
COVERS = {w: set(regions.split()) - {"open"} for _, regions, words in GARMENTS for w in word_list(words)}
COVERS.update({w: set(covers.split()) for _, covers, words in UNDERWEAR_ON for w in word_list(words)})
OPEN = {w for _, regions, words in GARMENTS if "open" in regions.split() for w in word_list(words)}
UNDER_REGION = {w: region for region, _, words in UNDERWEAR_ON for w in word_list(words)}
CANON = {joint_free(w): w for w in list(KIND) + list(UNDER_REGION)}
OUTER_FORMS = word_forms(KIND)
UNDER_FORMS = word_forms(UNDER_REGION)
ALL_FORMS = word_forms(list(KIND) + list(UNDER_REGION))
TAKEN_OFF_FORMS = word_forms([w for w in list(KIND) + list(UNDER_REGION) if w != "chastity belt"])
DIAPER = re.compile(r"\b%s\b(?![- ]?covers?\b)" % word_forms(["diaper", "nappy"]), re.I)

SHE = re.compile(r"\b(?:she|her|hers|herself|woman|women|girl|female|lady|wife|mother|mom|daughter|sister|girlfriend|"
                 r"bride|queen|princess|actress|waitress|heroine|aunt|grandmother|niece|widow|nun|duchess|empress)\b", re.I)
HE = re.compile(r"\b(?:he|him|his|himself|man|men|boy|male|guy|gentleman|husband|father|dad|son|brother|boyfriend|"
                r"groom|king|prince|actor|waiter|hero|uncle|grandfather|nephew|widower|monk|duke|emperor|beard|bearded|"
                r"moustache|mustache|goatee|stubble|sideburns)\b", re.I)
PERSON_WORD = re.compile(r"\b(?:woman|women|man|men|girl|boy|lady|guy|person|she|he)\b", re.I)
PERSON_SIGN = re.compile(r"\b(?:woman|man|girl|boy|lady|guy)\b|(?:^|,)\s*\d{1,2}\s*(?:,|$)|\b\d{1,2}\s*(?:years?|yrs?|"
                         r"y/?o)\b|\byears?\s+old\b", re.I)
THING = re.compile(
    r"\b(?:helmet|hood|veil|crown|tiara|necklace|pendant|locket|bracelet|ring|earrings?|watch|bag|handbag|purse|"
    r"backpack|briefcase|suitcase|wallet|phone|laptop|camera|book|notebook|letter|envelope|map|keys?|knife|dagger|"
    r"sword|axe|gun|pistol|revolver|rifle|shotgun|umbrella|cane|stick|staff|wand|bottle|glass|cup|mug|box|chest|crate|"
    r"cage|kennel|car|truck|van|bike|bicycle|motorcycle|boat|chair|table|bed|couch|sofa|lamp|candle|lantern|torch|"
    r"collar|leash|gag|blindfold|handcuffs|cuffs|rope|chain|flowers?|bouquet|doll|teddy|toy|ball|guitar|piano|violin|"
    r"microphone|radio|clock|mirror|painting|photo|device|machine|robot|drone|shield|armou?r|badge|medal|ticket|"
    r"card|coin|jewel|gem|crystal|amulet|charm|bow|arrow|whip|harness|muzzle)s?\b|\b%s\b" % ALL_FORMS, re.I)

MEMORY_TAG = re.compile(r"[<\[(]\s*picture[\s_#-]*(\d+)\s*[>\])]|\bpicture_(\d+)\b|\bpicture\s*#?\s*(\d+)\b", re.I)
STORY_TAG = re.compile(r"[<\[(]\s*picture[\s_#-]*(\d+)\s*[>\])]|\bpicture_(\d+)\b", re.I)
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "prof", "jr", "sr", "lt", "sgt", "capt"}
NEXT_ENTRY = re.compile(r"(?<=[.;,])%s\s*(?=[A-Z][\w'-]*(?: [A-Z][\w'-]*){0,2}\s*:)"
                        % "".join(r"(?<!\b(?i:%s)\.)" % a for a in sorted(ABBREVIATIONS)))
ENTRY = re.compile(r"\s*(.+?)\s*(?::|,|;|\s[-–—]\s)\s*(.*)$", re.S)
EDGES = " ,;:-–—."
LIST_MARK = re.compile(r"^(?:[-*•·]+\s*|(?:\(?\d{1,2}[.):]|#\s?\d{1,2}[.):]?)\s+)")
SEATED_FIELD = r"hair|eyes?|skin|build|body|figure|lips|nails|make-?up"
FIELD = re.compile(r"^(?:(?:her|his|their|[A-Z][\w-]*['’]s)\s+)?(?:(%s)(?:\s+(?:colou?r|tone|type|style|shape|length))?|age|height|"
                   r"weight|looks?|appearance|description|details?|features?|notes?|outfit|clothes|clothing|wearing|"
                   r"wears|attire|style|underwear|accessories|shoes|footwear|top|bottoms?|personality|traits?|voice|"
                   r"gender|sex|occupation|job|ethnicity|nationality|relationship|species)$" % SEATED_FIELD, re.I)
NAME_FIELD = re.compile(r"^(?:full\s+)?name$|^(?:main\s+)?(?:character|person|char|cast\s+member|subject)\s*#?\s*\d*$",
                        re.I)
GOES_ON = re.compile(r"^(?:she|he|they|her|his|their|it|its|and|with|wearing|wears|also|plus)\b", re.I)
NOT_A_NAME = re.compile(r"\b(?:hair|haired|eyes|eyed|skin|skinned|years?|old|tall|short|slim|young)\b|\d", re.I)

TAG = re.compile(r"\[([^\[\]]*)\]")
SECONDS = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)?$", re.I)
INSET = re.compile(r"^inset(?:\s+(top-left|top-right|bottom-left|bottom-right))?\s*:\s*(.+)$", re.I | re.S)
FRESH = {"new shot", "cut", "fresh", "fresh start"}
VIEW_TAGS = {"from behind": "rear", "behind": "rear", "rear": "rear", "back": "rear", "from the back": "rear",
             "side": "side", "profile": "side", "from the side": "side", "front": "front", "from the front": "front",
             "close-up": "close", "closeup": "close", "close up": "close", "wide": "wide", "wide shot": "wide"}
REAR = re.compile(r"\b(?:seen|filmed|shot|viewed|framed) from behind\b|\b(?:her|his|their) back (?:is )?(?:to|towards|toward) "
                  r"the camera\b|\b(?:faces?|facing|faced|turned|turns) away from the camera\b|\brear view\b|"
                  r"\bthe camera (?:is |stays |sits )?behind (?:her|him|them)\b", re.I)
SIDE = re.compile(r"\bin profile\b|\b(?:seen|filmed|shot|viewed) from the side\b|\bside view\b", re.I)

QUOTE = re.compile(r"\"([^\"]*)\"|“([^”]*)”")
SINGLE_OPEN = re.compile(r"(?<![^\s(\[—–-])['‘](?=[^\s'‘’])")
SINGLE_CLOSE = re.compile(r"(?<=[^\s'‘’])['’](?=[\s.,;:!?)\]—–-]|$)")
WRITTEN_CUE = re.compile(r"(?:\b(?:reads?|reading|written|writes?|wrote|writing|printed|prints?|spells?|spelled|"
                         r"spelling|labell?ed|labels?|titled|entitled|called|named|nicknamed|known\s+as|signed|"
                         r"stamped|engraved|embroidered|stitched|tattooed|painted|scrawled|marked|types?|typed|typing|"
                         r"texts?|texted|captioned|caption|headline|banner|sign|logo|slogan|motto|brand|password|"
                         r"words?|name|phrase|letters|title|message)|\b(?:a|an|the|her|his|their|its|my|your|our|this|"
                         r"that|some|[A-Z][\w-]*'s)|\b(?:is|are|was|were|seems|looks|feels))\s*[,:]?\s*$", re.I)
OBJECT_SAYS = re.compile(r"\b(?:sign|shirt|t-shirt|top|tank\s+top|hoodie|sweater|jacket|cap|hat|note|card|screen|"
                         r"display|monitor|phone|message|text|letter|label|tag|poster|banner|tattoo|mug|cup|book|cover|"
                         r"door|plate|badge|board|wall|neon|t-shirt\s+front|caption|headline|page|paper|sticker|"
                         r"collar|bracelet|necklace|pendant)s?\s+(?:that\s+|which\s+)?(?:says|said|reads|read|shows|"
                         r"showed|displays|displayed)\s*[,:]?\s*$", re.I)
WRITTEN_AFTER = re.compile(r"\s*[,]?\s*(?:printed|written|engraved|stitched|embroidered|stamped|painted|scrawled|"
                           r"tattooed|carved|etched|spelled\s+out|in\s+(?:[\w-]+\s+){0,2}(?:letters|writing|print|"
                           r"font|ink|lettering)|on\s+(?:it|them)\b)", re.I)
PRINTED_CUE = re.compile(r"\b(?:reads?|reading|written|writes?|wrote|writing|printed|prints?|spells?|spelled|spelling|"
                         r"labell?ed|labels?|signed|stamped|engraved|embroidered|stitched|tattooed|painted|scrawled|"
                         r"marked|types?|typed|typing|texts?|texted|captioned|caption|headline|banner|sign|logo|slogan|"
                         r"motto|brand|password|words?|letters|message)\s*[,:]?\s*$", re.I)
PRINTED_NOUN = re.compile(r"\s*(?:sign|label|logo|banner|poster|sticker|slogan|caption|decal|patch|tag|tattoo|print|"
                          r"t-shirt|shirt|tee|hoodie|cap|mug)s?\b", re.I)
CLOSE_UP = re.compile(r"\b(?:close[- ]?ups?|extreme\s+close|fills?\s+the\s+(?:frame|screen)|tight\s+shot|macro\s+shot)",
                      re.I)
CAMERA_IN = re.compile(r"\b(?:zoom(?:s|ed|ing)?\s+(?:right\s+|slowly\s+|tight\s+)?in\b|push(?:es|ed)?\s+in\b|"
                       r"mov(?:es|ed)\s+in\s+(?:close\s+)?on|focus(?:es|ed)?\s+(?:in\s+)?on)", re.I)
LEAVES = re.compile(r"\b(?:leaves|exits)\b(?!\s+(?:the|a|an|her|his|their|its|my|this|that|him|them|it|me|us|you|some|"
                    r"no|(?-i:[A-Z])[\w'-]*)\b)|\b(?P<past>left|exited)\b(?=\s*(?:[.,;!?]|$|\s+(?:and|then|for|without|"
                    r"quickly|slowly|silently|quietly|early|again)\b))|\b(?:walks|walked|goes|went|steps|stepped|"
                    r"storms|stormed|heads|headed|runs|ran|hurries|hurried|slips|slipped)\s+out\b(?!\s+of\s+(?:her|his|"
                    r"their)\b)|\b(?:goes|went|heads|headed|drives|drove|walks|walked|runs|ran|hurries|hurried)\s+"
                    r"(?:back\s+)?home\b|\b(?:disappears|disappeared|is\s+gone)\b", re.I)
LEFT_GAP = re.compile(r"\s+(?:(?:has|had|have|just|already|finally|then|also|\w+ly)\s+)*", re.I)
TITLE_BEFORE = re.compile(r"\b(?:watch(?:es|ed|ing)?|listens?\s+to|listened\s+to|listening\s+to|(?:song|film|movie|"
                          r"show|series|book|novel|album|track|episode|poem|tune|play|musical|magazine|game|record)s?)"
                          r"\s*[,:]?\s*$", re.I)
TITLE_AFTER = re.compile(r"\s*,?\s*(?:plays|is\s+playing|comes\s+on|starts\s+playing|blares|on\s+(?:the\s+)?(?:tv|"
                         r"television|radio|screen|stereo|speakers?))\b", re.I)
LOOK_SAYS = re.compile(r"\b(?:looks?|glances?|eyes|smiles?|smirks?|expressions?|face|stares?|gazes?|grins?|nods?|"
                       r"shrugs?|frowns?|gestures?|winks?|silence)\s+(?:that|which)\s+(?:says|said|seems\s+to\s+say|"
                       r"seemed\s+to\s+say)\s*[,:]?\s*$", re.I)
NAMING = re.compile(r"(?:\b([\w'-]+)\s+)?\b(?:called|named|nicknamed|titled|entitled|known\s+as)\s*[,:]?\s*$", re.I)
REPORTED = re.compile(r"\b(?:says|said|tells|told|asks|asked|explains|explained|whispers|whispered|shouts|shouted|"
                      r"yells|yelled|replies|replied|answers|answered|mentions|mentioned|announces|announced|admits|"
                      r"admitted|complains|complained|jokes|joked|chats|chatted|talks|talked|speaks|spoke|begs|begged|"
                      r"pleads|pleaded|promises|promised|warns|warned|insists|insisted|suggests|suggested|agrees|"
                      r"agreed|argues|argued|apologi[sz]es|apologi[sz]ed|introduces|introduced|greets|greeted|"
                      r"thanks|thanked|teases|teased|orders|ordered|describes|described|discuss(?:es|ed)?|"
                      r"gossip(?:s|ed)?|bicker(?:s|ed)?)\b|(?<!\ba\s)(?<!\bthe\s)(?<!\bsome\s)(?<!\bsmall\s)\b"
                      r"(?:chat|talk|speak|whisper|argue|say|tell|ask|explain|shout|yell|reply)\b", re.I)
PRONOUN = re.compile(r"\b(she|her|hers|herself|he|him|his|himself|they|them|their|theirs|themselves)\b", re.I)
PRONOUN_GENDER = {"she": "she", "her": "she", "hers": "she", "herself": "she", "he": "he", "him": "he", "his": "he",
                  "himself": "he", "they": "they", "them": "they", "their": "they", "theirs": "they",
                  "themselves": "they"}
PRONOUN_KIND = {"she": "subject", "he": "subject", "they": "subject", "her": "her", "him": "object", "them": "object",
                "his": "possessive", "their": "possessive", "hers": "possessive", "theirs": "possessive",
                "herself": "object", "himself": "object", "themselves": "object"}
PLURAL_WORDS = ("they", "their", "theirs", "themselves")
GROUP_NOUN = re.compile(r"\b(?:both\s+of\s+them|the\s+two\s+of\s+them|(?:all|each)\s+of\s+them|"
                        r"(?:both|the\s+two|the\s+three|the|all\s+three|all\s+the)\s+(women|girls|ladies|men|boys|guys)|"
                        r"the\s+pair|the\s+couple|the\s+twins)\b", re.I)
DESCRIBED = re.compile(r"\b[Tt]he\s+(blonde|blond|brunette|redhead|red-haired|redheaded|ginger|black-haired|dark-haired|"
                       r"fair-haired|curly-haired|bearded|older|younger)(?:\s+(one|girl|woman|lady|guy|man|boy))?\b"
                       r"(?!\s+(?:hair|wig|locks|curls|strands|streaks?|braid|ponytail)\b)|\b[Tt]he\s+(girl|woman|"
                       r"lady|guy|man|boy|one)\s+(?:in|wearing|with)\s+(?:the\s+|a\s+|an\s+|her\s+|his\s+)?"
                       r"((?:[\w-]+\s+){0,2}?[\w-]+)\b")
LOOKS = {"blonde": r"\bblond|\bgolden\s+hair|\bplatinum|\bfair\s+hair|\bfair-haired",
         "brunette": r"\bbrunette|\bbrown\s+hair|\bdark\s+hair|\bdark-haired|\bchestnut",
         "redhead": r"\bred\s+hair|\bred-haired|\bredhead|\bauburn|\bginger|\bcopper\s+hair",
         "black-haired": r"\bblack\s+hair|\bblack-haired|\braven",
         "curly-haired": r"\bcurly|\bcurls",
         "bearded": r"\bbeard"}
LOOK_WORDS = {"blond": "blonde", "fair-haired": "blonde", "dark-haired": "brunette", "red-haired": "redhead",
              "redheaded": "redhead", "ginger": "redhead"}
NOUN_GENDER = {"girl": "she", "woman": "she", "lady": "she", "guy": "he", "man": "he", "boy": "he"}
GROUP_GENDER = {"women": "she", "girls": "she", "ladies": "she", "men": "he", "boys": "he", "guys": "he"}
JOINED = re.compile(r"\s*(?:,\s*)?(?:and|&)\s+(?:also\s+)?|\s*,\s*", re.I)
SINGLE_OWNER = re.compile(r"\b(?:her|his|hers)\b|'s\b", re.I)
PLURAL_OWNER = re.compile(r"\b(?:their|theirs)\b", re.I)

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
OFF_CAMERA = re.compile(r"\b(?:off[- ]?screen|off[- ]camera|out of (?:frame|shot|view|sight)|unseen|(?:in|from) the next "
                        r"room|(?:in|from) (?:another|the other) room|behind the (?:closed )?door|from the hallway)\b", re.I)
TALKED_ABOUT = re.compile(
    r"(?:\b(?:texts?|texted|texting|messages?|messaged|messaging|emails?|emailed|emailing|phones?|phoned|phoning|"
    r"misses|missed|missing|miss|remembers?|remembered|remembering|about|(?:thinks?|thought|thinking|dreams?|dreamed|"
    r"dreamt|dreaming)\s+of|(?:writes?|wrote|writing)\s+to|(?:waits?|waited|waiting|longs?|longed|longing|looks?|"
    r"looked|looking|searches|searched|searching)\s+for|(?:hears?|heard|hearing)\s+from|(?:letters?|messages?|texts?|"
    r"calls?|emails?|postcards?|notes?|gifts?|voicemails?|news)\s+from|(?:photos?|pictures?|portraits?|paintings?|"
    r"drawings?|videos?|memories|thoughts)\s+of))\s+(?:(?-i:[A-Z][\w'-]*)\s*(?:,\s*(?:and\s+)?|and\s+))*$", re.I)
TALKED_WITH = re.compile(r"'s\s+(?:[\w-]+\s+)?(?:texts?|messages?|letters?|emails?|calls?|voicemails?|photos?|"
                         r"pictures?|portraits?|notes?|postcards?|number|voice\s+on\s+the\s+phone)\b", re.I)

BIND = (r"(?:tied|bound|taped|cuffed|handcuffed|chained|roped|shackled|manacled|zip[- ]?tied|strapped|secured|"
        r"restrained|fastened|lashed|tethered)")
BIND_VERB = (r"(?:ties|tie|tying|binds|bind|binding|tapes|tape|taping|cuffs|cuff|cuffing|handcuffs|handcuff|handcuffing|"
             r"chains|chain|chaining|ropes|shackles|manacles|zip[- ]?ties|straps|strap|strapping|secures|secure|securing|"
             r"restrains|fastens|lashes|tethers)")
POSS = r"(?:(?:her|his|their|[A-Z][\w-]*'s)\s+)"
WRIST_PART = r"(?:wrists|hands|arms)"
ANKLE_PART = r"(?:ankles|feet|legs)"
WORN_ON = (r"(?:wrists?|ankles?|neck|throat|mouth|head|eyes|face|waist|hips|lips|teeth|arms|legs|hands|feet|crotch|"
           r"body|collar)")
GARMENT_PART = r"(?:%s|sleeves?)" % ALL_FORMS
PERSON_NOUN = r"(?:women|woman|men|man|girls?|boys?|lady|ladies|guys?|person|people|prisoners?|captives?)"
FILLER = (r"(?:(?:are|is|were|was|stay|stays|stayed|remain|remains|remained|still|now|already|tightly|firmly|securely|"
          r"together|kept|left|being|been)\s+)*")
GEAR = r"(?:rope|ropes|tape|cuffs|handcuffs|chains?|zip[- ]?ties|straps?|cords?|shackles|restraints?|bonds)"
APPARATUS = (r"(?:chair|post|pole|stake|pillar|column|bed|bedposts?|headboard|bed frame|bedframe|wall|pipe|radiator|tree|"
             r"table|bench|railing|rail|beam|cross|frame|hook|ring|bars|grate|fence|gate|sawhorse|stool|rack|"
             r"pillory|stocks|seat|wheel|eyebolt)")
ENCLOSURE = r"(?:cage|birdcage|kennel|crate|cell|jail|enclosure)"

GAG = re.compile(r"\bungag\w*|\bgagged\b(?!\s+(?:\w+ly\s+)?(?:on|at|from|over|into)\b)|"
                 r"\b(?:duct )?tape (?:over|across) (?:her|his|their|[A-Z][\w-]*'s) mouth\b|"
                 r"\b(?:her|his|their|[A-Z][\w-]*'s) mouth (?:is |was |stays |remains )?taped(?: shut)?\b", re.I)
WRISTS = re.compile(
    r"\buncuff\w*\b|\b(?:un)?%s\s+%s?%s\b|\b%s?%s\s+(?:and\s+%s?%s\s+)?%s%s\b|\b%s\s+(?:from|on|around|off)\s+%s%s\b|"
    r"\b(?:handcuffed|manacled|zip[- ]?tied)\b|\bcuffed\b(?!\s+(?:[\w-]+\s+)?%s\b)"
    % (BIND_VERB, POSS, WRIST_PART, POSS, WRIST_PART, POSS, ANKLE_PART, FILLER, BIND, GEAR, POSS, WRIST_PART,
       GARMENT_PART), re.I)
ANKLES = re.compile(
    r"\b(?:un)?%s\s+%s?(?:%s\s+and\s+%s?)?%s\b|\b%s?%s\s+%s%s\b|\b%s?%s\s+and\s+%s?%s\s+%s%s\b|"
    r"\b%s\s+(?:from|on|around|off)\s+%s%s\b|\bhobbled\b"
    % (BIND_VERB, POSS, WRIST_PART, POSS, ANKLE_PART, POSS, ANKLE_PART, FILLER, BIND, POSS, WRIST_PART, POSS,
       ANKLE_PART, FILLER, BIND, GEAR, POSS, ANKLE_PART), re.I)
HELD = re.compile(r"\b(?:un)?(%s|%s)\b([^.;]{0,40}?)\b(?:to|onto|against)\s+(?:the|a|an|her|his|their|its)\s+"
                  r"((?:[\w-]+\s+){0,2}?%s)s?\b" % (BIND, BIND_VERB, APPARATUS), re.I)
HELD_MIDDLE = re.compile(r"^\s*(?:(?:her|him|them|his|their|herself|himself|themselves|[A-Z][\w'-]*(?:'s)?|wrists?|"
                         r"hands|arms|ankles?|feet|legs|neck|waist|and|both|tightly|firmly|securely|down|up|back|"
                         r"upright|spread[- ]eagled?|together|by\s+the|with\s+(?:a\s+|the\s+|some\s+)?(?:[\w-]+\s+)?"
                         r"(?:rope|ropes|chains?|straps?|tape|cuffs|handcuffs|zip ties|cords?|belts?))\s*,?\s*)*$")
PASSIVE_GAP = re.compile(r"[\s,]*(?:(?:is|are|was|were|be|been|being|gets?|got|stays?|stayed|remains?|remained|still|"
                         r"now|already|left|kept|lies|lay|lying|sits?|sat|sitting|stands?|stood|standing|kneels?|knelt|"
                         r"kneeling|hangs?|hung|hanging|there|here|both|all|\w+ly)[\s,]+)*", re.I)
GEAR_WORD = re.compile(
    r"\b(?P<gag>(?:(?:ball|bit|ring|panel|cloth|cleave|tape|leather|rubber|o-ring|muzzle)[- ])?gag(?:s|ging)?)\b|"
    r"\b(?P<wrists>wrist (?:cuffs|restraints|shackles)|(?:hand)?cuff(?:s|ing)?|manacles|zip[- ]?ties)\b|"
    r"\b(?P<ankles>leg irons|ankle (?:cuffs|shackles|restraints|chains))\b|"
    r"(?<![\w-])(?P<collar>collar(?:s|ing)?)\b(?!-|\s*bones?\b)|\b(?P<leash>leash(?:es|ing)?)\b|"
    r"\b(?P<belt>chastity[- ](?:belt|device)s?)\b|\b(?P<blindfold>blindfold(?:s|ing)?)\b", re.I)
GEAR_VERB_FORM = re.compile(r"(?:gag|cuff|handcuff|collar|leash|blindfold)(?:s|es|ing)?|manacles|zip[- ]?ties", re.I)
GARMENT_GEAR = ("wrists", "collar")
CHASTITY = re.compile(r"\bchastity[- ](?:belt|device)s?\b", re.I)
PLAIN_BELT = re.compile(r"(?<!chastity )(?<!chastity-)\bbelts?\b", re.I)
FIT = (r"(?:puts?|putting|places?|placed|placing|locks?|locked|locking|fastens?|fastened|fastening|buckles?|buckled|"
       r"buckling|straps?|strapped|strapping|fits?|fitted|fitting|clicks?|clicked|snaps?|snapped|slips?|slipped|ties|"
       r"tied|tying|clips?|clipped|clipping|cinches?|cinched|forces?|forced|pushes?|pushed|stuffs?|stuffed|wraps?|"
       r"wrapped|secures?|secured|closes?|closed|attaches|attached|hooks?|hooked|tightens?|tightened|pulls?|pulled|"
       r"slides?|slid)")
FIT_VERB = re.compile(r"\b%s\b" % FIT, re.I)
WEAR_LEAD = re.compile(r"(?:\b(?:wears?|wearing|wore|worn|dressed\s+in|(?:has|have|had|having)\s+on|%s\s+on)|"
                       r"(?<![\w'-])(in|into|on))\s+(?:(?:a|an|the|some|her|his|their|its|[\w-]+'s)\s+)?"
                       r"(?:pair\s+of\s+)?(?:(?!of\b)[\w-]+\s+){0,2}$" % FIT, re.I)
OBJECT_BEFORE = re.compile(r"(\b[\w'-]+\s+)?\b(?:the|a|an|her|his|their|its|my|your|[\w-]+'s)\s+(?:[\w-]+\s+)?"
                           r"([\w-]+)\s+$", re.I)
DETERMINED = re.compile(r"\b(?:a|an|the|some|her|his|their|its|my|your|this|that|these|those|[\w-]+'s)\s+$", re.I)
GEAR_STATE = re.compile(r"\s+(?:is|are|was|were|stays?|stayed|remains?|remained)\s+(?:(?:still|now|firmly|securely|"
                        r"tightly|already|locked)\s+)*(?:locked|fastened|buckled|strapped|secured|shut|tight|on|"
                        r"in\s+place)\b(?!\s+(?:in|inside|into|away|up|on|the|a|an|top|to|under)\b)", re.I)
ONTO = re.compile(r"\s+(?:(?:back|again|securely|firmly|tightly|tight|shut|locked|\w+ly)\s+)?(?:on|onto|around|over|"
                  r"behind|between|in|into|to|across|upon|inside)\s+", re.I)
PUT_AWAY = re.compile(r"\s+(?:(?:back|again|\w+ly)\s+)?(?:on|onto|in|into|inside|to|beside|near|from|at|by|off|"
                      r"next\s+to)\s+(?:the|a|an|her|his|their|its|my|your|this|that|some|[\w-]+'s)\b|\s+(?:away|aside|"
                      r"down|up|out|back)\b(?!\s+on\b)", re.I)
PUT_ON = re.compile(r"\s+(?:back\s+)?on\b(?!\s+(?:the|a|an|top|to|her|his|their|its)\b)", re.I)
OBJECT_END = (r"(?:and|or|then|to|into|onto|on|in|inside|with|by|from|for|at|as|while|before|after|until|so|but|again|"
              r"too|now|back|up|down|off|out|tight|shut|over|behind|around|together|against|\w+ly)")
COLLAR = re.compile(r"(?<![\w-])(?:un)?collared\b(?!\s+(?:[\w-]+\s+)?%s\b)" % GARMENT_PART, re.I)
CLOTH_COLLAR = re.compile(r"\b(?:shirt|coat|jacket|dress|blouse|polo|fur|lace|starched|popped|button-down|turtleneck|"
                          r"mandarin|sailor|lapel|white|stiff|high|open)\s+collar|\bcollar of\b|\bby the collar\b|"
                          r"\b(?:loosens?|straightens?|adjusts?|turns? up|pops?|buttons?|unbuttons?|grabs?|grips?|seizes?|"
                          r"fixes?|smooths?)\s+(?:his|her|their|the|[A-Z][\w-]*'s)\s+collar\b", re.I)
LEASH = re.compile(r"\b(?:un)?leashed\b", re.I)
LEASH_TIED = re.compile(r"\b(?:ties|tied|hooks?|hooked|clips?|clipped|fastens?|fastened|loops?|looped|attaches|attached|"
                        r"secures?|secured)\s+(?:the\s+|her\s+|his\s+|its\s+)?(?:end of the\s+)?leash\s+(?:to|on|onto|around)"
                        r"\s+(?:the|a|an)\s+((?:[\w-]+\s+){0,2}?(?:%s|door|handle|leg|hook))\b" % APPARATUS, re.I)
LEASH_DROP = re.compile(r"\b(?:drops?|dropped|lets? go of|let go of|releases?|released)\s+(?:the|her|his|their)\s+leash\b", re.I)
HOLDING = re.compile(r"\b(?:holds?|holding|held|shows?|showing|showed|picks?\s+up|picked\s+up|picking\s+up|carries|"
                     r"carrying|carried|hands?|handing|handed|gives?|giving|gave|takes?\s+out|took\s+out|pulls?\s+out|"
                     r"pulled\s+out|brings?|bringing|brought|dangles?|dangling|inspects?|inspecting|examines?|examining|"
                     r"looks?\s+at|looking\s+at|stares?\s+at|staring\s+at|points?\s+at|sets?\s+down|puts?\s+down|"
                     r"lays?\s+down|laid\s+down|tosses?|tossed|throws?|threw|polishes|cleans|unpacks?|unwraps?|buys?|"
                     r"bought|finds?|found|reaches?\s+for|grabs?|grabbed)\b", re.I)
BELT_IT = re.compile(r"\b(?:locks?|locked|locking|fastens?|fastened|buckles?|buckled|puts?|putting|straps?|strapped|fits?|"
                     r"fitted|clicks?|clicked|closes?|closed|snaps?|snapped)\s+it\s+(?:shut\s+)?(?:on|onto|around)\b"
                     r"(?!\s+(?:the|a|an|top)\b)", re.I)
BLINDFOLD = re.compile(r"\b(?:un)?blindfolded\b", re.I)
DRESS =re.compile(r"\b(?:gets dressed|got dressed|dresses|puts (?:her|his|their) clothes (?:back )?on|pulls (?:her|his|"
                   r"their) clothes (?:back )?on)\b", re.I)
WORN = TAKEN_OFF_FORMS
CLOTHING_NAMES = set(CANON.values())
ANY_GARMENT = re.compile(r"\b%s\b" % ALL_FORMS, re.I)
GARMENT = re.compile(r"\b(?:%s|wearing|wears|dressed in)\b" % ALL_FORMS, re.I)
COVERING = OUTER_FORMS
COVER_WORD = re.compile(r"\b%s\b" % COVERING, re.I)
WHOLE_OUTFIT = ("outfit", "clothes", "clothing", "attire")
LOGO_NOUN = re.compile(r"\b(?:logos?|emblems?|insignias?|crests?|badges?|patch(?:es)?|decals?|graphics?|prints?|"
                       r"artwork|motifs?|designs?|symbols?|mascots?|icons?)\b", re.I)
LOGO = re.compile(r"%s|\b(?:printed|embroidered|stitched|screen-?printed)\b" % LOGO_NOUN.pattern, re.I)
LOGO_HOLDER = re.compile(r"\b(?:%s|helmet|hood|bag|handbag|backpack|purse|tote)\b" % ALL_FORMS, re.I)
LOGO_WHERE = re.compile(r"\bon\s+(?:the\s+|its\s+|her\s+|his\s+|their\s+)?((?:left\s+|right\s+|upper\s+|lower\s+)?"
                        r"(?:front|back|chest|breast|sleeve|arm|shoulder|pocket|hood|collar|waistband|seat|leg|hip|"
                        r"thigh|brim|side))\b", re.I)
PICTURE_FROM = re.compile(r"\b(?:as\s+)?(?:shown\s+|seen\s+|pictured\s+)?(?:from|of|in|like|matching)\s+"
                          r"(?=[<\[(]\s*picture|picture_\d|picture\s*#?\s*\d)", re.I)
UNDERWEAR = UNDER_FORMS
UNDERWEAR_WORD = re.compile(r"\b%s\b" % UNDERWEAR, re.I)
LEAD =(r"((?:(?:she|he|they)\s+)?(?:(?:secretly|also|always|still|usually)\s+)*(?:(?:wears|wearing|is wearing|has on|"
        r"has|with|and|in)\s+)?)")
LAYER_UNDER = re.compile(r"^%s(.+?)\s+(?:(hidden|tucked|worn|kept|concealed|secretly|on|right)\s+)?(?:under|underneath|"
                         r"beneath)\s+(.+)$" % LEAD, re.I)
LAYER_WITH = re.compile(r"^%s(.+?)\s+with\s+(.+?)\s+(?:(hidden|concealed|worn)\s+)?(?:on\s+)?(?:underneath|"
                        r"under(?:neath)?\s+(?:it|them)|beneath(?:\s+(?:it|them))?)$" % LEAD, re.I)
LAYER_OVER = re.compile(r"^%s(.+?)\s+(?:(?:worn|pulled|kept)\s+)?over\s+(.+)$" % LEAD, re.I)
LAYER_HIDES = re.compile(r"^%s(.+?)\s+(?:that\s+|which\s+)?(?:hiding|hides|hide|concealing|conceals|covering|covers)\s+"
                         r"(.+)$" % LEAD, re.I)
LAYER_FIRST = re.compile(r"^(?:under|underneath|beneath)\s+(.+?)\s*,?\s+(?:she|he|they|[A-Z][\w'-]*)\s+(?:(?:also|secretly|"
                         r"always|still)\s+)?(?:wears|has on|is wearing|has)\s+(.+)$", re.I)
PRONOUN_COVER = re.compile(r"^(?:it|them|those|these)$", re.I)
NP_GLUE = (r"(?:and|or|with|over|under|underneath|beneath|in|on|plus|but|wearing|wears|wear|she|he|they|is|are|has|have|"
           r"her|his|their|a|an|the|some|that|which|who)")
UNDER_NP = re.compile(r"(?:\b(?:a|an|the|her|his|their|some)\s+)?(?:\b(?!%s\b)(?!%s\b)[\w'-]+\s+){0,3}%s\b(?:\s+(?:on\s+)?"
                      r"(?:underneath|beneath|under\s+(?:it|them)))?" % (NP_GLUE, COVERING, UNDERWEAR), re.I)
HEAD_LEAD = re.compile(r"^\s*(?:(?:[Ss]he|[Hh]e|[Tt]hey|[A-Z][\w'-]*)\s+)?(?i:(?:(?:also|always|usually|secretly|still|now)"
                       r"\s+)*(?:(?:wears?|wearing|is wearing|has on|has|in|with|and|plus)\s+)?"
                       r"(?:(?:only|just|nothing\s+but)\s+)?)$")
TRAILING_GLUE = re.compile(r"\s+(?:and|or|with|plus|over|under|underneath|beneath|in|on|wearing|wears|wear)\s*(?=[.;!?]?$)",
                           re.I)
HIDING = re.compile(r"\b(?:hidden|concealed|tucked|secretly)\b", re.I)
NOT_A_LAYER = re.compile(r"\b(?:legs?|thighs?|hips?|waist|butt|chest|breasts?|belly|stomach|arms?|shoulders?|skin|body|"
                         r"figure|curves|muscles|abs|eyes?|hair|face|mouth|lips|head|neck|ears?|nose|hands?|feet|foot|"
                         r"toes|knees?|crotch(?![- ]?chain)|groin|bottom|backside)\b", re.I)
SHOWS_ANYWAY = re.compile(r"\b(?:shirt|t-shirt|blouse|top|sweater|hoodie|cardigan|vest|dress|turtleneck|polo|jersey|"
                          r"leggings|tights|stockings|socks|jeans|pants|trousers)\b", re.I)
CLOTHES_OFF = re.compile(r"\b(?:takes? off|took off|taking off|removes?|removed|removing|pulls? off|pulled off|slips? off|"
                         r"slipped off|slips? out of|slipped out of|strips? off|stripped off|sheds?|unbuttons? and removes?|"
                         r"drops?|dropped|peels? off|tugs? off|kicks? off|kicked off)\s+(?:%s|the\s+|a\s+)?"
                         r"((?:[\w-]+\s+){0,2}?%s)\b" % (POSS, WORN), re.I)
CLOTHES_ON = re.compile(r"\b(?:puts? on|putting on|pulls? on|pulled on|slips? on|slipped on|slips? into|slipped into|"
                        r"changes? into|changed into)\s+((?:%s|the\s+|a\s+|an\s+)?(?:[\w-]+\s+){0,3}?%s)\b"
                        % (POSS, WORN), re.I)
CLOTHES_BACK_ON = re.compile(r"\b(?:puts?|putting|pulls?|pulled|slips?|slipped|gets?|got)\s+((?:%s|the\s+)"
                             r"(?:[\w-]+\s+){0,3}?%s)\s+(?:back\s+)?on\b(?!\s+(?:the|a|an|her|his|their|its|top|to|of|"
                             r"[A-Z][\w-]*'s)\b)" % (POSS, WORN), re.I)
GARMENT_WORD = re.compile(r"\b%s\b" % WORN, re.I)
STRIPPABLE = tuple(w for w in CANON.values() if w not in LOCKED_ON + DIAPER_KIND)
DOWN_GARMENT = word_forms([w for w, kind in KIND.items() if kind == "bottoms"]
                          + [w for w, region in UNDER_REGION.items() if region != "chest" and w not in LOCKED_ON])
OFF_ADVERB = r"(?:all the way\s+|right\s+|straight\s+|slowly\s+|quickly\s+)?"
OFF_VERBS = (r"(?:takes?|took|taking|pulls?|pulled|pulling|slides?|slid|sliding|slips?|slipped|slipping|tugs?|tugged|"
             r"kicks?|kicked|peels?|peeled|strips?|stripped|stripping|pushes?|pushed|shoves?|shoved|wriggles?|wriggled|"
             r"wiggles?|wiggled|shimmies|shimmied|works?|worked|eases?|eased|rolls?|rolled|yanks?|yanked|gets?|got|"
             r"rips?|ripped|tears?|tore|shrugs?|shrugged|throws?|threw|tosses?|tossed|whips?|whipped)")
CLOTHES_DOWN = re.compile(r"\b(?:pulls?|pulled|pulling|pushes?|pushed|pushing|slides?|slid|sliding|tugs?|tugged|tugging|"
                          r"yanks?|yanked|rolls?|rolled|shoves?|shoved|works?|worked|eases?|eased|wiggles?|wiggled|"
                          r"shimmies|shimmied|peels?|peeled|drops?|dropped)\s+(?:down\s+(?:%s|the\s+)?((?:[\w-]+\s+){0,2}?"
                          r"%s)\b|(?:%s|the\s+)((?:[\w-]+\s+){0,2}?%s)\s+%s(?:down|to\s+(?:her|his|their)\s+(?:ankles|"
                          r"knees|feet))\b)" % (POSS, DOWN_GARMENT, POSS, DOWN_GARMENT, OFF_ADVERB), re.I)
CLOTHES_OFF_AFTER = re.compile(r"\b%s\s+(?:%s|the\s+)((?:[\w-]+\s+){0,3}?%s)\s+%soff\b(?!\s+(?:the|a|an|of)\b)"
                               % (OFF_VERBS, POSS, WORN, OFF_ADVERB), re.I)
CLOTHES_OUT_OF = re.compile(r"\b(?:slides?|slid|sliding|slips?|slipped|slipping|wriggles?|wriggled|wriggling|wiggles?|"
                            r"wiggled|wiggling|shimmies|shimmied|shimmying|steps?|stepped|stepping|climbs?|climbed|gets?|"
                            r"got|getting|squirms?|squirmed|peels?\s+(?:herself|himself|themselves))\s+out\s+of\s+"
                            r"(?:%s|the\s+)?((?:[\w-]+\s+){0,2}?%s)\b" % (POSS, WORN), re.I)
CLOTHES_FALL = re.compile(r"(?:\b(?:lets?|letting)\s+)?(?:\b%s|\bthe\s+)((?:[\w-]+\s+){0,2}?%s)\s+(?:falls?|fell|falling|"
                          r"drops?|dropped|dropping|slides?|slid|sliding|slips?|slipped|slipping|pools?|pooled|comes?|"
                          r"came|coming|fall|drop|slide|slip|pool|come)\s+(?:off|down|away|loose|to\s+the\s+(?:floor|"
                          r"ground)|(?:around|to)\s+(?:her|his|their)\s+(?:ankles|feet|knees))\b" % (POSS, WORN), re.I)
CROTCH_CHAIN = re.compile(r"\bcrotch[- ]?chains?\b", re.I)
CHAIN_ON = re.compile(r"\b(?:locks?|locked|locking|padlocks?|padlocked|padlocking|fastens?|fastened|fastening|puts?|"
                      r"putting|wraps?|wrapped|wrapping|secures?|secured|securing|clips?|clipped|clipping|chains?|"
                      r"chained)\s+(?:in(?:to)?\s+)?(?:a\s+|an\s+|the\s+|%s)?((?:[\w-]+\s+){0,3}?crotch[- ]?chains?)\b"
                      % POSS, re.I)
CHAIN_OFF = re.compile(r"\b(?:unlocks?|unlocked|unlocking|unfastens?|unfastened|unhooks?|unhooked|unclasps?|"
                       r"unclasped|unchains?|unchained)\s+(?:%s|the\s+)?((?:[\w-]+\s+){0,2}?crotch[- ]?chains?)\b"
                       % POSS, re.I)
CLOTHES_HELPED = re.compile(r"\b(?:helps?|helped|helping|gets?|got|getting|eases?|eased|easing|peels?|peeled|"
                            r"pulls?|pulled|tugs?|tugged|wriggles?|wriggled|lifts?|lifted)\s+(?:[A-Z][\w'-]*|her|him|"
                            r"them)\s+out\s+of\s+(?:%s|the\s+)?((?:[\w-]+\s+){0,2}?%s)\b" % (POSS, WORN))
CLOTHES_PASSIVE = re.compile(r"(?:\b%s|\bthe\s+)((?:[\w-]+\s+){0,2}?%s)\s+(?:is|are|was|were|gets?|got|get)\s+"
                             r"(?:being\s+)?(?:slowly\s+|quickly\s+)?(?:pulled|taken|tugged|yanked|slid|slipped|peeled|"
                             r"stripped|dragged|pushed|eased|worked|wrenched|ripped|torn|removed)(?:\s+(?:off|down|"
                             r"away))?\b" % (POSS, WORN), re.I)
CLOTHES_IT_OFF = re.compile(r"\b(?:%s|lets?|letting)\s+(them|it)\s+%s(?:off|down|fall|drop|slide|slip|pool)\b"
                            % (OFF_VERBS, OFF_ADVERB), re.I)
CLOTHES_CHAIN = re.compile(r"(?:\s*,\s*(?:and\s+)?|\s+(?:and|then)\s+)(?:%s|the\s+|a\s+)?((?:[\w-]+\s+){0,2}?%s)\b"
                           r"(?!\s+(?:is|are|was|were|shows?|showed|comes?|appears?|stays?|remains?)\b)" % (POSS, WORN),
                           re.I)
STRIP_TO = re.compile(r"\b(?:strips?|stripped|stripping|undress(?:es|ed|ing)?|gets?\s+down|got\s+down)\s+(?:down\s+)?to\s+"
                      r"(?:just\s+|only\s+|nothing\s+but\s+)?(?:%s|the\s+|a\s+|an\s+)?((?:[\w-]+\s+){0,3}?(?:%s|%s))\b"
                      % (POSS, WORN, UNDERWEAR), re.I)
NOTHING_BUT = re.compile(r"\b(?:wears?|wearing|wore|in|dressed in|left in|down to)\s+(?:just|only|nothing\s+but|"
                         r"nothing\s+except)\s+(?:%s|the\s+|a\s+|an\s+)?((?:[\w-]+\s+){0,3}?(?:%s|%s))\b"
                         % (POSS, WORN, UNDERWEAR), re.I)
CLOTHES_OFF_HERS = re.compile(r"\b(?:takes? off|took off|taking off|removes?|removed|pulls? (?:off|down)|pulled (?:off|down)|"
                              r"slips? off|slipped off|strips? off|stripped off|peels? off|kicks? off|kicked off|drops?|"
                              r"dropped|(?:slides?|slid|slips?|slipped|steps?|stepped|wriggles?|wriggled|wiggles?|"
                              r"wiggled|shimmies|shimmied|gets?|got)\s+out\s+of)\s+(?:hers|his|theirs)\b|"
                              r"\b%s\s+(?:hers|his|theirs)\s+%s(?:off|down)\b" % (OFF_VERBS, OFF_ADVERB), re.I)
SAME_AS = re.compile(r"\b(?:does|did|do|doing)\s+(?:just\s+)?the\s+same(?:\s+thing)?\b|\b(?:follows?|followed|following)\s+"
                     r"suit\b|\bso\s+(?:does|did|do)\b|\bdoes\s+likewise\b", re.I)
CLOTHES_FIELDS = ("removed", "stripto", "naked", "dressed", "added")
STRIP_NOT_NAKED = (r"(?!\s+(?:of|off|down\s+to|to|out\s+of)\b)(?!\s+(?:%s|the\s+)(?:[\w-]+\s+){0,2}?%s\b)"
                   r"(?!\s+(?:the|a|an|her|his|their)\s+(?:[\w-]+\s+)?(?:beds?|sheets?|mattress|paint|wallpaper|wires?|"
                   r"floor|room|car|engine|varnish|bark)\b)" % (POSS, WORN))
NAKED = re.compile(r"\b(?:naked|nude|unclothed|in the nude|bare-skinned)\b|\bundressed\b(?!\s+(?:down\s+)?to\b)|"
                   r"\bstrips?\b%s|\bundress(?:es|ing)?\b(?!\s+(?:down\s+)?to\b)|\bstripped\b%s"
                   % (STRIP_NOT_NAKED, STRIP_NOT_NAKED), re.I)
MASS = re.compile(r"\b(?:lingerie|underwear|clothing|tape|padding)$", re.I)
RELEASE = re.compile(r"\b(?:frees?|freed|unties|untied|releases?|released|cuts? (?:\w+ )?(?:loose|free|down)|"
                     r"sets? (?:\w+ )?free|breaks? free|wriggles? free|pulls? free|gets? free|slips? free)\b", re.I)
SPECIFIC = re.compile(r"^\s*(?:(?:her|his|their|the|[A-Z][\w-]*'s)\s+)?(?:wrists|hands|arms|ankles|feet|legs|gag|mouth|"
                      r"blindfold|eyes|collar|neck|leash)\b|^\s*(?:\w+\s+)?from\s+(?:the|a|an|her|his|their|its)\s+"
                      r"(?:[\w-]+\s+){0,2}?%s" % ENCLOSURE, re.I)
EVERYTHING = re.compile(r"\b(?:all (?:of )?(?:her|his|their|the) (?:restraints|bonds|ropes|cuffs|chains)|every restraint|"
                        r"completely free|fully free)\b", re.I)

ADJECTIVES = r"(?:(?!(?:with|next|near|beside|by|of|and|the|a|an|to|from|in|on)\b)[\w'-]+\s+){0,3}?"
IN_PLACE = re.compile(r"\b(?:back\s+)?(in|into|inside|within)(?:\s+of)?\s+(?:the|a|an|her|his|their|its)\s+"
                      r"(%s%s)s?\b(?!\s*(?:door|doorway|gate|bars|lock|key|latch|phones?|floor|walls?|"
                      r"block)\b)" % (ADJECTIVES, ENCLOSURE), re.I)
OUT_PLACE = re.compile(r"\bout\s+(?:of|from)\s+(?:the|a|an|her|his|their|its)\s+(%s%s)\b" % (ADJECTIVES, ENCLOSURE), re.I)
FROM_PLACE = re.compile(r"\b(?:releases?|released|frees?|freed|rescues?|rescued)\b[^.;]{0,20}?\bfrom\s+(?:the|a|an|her|"
                        r"his|their|its)\s+(%s%s)\b" % (ADJECTIVES, ENCLOSURE), re.I)
LETS_OUT = re.compile(r"\b(?:lets?|helps?|helped|pulls?|pulled|drags?|dragged|takes?|took|leads?|led|releases?|released|"
                      r"frees?|freed|gets?|got|steps?|stepped|crawls?|crawled|climbs?|climbed|walks?|walked|comes?|came|"
                      r"emerges?|emerged|tumbles?|tumbled|stumbles?|stumbled)\b[^.;]{0,25}?\bout\b(?!\s+(?:of|from)\b)",
                      re.I)
CAGED = re.compile(r"\bcaged\b", re.I)
POSE_OWN = r"(?:her|his|their)"
POSE_DET = r"(?:the|a|an|her|his|their|its|[A-Z][\w'-]*'s)"
POSE_PLACE = re.compile(
    r"^(?:\s+(?:quietly|alone|together|still|comfortably|calmly|silently|patiently|nervously|side\s+by\s+side|back|"
    r"up|down|close))*\s+((?:at|on|in|by|beside|next\s+to|near|across\s+from|against|under|onto|into|upon)\s+%s\s+"
    r"[^,.;:!?\"]*?)(?=\s*[,.;:!?\"]|\s+(?:and|while|with|as|then|but|until|so|when|after|before|to|for|watching|"
    r"reading|holding|drinking|eating|smiling|looking|talking|staring|waiting|listening)\b|\s*$)" % POSE_DET)
POSES = [(kind, action, re.compile(pattern, re.I)) for kind, action, pattern in (
    ("sitting", True, r"\b(?:sits?|sat|sitting)\s+(?:back\s+)?(?:down|up)\b|\b(?:takes?|took|taking)\s+a\s+seat\b"),
    ("standing", True, r"\b(?:stands?|stood|standing)\s+(?:back\s+)?up\b|\b(?:gets?|got|getting)\s+(?:up|to\s+%s\s+"
                       r"feet|out\s+of\s+(?:the\s+)?bed)\b|\b(?:rises?|rose|rising)\b(?=\s+(?:from|to|up|slowly|"
                       r"quickly|and|,|\.))|\b(?:jumps?|jumped|leaps?|leapt|springs?|sprang)\s+(?:up|to\s+%s\s+feet)\b"
                       % (POSE_OWN, POSE_OWN)),
    ("lying", True, r"\b(?:lies|lay|lying|lays)\s+(?:back\s+)?down\b"),
    ("kneeling", True, r"\b(?:kneels?|knelt|kneeling)\s+down\b|\b(?:drops?|dropped|sinks?|sank|falls?|fell|gets?|"
                       r"got)\s+(?:down\s+)?(?:to|on|onto)\s+%s\s+knees\b" % POSE_OWN),
    ("sitting", False, r"\b(?:sits?|sat|sitting|seated)\b"),
    ("standing", False, r"\b(?:stands?|stood|standing)\b(?!\s+(?:out|for)\b)|\blean(?:s|ed|ing)?\s+against\b"),
    ("lying", False, r"\b(?:lies|lying)\b(?!\s+(?:to|about|that)\b)(?!\s*[,:]?\s*[\"“‘'])|\blay\s+(?=(?:on|in|across|"
                     r"beside|next|back|curled|flat|still|asleep)\b)"),
    ("kneeling", False, r"\b(?:kneels?|knelt|kneeling)\b|\bon\s+%s\s+knees\b" % POSE_OWN),
    ("bent over", True, r"\bbend(?:s|ing)?\s+over\b"),
    ("bent over", False, r"\bbent\s+over\b"),
    ("standing", True, r"\b(?:walks?|walked|walking|runs?|ran|running|crosses|crossed|paces|paced|pacing|wanders?|"
                       r"wandered|strolls?|strolled|marches|marched|dances|danced|dancing|enters|entered|leaves|"
                       r"approaches|approached)\b(?!\s+(?:her|his|their)\s+(?:fingers|hands?)\b)|\b(?:heads?|headed|"
                       r"goes|went|comes|came)\s+(?:to|toward|towards|for|out|back|into|over|inside|outside|in)\b|"
                       r"\bsteps?\s+(?:forward|back|away|out|in|inside|outside|toward|towards|closer)\b"),
)]
TIME_JUMP = re.compile(r"\s*(?:(?:a|an|one|two|three|four|five|a\s+few|few|several|some|\d+)\s+)?(?:(?:minutes?|hours?|"
                       r"days?|weeks?|months?|years?)\s+later|later(?:\s+that\s+\w+)?|the\s+next\s+(?:morning|day|"
                       r"evening|night|week|afternoon)|next\s+(?:morning|day)|that\s+(?:night|evening|afternoon|"
                       r"morning)|the\s+following\s+\w+|the\s+(?:morning|day|night)\s+after|meanwhile|in\s+the\s+"
                       r"morning|after\s+(?:dinner|lunch|breakfast|work|school))\b", re.I)
PLACE_CHANGE = re.compile(r"\b(?:drives?|drove|driving|rides?|rode|travels?|travell?ed|travell?ing|flies|flew|arrives?|"
                          r"arrived|arriving|gets?\s+home|got\s+home)\b|\b(?:is|are)\s+(?:now\s+(?:at|in)|(?:at|in)\s+"
                          r"(?:the|her|his|their|a|an)\s+(?:[\w-]+\s+)?[\w-]+\s+now)\b", re.I)
POSE_SUBJECT_GAP = re.compile(r"^(?:'s)?\s*(?:(?:\w+ly|is|are|was|were|remains?|remained|stays?|stayed|keeps?|kept|"
                              r"still|now|then|also|both|all|together|just|already|again|soon|finally|who|each|"
                              r"slowly|quietly)\s+)*$", re.I)
POSE_MOVES_INTO = re.compile(r"^(?:sits?|stands?|lies|kneels?|sat|stood|knelt|lay|bends?\s+over)$", re.I)
POSE_LEAD_ONLY = re.compile(r"^\s*(?:(?:\w+ly|who|then|now|also|still|both|all|together|just|soon|finally|is|are|"
                            r"was|were|remains?|stays?)\s+)*$", re.I)
ENCLOSED_GAP = re.compile(r"[\s,]*(?:(?:is|are|was|were|be|been|being|gets?|got|stays?|stayed|remains?|remained|"
                          r"still|now|already|left|kept|locked|shut|trapped|stuck|caged|safely|sits?|sat|sitting|lies|"
                          r"lay|lying|kneels?|knelt|kneeling|stands?|stood|standing|crouch(?:es|ed|ing)?|curls?\s+up|"
                          r"curled\s+up|waits?|waited|waiting|sleeps?|slept|sleeping|hides?|hid|hiding|crawls?|crawled|"
                          r"crawling|climbs?|climbed|climbing|steps?|stepped|stepping|goes|went|going|walks?|walked|"
                          r"squeezes?|squeezed|up|down|alone|there|both|all|\w+ly)[\s,]+)*", re.I)
DOOR = re.compile(r"\b(?:opens?|opened|unlocks?|unlocked|unlatches?|unlatched|swings? open|pulls? open|throws? open|"
                  r"stands? open|is open)\b[^.;]{0,40}?\b(?:door|gate|lid|hatch|cage|cell|kennel|crate)\b|\b(?:door|gate|lid|"
                  r"hatch)\b[^.;]{0,30}?\b(?:opens|swings open|is open|stands open|creaks open|falls open)\b", re.I)
INTO = re.compile(r"\binto\b", re.I)

OFF_VERB = re.compile(r"\b(?:remov\w*|takes? off|took off|taking off|takes? (?:out|away)|pulls? (?:off|out|away|free)|"
                      r"pulled (?:off|out|away|free)|unlock\w*|unti\w*|uncuff\w*|ungag\w*|unbuckl\w*|unclip\w*|unhook\w*|"
                      r"unstrap\w*|unchain\w*|unfasten\w*|unwrap\w*|unbind\w*|unbound|cuts?|snips?|frees?|freed|freeing|"
                      r"releas\w*|slips? (?:out of|free of|off)|lifts? (?:off|up|away)|peels? off|rips? off|tears? off|"
                      r"spits? out|no longer|not|without|free of|free from)\b", re.I)
UNDO = re.compile(r"^un(?:cuff|gag|ti|chain|buckl|clip|hook|strap|lock|bind|bound|fasten|wrap|collar|leash|blindfold)",
                  re.I)
MOVED_OFF = re.compile(r"^\s+(?:of\s+)?(?:the|a|an|her|his|their|its)\s+(?:[\w-]+\s+){0,2}?(?:%s|%s|floor|ground|couch|"
                       r"sofa|mattress|stairs|steps|car|truck|van|horse|stage|platform|ledge|counter|cot|bunk)s?\b"
                       % (APPARATUS, ENCLOSURE), re.I)
ATTRIBUTION = re.compile(r"^\s*[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)?\s+(?:\w+ly\s+)?%s\b" % SAY)
NEGATION = re.compile(r"\b(?:no longer|not|without|free of|free from)\b", re.I)
OFF_AFTER = re.compile(r"^\s+(?:out|off|away|free|loose)\b", re.I)
ATTEMPT = re.compile(r"\b(?:tries|tried|trying|try|struggl\w*|fights?|fought|fighting|fails?|failed|failing|can't|cannot|"
                     r"unable|attempt\w*|strains? against|tugs? at|pulls? at|pulled at|yanks? at|twists? against|wriggl\w*|"
                     r"squirm\w*|works? at|picks? at)\b", re.I)
ON_VERB = re.compile(r"\b(?:puts?|putting|placed|places?|locks?|locked|locking|ties|tied|tying|binds?|bound|binding|"
                     r"cuffs?|cuffed|cuffing|handcuffs?|handcuffed|handcuffing|gags?|gagged|gagging|blindfolds?|"
                     r"blindfolded|collars?|collared|leash(?:es|ed)?|clips?|clipped|clipping|fastens?|fastened|buckles?|"
                     r"buckled|straps?|strapped|tapes?|taped|taping|chains?|chained|shackles?|shackled|slips? on|"
                     r"slipped on|pulls? on|wraps?|wrapped|forces?|forced|pushes?|pushed|shoves?|shoved|stuffs?|stuffed|"
                     r"secures?|secured|drags?|dragged|throws?|threw|crawls?|crawled|climbs?|climbed|steps?|stepped|"
                     r"walks?|walked|goes|went|hooks?|hooked|attaches|attached|snaps?|snapped|cinches?|leads?|led|"
                     r"carries|carried|lowers?|lowered|guides?|guided|strips?|stripped|undress\w*)\b", re.I)
AUX = re.compile(r"\b(?:is|are|was|were|am|be|been|stays?|stayed|remains?|remained|still|already|wears?|wearing|wore|"
                 r"sits?|sitting|kneels?|kneeling|lies|lying|stands?|standing|hangs?|hanging|kept|left|waits?|waiting)\b",
                 re.I)
AFTER_PREPOSITION = re.compile(r"\b(?:to|at|with|toward|towards|for|from|on|behind|near|beside|by|of|over|under|past|"
                               r"about|into|onto|than|like)\s+$", re.I)
BOUNDARY = re.compile(r"[;:,]|\b(?:and|then|while|before|after|as|but|until|so|when)\b", re.I)
CLAUSE_START = re.compile(r"(?:^|[.!?;:,(\"“”]|\b(?:and|then|but|while|as|when|so|after|before|until|because|once)\b)"
                          r"[\s\"“”]*(?:(?:\w+ly|then|now|later|meanwhile|finally|still|also|just|soon|together|both)"
                          r"[\s,]+)*$", re.I)
POSS_GAP = re.compile(r"^(?:'s)?\s+(?:[\w-]+\s+){0,2}$")
PREP_GAP = re.compile(r"^\s*(?:[\w-]+\s+){0,3}?(?:in|into|on|onto|around|over|across|to|from|off|between|against|of)\s+"
                      r"(?:the\s+)?$", re.I)


ROOM = (r"(?:living room|sitting room|family room|front room|dining room|guest room|master bedroom|spare room|"
        r"laundry room|utility room|entrance hall|walk-in closet|games room|lounge|kitchen|bedroom|bathroom|restroom|"
        r"toilet|hallway|hall|corridor|landing|study|office|library|garage|basement|cellar|attic|nursery|den|foyer|"
        r"entryway|lobby|pantry|closet|playroom|gym|room|house|home|apartment|flat|cabin|cottage|building|shop|store|"
        r"bar|restaurant|cafe|church|barn|shed|studio|classroom)")
OUTDOORS = (r"(?:outside|outdoors|front yard|garden|yard|backyard|street|porch|patio|balcony|terrace|deck|driveway|"
            r"parking lot|courtyard|alley|rain|snow|cold|car)")
GO = (r"(?:walks?|walked|walking|comes?|came|coming|steps?|stepped|stepping|goes|go|went|going|heads?|headed|runs?|ran|"
      r"hurries|hurried|wanders?|wandered|slips?|slipped|strolls?|strolled|bursts?|storms?|stormed|moves?|moved|"
      r"rushes|rushed|creeps?|crept|sneaks?|snuck|stumbles?|stumbled|limps?|limped|marches|marched|dashes|dashed|"
      r"makes? (?:her|his|their) way|gets?|got|ducks?|ducked|backs?|backed)")
INTO_PLACE = re.compile(r"\b(?:enters?|entered|entering|(?:%s)\s+(?:back\s+)?(?:into|inside)|returns?\s+to|returned\s+to|"
                        r"arrives?\s+(?:in|at))\s+(?:the\s+|her\s+|his\s+|their\s+|a\s+)?((?:[\w-]+\s+){0,2}?%s)\b"
                        % (GO, ROOM), re.I)
COME_INSIDE = re.compile(r"\b(?:%s)\s+(?:back\s+)?(?:inside|indoors|in)\b(?!\s+(?:to|the|a|an|her|his|their|front|for|"
                         r"time|line|place|half|love|bed|close|closer)\b)(?:\s+(?:from|out of)\s+(?:the\s+)?"
                         r"((?:[\w-]+\s+){0,2}?%s))?" % (GO, OUTDOORS), re.I)
OUT_OF_PLACE = re.compile(r"\b(?:leaves|leave|left|leaving|exits?|exited|exiting|(?:%s)\s+(?:back\s+)?out\s+of)\s+"
                          r"(?:the\s+|her\s+|his\s+|their\s+)?((?:[\w-]+\s+){0,2}?%s)\b" % (GO, ROOM), re.I)
GO_OUTSIDE = re.compile(r"\b(?:%s)\s+(?:back\s+)?(?:outside|outdoors|out\s+(?:into|to|onto)\s+the\s+((?:[\w-]+\s+)?%s))\b"
                        % (GO, OUTDOORS), re.I)
DOOR_USED = re.compile(r"\b(?:through|via|out of|out through|in through|in by|out by)\s+(?:the\s+|a\s+|an\s+|her\s+|his\s+|"
                       r"their\s+)?((?:[\w-]+\s+){0,2}?(?:door|doors|doorway|entrance|exit|gate|archway))\b|\bopens?\s+"
                       r"(?:the\s+|a\s+)?((?:[\w-]+\s+){0,2}?(?:door|doors|gate))\b", re.I)
BUILDING = re.compile(r"\b(?:house|home|apartment|flat|cabin|cottage|building|shop|store|bar|restaurant|cafe|church|barn|"
                      r"shed|studio)$", re.I)
ROOM_END = re.compile(r"\b%s$" % ROOM, re.I)
OUTDOORS_END = re.compile(r"\b%s$" % OUTDOORS, re.I)
WEATHER = ("rain", "snow", "cold", "outside", "outdoors")


@dataclass
class Move:
    kind: str
    place: str = ""
    door: str = ""
    outdoors: bool = False
    source: str = ""
    back: bool = False
    shot: int = 0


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
    """Something in character memory with its own picture. A logo (`logo`) is a picture printed on a garment
    (`garment`, e.g. 'white t-shirt', at `where`, e.g. 'front') that its owner wears; it shows only while the
    garment does."""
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
    description: str
    tag: int = 0
    item: bool = False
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


@dataclass
class Status:
    gag: str = ""
    wrists: str = ""
    wrists_where: str = ""
    ankles: str = ""
    held: str = ""
    held_how: str = ""
    collar: bool = False
    leash: str = ""
    belt: bool = False
    blindfold: bool = False
    inside: str = ""
    naked: bool = False
    removed: tuple = ()
    added: tuple = ()
    pose: str = ""

    def restrained(self):
        return bool(self.gag or self.wrists or self.ankles or self.held or self.collar or self.leash or self.belt
                    or self.blindfold or self.inside)


@dataclass
class Event:
    person: object
    field: str
    value: object
    action: bool


@dataclass
class Facts:
    shot: Shot
    present: list
    off: list
    lines: list
    items: list
    start: dict
    end: dict
    opened: bool
    view: str
    sounds: list
    notes: list = field(default_factory=list)
    moves: list = field(default_factory=list)
    close: bool = False
    close_on: object = None


@dataclass
class Plan:
    shots: list
    scene: str
    facts: list
    notes: list


def tag_number(m):
    return int(next(g for g in m.groups() if g))


def tidy(text):
    text = re.sub(r"\s*,\s*(?:,\s*)+", ", ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip(EDGES)


def phrase_before(text):
    pieces = [p.strip(EDGES) for p in text.split(",")]
    pieces = [p for p in pieces if p]
    return pieces[-1] if pieces else ""


def item_name(phrase):
    """The name of a thing from the words before its picture tag: what follows the verb, article or owner it starts
    with, at most its last two words, and nothing after 'with' ('carries a red handbag' -> 'red handbag', 'holds a
    phone' -> 'phone', 'brown leather belt' -> 'leather belt')."""
    core = re.split(r"\s+with\s+", phrase, maxsplit=1, flags=re.I)[0].strip(EDGES)
    core = re.sub(r"^(?:(?:a|an|the|her|his|their|its|my|some|wearing|wears|in|holds?|holding|carries|carry|carrying|"
                  r"has|have|having|owns?|keeps?|uses?|with|(?:a\s+)?pair\s+of|[\w-]+['’]s)\s+)+", "", core, flags=re.I)
    words = core.split()
    return " ".join(words[-2:]) if len(words) > 2 else core


def describes_person(description):
    """Does a character memory description describe a person: it says 'a woman', 'a man', 'a girl' and the like,
    or gives an age ('30', '30 years old')? Picture tags do not count as numbers."""
    return bool(PERSON_SIGN.search(MEMORY_TAG.sub(" ", description or "")))


def is_item(name, description=""):
    """Is a character memory entry a thing, not a person: its name is in lower case ('red umbrella') or names a thing
    ('Umbrella'), and its description does not describe a person, so 'Crystal: a woman, 30', 'Jersey: 25, red hair'
    and 'mia: a woman, 30' are people."""
    return bool(name) and (name[:1].islower() or bool(THING.search(name))) and not describes_person(description)


def garment_label(piece, holder):
    """The garment a logo is on, with the words that pick it out: 'white t-shirt' from 'white t-shirt with the logo
    on the front'; articles and someone's name ('Mia's') left off."""
    m = re.search(r"((?:[\w'’-]+\s+){0,2})(%s)\b" % re.escape(holder), piece, re.I)
    if not m:
        return holder.lower()
    words = [w for w in m.group(1).split() if not re.fullmatch(
        r"a|an|the|her|his|their|its|my|with|wearing|wears|in|and|on|of|printed|[\w-]+['’]s", w, re.I)]
    return " ".join(words + [m.group(2)]).lower()


ON_GARMENT = re.compile(r"^\s*(?:(?:is|are|printed|stitched|embroidered|sewn|placed|sits?|right|also)\s+)*"
                        r"(?:on|onto|across)\s+(?:the\s+)?(?:(?:(?:left|right|upper|lower)\s+)?(?:front|back|side|seat|"
                        r"waistband|chest|sleeve|leg|hip)\s+of\s+)?(?:(?:the|her|his|their|its|a|an|[\w-]+['’]s)\s+)?"
                        r"(?:[\w-]+\s+){0,2}$", re.I)
GARMENT_TAGGED = re.compile(r"(?:%s)\s*$" % LOGO_HOLDER.pattern, re.I)


def logo_holder(piece):
    """The garment a logo in this piece of a description is on: the one it is said to be on ('the logo on her
    diaper', 'printed on the front of Mia's diaper') unless that is part of the garment before it (the hood of a
    hoodie), else the nearest one before it ('pink skirt over a white diaper with the logo' is the diaper's), else
    the first one named."""
    holders = list(LOGO_HOLDER.finditer(piece))
    logo = LOGO.search(piece)
    if not holders or logo is None:
        return holders[0] if holders else None
    before = [h for h in holders if h.end() <= logo.start()]
    said_on = [h for h in holders if h.start() >= logo.end() and ON_GARMENT.match(piece[logo.end():h.start()])]
    if said_on and not (before and said_on[0].group(0).lower() in before[-1].group(0).lower()):
        return said_on[0]
    return before[-1] if before else holders[0]


def logo_in(piece, item_name_=""):
    """A picture tag's piece of a description that puts a logo on a garment: (garment, where on it), or None."""
    if not LOGO.search(piece):
        return None
    holder = logo_holder(piece) or LOGO_HOLDER.search(item_name_)
    if holder is None:
        return None
    where = LOGO_WHERE.search(piece)
    source = piece if LOGO_HOLDER.search(piece) else item_name_
    return garment_label(source, holder.group(0)), (where.group(1).lower() if where else "")


def logo_tags(rest):
    """Where the picture tags of a description that show a logo start: the tag next to a logo word, at most two
    words away and the nearest of those, in the same comma-separated piece. So 'white diaper with the logo
    <picture 3> on the front <picture 1>' gives the logo picture 3, and in 'white diaper with the logo on the front
    <picture 1>' picture 1 stays its owner's. A tag straight after a garment ('white diaper <picture 3> with the
    logo <picture 2>') is a picture of that garment, never of the logo."""
    blank = MEMORY_TAG.sub(lambda m: " " * len(m.group(0)), rest)

    def words_between(t, word):
        a, b = (word.end(), t.start()) if t.start() >= word.end() else (t.end(), word.start())
        return len(re.findall(r"[\w'’-]+", blank[a:b]))

    claimed = set()
    for piece in re.finditer(r"[^,]+", rest):
        tags = [t for t in MEMORY_TAG.finditer(rest, piece.start(), piece.end())
                if not GARMENT_TAGGED.search(MEMORY_TAG.sub(" ", rest[piece.start():t.start()]))]
        for word in LOGO.finditer(blank, piece.start(), piece.end()):
            near = [t for t in tags if words_between(t, word) <= 2]
            if near:
                claimed.add(min(near, key=lambda t: words_between(t, word)).start())
    return claimed


def parse_entry(chunk):
    """One character memory line. Its own picture is the tag in its name, else the first tag in its description
    that does not come straight after something it wears or carries, else the first one after something it wears,
    since a person's picture shows the clothes and often ends the line ('Mia: a woman, 30, pink skirt, white diaper
    <picture 1>'), else the first tag of all. Other tags after something worn or carried are pictures of those
    things, and tags next to a logo are logos."""
    m = ENTRY.match(chunk)
    name, rest = (m.group(1), m.group(2)) if m else (chunk, "")
    own = next((tag_number(t) for t in MEMORY_TAG.finditer(name)), 0)
    name = " ".join(w.capitalize() if w.isupper() and len(w) > 2 else w for w in tidy(MEMORY_TAG.sub(" ", name)).split())
    if name.lower().startswith("the "):
        name = name[4:]
    item = is_item(name, rest)
    if not item and name[:1].islower():
        name = " ".join(w[:1].upper() + w[1:] for w in name.split())
    rest = PICTURE_FROM.sub(" ", rest)
    logo_at = logo_tags(rest)
    logos, swaps, tagged = [], [], []
    for t in MEMORY_TAG.finditer(rest):
        number = tag_number(t)
        a = rest.rfind(",", 0, t.start()) + 1
        b = rest.find(",", t.end())
        piece = tidy(MEMORY_TAG.sub(" ", rest[a:b if b >= 0 else len(rest)]))
        on = logo_in(piece, name if item else "") if t.start() in logo_at else None
        if on is not None:
            logos.append((piece, number) + on)
            swaps.append((t.start(), t.end(), "" if LOGO_NOUN.search(piece) else " a logo "))
        else:
            tagged.append((number, phrase_before(MEMORY_TAG.sub(" ", rest[:t.start()]))))
    things = [] if item else [(n, phrase) for n, phrase in tagged
                              if phrase and THING.search(phrase) and not PERSON_WORD.search(phrase)]
    worn = [(n, phrase) for n, phrase in things if COVER_WORD.search(phrase) or UNDERWEAR_WORD.search(phrase)]
    if not own:
        mine = [t for t in tagged if t not in things] or worn or tagged
        own = mine[0][0] if mine else 0
    carried = []
    for number, phrase in things:
        if number != own and all(c[1] != phrase for c in carried):
            carried.append((item_name(phrase), phrase, number))
    for a, b, text in reversed(swaps):
        rest = rest[:a] + text + rest[b:]
    description = tidy(MEMORY_TAG.sub(" ", rest))
    return Entry(name=name, description=description, tag=own, item=item, carried=carried, logos=logos)


def a_name(words, rest=""):
    """Could these words be someone's name ('Mia', 'Mia Jones'), not a description ('Red hair', 'Pink Skirt')? A
    name that is also a thing ('Crystal', 'Jersey') is one when what follows it describes a person ('a woman, 30')."""
    parts = words.split()
    return 0 < len(parts) <= 3 and all(w[:1].isupper() for w in parts) \
        and (not THING.search(words) or describes_person(rest)) \
        and not NOT_A_NAME.search(words) and not FIELD.match(words) and not GOES_ON.match(words)


def entry_start(chunk):
    """The text of the character memory entry a piece of a line starts, or None when the piece goes on describing
    the entry before it. An entry starts with a name and a colon ('Mia: a woman', 'red umbrella: ...'), a person's
    name and a dash or comma ('Mia - a woman'), or a person's name alone ('Mia <picture 1>'); 'Character 1: Mia, a
    woman' and 'Name: Mia' start one for Mia. A field ('Hair: red', 'Outfit: ...') or anything else ('She wears a
    pink skirt', 'short brown hair') goes on describing."""
    m = ENTRY.match(chunk)
    head, rest = (m.group(1), m.group(2)) if m else (chunk, "")
    mark = chunk[m.end(1):m.start(2)].strip()[:1] if m else ""
    bare = tidy(MEMORY_TAG.sub(" ", head))
    if NAME_FIELD.match(bare):
        tags = " ".join(t.group(0) for t in MEMORY_TAG.finditer(head))
        return ("%s %s" % (tags, rest)).strip() or None
    if FIELD.match(bare) or GOES_ON.match(bare) or not bare:
        return None
    if mark == ":" and len(bare.split()) <= 4:
        return chunk
    return chunk if a_name(bare, rest) else None


def field_text(chunk):
    """A piece that goes on describing an entry, as part of its description: a field reads as plain words ('Hair:
    short brown' -> 'short brown hair', 'Outfit: pink skirt' -> 'pink skirt')."""
    m = ENTRY.match(chunk)
    label = FIELD.match(tidy(MEMORY_TAG.sub(" ", m.group(1)))) if m else None
    if label is None:
        return chunk.strip(EDGES)
    value = m.group(2).strip(EDGES)
    noun = (label.group(1) or "").lower()
    if not noun or re.search(r"\b%s" % noun.rstrip("s"), value, re.I):
        return value
    return "%s %s" % (value, "eyes" if noun == "eye" else noun)


def entries(text):
    """Character memory as entries. A line, or a 'Name:' within one, starts an entry when it begins with a name (see
    entry_start), after any list number or bullet ('1. Mia: ...'); every other line goes on describing the entry
    above it, so a description can run over several lines and use fields ('Hair: red')."""
    blocks = []
    for line in (text or "").splitlines():
        line = LIST_MARK.sub("", line.strip(), count=1).strip()
        for chunk in NEXT_ENTRY.split(line):
            if not chunk.strip(EDGES):
                continue
            start = entry_start(chunk)
            if start is not None or not blocks:
                blocks.append(start if start is not None else chunk)
            else:
                more = field_text(chunk)
                blocks[-1] = "%s, %s" % (blocks[-1].rstrip(EDGES), more) if more else blocks[-1]
    return [e for e in (parse_entry(b) for b in blocks) if e.name]


def polish(description):
    out = []
    pieces = description.split(",")
    named = any(PERSON_WORD.search(p) and p.strip().lower() not in ("she", "he") for p in pieces)
    for piece in pieces:
        piece = piece.strip()
        low = piece.lower()
        if low in ("she", "he") and named:
            piece = ""
        elif low == "she":
            piece = "a woman"
        elif low == "he":
            piece = "a man"
        elif re.fullmatch(r"\d{1,2}", piece):
            piece = piece + " years old"
        if piece:
            out.append(piece)
    return ", ".join(out)


def gender_of(description):
    she = [m.start() for m in SHE.finditer(description)]
    he = [m.start() for m in HE.finditer(description)]
    if len(she) != len(he):
        return "she" if len(she) > len(he) else "he"
    if she:
        return "she" if she[0] < he[0] else "he"
    return "they"


def wearers_of(t, everyone, things):
    """Who a logo on its own character memory line ('logo: <picture 3>', 'the logo: printed on Mia's hoodie') is
    on, as (person, garment, where on it): the person it names, else everyone whose description puts a logo on a
    garment (the garment it names, if it names one) and has no logo picture there yet. Of several such garments,
    underwear comes first, then description order."""
    text = "%s %s" % (t.name, t.description)
    named = [p for p in everyone if re.search(r"\b%s\b" % re.escape(p.name.split()[0]), text)]

    def has_one(p, holder):
        return any(x.logo and x.owner is p and x.holder() == holder for x in things)

    def place(p):
        found = [on for on in (logo_in(piece.strip()) for piece in p.description.split(","))
                 if on and on[0] and (not t.garment or t.holder() in on[0]) and not has_one(p, on[0].split()[-1])]
        if found:
            return min(found, key=lambda on: not UNDERWEAR_WORD.search(on[0]))
        if t.garment and re.search(r"\b%ss?\b" % re.escape(t.holder()), p.description, re.I):
            return t.garment, t.where
        return None

    found = [(p, place(p)) for p in (named or everyone)]
    return [(p, on[0], t.where or on[1]) for p, on in found if on]


def read_memory(text, pictures):
    """The people and things in character memory, with their pictures. An entry's picture is the one its tag names;
    an entry without a tag takes the first picture no tag names, in line order, so with no tags picture_1 goes with
    line 1 and so on, and a line someone forgot to tag still gets the picture beside it."""
    listed = entries(text)
    claimed = {n for e in listed for n in [e.tag] + [c[2] for c in e.carried] + [l[1] for l in e.logos]}
    free = (n for n in count(1) if n not in claimed)
    everyone, things, notes = [], [], []
    loose = []

    def picture(number):
        return pictures[number - 1] if 0 < number <= len(pictures) else None

    for entry in listed:
        if entry.item and entry.logos:
            _, number, garment, where = entry.logos[0]
            name = entry.name if LOGO_NOUN.search(entry.name) else entry.name + " logo"
            t = Item(name, entry.description, number, picture(number), logo=True, garment=garment, where=where)
            loose.append(t)
            things.append(t)
            continue
        slot = entry.tag or next(free)
        if entry.item:
            t = Item(entry.name, entry.description, slot, picture(slot))
            if LOGO_NOUN.search(entry.name):
                on = logo_in(entry.description, entry.name) if entry.description else None
                t.garment, t.where = on if on and on[0] else ("", "")
                loose.append(t)
            things.append(t)
            continue
        person = Person(entry.name, polish(entry.description), gender_of(entry.description), slot, picture(slot))
        everyone.append(person)
        for name, phrase, number in entry.carried:
            things.append(Item(name, phrase, number, picture(number), owner=person))
        for phrase, number, garment, where in entry.logos:
            things.append(Item("logo", phrase, number, picture(number), owner=person, logo=True, garment=garment,
                               where=where))
    for t in loose:
        found = wearers_of(t, everyone, things)
        if not found:
            t.logo = False
            continue
        for i, (p, garment, where) in enumerate(found):
            x = t if i == 0 else Item(t.name, t.description, t.slot, t.picture)
            x.owner, x.logo, x.garment, x.where = p, True, garment, where
            if i:
                things.append(x)
    return Cast(everyone, things, listed, notes)


def owner_of(cast, number):
    for p in cast.everyone:
        if p.slot == number and number:
            return p.name
    for t in cast.things:
        if t.slot == number and number:
            return t.label()
    return None


def name_tags(text, cast, notes):
    text = text or ""

    def swap(m):
        number = tag_number(m)
        name = owner_of(cast, number)
        if name is None:
            notes.append("picture %d is named in the story, but no character memory line goes with it, so the tag was "
                         "taken out" % number)
            return ""
        bare = name[4:] if name.startswith("the ") else name
        if text[:m.start()].rstrip().lower().endswith(bare.lower()):
            return ""
        return name

    text = STORY_TAG.sub(swap, text)
    return re.sub(r"[ \t]+([.,;:!?])", r"\1", re.sub(r"[ \t]{2,}", " ", text))


def quote_kind(text, start):
    """What the quote starting at `start` is: 'spoken' (words someone says), 'printed' (words printed, written or
    shown on something: 'her shirt says "Bad Girl"', 'a sign reading "Closed"', 'a "do not disturb" sign'), or
    'other' (a name or a phrase in quote marks: 'nicknamed "Bunny"', 'a cafe called "Luna"', 'her "special" drink',
    a title: 'watch "Titanic"', '"Yesterday" plays on the radio', or what a look says: 'a look that says "Don't."')."""
    a = max([0] + [m.end() for m in re.finditer(r"[.!?;]\s|\n", text[:start])])
    before = text[a:start]
    closing = QUOTE.match(text, start)
    after = closing.end() if closing else start
    if OBJECT_SAYS.search(before) or WRITTEN_AFTER.match(text, after) or PRINTED_NOUN.match(text, after):
        return "printed"
    if TITLE_BEFORE.search(before) or TITLE_AFTER.match(text, after) or LOOK_SAYS.search(before):
        return "other"
    named = NAMING.search(before)
    if named:
        return "spoken" if re.match(r"(?:she|he|they|i|we|you|[A-Z][\w'-]*)$", named.group(1) or "") else "other"
    if SAY_WORD.search(before):
        return "spoken"
    if PRINTED_CUE.search(before):
        return "printed"
    return "other" if WRITTEN_CUE.search(before) else "spoken"


def written_quote(text, start):
    """True when the quote starting at `start` is not words someone says."""
    return quote_kind(text, start) != "spoken"


def unquote(text, keep=None):
    """The text with quote marks taken off, so the video model never reads a description or a name as something to
    say. `keep(match)` picks the quotes to leave alone."""
    def plain(m):
        if keep is not None and keep(m):
            return m.group(0)
        return m.group(1) if m.group(1) is not None else m.group(2)
    return QUOTE.sub(plain, text or "")


def keep_printed(text):
    """Quote marks off names and phrases in a description; printed words (a shirt's slogan) keep theirs, which helps
    the video model print them exactly."""
    return unquote(text, lambda m: quote_kind(text, m.start()) == "printed")


def unquote_written(text):
    """Quote marks off names and phrases in a paragraph; spoken lines and printed words keep theirs."""
    return unquote(text, lambda m: quote_kind(text, m.start()) != "other")


def printed_words(text):
    """The printed words in quote marks in a text ('Bad Girl' from 'her shirt says "Bad Girl"')."""
    return [(m.group(1) if m.group(1) is not None else m.group(2)).strip() for m in QUOTE.finditer(text or "")
            if quote_kind(text, m.start()) == "printed" and (m.group(1) or m.group(2) or "").strip()]


def masked(text):
    return QUOTE.sub(lambda m: " " * len(m.group(0)), text)


def double_quoted(text):
    """The story with each line in single quotes ('Hi,' Mia says. ‘Hi,’ Mia says.) put in double quotes, so it is
    read as said like any other line; the text keeps its length. Apostrophes stay ("don't", "Mia's", "the girls'
    room", "rock 'n' roll"): a single quote opens at the start of a word and closes at the end of one, with at least
    two letters between, in the same paragraph and outside double quotes."""
    out = list(text)
    taken = [False] * len(text)
    for m in QUOTE.finditer(text):
        taken[m.start():m.end()] = [True] * (m.end() - m.start())
    pos = 0
    while True:
        opening = SINGLE_OPEN.search(text, pos)
        closing = SINGLE_CLOSE.search(text, opening.end()) if opening else None
        if closing is None:
            return "".join(out)
        inside = text[opening.end():closing.start()]
        if taken[opening.start()] or any(taken[opening.end():closing.end()]) or "\n" in inside \
                or len(re.findall(r"[^\W\d_]", inside)) < 2:
            pos = opening.end()
            continue
        out[opening.start()] = out[closing.start()] = "\""
        pos = closing.end()


def sentences(text):
    spans = []
    start = 0
    quoted = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\"" or ch in "“”":
            closing = quoted if ch == "\"" else ch == "”"
            quoted = not closing if ch == "\"" else ch == "“"
            if closing and i > 0 and text[i - 1] in ".!?":
                j = i + 1
                k = j
                while k < n and text[k] == " ":
                    k += 1
                if j >= n or (k > j and k < n and text[k].isupper() and not ATTRIBUTION.match(text[j:])):
                    spans.append((start, j))
                    start = j
        elif ch in ".!?" and not quoted:
            j = i + 1
            while j < n and text[j] in ".!?)'":
                j += 1
            word = re.search(r"(\w+)$", text[start:i])
            short = ch == "." and word is not None and word.group(1).lower() in ABBREVIATIONS
            if (j >= n or text[j].isspace()) and not short:
                spans.append((start, j))
                start = j
                i = j
                continue
        i += 1
    if start < n:
        spans.append((start, n))
    out = []
    for a, b in spans:
        while a < b and text[a].isspace():
            a += 1
        if a < b:
            out.append((a, b))
    return out


def name_forms(everyone):
    """The ways the story can name each person: the full name, and its first or last word when no one else shares
    it ('Mia Jones' -> 'Mia', 'Jones'). A title is never a name on its own ('Dr. Smith' -> 'Smith', not 'Dr.')."""
    words = {}
    for p in everyone:
        parts = p.name.split()
        if len(parts) > 1:
            for w in {parts[0], parts[-1]}:
                words.setdefault(w, set()).add(p)
    forms = {}
    for p in everyone:
        found = [p.name]
        parts = p.name.split()
        if len(parts) > 1:
            found += [w for w in (parts[0], parts[-1]) if len(words[w]) == 1 and w not in found and len(w) > 1
                      and w.rstrip(".").lower() not in ABBREVIATIONS]
        forms[p] = found
    return forms


class Names:
    def __init__(self, everyone):
        self.everyone = everyone
        pairs = [(form, p) for p, forms in name_forms(everyone).items() for form in forms]
        pairs.sort(key=lambda pair: -len(pair[0]))
        self.by_form = dict(pairs)
        self.pattern = (re.compile(r"(?<![\w'])(%s)(?!\w)" % "|".join(re.escape(f) for f, _ in pairs)) if pairs else None)
        self.genders = {g: [p for p in everyone if p.gender == g] for g in PRONOUNS}

    def named(self, text):
        if self.pattern is None:
            return []
        seen = []
        for m in self.pattern.finditer(masked(text)):
            p = self.by_form[m.group(1)]
            if p not in seen:
                seen.append(p)
        return seen

    def refs(self, text, last, spans=None):
        """Who each name, pronoun and group word in a text stands for, in order. A name sets who 'she', 'he' or 'they'
        means next. 'She' or 'he' as a subject means the person of that sex who is the subject of the latest sentence
        naming someone of that sex ('Mia looks at Ava. "You're sweet," she says.' -> Mia), else the last one named
        ('Jon kisses Mia. She smiles.' -> Mia); other pronouns mean the last one named or meant ('Mia looks at Ava.
        She takes off her shirt.' -> Mia's shirt), except that 'her', 'him' or 'them' as an object never means the
        one the clause is about ('Mia looks at Ava. She hugs her.' -> Ava; 'herself' is for that). 'They', 'their'
        and 'themselves' mean a group when people were named together ('Mia and Ava') after the last mention of a
        cast member who goes by 'they', and that person otherwise. `last` carries who was named or meant last from
        text to text; `spans` are the text's sentences, found in it before its quotes were masked."""
        found = []
        if self.pattern is not None:
            found += [(m.start(), m.end(), self.by_form[m.group(1)], "name", "") for m in self.pattern.finditer(text)]
        for m in PRONOUN.finditer(text):
            word = m.group(1).lower()
            found.append((m.start(), m.end(), PRONOUN_GENDER[word], PRONOUN_KIND[word], word))
        for m in GROUP_NOUN.finditer(text):
            found.append((m.start(), m.end(), GROUP_GENDER.get((m.group(1) or "").lower(), "they"), "group", ""))
        for m in DESCRIBED.finditer(text):
            who = self.described(m)
            if who is not None:
                found.append((m.start(), m.end(), who, "name", "described"))
        found.sort(key=lambda f: (f[0], -f[1]))
        spans = spans if spans is not None else sentences(text)
        out, named, taken = [], [], -1
        seen_in, subject_in, single_they = {}, {}, -1
        for start, end, who, kind, word in found:
            if start < taken:
                continue
            at = max([a for a, _ in spans if a <= start] or [0])
            if kind == "name":
                if word == "described":
                    taken = end
                last[who.gender] = who
                out.append(Ref(start, end, who, kind))
                if who not in named:
                    named.append(who)
                seen_in[who.gender] = at
                if CLAUSE_START.search(text[at:start]):
                    subject_in[who.gender] = (at, who)
                if who.gender == "they":
                    single_they = start
                continue
            plural = kind == "group"
            if word in PLURAL_WORDS:
                together = run_end(text, out)
                plural = together > single_they if together >= 0 else (last.get("they") is None
                                                                        and len(self.genders["they"]) != 1)
            if plural:
                members = self.plural(text, out, named, last, who, kind == "group")
                if len(members) >= 2:
                    use = "subject" if kind == "group" else kind
                    out += [Ref(start, end, p, use) for p in members]
                    taken = end
                    continue
                if kind == "group":
                    continue
            person = last.get(who)
            if kind == "subject" and who in subject_in and subject_in[who][0] == seen_in.get(who):
                person = subject_in[who][1]
            if person is None:
                pool = self.genders[who] or (self.genders["they"] if who != "they" else [])
                person = pool[0] if len(pool) == 1 else None
            if kind in ("object", "her") and not word.endswith(("self", "selves")) and not her_owns(text, end, kind):
                doer = clause_doer(text, out, at, start)
                others = [r.person for r in out if person is not None and r.person.gender == person.gender
                          and r.person is not doer]
                if person is doer and others:
                    person = others[-1]
            if person is not None:
                last[who] = person
                out.append(Ref(start, end, person, kind))
                seen_in[who] = at
                if kind == "subject":
                    subject_in[who] = (at, person)
                if who == "they":
                    single_they = start
        together = [r for r in runs_of(text, out) if len(r) >= 2]
        if together or len(named) >= 2:
            last["group"] = together[-1] if together else named
        return out

    def described(self, m):
        """The one cast member a description points at ('the blonde', 'the redhead girl', 'the older woman', 'the girl
        in the shorts'), or None when nobody or more than one person fits."""
        word = LOOK_WORDS.get((m.group(1) or "").lower(), (m.group(1) or "").lower())
        noun = (m.group(2) or m.group(3) or "").lower()
        pool = [p for p in self.everyone if NOUN_GENDER.get(noun) in (None, p.gender)]
        if word in ("older", "younger"):
            aged = [(int(a.group(1)), p) for p in pool for a in [re.search(r"\b(\d{1,2})\b", p.description or "")] if a]
            if len(aged) != len(pool) or len(aged) < 2:
                return None
            aged.sort(key=lambda x: x[0], reverse=word == "older")
            return aged[0][1] if aged[0][0] != aged[1][0] else None
        if word:
            fits = [p for p in pool if re.search(LOOKS[word], p.description or "", re.I)]
        else:
            last_word = (m.group(4) or "").split()[-1]
            fits = [p for p in pool if re.search(r"\b%ss?\b" % re.escape(singular(last_word)), p.description or "",
                                                 re.I)]
        return fits[0] if len(fits) == 1 else None

    def plural(self, text, out, named, last, gender, noun):
        """Who 'they', 'their' or 'both women' means: the people last named together ('Mia and Ava'), else everyone
        named so far in this paragraph, else the last group from earlier shots; for 'the women' or 'the men', everyone
        of that sex in the cast when nothing else fits."""
        runs = [r for r in runs_of(text, out) if len(r) >= 2]
        for pool in (runs[-1] if runs else [], named, last.get("group", [])):
            members = [p for p in pool if gender == "they" or p.gender == gender]
            if len(members) >= 2:
                return members
        if noun and gender != "they" and len(self.genders[gender]) >= 2:
            return list(self.genders[gender])
        return []


def her_owns(text, end, kind="her"):
    """Is the 'her' ending at `end` an owner ('her phone', 'her left hand') rather than an object ('hugs her', 'pulls
    her close', 'looks at her and smiles')? Only 'her' can be either; for any other `kind` the answer is no."""
    return kind == "her" and re.match(r"\s+(?!%s\b)[a-z]" % OBJECT_END, text[end:end + 40]) is not None


def clause_doer(text, refs, at, pos):
    """Who the clause holding `pos` is about: the latest person named, or meant by 'she', 'he' or 'they', at the
    start of a clause between the sentence start `at` and `pos` ('Mia looks at Ava and hugs her' -> Mia), or None."""
    doers = [r for r in refs if at <= r.start < pos and r.kind in ("name", "subject")
             and CLAUSE_START.search(text[at:r.start])]
    return doers[-1].person if doers else None


def run_end(text, refs):
    """Where the latest run of two or more people named together (see runs_of) ends in the text, or -1."""
    end, people, prev = -1, [], None
    for r in sorted(refs, key=lambda r: r.start):
        if r.kind not in ("name", "subject", "possessive", "object", "her"):
            continue
        if prev is not None and (r.start == prev.start or JOINED.fullmatch(text[prev.end:r.start])):
            people.append(r.person)
        else:
            people = [r.person]
        prev = r
        if len(set(people)) >= 2:
            end = r.end
    return end


def runs_of(text, refs):
    """People named together: refs joined by 'and' or commas ('Mia and Ava', 'Mia, Ava and Zoe'), or one group word.
    Each run is a list of distinct people, in order."""
    runs, spans = [], []
    for r in sorted(refs, key=lambda r: r.start):
        if r.kind not in ("name", "subject", "possessive", "object", "her"):
            continue
        if spans and (r.start == spans[-1][0] or JOINED.fullmatch(text[spans[-1][1]:r.start])):
            if r.person not in runs[-1]:
                runs[-1].append(r.person)
            spans[-1] = (r.start, r.end)
        else:
            runs.append([r.person])
            spans.append((r.start, r.end))
    return runs or [[]]


def view_in_text(text):
    plain = masked(text)
    if REAR.search(plain):
        return "rear"
    if SIDE.search(plain):
        return "side"
    return ""


def blocks(text, notes):
    text = (text or "").replace("\r\n", "\n").strip()
    if not text:
        return []
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(parts) == 1 and "\n" in parts[0]:
        parts = [p.strip() for p in parts[0].split("\n") if p.strip()]
        notes.append("the prompt has no blank lines between paragraphs, so each line is one shot")
    return parts


def make_shot(number, block, notes):
    shot = Shot(number)

    def apply(m):
        raw = m.group(1).strip()
        low = re.sub(r"\s+", " ", raw.lower())
        seconds = SECONDS.match(low)
        inset = INSET.match(raw)
        if seconds:
            shot.seconds = float(seconds.group(1))
        elif low in FRESH:
            shot.fresh = True
        elif low in VIEW_TAGS:
            shot.view = VIEW_TAGS[low]
        elif inset:
            shot.inset = inset.group(2).strip()
            shot.corner = (inset.group(1) or "top-right").lower()
        else:
            notes.append("shot %d: the tag [%s] means nothing to the node and was taken out" % (number, raw))
        return " "

    shot.text = re.sub(r"\s{2,}", " ", TAG.sub(apply, block)).strip()
    shot.text = re.sub(r"\s+([.,;:!?])", r"\1", shot.text)
    if not shot.view:
        shot.view = view_in_text(shot.text)
    return shot


def split_shots(prompt, notes):
    shots = []
    for block in blocks(prompt, notes):
        shot = make_shot(len(shots) + 1, block, notes)
        if shot.text:
            shots.append(shot)
        else:
            notes.append("a paragraph held only tags, so it was skipped")
    return shots


def clean_scene(anchor, notes):
    if TAG.search(anchor or ""):
        notes.append("tags in the anchor do nothing and were taken out")
    return re.sub(r"\s{2,}", " ", TAG.sub(" ", anchor or "")).strip()


def window_start(text, a, s):
    start = a
    for m in BOUNDARY.finditer(text, a, s):
        start = m.end()
    return start


def talked_about(plain, r):
    """Is this mention of someone only talk or thought about them ('texts Ava', 'misses Jon', 'thinks about him',
    'waits for Ava and Jon', 'a photo of Mia', 'Ava's message'), which does not put them in the shot?"""
    return bool(TALKED_ABOUT.search(plain, max(0, r.start - 80), r.start)) or bool(TALKED_WITH.match(plain, r.end))


def person_at(text, refs, pos):
    """The person a phrase starting at `pos` stands for, and whether it names a body part of theirs: (Mia, False) for
    'Mia', 'him' or 'her' with no noun after it, (Mia, True) for 'her wrists' or 'Mia's neck', and (None, False) for
    anything else, such as 'her dog', 'Mia's bike' or 'the table'."""
    r = next((r for r in refs if r.start == pos), None)
    if r is None:
        return None, False
    rest = text[r.end:r.end + 40]
    if re.match(r"(?:'s)?\s+(?:[\w-]+\s+)?%s\b" % WORN_ON, rest, re.I):
        return r.person, True
    if r.kind == "possessive" or rest.startswith("'s"):
        return None, False
    if her_owns(text, r.end, r.kind):
        return None, False
    return r.person, False


def gear_part(text, a, s, e, b):
    """Is the cuff or collar word at s:e part of a garment: 'shirt cuffs', 'the cuffs of her sleeves', 'jeans with
    rolled cuffs', 'a dress with a lace collar' (but not 'a skirt with a collar under it')?"""
    before, after = text[a:s], text[e:b]
    if re.search(r"\b%s\s+$" % GARMENT_PART, before, re.I):
        return True
    if re.match(r"\s+of\s+(?:(?:the|a|an|her|his|their|its|[\w-]+'s)\s+)?(?:[\w-]+\s+)?%s\b" % GARMENT_PART, after,
                re.I):
        return True
    return bool(re.search(r"\b%s\s+with\s+(?:(?:a|an|the|some)\s+)?(?:[\w-]+\s+){0,2}$" % GARMENT_PART, before, re.I)) \
        and not re.match(r"\s+(?:\w+\s+)?(?:under|underneath|beneath)\b", after, re.I)


def thing_before(text):
    """Does a phrase that ends right before 'in', 'into' or 'on' end on a thing a verb acts on ('walks her dog' in
    'walks her dog on a leash'), so that what follows belongs to that thing? A place after a preposition ('sits on
    the bed' in 'sits on the bed in a collar'), a person ('keeps the girl in handcuffs') or a body part ('her hands in
    cuffs', 'Mia's wrists are in cuffs') is not one."""
    m = OBJECT_BEFORE.search(text)
    if m is None or re.fullmatch(r"%s|%s" % (PERSON_NOUN, WORN_ON), m.group(2), re.I) or AUX.fullmatch(m.group(2)):
        return False
    return not (m.group(1) and AFTER_PREPOSITION.search(m.group(1)))


def gear_verb(text, refs, lead, e, b, word):
    """Is a restraint word a verb done to someone: a verb form with no article or owner right before it and a person
    or a body part of theirs straight after it ('Jon gags Mia', 'cuffs her hands', 'is blindfolding him')? 'Mia gags
    at the smell', 'the cuffs' and 'a collar Jon bought' are not."""
    if not GEAR_VERB_FORM.fullmatch(word) or DETERMINED.search(lead):
        return False
    m = re.match(r"\s+(?:\w+ly\s+)?", text[e:b])
    return m is not None and person_at(text, refs, e + m.end())[0] is not None


def gear_worn(text, refs, w, s, e, b, listing):
    """Does restraint gear named at s:e ('the handcuffs', 'a ball gag', 'a chastity belt') mean someone has it on or
    has it put on, rather than holding it or putting it somewhere? It does when it sits on a body part ('a gag in her
    mouth', 'cuffs on her wrists'), is worn ('wears a collar', 'in handcuffs', 'on a leash', but not 'walks her dog on
    a leash'), is said to be on ('her collar is locked'), or is fitted onto someone ('locks a chastity belt on Mia',
    'puts the gag on her', 'Jon locks Mia's collar', 'puts the collar on'). It does not when it is put somewhere
    ('puts the handcuffs on the table', 'locks the chastity belt away') or only handled ('picks up the handcuffs',
    'rolls up her cuffs'). In character memory (`listing`), where things worn are simply listed ('leather collar, ball
    gag'), it counts unless it is held, carried or put somewhere."""
    lead = text[w:s]
    landing = ONTO.match(text, e, b)
    onto, on_body = person_at(text, refs, landing.end()) if landing else (None, False)
    if on_body:
        return True
    worn = WEAR_LEAD.search(lead)
    if worn and not (worn.group(1) and thing_before(lead[:worn.start(1)])):
        return True
    if GEAR_STATE.match(text, e, b):
        return True
    if onto is None and PUT_AWAY.match(text, e, b):
        return False
    if listing:
        return not HOLDING.search(lead)
    fits = list(FIT_VERB.finditer(lead))
    if not fits:
        return False
    if onto is not None or PUT_ON.match(text, e, b):
        return True
    return any(w + fits[-1].end() <= r.start and r.end <= s for r in refs)


def antecedent(text, a, s):
    """What 'it' at `s` points back to: the last thing named before it in the same sentence, which starts at `a`
    ('the chastity belt' in 'Jon picks up the chastity belt and locks it on Mia'), or ''."""
    found = [m for pattern in (THING, GEAR_WORD) for m in pattern.finditer(text, a, s)]
    if not found:
        return ""
    end = max(m.end() for m in found)
    return " ".join(m.group(0) for m in found if m.end() == end)


def bound_person(text, refs, a, b, w, s, e, m, default):
    """Who a tying word ties to something ('Jon ties Mia to the chair', 'Mia is chained to the radiator', 'Tied to the
    bed, Mia waits'): the person, or the person whose body part, it is done to; for a passive word with no one after
    it, whoever is named right before it with only words like 'is', 'stays' or 'still' between, or, when the clause
    starts with it, the first person named after it. None when the thing tied is not a person ('ties the rope to the
    railing', 'Mia's bike is chained to the fence'). `m` is the HELD match, found in the sentence from `a`."""
    if not HELD_MIDDLE.match(m.group(2) or ""):
        return None
    inner = [r for r in refs if m.start(2) + a <= r.start < m.end(2) + a]
    if inner:
        return person_at(text, refs, inner[0].start)[0]
    if not re.fullmatch(BIND, m.group(1), re.I):
        return None
    before = [r for r in refs if a <= r.start and r.end <= s]
    if before and before[-1].kind != "possessive" and PASSIVE_GAP.fullmatch(text[before[-1].end:s]):
        return before[-1].person
    if text[w:s].strip():
        return None
    after = [r for r in refs if e <= r.start < b and r.kind in ("name", "subject")]
    return after[0].person if after else default


def binding_kind(text, ankles=False):
    t = text.lower()
    if "zip" in t:
        return "zip ties"
    if "leather" in t or "strap" in t:
        return "leather cuffs"
    if "cuff" in t:
        return "ankle cuffs" if ankles else "handcuffs"
    if re.search(r"chain|shackle|manacle|irons", t):
        return "chains"
    if "tape" in t:
        return "tape"
    if re.search(r"rope|cord|tied|ties|tie\b|bound|bind", t):
        return "rope"
    return ""


def wrist_place(text):
    t = text.lower()
    if re.search(r"behind (?:her|his|their|the) back", t):
        return "back"
    if re.search(r"(?:above|over) (?:her|his|their) head", t):
        return "head"
    if "in front" in t:
        return "front"
    return ""


GAG_WITH = re.compile(r"\s*(?:[A-Z][\w-]*|her|him|them)?\s*with\s+(?:a|an|some|the|her|his|their)?\s*"
                      r"((?:[\w-]+\s+){0,2}[\w-]+)", re.I)


def gag_kind(text):
    """The kind of gag a gag match and what it is done 'with' name ('ball gag', 'gags Mia with tape' -> 'tape'),
    each word matched whole, else a plain 'gag'."""
    for key, kind in (("ball", "ball gag"), ("bit gag", "bit gag"), ("o-ring", "ring gag"), ("ring gag", "ring gag"),
                      ("panel", "panel gag"), ("muzzle", "muzzle gag"), ("cloth", "cloth gag"), ("cleave", "cloth gag"),
                      ("tape", "tape"), ("leather", "leather gag"), ("rubber", "rubber gag")):
        if re.search(r"\b%s\b" % re.escape(key), text, re.I):
            return kind
    return "gag"


def how_held(word):
    w = word.lower()
    for key, how in (("handcuff", "handcuffed"), ("cuff", "cuffed"), ("zip", "zip-tied"), ("chain", "chained"),
                     ("shackle", "shackled"), ("manacle", "shackled"), ("tape", "taped"), ("strap", "strapped"),
                     ("lash", "lashed"), ("tether", "tethered"), ("secur", "secured"), ("restrain", "restrained"),
                     ("fasten", "fastened"), ("bind", "bound"), ("bound", "bound")):
        if key in w:
            return how
    return "tied"


def enclosure_place(phrase):
    words = phrase.strip().lower().split()
    words = [w for w in words if w not in ("her", "his", "their", "its", "a", "an", "the")]
    return "the " + " ".join(words) if words else "the cage"


def same_place(a, b):
    return bool(a) and bool(b) and a.split()[-1] == b.split()[-1]


def takes_off(window):
    return any(not MOVED_OFF.match(window[m.end():]) for m in OFF_VERB.finditer(window))


def is_action(window, mt):
    if ON_VERB.match(mt):
        return not AUX.search(window[-20:])
    verbs = list(ON_VERB.finditer(window))
    if not verbs:
        return False
    last = verbs[-1]
    after = any(x.start() > last.start() for x in AUX.finditer(window))
    before = AUX.search(window[max(0, last.start() - 12):last.start()])
    return not after and not before


def apply(status, event):
    f, v = event.field, event.value
    if f == "free":
        return replace(status, wrists="", wrists_where="", ankles="", held="", held_how="")
    if f == "everything":
        return replace(status, gag="", wrists="", wrists_where="", ankles="", held="", held_how="", blindfold=False,
                       leash="")
    if f == "gag":
        return replace(status, gag=(v if v != "gag" or not status.gag else status.gag) if v else "")
    if f == "wrists":
        if not v:
            return replace(status, wrists="", wrists_where="")
        kind, where = v
        return replace(status, wrists=kind or status.wrists or "rope", wrists_where=where or status.wrists_where)
    if f == "ankles":
        return replace(status, ankles=(v or status.ankles or "rope") if v is not None else "")
    if f == "held":
        if not v:
            return replace(status, held="", held_how="")
        return replace(status, held=v[0], held_how=v[1])
    if f == "collar":
        return replace(status, collar=bool(v), leash=status.leash if v else "")
    if f == "leash":
        if v is None:
            return replace(status, leash="")
        return replace(status, collar=True, leash=v or status.leash or "loose")
    if f == "belt":
        return replace(status, belt=bool(v))
    if f == "blindfold":
        return replace(status, blindfold=bool(v))
    if f == "naked":
        locked = tuple(a for a in status.added if CROTCH_CHAIN.search(a))
        return replace(status, naked=bool(v), added=locked if v else status.added)
    if f == "dressed":
        return replace(status, naked=False, removed=())
    if f == "stripto":
        kept = set(v)
        removed = tuple(r for r in status.removed if r not in kept)
        removed += tuple(w for w in STRIPPABLE if w not in kept and w not in removed)
        return replace(status, naked=False, removed=removed,
                       added=tuple(a for a in status.added if any(k in a for k in kept) or CROTCH_CHAIN.search(a)))
    if f == "inside":
        return replace(status, inside=v or "")
    if f == "pose":
        return replace(status, pose=v or "")
    if f == "removed":
        return replace(status, removed=status.removed + (v,) if v not in status.removed else status.removed,
                       added=tuple(a for a in status.added if not a.endswith(v)))
    if f == "added":
        word = v.split()[-1]
        bare = re.sub(r"^(?:(?:her|his|their|the|[a-z][\w-]*'s)\s+)+", "", v)
        if bare == word and word in status.removed:
            return replace(status, removed=tuple(r for r in status.removed if r != word), naked=False)
        if CROTCH_CHAIN.search(v):
            return replace(status, removed=tuple(r for r in status.removed if not CROTCH_CHAIN.search(r)),
                           added=status.added + (v,) if v not in status.added else status.added)
        return replace(status, removed=tuple(r for r in status.removed if r != word),
                       added=status.added + (v,) if v not in status.added else status.added, naked=False)
    return status


@dataclass
class Layer:
    thing: str
    cover: str
    garment: str
    underwear: bool = False

    def plural(self):
        return self.garment in ("clothes",) or (self.garment.endswith("s") and not self.garment.endswith("ss"))

    def noun(self):
        m = UNDERWEAR_WORD.search(self.thing)
        if m:
            return m.group(0).lower()
        return self.thing.split()[-1].lower()


def with_article(thing):
    thing = thing.strip(EDGES)
    low = thing.lower()
    if re.match(r"(?:a|an|the|her|his|their|some|one|two|\d+)\b", low) or MASS.search(low) \
            or (low.endswith("s") and not low.endswith("ss")):
        return thing
    return ("an " if low[:1] in "aeiou" else "a ") + thing


def bare_cover(cover):
    return re.sub(r"^(?:(?:her|his|their|its|the|a|an)\s+)+", "", cover.strip(EDGES), flags=re.I)


def cover_words(text):
    """The garments a text names that can be worn over something: every garment but underwear, and the underwear
    made to go over a diaper ('plastic pants'). Each as the garment table names it ('T-shirts' -> 't-shirt')."""
    names = [singular(m.group(0)) for m in ANY_GARMENT.finditer(text or "")]
    return [n for n in names if n in KIND or COVERS.get(n)]


@lru_cache(maxsize=None)
def word_regex(word):
    """A garment word in any of its written forms (see word_forms); any other word as itself."""
    name = singular(word)
    if name in CLOTHING_NAMES:
        return re.compile(r"\b%s\b" % word_forms([name]), re.I)
    return re.compile(r"\b%s\b" % re.escape(word), re.I)


def names_any(text, words):
    return any(word_regex(word).search(text or "") for word in words)


def named_at(text, word):
    m = word_regex(word).search(text or "")
    return m.start() if m else len(text or "")


def layer_cover(cover, underwear):
    """The garment a layer is said to be under, by the sentence's own shape ('a diaper under her nightdress', 'a
    tunic over a diaper'): a garment named in the cover, else, for underwear, the cover's own last word, so a garment
    missing from the garment table still covers what the sentence says it covers. None when the cover is a body part,
    a thing nobody wears ('under her arm', 'under the table') or more than a few words naming one thing ('underneath
    with the logo on the front')."""
    words = cover_words(cover)
    if words:
        return words
    bare = bare_cover(cover)
    under = UNDERWEAR_WORD.search(bare)
    if not underwear or not bare or NOT_A_LAYER.search(bare) or len(bare.split()) > 4 \
            or any(re.fullmatch(NP_GLUE, w, re.I) for w in bare.split()):
        return None
    if under:
        return [singular(under.group(0))]
    head = bare.split()[-1].lower()
    return None if THING.search(head) or not re.fullmatch(r"[a-z][\w-]*", head) else [head]


def hidden_layer(sentence):
    s = sentence.strip().strip(EDGES)
    lead = how = None
    over = False
    m = LAYER_FIRST.match(s)
    if m:
        cover, thing = m.groups()
    else:
        m = LAYER_WITH.match(s)
        if m:
            lead, cover, thing, how = m.groups()
        else:
            m = LAYER_UNDER.match(s)
            if m:
                lead, thing, how, cover = m.groups()
            else:
                m = LAYER_HIDES.match(s)
                if not m:
                    m = LAYER_OVER.match(s)
                    over = True
                if not m:
                    return None
                lead, cover, thing = m.groups()
    thing = thing.strip(EDGES)
    underwear = bool(UNDERWEAR_WORD.search(thing))
    if not thing or NOT_A_LAYER.search(thing) or (over and not underwear):
        return None
    if underwear and PRONOUN_COVER.match(bare_cover(cover)):
        return Layer(thing=with_article(thing), cover="", garment="", underwear=True)
    words = layer_cover(cover, underwear)
    if not words:
        return None
    if SHOWS_ANYWAY.search(thing) and not underwear and not HIDING.search("%s %s" % (lead or "", how or "")):
        return None
    return Layer(thing=with_article(thing), cover=bare_cover(cover), garment=words[-1], underwear=underwear)


def layered(sentence):
    return hidden_layer(sentence) is not None or bool(UNDERWEAR_WORD.search(sentence))


def chunks(description):
    out = []
    for piece in (description or "").split(","):
        piece = piece.strip()
        if piece:
            out.append((piece, [s for s in re.split(r"(?<=[.;!?])\s+", piece) if s.strip()]))
    return out


def np_things(sentence):
    found = [with_article(re.sub(r"\s+(?:on\s+)?(?:underneath|beneath|under\s+(?:it|them))$", "", m.group(0), flags=re.I))
             for m in UNDER_NP.finditer(sentence)]
    return found


def tidy_cut(text):
    for _ in range(3):
        text = re.sub(r"\b(and|or|with|plus)\s+(?:and|or|with|plus)\b", r"\1", text, flags=re.I)
        text = re.sub(r"\b(wearing|wears|wear|in|with)\s+(?:and|or|plus)\s+", r"\1 ", text, flags=re.I)
        text = re.sub(r"^\s*(?:and|or|plus|with)\s+", "", text, flags=re.I)
        text = re.sub(r"\s+([.,;:!?])", r"\1", text)
        text = re.sub(r"\s{2,}", " ", text).strip()
        text = TRAILING_GLUE.sub("", text)
    return text.strip()


UNDER_TRAIL = re.compile(r"\s*,?\s*(?:with|which\s+(?:has|have|bears?)|that\s+(?:has|have|bears?)|having|bearing|"
                         r"featuring)\s+(?:(?!\b(?:and|under|underneath|beneath|over)\b)[^,;.!?])*", re.I)


def cut_underwear(sentence):
    """The sentence without its underwear and everything said about it, so none of it lands on the clothes over it:
    'pink skirt and a white diaper with the logo on the front' -> 'pink skirt'. '' when no garment is left."""
    for _ in range(4):
        m = UNDER_NP.search(sentence)
        if not m:
            break
        before, after = sentence[:m.start()], sentence[m.end():]
        trail = UNDER_TRAIL.match(after)
        if trail and not cover_words(trail.group(0)):
            after = after[trail.end():]
        if HEAD_LEAD.match(before) and not cover_words(after):
            return ""
        sentence = tidy_cut(before + " " + after)
    return "" if LOGO.search(sentence) and not cover_words(sentence) else sentence


def worn(person, status):
    """The garments the person has on right now that can cover something: every garment but underwear, and what a
    sentence says a layer is under even when that is underwear itself ('a diaper under her plastic pants')."""
    if status.naked:
        return set()
    found = []
    for _, parts in chunks(person.description):
        for s in parts:
            layer = hidden_layer(s)
            if layer is None:
                found += cover_words(s)
            elif layer.garment:
                found += cover_words(layer.cover) or [layer.garment]
    for a in status.added:
        found += cover_words(a)
    return {w for w in found if w not in status.removed}


def wears(person, status, word):
    """Has the person got this garment (or underwear) on right now, from character memory or put on later?"""
    word = singular(word)
    names = {singular(w) for w in worn(person, status)} | {singular(l.noun()) for l in layers(person)
                                                           if thing_worn(l.thing, status)}
    names |= {singular(a.split()[-1]) for a in status.added}
    return any(word == n or n.endswith("-" + word) or n.endswith(" " + word) for n in names)


def thing_worn(thing, status):
    if re.search(r"\bchastity\b", thing, re.I):
        return bool(status.belt)
    if CROTCH_CHAIN.search(thing):
        return not any(CROTCH_CHAIN.search(r) for r in status.removed)
    return not status.naked and not names_any(thing, status.removed)


def has_chain(person, status):
    """Is a crotch chain locked on the person right now?"""
    return any(CROTCH_CHAIN.search(l.thing) and thing_worn(l.thing, status)
               for l in layers(person) + added_layers(status))


def added_layers(status):
    """Underwear put on during the story ('Jon locks a crotch chain on Mia'), as layers that clothes can cover."""
    return [Layer(thing=a if re.match(r"(?:a|an|the|her|his|their)\b", a) else with_article(a), cover="", garment="",
                  underwear=True) for a in status.added if UNDERWEAR_WORD.search(a)]


def belt_cover(person, status):
    """The garment hiding the person's chastity belt right now; '' when the belt shows or is not worn."""
    if not status.belt:
        return ""
    on, known = worn(person, status), worn(person, Status())
    bare = Layer(thing="a chastity belt", cover="", garment="", underwear=True)
    if not covered(bare, on, known):
        return ""
    return with_cover(bare, on).cover or "clothes"


def cover_for(layer):
    """The part of the body this underwear is on, as GARMENTS names the parts a garment covers: the chest for a bra
    (a top or a dress covers it), the legs for stockings and tights (full-length trousers cover them; a skirt or dress
    leaves them showing), 'diaper' for a diaper (plastic pants cover it, and so does anything over the hips), and
    the hips for the rest."""
    if DIAPER.search(layer.thing):
        return "diaper"
    return UNDER_REGION.get(singular(layer.noun()), "hips")


def covers_part(word, region):
    covers = COVERS.get(word, ())
    return region in covers or (region == "diaper" and "hips" in covers)


def covered(layer, on, known=()):
    """Underwear is covered by a garment over the part of the body it is on (see cover_for); 'clothes' only counts
    when no such garment is named. Anything else, and underwear a sentence puts under something, is covered by the
    garment it is said to be under."""
    if layer.underwear:
        region = cover_for(layer)
        specific = any(covers_part(w, region) and w not in WHOLE_OUTFIT for w in known)
        if any(covers_part(w, region) and not (specific and w in WHOLE_OUTFIT) for w in on):
            return True
        if specific and not layer.garment:
            return False
    return bool(layer.garment) and layer.garment in on


def layers(person):
    found = []
    for _, parts in chunks(person.description):
        for s in parts:
            layer = hidden_layer(s)
            if layer is not None:
                found.append(layer)
            elif UNDERWEAR_WORD.search(s):
                found += [Layer(thing=t, cover="", garment="", underwear=True) for t in np_things(s)]
    return found


def with_cover(layer, on, gone=()):
    pool = sorted(gone) if gone else sorted(on)
    if layer.garment and (layer.garment in pool or not pool):
        return layer
    picks = [w for w in pool if covers_part(w, cover_for(layer))] if layer.underwear else []
    picks = sorted([w for w in picks if w not in WHOLE_OUTFIT] or picks, key=lambda w: w in UNDER_REGION)
    if not picks:
        return layer
    return Layer(thing=layer.thing, cover=picks[0], garment=picks[0], underwear=layer.underwear)


def hidden_under(person, status):
    """Layers the person has on that their clothes cover right now."""
    on, known = worn(person, status), worn(person, Status())
    return [with_cover(l, on) for l in layers(person) + added_layers(status)
            if thing_worn(l.thing, status) and covered(l, on, known)]


PEEK = re.compile(r"\b(?:show(?:s|ing|ed|n)?|flash(?:es|ing|ed)?|reveal(?:s|ing|ed)?|peek(?:s|ing|ed)?|"
                  r"pok(?:es|ing|ed)\s+out|stick(?:s|ing)?\s+out|stuck\s+out|visible|can\s+be\s+seen|on\s+display|"
                  r"display(?:s|ing|ed)?)\b", re.I)
PEEK_BEND = re.compile(r"\bbend(?:s|ing)?\s+(?:all\s+the\s+way\s+|right\s+|far\s+)?(?:over|down)\b|\bbent\s+over\b|"
                       r"\btouch(?:es|ing)?\s+(?:her|his|their)\s+toes\b", re.I)
PEEK_PART = r"(?:the\s+(?:back|hem|front)\s+of\s+)?(?:her|his|their|the)\s+(?:[\w-]+\s+)?"
PEEK_SKIRT = r"(?:%s|hem)" % word_forms(OPEN)
PEEK_LIFT = re.compile(r"\b(?:lift|rais|hik|hitch|flip)\w*\s+(?:up\s+)?%s%s\b|\b(?:pull|tug|hold|bunch|gather)\w*\s+"
                       r"(?:up\s+%s%s\b|%s%s\s+up\b)" % (PEEK_PART, PEEK_SKIRT, PEEK_PART, PEEK_SKIRT, PEEK_PART,
                                                         PEEK_SKIRT), re.I)
PEEK_HIDE = re.compile(r"\b(?:hid(?:e|es|ing|den)|conceal\w*|nobody|no\s+one|careful|unnoticed|discreet\w*|"
                       r"(?:does\s+not|doesn't|don't|do\s+not|never|without)\s+(?:\w+\s+){0,2}?(?:show|reveal|flash)\w*|"
                       r"not\s+to\s+(?:show|reveal|flash))\b", re.I)
OPEN_COVER = re.compile(r"\b%s\b" % word_forms(OPEN), re.I)
PEEK_SHOW = re.compile(r"\b(?:flash(?:es|ing|ed)?|show(?:s|ing|ed)?|reveal(?:s|ing|ed)?|display(?:s|ing|ed)?|"
                       r"expos(?:es|ing|ed))\b", re.I)


def peek_how(part, at, plain):
    """How a sentence naming a layer (at `at`) shows it under a skirt or dress: 'lift' (she lifts the skirt), 'bend'
    (she bends over, in this sentence or, for a layer said to show, anywhere in the shot), 'show' (a verb before the
    layer: she flashes or shows it), 'peek' (it peeks out or shows on its own) or '' (it does not show)."""
    if PEEK_LIFT.search(part):
        return "lift"
    if PEEK_BEND.search(part):
        return "bend"
    if PEEK_SHOW.search(part[:at]):
        return "show"
    if PEEK.search(part):
        return "bend" if PEEK_BEND.search(plain) else "peek"
    return ""


def whose(plain, at, people, his=""):
    """Who the shot's text means at `at`: the last of `people` named before it that the possessive `his` fits ('her
    skirt' is never Jon's), else the only one it fits."""
    fits = [p for p in people if his not in ("her", "his") or p.word("possessive") == his]
    forms = name_forms(fits)
    named = [(m.start(), p) for p in fits for f in forms[p] for m in re.finditer(r"\b%s\b" % re.escape(f), plain[:at])]
    if named:
        return max(named, key=lambda x: x[0])[1]
    return fits[0] if len(fits) == 1 else None


def peek_owner(part, lift, named):
    """The possessive a showing sentence puts on the skirt it lifts ('pulls up her skirt') or on the layer it names
    ('flashes her diaper'), or ''."""
    m = (re.search(r"\b(her|his|their)\b", lift.group(0), re.I) if lift
         else re.search(r"\b(her|his|their)\s+(?:[\w-]+\s+){0,3}$", part[:named.start()], re.I))
    return m.group(1).lower() if m else ""


def peeked(person, status, text, people=()):
    """Layers under a skirt or dress that the shot shows with the skirt or dress kept on, as (layer, how), how as
    in peek_how. Lifting the skirt shows everything under it, named or not ('Mia pulls up her skirt'). Otherwise a
    sentence has to name the layer and show it: 'hopes nobody notices her diaper' does not, and a diaper, too thick to
    peek out on its own, shows only when she bends over or flashes it. Under pants or shorts a layer stays hidden,
    and so does a diaper under plastic pants (the plastic pants show in its place). The sentence has to be about
    this person, one of `people`, everyone in the shot (see whose)."""
    plain = masked(text)
    people = list(people) or [person]
    found = []
    shielded = any(w in UNDER_REGION and covers_part(w, "diaper") for w in worn(person, status))
    for layer in hidden_under(person, status):
        if not OPEN_COVER.search(layer.cover or "") or (shielded and DIAPER.search(layer.thing)):
            continue
        word = word_regex(layer.noun())
        for a, b in sentences(plain):
            part = plain[a:b]
            lift, named = PEEK_LIFT.search(part), word.search(part)
            if not (lift or named) or PEEK_HIDE.search(part):
                continue
            at = (lift or named).start()
            if whose(plain, a + at, people, peek_owner(part, lift, named)) is not person:
                continue
            how = peek_how(part, at, plain)
            if how and not (how == "peek" and DIAPER.search(layer.noun())):
                found.append((layer, how))
                break
    return found


def shown_layers(person, status):
    """Layers (underwear or 'X under Y') the person has on that nothing covers right now."""
    on, known = worn(person, status), worn(person, Status())
    return [l for l in layers(person) + added_layers(status) if thing_worn(l.thing, status)
            and not covered(l, on, known)]


def diapers(person, status):
    """The diapers the person has on right now, from character memory or put on during the story."""
    return [l for l in layers(person) + added_layers(status) if DIAPER.search(l.thing) and thing_worn(l.thing, status)]


def bared(person, status):
    """Underwear the person has on in plain view right now: nothing is worn over it ('white t-shirt, white diaper'),
    or the story took off what was ('Mia takes off her skirt'). The outfit never names underwear (see dress_part),
    so this is what keeps it in every shot it shows in. A chastity belt, and what is left on someone naked, are the
    state lines'."""
    if status.naked:
        return []
    return [l for l in shown_layers(person, status) if l.underwear and "chastity" not in l.noun()]


def off_garments(person, status):
    """Garments from the person's description (or put on later) that are off right now, in description order."""
    if status.naked:
        return []
    text = (person.description or "") + " " + " ".join(status.added)
    gone = [w for w in status.removed if names_any(text, [w])]
    gone = [w for w in gone if not any(o != w and re.search(r"\b%s\b" % re.escape(w), o) for o in gone)]
    return sorted(gone, key=lambda w: named_at(text, w))


def outfit_changed(status):
    return bool(status.removed or status.added or status.naked)


def revealed(person, start, end):
    """Underwear covered at the start of a shot that shows by its end because the clothes over it came off. What is
    left on someone who ends the shot naked is the state lines'."""
    if end.naked:
        return []
    on_start, on_end, known = worn(person, start), worn(person, end), worn(person, Status())
    out = []
    for l in layers(person) + added_layers(start):
        if thing_worn(l.thing, start) and thing_worn(l.thing, end) and covered(l, on_start, known) \
                and not covered(l, on_end, known):
            out.append(with_cover(l, on_start, [w for w in on_start if w not in on_end]))
    return out


def dress_part(sentence, status, on, known, plain_text):
    """One sentence of a person's description as it goes into their outfit right now. Underwear never does: a layer
    under clothes leaves only the clothes over it ('a diaper under her pink sundress' -> 'pink sundress'), and the
    shot's own lines name it where the shot shows it."""
    layer = hidden_layer(sentence)
    if layer is not None:
        if thing_worn(layer.thing, status) and not covered(layer, on, known):
            return "" if layer.underwear else "wearing " + layer.thing
        if not layer.garment or layer.garment not in on or layer.cover.lower() in WHOLE_OUTFIT \
                or names_any(plain_text, [layer.garment]):
            return ""
        if UNDERWEAR_WORD.search(layer.cover):
            cover = Layer(thing=layer.cover, cover="", garment="", underwear=True)
            return "" if covered(cover, on, known) else "wearing " + with_article(layer.cover)
        return layer.cover
    if UNDERWEAR_WORD.search(sentence):
        sentence = cut_underwear(sentence)
        if not sentence:
            return ""
    low = sentence.lower()
    if status.naked and GARMENT.search(low):
        return ""
    if names_any(low, status.removed):
        return ""
    return sentence


def dressed(person, status):
    """The person's outfit right now, for the prompt: what they have on, nothing that is off, and no underwear (see
    dress_part)."""
    on, known = worn(person, status), worn(person, Status())
    pieces = chunks(person.description)
    plain_text = " ".join(s for _, parts in pieces for s in parts if hidden_layer(s) is None)
    keep = []
    for piece, parts in pieces:
        if not any(layered(s) for s in parts):
            low = piece.lower()
            if status.naked and GARMENT.search(low):
                continue
            if names_any(low, status.removed):
                continue
            keep.append(piece)
            continue
        out = [t for t in (dress_part(s, status, on, known, plain_text) for s in parts) if t]
        for i in range(1, len(out)):
            if out[i - 1][-1:] in ".!?;":
                out[i] = out[i][:1].upper() + out[i][1:]
        if out:
            keep.append(" ".join(out))
    if not status.naked:
        keep += ["wearing " + a for a in status.added if not UNDERWEAR_WORD.search(a)]
    return ", ".join(keep)


class Reader:
    def __init__(self, cast, scene):
        self.cast = cast
        self.names = Names(cast.everyone)
        self.scene = scene
        self.last = {}
        self.last_clothes = []
        self.on_screen = []
        self.states = {p: Status() for p in cast.everyone}
        self.where = {}

    def movement(self, number, plain, refs, spans):
        """Each person's comings and goings in a shot, in order: (position, people, Move)."""
        found = []
        for a, b in spans:
            moves = []

            def add(m, kind, place, outdoors, source):
                who = movers(plain, refs, a, m.start())
                if who:
                    back = bool(re.search(r"\bback\b|\breturn", m.group(0), re.I))
                    moves.append([m.start(), m.end(), who, Move(kind, place, "", outdoors, source, back, number)])

            for m in INTO_PLACE.finditer(plain, a, b):
                place = room_name(m.group(1))
                add(m, "in", "" if BUILDING.search(place) else place, bool(BUILDING.search(place)), "")
            for m in COME_INSIDE.finditer(plain, a, b):
                inside = bool(m.group(1)) or bool(re.search(r"\b(?:inside|indoors)\b", m.group(0), re.I))
                add(m, "in", "", inside, room_name(m.group(1) or ""))
            for m in OUT_OF_PLACE.finditer(plain, a, b):
                place = room_name(m.group(1))
                add(m, "out", "" if BUILDING.search(place) else place, bool(BUILDING.search(place)), "")
            for m in GO_OUTSIDE.finditer(plain, a, b):
                add(m, "out", "", True, room_name(m.group(1) or ""))
            for d in DOOR_USED.finditer(plain, a, b):
                if moves:
                    nearest = min(moves, key=lambda mv: min(abs(d.start() - mv[1]), abs(mv[0] - d.end())))
                    nearest[3].door = nearest[3].door or next(g for g in d.groups() if g).strip().lower()
            found += [(mv[0], mv[2], mv[3]) for mv in moves]
        found.sort(key=lambda f: f[0])
        return found

    def target(self, text, refs, a, b, w, s, e, default):
        inner = [r for r in refs if s <= r.start < e and r.kind != "subject"]
        if inner:
            return inner[0].person
        before = [r for r in refs if a <= r.start and r.end <= s]
        after = [r for r in refs if e <= r.start < min(b, e + 45)]
        if before:
            r = before[-1]
            gap = text[r.end:s]
            owner = r.kind in ("possessive", "her") or text[r.end:r.end + 2] == "'s"
            if owner and POSS_GAP.match(gap):
                return r.person
            if r.kind in ("object", "her") and re.fullmatch(r"[\s,]*", gap):
                return r.person
        if after:
            r = after[0]
            if r.start - e <= 2 and r.kind in ("object", "her", "name"):
                return r.person
            if PREP_GAP.match(text[e:r.start]):
                return r.person
        window = [r for r in before if r.start >= w]
        if len(window) >= 2:
            return window[-1].person
        if len(window) == 1 and window[0].kind in ("object", "her"):
            return window[0].person
        subjects = [r for r in before if r.kind in ("name", "subject")]
        if subjects:
            return subjects[-1].person
        if default is not None:
            return default
        if after:
            return after[0].person
        return None

    def matches(self, text, a, b):
        part = text[a:b]
        found = []
        for name, pattern in (("gag", GAG), ("wrists", WRISTS), ("ankles", ANKLES), ("held", HELD), ("collar", COLLAR),
                              ("leash", LEASH), ("gear", GEAR_WORD), ("plainbelt", PLAIN_BELT), ("beltit", BELT_IT),
                              ("blindfold", BLINDFOLD), ("naked", NAKED),
                              ("dress", DRESS), ("off", CLOTHES_OFF), ("off", CLOTHES_DOWN), ("off", CLOTHES_OFF_AFTER),
                              ("off", CLOTHES_OUT_OF), ("off", CLOTHES_FALL), ("off", CLOTHES_HELPED),
                              ("off", CLOTHES_PASSIVE), ("off", CHAIN_OFF), ("offit", CLOTHES_IT_OFF),
                              ("stripto", STRIP_TO), ("nothingbut", NOTHING_BUT), ("offhers", CLOTHES_OFF_HERS),
                              ("same", SAME_AS), ("on", CLOTHES_ON), ("on", CHAIN_ON),
                              ("on", CLOTHES_BACK_ON), ("free", RELEASE),
                              ("everything", EVERYTHING)):
            for m in pattern.finditer(part):
                found.append((m.start() + a, m.end() + a, name, m))
        found.sort(key=lambda f: (f[0], -f[1]))
        return found

    def wearer(self, person, field_name, on, owned=False):
        """Who a leash, or a belt, collar, blindfold or gag coming off, is on: the person the words point at when they
        have it, or are its owner ('her gag'), else the only person who has one ('Jon removes the gag')."""
        if field_name == "leash" or (not on and field_name in ("belt", "collar", "blindfold", "gag")):
            if person is not None and (getattr(self.states[person], field_name) or (owned and not on)):
                return person
            wearing = [p for p in self.cast.everyone if getattr(self.states[p], field_name)]
            if field_name == "leash" and not wearing:
                wearing = [p for p in self.cast.everyone if self.states[p].collar]
            if len(wearing) == 1:
                return wearing[0]
        return person

    def group_of(self, text, refs, a, b, s, e, person, mt):
        """Everyone an action is about when it is about a group: 'Mia and Ava take off their shorts', 'They strip',
        'Both women are gagged', 'Jon gags Mia and Ava'. Empty when it is about one person ('her shorts')."""
        if person is None:
            return []
        near = [r for r in refs if a <= r.start < b]
        runs, spans = [], []
        for r in sorted(near, key=lambda r: r.start):
            if spans and (r.start == spans[-1][0] or JOINED.fullmatch(text[spans[-1][1]:r.start])):
                runs[-1].append(r)
                spans[-1] = (r.start, r.end)
            else:
                runs.append([r])
                spans.append((r.start, r.end))
        single = SINGLE_OWNER.search(mt) and not PLURAL_OWNER.search(mt)
        for run in runs:
            people = list(dict.fromkeys(r.person for r in run))
            if len(people) < 2 or person not in people:
                continue
            first, final = run[0], run[-1]
            if single:
                if first.start < s <= final.start < e and text[final.end:final.end + 2] == "'s":
                    return people
                continue
            if first.start >= s and final.end <= e:
                return people
            if final.end <= s and not any(r.kind in ("name", "subject") and final.end <= r.start and r.end <= s
                                          for r in near):
                return people
            if first.start >= e and (first.start - e <= 3 or PREP_GAP.match(text[e:first.start])):
                return people
        return []

    def wearer_of(self, person, word):
        """Whose clothes these are, when the text points at someone not wearing them: 'She takes off her shorts'
        right after Ava (in jeans) is named means Mia's shorts, when Mia is the only woman here wearing shorts."""
        if person is None or wears(person, self.states[person], word):
            return person
        others = [p for p in self.cast.everyone if p is not person and p.gender == person.gender
                  and wears(p, self.states[p], word)]
        return others[0] if len(others) == 1 else person

    def share(self, out, pending):
        """Copy what one match did to one person onto the rest of the group, and remember the last clothing change
        so 'Ava takes off hers' or 'Ava does the same' can repeat it."""
        if not pending:
            return
        n0, person, group = pending
        made = [ev for ev in out[n0:] if ev.person is person]
        clothes = [ev for ev in out[n0:] if ev.field in CLOTHES_FIELDS]
        for p in group:
            if p is not person:
                out += [Event(p, ev.field, ev.value, ev.action) for ev in made]
        if clothes:
            self.last_clothes = [(ev.field, ev.value, ev.action) for ev in clothes]
        pending.clear()

    def belted(self, person, events):
        """Is the person in a chastity belt at this point of the shot: from its start, or locked on earlier in it."""
        on = self.states[person].belt
        for ev in events:
            if ev.person is person and ev.field == "belt":
                on = bool(ev.value)
        return on

    def events(self, text, refs, a, b, default, holders, listing=False):
        """Restraints, clothes and nakedness put on or taken off in one sentence. A restraint word that names gear
        (GEAR_WORD) counts only as a verb done to someone or when the gear is worn or fitted (see gear_worn); in
        character memory (`listing`) gear that is listed is worn. A chastity belt goes on only from the words
        'chastity belt' or 'chastity device' (or 'it' when that is the last thing named in the sentence); a plain
        'belt' coming off unlocks one only on a person who is in one and wears no other belt."""
        out = []
        pending = []
        polarity, timing, seen = True, False, False
        state = self.states
        for s, e, name, m in self.matches(text, a, b):
            self.share(out, pending)
            mt = m.group(0)
            gear = name == "gear"
            if gear:
                name = m.lastgroup
            w = window_start(text, a, s)
            window = text[w:s]
            if ATTEMPT.search(window):
                continue
            undo = bool(UNDO.match(mt))
            off = undo or takes_off(window) or bool(OFF_AFTER.match(text[e:b]))
            if name == "blindfold" and re.search(r"\blift", window, re.I):
                off = True
            negated = bool(NEGATION.search(window))
            verb = gear and gear_verb(text, refs, window, e, b, mt)
            doing = "" if gear and not verb else mt
            if off or ON_VERB.search(window) or AUX.search(window) or not seen:
                polarity = not off
                timing = (not polarity and not negated) or (polarity and is_action(window, doing))
            seen = True
            on, action = polarity, timing
            if gear and name in GARMENT_GEAR and gear_part(text, a, s, e, b):
                continue
            if gear and on and not verb and not gear_worn(text, refs, w, s, e, b, listing):
                continue
            if name == "held":
                person = bound_person(text, refs, a, b, w, s, e, m, default)
            else:
                person = self.target(text, refs, a, b, w, s, e, default)
            group = [] if name == "leash" else self.group_of(text, refs, a, b, s, e, person, mt)
            if name in ("leash", "belt", "collar", "blindfold", "gag"):
                owned = bool(re.search(r"\b(?:her|his|their|[\w-]+'s)\s+(?:[\w-]+\s+){0,2}$", window, re.I))
                person = self.wearer(person, name, on, owned)
            if person is None:
                continue
            pending[:] = [len(out), person, group if person in group else []]
            context = text[w:min(b, e + 40)]
            if name == "gag":
                used = GAG_WITH.match(text, e, b)
                kind = gag_kind("%s %s" % (mt, used.group(1) if used else ""))
                out.append(Event(person, "gag", kind if on else None, action))
            elif name == "wrists":
                value = (binding_kind(context), wrist_place(text[s:min(b, e + 60)])) if on else None
                out.append(Event(person, "wrists", value, action))
            elif name == "ankles":
                out.append(Event(person, "ankles", binding_kind(context, True) if on else None, action))
            elif name == "held":
                value = ("the " + m.group(3).strip(), how_held(m.group(1))) if on else None
                out.append(Event(person, "held", value, action))
            elif name == "collar":
                if CLOTH_COLLAR.search(text[max(a, s - 30):min(b, e + 12)]):
                    continue
                out.append(Event(person, "collar", on, action))
            elif name == "leash":
                if not on:
                    out.append(Event(person, "leash", None, action))
                    continue
                tied = LEASH_TIED.search(text[a:b])
                if tied:
                    holder = "the " + tied.group(1).strip()
                elif LEASH_DROP.search(text[a:b]):
                    holder = "loose"
                else:
                    others = [r.person for r in refs if a <= r.start < b and r.person is not person
                              and r.kind in ("name", "subject", "possessive")]
                    holder = others[0].name if others else ""
                    if others:
                        holders[person] = others[0]
                out.append(Event(person, "leash", holder, action))
            elif name == "belt":
                out.append(Event(person, "belt", on, action))
            elif name == "plainbelt":
                if on or not self.belted(person, out) or "belt" in {singular(x) for x in worn(person, state[person])}:
                    continue
                out.append(Event(person, "belt", False, action))
            elif name == "beltit":
                if CHASTITY.search(antecedent(text, a, s)):
                    out.append(Event(person, "belt", True, True))
            elif name == "blindfold":
                out.append(Event(person, "blindfold", on, action))
            elif name == "naked":
                verb = re.match(r"(?:strip|undress)", mt, re.I) is not None
                out.append(Event(person, "naked", on, verb or action))
            elif name == "dress":
                out.append(Event(person, "dressed", True, True))
            elif name == "off":
                words = garment_words(next((g for g in m.groups() if g), "")) + listed_after(text, e, b)
                for word in dict.fromkeys(words):
                    out.append(Event(person if pending[2] else self.wearer_of(person, word), "removed", word, True))
            elif name == "offit":
                earlier = list(GARMENT_WORD.finditer(text, 0, s))
                if earlier:
                    word = singular(earlier[-1].group(0))
                    out.append(Event(person if pending[2] else self.wearer_of(person, word), "removed", word, True))
            elif name in ("stripto", "nothingbut"):
                kept = tuple(dict.fromkeys(garment_names(m.group(1)) + listed_after(text, e, b)))
                if kept:
                    who = person if pending[2] else self.wearer_of(person, kept[-1])
                    out.append(Event(who, "stripto", kept, name == "stripto" or "down to" in mt.lower()))
            elif name == "offhers":
                words = [v for f, v, _ in self.last_clothes if f == "removed"]
                if not words:
                    earlier = list(GARMENT_WORD.finditer(text, 0, s))
                    words = [singular(earlier[-1].group(0))] if earlier else []
                for word in words:
                    out.append(Event(person, "removed", word, True))
            elif name == "same":
                for field_name, value, act in self.last_clothes:
                    out.append(Event(person, field_name, value, act))
            elif name == "on":
                phrase = m.group(1).strip().lower().split()
                out.append(Event(person, "added", " ".join(phrase[:-1] + [singular(phrase[-1])]), True))
            elif name == "free":
                if SPECIFIC.match(text[e:b]):
                    continue
                out.append(Event(person, "free", None, True))
            elif name == "everything":
                out.append(Event(person, "everything", None, True))
        self.share(out, pending)
        return out

    def goes_in(self, text, refs, a, b, w, s, default):
        """Who 'in the cage' or 'into the crate' at `s` puts inside: the person named right before it with only words
        for being, staying, sitting, crawling and the like between ('Mia crawls into the crate', 'Jon locks her in the
        cage', 'Jon looks at Mia in the cage'), or the one the clause is about when nothing but such words comes
        before it ('Still in the cage, ...'). Nobody when something else stands between ('Mia digs in the crate',
        'lifts the puppy into the crate', 'a sharp pain in her rib cage')."""
        before = [r for r in refs if w <= r.start and r.end <= s]
        if before:
            r = before[-1]
            if r.kind == "possessive" or text.startswith("'s", r.end) or not ENCLOSED_GAP.fullmatch(text[r.end:s]):
                return None
            return r.person
        if not ENCLOSED_GAP.fullmatch(text[w:s]):
            return None
        return self.target(text, refs, a, b, w, s, s, default)

    def enclosure_events(self, text, refs, a, b, default):
        out = []
        part = text[a:b]
        for m in IN_PLACE.finditer(part):
            s, e = m.start() + a, m.end() + a
            w = window_start(text, a, s)
            window = text[w:s]
            if ATTEMPT.search(window) or NEGATION.search(window):
                continue
            place = enclosure_place(m.group(2))
            person = self.goes_in(text, refs, a, b, w, s, default)
            if person is None:
                continue
            action = m.group(1).lower() == "into" or is_action(window, "")
            out.append(Event(person, "inside", place, action))
        for m in CAGED.finditer(part):
            s = m.start() + a
            w = window_start(text, a, s)
            person = self.target(text, refs, a, b, w, s, m.end() + a, default)
            if person is not None:
                out.append(Event(person, "inside", "the cage", is_action(text[w:s], "caged")))
        for pattern in (OUT_PLACE, FROM_PLACE, LETS_OUT):
            for m in pattern.finditer(part):
                s, e = m.start() + a, m.end() + a
                w = window_start(text, a, s)
                if ATTEMPT.search(text[w:s]) or ATTEMPT.search(m.group(0)):
                    continue
                inner = [r for r in refs if s <= r.start < e and r.kind in ("object", "her", "name")]
                person = inner[0].person if inner else self.target(text, refs, a, b, w, s, s, default)
                if person is None:
                    continue
                out.append(Event(person, "inside", None, True))
        return out

    def pose_events(self, raw, text, refs, a, b, default, fresh=False):
        """Sitting, standing, lying and kneeling, with where ('sitting at the table'), so a pose carries from shot to
        shot until the story changes it. 'Sits down', 'stands up' and walking somewhere change the pose during the
        shot; 'sits at the table' is how someone already is, unless the shot carries on from one where they were
        posed differently (then they move into it). A pose word counts only when it belongs to a person ('the cup
        sits on the table' does not), and belongs to whoever is named right before it ('Mia sits on Jon's lap').
        Pose words are read in the story as written (`raw`, where 'Mia lies, "I didn't do it."' is speech, not lying
        down), never inside quotes. Someone who travels or turns up somewhere else ('Mia drives to work', 'Mia is at
        the office now') drops the pose they had."""
        found = []
        for kind, action, pattern in POSES:
            for m in pattern.finditer(raw, a, b):
                if text[m.start():m.end()] != m.group(0):
                    continue
                if not any(s < m.end() and m.start() < e for s, e, _, _, _ in found):
                    found.append((m.start(), m.end(), kind, action, m))
        for m in PLACE_CHANGE.finditer(text, a, b):
            if not any(s < m.end() and m.start() < e for s, e, _, _, _ in found):
                found.append((m.start(), m.end(), "", False, m))
        out = []
        for s, e, kind, action, m in sorted(found, key=lambda f: f[0]):
            if not kind:
                out += [Event(p, "pose", "", False) for p in movers(text, refs, a, s)]
                continue
            w = window_start(text, a, s)
            window = text[w:s]
            if ATTEMPT.search(window) or NEGATION.search(window):
                continue
            owners = [r for r in refs if w <= r.start and r.end <= s]
            if owners and not POSE_SUBJECT_GAP.match(text[owners[-1].end:s]):
                continue
            if not owners and not POSE_LEAD_ONLY.match(window):
                continue
            if owners:
                person = owners[-1].person
            else:
                subjects = [r for r in refs if a <= r.start and r.end <= s and r.kind in ("name", "subject")]
                person = subjects[-1].person if subjects else default
            if person is None:
                continue
            place = POSE_PLACE.match(text[e:b])
            where = place.group(1).strip() if place and (kind != "standing" or not action) else ""
            value = "%s %s" % (kind, where) if where else kind
            group = self.group_of(text, refs, a, b, s, e, person, m.group(0)) or [person]
            moves = not action and not fresh and bool(POSE_MOVES_INTO.match(m.group(0).strip()))
            for p in group:
                before = self.states[p].pose
                if not action and not where and before == kind:
                    out.append(Event(p, "pose", before, False))
                    continue
                out.append(Event(p, "pose", value, action or (moves and bool(before) and before != value)))
        return out

    def start_from(self, text, default, source, notes):
        """How people are at the start, from a character's memory description (`default` is that character; what it
        lists is worn) or from the anchor text (prose, like a story)."""
        plain = masked(text)
        refs = self.names.refs(plain, {}, sentences(text))
        found = []
        holders = {}
        for a, b in sentences(text):
            found += self.events(plain, refs, a, b, default, holders, default is not None)
            found += self.enclosure_events(plain, refs, a, b, default)
        for event in found:
            if event.value is None and event.field not in ("free", "everything"):
                continue
            self.states[event.person] = apply(self.states[event.person], event)
        described = {}
        for event in found:
            if event.value:
                described.setdefault(event.person, []).append(describe(event))
        for person, words in described.items():
            notes.append("%s starts %s (from %s)" % (person.name, ", ".join(dict.fromkeys(words)), source))

    def off_camera(self, text, refs, lines, spans):
        off = []
        for a, b in spans:
            for m in OFF_CAMERA.finditer(text, a, b):
                speakers = [l.speaker for l in lines if a <= l.start < b and l.speaker is not None]
                if speakers:
                    who = speakers[0]
                else:
                    before = [r for r in refs if a <= r.start < m.start()]
                    after = [r for r in refs if m.end() <= r.start < b]
                    who = before[-1].person if before else (after[0].person if after else None)
                if who is not None and who not in off:
                    off.append(who)
        return off

    def lines(self, text, plain, refs, spans, present):
        found = []
        for q in QUOTE.finditer(text):
            words = (q.group(1) if q.group(1) is not None else q.group(2)).strip()
            if not words or written_quote(text, q.start()):
                continue
            a = next((s for s, e in spans if s <= q.start() < e), 0)
            b = next((e for s, e in spans if s <= q.start() < e), len(text))
            previous = [l for l in found if l.end <= q.start() and l.end > a]
            seg = previous[-1].end if previous else a
            before = [r for r in refs if seg <= r.start < q.start() and r.kind in ("name", "subject")]
            after_end = next((x.start() for x in QUOTE.finditer(text, q.end())), b)
            after_end = min(after_end, b, q.end() + 60)
            after = [r for r in refs if q.end() <= r.start < after_end and r.kind in ("name", "subject")]
            speaker = None
            before_text = plain[seg:q.start()]
            said = list(SAY_WORD.finditer(plain, seg, q.start()))
            if before and said:
                speaker = clause_subject(plain, refs, seg, said[-1].start()) or before[0].person
            elif before and before_text.rstrip().endswith(":"):
                speaker = before[0].person
            elif after and SAY_WORD.search(plain[q.end():min(after_end, q.end() + 40)]):
                speaker = after[0].person
            elif before:
                speaker = before[0].person
            else:
                earlier = [r for r in refs if r.start < q.start() and r.kind in ("name", "subject")]
                if earlier:
                    speaker = earlier[-1].person
                elif len(present) == 1:
                    speaker = present[0]
            cries = [w for w in re.findall(r"[^\W\d_]+", words)]
            sound = bool(cries) and all(CRY.match(w) for w in cries)
            found.append(Line(words=words, speaker=speaker, start=q.start(), end=q.end(), sound=sound))
        return found

    def sounds(self, plain, refs):
        """Who makes each described sound: the person named right before the sound word ('Jon watches her moan' ->
        her), or else whoever the clause is about ('Mia lets out a soft moan' -> Mia)."""
        found = []
        spans = sentences(plain)
        for m in SOUNDS.finditer(plain):
            before = [r for r in refs if r.end <= m.start()]
            who = None
            if before:
                gap = plain[before[-1].end:m.start()]
                if len(re.findall(r"[\w']+", gap)) <= 3 and not BOUNDARY.search(gap):
                    who = before[-1].person
            if who is None:
                start = max([a for a, b in spans if a <= m.start()] or [0])
                who = clause_subject(plain, refs, start, m.start())
            if who is not None and who not in found:
                found.append(who)
        return found

    def outfit_from_story(self, plain, refs, spans):
        """Underwear the story itself says someone wears under their clothes ('Mia and Ava both wear thongs under
        their shorts', 'Under her shorts, Mia wears panties') joins that person's outfit, as if it were in character
        memory, so it stays hidden while covered and shows (and stays on) when the clothes over it come off."""
        for a, b in spans:
            part = plain[a:b]
            first = LAYER_FIRST.match(part.strip())
            verb = re.search(r"\b(?:wears?|wearing|has\s+on|have\s+on|has|have|had)\b", part)
            if first:
                layer = hidden_layer(part.strip())
                head = a
            elif verb:
                layer = hidden_layer(part[verb.end():].strip())
                head = a + verb.start()
            else:
                continue
            if layer is None or not layer.underwear or not layer.cover or "chastity" in layer.noun():
                continue
            near = [r for r in refs if a <= r.start < (head if not first else b)
                    and r.kind in ("name", "subject", "group")]
            runs = [run for run in runs_of(plain, near)] if near else []
            people = runs[-1] if runs and runs[-1] else []
            thing = with_article(re.sub(r"\b(both|each|all)\b\s*", "", layer.thing).strip())
            for p in people:
                noun = singular(thing.split()[-1])
                chunk = "wearing %s under %s %s" % (with_article(noun if len(people) > 1 else thing),
                                                     p.word("possessive"), bare_cover(layer.cover))
                if chunk not in (p.description or ""):
                    p.description = (p.description.rstrip(" ,.") + ", " if p.description else "") + chunk

    def read_shot(self, shot):
        """What happens in one shot and who is in it. Someone the shot names is in it, unless every mention is only
        talk or thought about them ('texts Ava', 'misses Jon'; see talked_about); people still on screen from the
        shot before stay unless the shot is fresh or a close-up. A fresh shot or one that opens with a jump in time
        ('The next morning, ...') starts with nobody's pose carried over. Someone who comes in joins whoever is
        already on screen; someone on screen who moves to another place takes the camera with them; someone who
        leaves ('leaves', 'Mia left', 'goes home'; not 'to her left') is gone from the next shot."""
        text = shot.text
        plain = masked(text)
        spans = sentences(text)
        refs = self.names.refs(plain, self.last, spans)
        self.outfit_from_story(plain, refs, spans)
        mentioned = []
        for r in refs:
            if r.person not in mentioned and not talked_about(plain, r):
                mentioned.append(r.person)
        if shot.fresh or TIME_JUMP.match(plain):
            self.states = {p: replace(s, pose="") for p, s in self.states.items()}
        start = dict(self.states)
        if not shot.fresh:
            for p in self.cast.everyone:
                if (start[p].inside or start[p].held) and p not in mentioned:
                    mentioned.append(p)
        default = mentioned[0] if len(mentioned) == 1 else None
        holders = {}
        events = []
        for a, b in spans:
            events += self.events(plain, refs, a, b, default, holders)
            events += self.enclosure_events(plain, refs, a, b, default)
            events += self.pose_events(text, plain, refs, a, b, default, shot.fresh)
        opened = bool(DOOR.search(plain))
        notes = []
        for event in events:
            if not event.action:
                start[event.person] = apply(start[event.person], event)
        end = dict(start)
        for event in events:
            if event.action:
                if event.field == "inside" and event.value is None and not end[event.person].inside:
                    continue
                end[event.person] = apply(end[event.person], event)
        for p in self.cast.everyone:
            loosened = (start[p].wrists and not end[p].wrists) or (start[p].ankles and not end[p].ankles)
            if end[p].held and loosened:
                end[p] = replace(end[p], held="", held_how="")
        for p in self.cast.everyone:
            if (start[p].inside or end[p].inside) and p not in mentioned and not shot.fresh:
                mentioned.append(p)
        lines = self.lines(text, plain, refs, spans, mentioned)
        for a, b in spans:
            if any(a <= line.start < b for line in lines):
                continue
            said = REPORTED.search(plain, a, b)
            if said is None or re.match(r"\s+(?:nothing|not\s+a\s+word|no\s+words?)\b", plain[said.end():b], re.I) \
                    or re.search(r"(?:\b(?:not|never|without)\s+(?:\w+\s+)?|n't\s+)$", plain[a:said.start()], re.I):
                continue
            notes.append("shot %d: \"%s\" asks for speech without saying the words, so H3 has to make them up "
                         "(often out of the prompt itself) and the voice check takes them out; put the exact words in "
                         "quotes to have them said" % (shot.number, short(text[a:b].strip(), 60)))
        off = self.off_camera(plain, refs, lines, spans)
        present = [p for p in mentioned if p not in off]
        close_up = shot.view == "close" or close_up_at(plain, refs) is not None
        if not shot.fresh and not close_up:
            present += [p for p in self.on_screen if p not in present and p not in off]
        for line in lines:
            if line.speaker is None and lines and not line.sound:
                notes.append("shot %d: could not tell who says \"%s\"" % (shot.number, short(line.words)))
            who = line.speaker
            if who is not None and start[who].gag and end[who].gag:
                line.muffled = True
        items = items_named(text, self.cast.things, present)
        self.states = end
        moves = []
        went_in, went_out = [], []
        for _, who, move in self.movement(shot.number, plain, refs, spans):
            for p in who:
                line = door_line(p, self.where.get(p), move, shot)
                if line and line not in moves:
                    moves.append(line)
                self.where[p] = move
                (went_in if move.kind == "in" else went_out).append(p)
        for m in LEAVES.finditer(plain):
            a = max([s for s, _ in spans if s <= m.start()] or [0])
            if m.group("past"):
                said = [r for r in refs if a <= r.start and r.end <= m.start() and r.kind in ("name", "subject")]
                if not said or not LEFT_GAP.fullmatch(plain[said[-1].end:m.start()]):
                    continue
            went_out += movers(plain, refs, a, m.start())
        close, close_on = framing(plain, refs, shot.view, present)
        moved_on = [] if shot.fresh else [p for p in went_in if p in self.on_screen]
        if moved_on:
            self.on_screen = went_in
        elif close and not went_out:
            self.on_screen = [p for p in self.on_screen if p not in went_out] or present
        else:
            self.on_screen = [p for p in present if p not in went_out]
        return Facts(close=close, close_on=close_on,shot=shot, present=present, off=off, lines=lines, items=items, start=start, end=end,
                     opened=opened, view=shot.view, sounds=self.sounds(plain, refs), notes=notes, moves=moves)


def close_up_at(plain, refs):
    """The words that make a shot a close-up: framing words ('close-up of her', 'her face fills the frame') or the
    camera moving in ('the camera zooms in on Ava', 'the camera focuses on Mia'), but not a person doing it ('Mia
    focuses on her homework', 'Mia zooms in on the photo'). None when there are none."""
    found = [m for m in (CLOSE_UP.search(plain),) if m is not None]
    for m in CAMERA_IN.finditer(plain):
        doer = [r for r in refs if r.end <= m.start() and r.kind in ("name", "subject")]
        if not (doer and re.fullmatch(r"\s+(?:\w+ly\s+)?", plain[doer[-1].end:m.start()])):
            found.append(m)
    return min(found, key=lambda m: m.start()) if found else None


def framing(plain, refs, view, present):
    """Is this shot a close-up, and of whom? From a [close-up] tag or the words (see close_up_at). The person is the
    first one named after those words, else the only person in the shot."""
    m = close_up_at(plain, refs)
    if m is None and view != "close":
        return False, None
    if m is not None:
        end = next((b for a, b in sentences(plain) if a <= m.start() < b), len(plain))
        after = [r for r in refs if m.start() <= r.start < end]
        if after:
            return True, after[0].person
    return True, present[0] if len(present) == 1 else None


def room_name(phrase):
    phrase = (phrase or "").strip().lower()
    m = ROOM_END.search(phrase) or OUTDOORS_END.search(phrase)
    return m.group(0).lower() if m else phrase


def movers(plain, refs, start, verb):
    """Who makes a move: the people named right before the verb, in the same clause ('Mia and Jon walk into...'),
    else whoever the clause is about ('Ava kisses Mia goodbye and leaves' -> Ava)."""
    near = [r for r in refs if start <= r.start and r.end <= verb and r.kind in ("name", "subject")]
    gap = plain[near[-1].end:verb] if near else ""
    if near and len(re.findall(r"[\w']+", gap)) <= 2 and not BOUNDARY.search(gap):
        group = [near[-1]]
        for r in reversed(near[:-1]):
            if re.fullmatch(r"\s*(?:,|and|,\s*and)\s*", plain[r.end:group[0].start]):
                group.insert(0, r)
            else:
                break
        return list(dict.fromkeys(r.person for r in group))
    who = clause_subject(plain, refs, start, verb)
    return [who] if who is not None else []


def door_used(p, prev):
    """How to name the door a person last went through."""
    if prev.door:
        return prev.door if prev.door.startswith(("the ", "a ")) else "the " + prev.door
    she = p.word("subject")
    if prev.kind == "in" and prev.outdoors:
        source = " from the %s" % prev.source if prev.source and prev.source not in WEATHER else " from outside"
        return "the door %s came in by%s" % (she, source)
    if prev.kind == "in" and prev.place:
        return "the door %s came into the %s by" % (she, prev.place)
    if prev.kind == "out" and prev.outdoors:
        return "the door %s went out by" % she
    if prev.kind == "out" and prev.place:
        return "the %s door %s left by" % (prev.place, she)
    return "the door %s came through" % she


def door_line(p, prev, move, shot):
    """When someone goes into a new place, they come through a different door from the one they last used, never back
    through it (a person who came in from the garden reaches the living room from inside the house). Nothing to say
    when the story names the door they use, or when they come in from outside after being outside."""
    if move.kind != "in" or prev is None or move.back or move.door:
        return ""
    if move.place and move.place == prev.place:
        return ""
    if move.outdoors and prev.outdoors:
        return ""
    used = door_used(p, prev)
    where = "the %s" % move.place if move.place else "the room"
    if prev.kind == "in" and prev.outdoors and not move.outdoors:
        text = ("%s is already indoors: %s comes into %s from inside, through an inside doorway, not through %s."
                % (p.name, p.word("subject"), where, used))
    elif move.outdoors:
        text = "%s comes in through a different door from %s." % (p.name, used)
    else:
        text = "%s comes into %s through its own doorway, a different door from %s." % (p.name, where, used)
    if prev.shot >= shot.number - 1 and not shot.fresh:
        text += " %s stays shut behind %s." % (used[0].upper() + used[1:], p.word("object"))
    return text


def clause_subject(plain, refs, start, verb):
    """Who does the saying: the person named right before the say verb ('Mia hears Jon shout' -> Jon), else the first
    person named in the clause holding it ('Jon laughs while Mia quietly says' -> Mia); a clause that starts with
    'who' is about the person named right before 'who' ('Mia says to Ava, who replies' -> Ava); when the clause names
    nobody, the nearest clause before it ('Mia turns to Jon and says' -> Mia)."""
    near = [r for r in refs if start <= r.start and r.end <= verb and r.kind in ("name", "subject")]
    if near and re.fullmatch(r"\s+(?:\w+ly\s+)?", plain[near[-1].end:verb]):
        return near[-1].person
    cuts = [start] + [m.end() for m in BOUNDARY.finditer(plain, start, verb)]
    ends = cuts[1:] + [verb]
    for a, b in reversed(list(zip(cuts, ends))):
        if re.match(r"\s*who\b", plain[a:b], re.I):
            owners = [r for r in refs if start <= r.start and r.end <= a and r.kind != "possessive"]
            if owners:
                return owners[-1].person
        named = [r for r in refs if a <= r.start < b and r.kind in ("name", "subject")
                 and not AFTER_PREPOSITION.search(plain[max(a, r.start - 12):r.start])]
        if named:
            return named[0].person
    return None


def short(text, size=40):
    return text if len(text) <= size else text[:size - 3].rstrip() + "..."


def describe(event):
    f, v = event.field, event.value
    if f == "gag":
        return "gagged (%s)" % v if v != "gag" else "gagged"
    if f == "wrists":
        return "with wrists in %s" % (v[0] or "rope")
    if f == "ankles":
        return "with ankles in %s" % v
    if f == "held":
        return "%s to %s" % (v[1], v[0])
    if f == "collar":
        return "in a collar"
    if f == "leash":
        return "on a leash"
    if f == "belt":
        return "in a chastity belt"
    if f == "blindfold":
        return "blindfolded"
    if f == "naked":
        return "naked"
    if f == "inside":
        return "inside %s" % v
    if f == "stripto":
        return "wearing only %s" % " and ".join(v)
    return f


def singular(word):
    """A garment word as the garment table names it: 'shirts' -> 'shirt', 'dresses' -> 'dress', 'nappies' -> 'nappy',
    'T shirt' -> 't-shirt'; garment names that are plural already ('shorts', 'jeans') stay. Any other word comes
    back lowercased."""
    word = word.lower()
    for cut, add in (("", ""), ("ies", "y"), ("es", ""), ("s", "")):
        if word.endswith(cut):
            name = CANON.get(joint_free(word[:len(word) - len(cut)] + add))
            if name:
                return name
    return word


def garment_words(phrase):
    """The garments a phrase names that can be taken off (see TAKEN_OFF_FORMS)."""
    return [singular(m.group(0)) for m in GARMENT_WORD.finditer(phrase or "")]


def garment_kind(phrase):
    """The kind GARMENTS gives the last garment a phrase names ('skirt', 'dress', 'robe', 'top'...), or ''."""
    names = [singular(m.group(0)) for m in COVER_WORD.finditer(phrase or "")]
    return KIND.get(names[-1], "") if names else ""


def garment_names(phrase):
    """Every garment and piece of underwear a phrase names, a chastity belt too."""
    return [singular(m.group(0)) for m in ANY_GARMENT.finditer(phrase or "")]


def listed_after(text, pos, end):
    """The garments listed straight after the one a match ends on, up to `end`: ', skirt and shoes' in 'takes off
    her shirt, skirt and shoes', ' and a t-shirt' in 'wearing only a diaper and a t-shirt'."""
    words = []
    chained = CLOTHES_CHAIN.match(text, pos, end)
    while chained:
        words += garment_words(chained.group(1))
        pos = chained.end()
        chained = CLOTHES_CHAIN.match(text, pos, end)
    return words


def items_named(text, things, present):
    """The character memory things a shot names, by name or by its last word ('phone' for 'black phone'). A thing
    someone owns comes only when its owner is in the shot, so Jon's phone stays out of a shot where Mia checks hers."""
    low = masked(text).lower()
    found = []
    for t in things:
        if t.owner is not None and t.owner not in present:
            continue
        words = t.name.lower().split()
        forms = {t.name.lower(), words[-1]} if words else set()
        if any(re.search(r"\b%ss?\b" % re.escape(f), low) for f in forms):
            found.append(t)
    return found


def read(prompt, anchor, cast):
    notes = list(cast.notes)
    prompt = double_quoted(name_tags(prompt, cast, notes))
    anchor = name_tags(anchor, cast, notes)
    shots = split_shots(prompt, notes)
    scene = clean_scene(anchor, notes)
    reader = Reader(cast, scene)
    for person in cast.everyone:
        reader.start_from(person.description, person, "character memory", notes)
    if scene:
        reader.start_from(scene, None, "the anchor", notes)
    facts = [reader.read_shot(shot) for shot in shots]
    for fact in facts:
        notes.extend(fact.notes)
    return Plan(shots=shots, scene=scene, facts=facts, notes=notes)
