"""Synthetic errors of the kind Spanish speakers make in English, applied to clean sentences.

Each rule takes a spaCy-parsed sentence and returns it with one error, or None when the rule doesn't
apply. The rules follow transfer from Spanish (and a few common over-generalisations), most of them
errors the rule-based checker in pipeline.py also explains:

  subject_drop        "Is raining."                    Spanish drops subject pronouns (llueve, es)
  third_person        "She work." / "They works."      the -s, missed or over-applied
  article_profession  "She is teacher."                es profesora
  article_generic     "The life is hard." "I like the music."   la vida, me gusta la música
  age_have            "I have twenty years."           tengo veinte años
  preposition         "depend of", "married with", "arrive to", "in Monday", "explain me the..."
  double_negative     "I don't know nothing."          no sé nada
  gerund_infinitive   "I enjoy to swim." "before go"   infinitive where English wants -ing
  question_no_do      "Where you live?"                Spanish questions have no auxiliary
  uncountable_plural  "informations", "advices"        countable in Spanish (informaciones, consejos)
  very_much_order     "I like very much coffee."       me gusta mucho el café
  double_comparative  "more big", "more better"        más grande
  make_do             "make my homework", "do a mistake"   hacer covers both
  possessive_gender   "She shook his head."            su: the owner's gender is lost
  people_singular     "People is friendly."            la gente es
  adjective_order     "a car red"                      un coche rojo
  be_agree            "I am agree."                    estoy de acuerdo
  ed_ing              "The film was bored." "I'm interesting in art."   aburrido covers both
  stative_progressive "I am knowing the answer."       over-using the continuous
  want_that           "I want that you come."          quiero que vengas
  since_present       "I live here since three years." vivo aquí desde hace tres años
  say_tell            "She said me the truth."         me dijo
  for_purpose         "I came here for learn."         vine para aprender
  comparative_that    "She is taller that her brother."   más alta que

A sentence gets one error at most, so every corrupted sentence has a clean twin that differs in one
place (a minimal pair), which is what teaches a classifier where errors are.

Every output has to be wrong out of context, or the classifier learns to flag good English. So some
rules apply only where the error is certain: possessive_gender only where the possessive must mean the
subject ("her own", "shook her head"; "He visited her uncle" is fine English), ed_ing only on things or
before the preposition that needs -ed ("I am boring" is grammatical), question_no_do only in wh-questions
("You like it?" is normal spoken English), double_negative only inside the negated clause.
"""
import random
import re

# ---- editing helpers (spaCy tokens keep their trailing whitespace) -----------------------------------


def _join(doc, start, end=None):
    return "".join(t.text_with_ws for t in doc[start:end])


def replace(doc, i, new):
    return _join(doc, 0, i) + new + doc[i].whitespace_ + _join(doc, i + 1)


def delete(doc, i):
    return _join(doc, 0, i) + _join(doc, i + 1)


def insert(doc, i, text):
    return _join(doc, 0, i) + text + _join(doc, i)


def cap(s):
    return s[:1].upper() + s[1:]


def add_s(verb):
    v = verb.lower()
    if v == "have":
        return verb[0] + "as"   # has, Has
    if re.search(r"(s|sh|ch|x|z|o)$", v):
        return verb + "es"
    if re.search(r"[^aeiou]y$", v):
        return verb[:-1] + "ies"
    return verb + "s"


def subject_of(tok):
    return next((c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")), None)


def third_singular(subj):
    if subj is None:
        return False
    if subj.lower_ in ("he", "she", "it", "this", "that", "everyone", "everybody", "nobody", "someone"):
        return True
    return subj.tag_ in ("NN", "NNP") and not any(c.dep_ == "cc" for c in subj.children)


# ---- the rules ---------------------------------------------------------------------------------------


def subject_drop(doc):
    if len(doc) > 3 and doc[0].lower_ in ("it", "there") and doc[1].lemma_ == "be" and doc[1].tag_ in ("VBZ", "VBD", "VBP"):
        word = {"'s": "is", "'re": "are"}.get(doc[1].lower_, doc[1].lower_)
        return cap(word) + doc[1].whitespace_ + _join(doc, 2)


def third_person(doc):
    for t in doc:
        if t.lemma_ in ("be", "have", "do") or not t.text.isalpha():
            continue
        if t.tag_ == "VBZ" and t.dep_ in ("ROOT", "conj", "ccomp") and third_singular(subject_of(t)):
            return replace(doc, t.i, t.lemma_)
        subj = subject_of(t)
        if t.tag_ == "VBP" and t.dep_ == "ROOT" and subj is not None and subj.lower_ in ("they", "we", "you"):
            return replace(doc, t.i, add_s(t.text))


def article_profession(doc):
    for t in doc[:-2]:
        nxt, noun = doc[t.i + 1], doc[t.i + 2]
        if t.lemma_ == "be" and nxt.lower_ in ("a", "an") and noun.tag_ == "NN" and noun.dep_ == "attr" \
                and noun.lower_ != "part":   # "It has been part of my life" is fine English
            return delete(doc, t.i + 1)


# Abstract nouns that take no article when they mean the thing in general. "The people", "the music",
# "the coffee" or "the cold" can mean particular ones ("You should not keep the people waiting", "I
# like the music here"), which is good English, so they aren't on the list.
GENERIC = set("""life love nature happiness friendship freedom society politics mathematics education health
success history science religion""".split())


def article_generic(doc):
    for t in doc:
        if t.tag_ not in ("NN", "NNS") or any(c.dep_ in ("det", "poss", "nummod", "amod", "compound", "prep", "relcl", "acl") for c in t.children):
            continue
        liked = t.dep_ == "dobj" and t.head.lemma_ in ("like", "love", "hate", "prefer", "enjoy")
        if (t.dep_ == "nsubj" or liked) and t.lemma_.lower() in GENERIC:
            if t.i == 0:
                return "The " + t.text.lower() + t.whitespace_ + _join(doc, 1)
            return insert(doc, t.i, "the ")


NUMBER_WORD = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ]\w+)?"


def age_have(doc):
    # any subject: "My brother has twenty years", "The house has 100 years" (la casa tiene cien años)
    m = re.search(rf"\b(\w+)( am|'m| is|'s| are|'re) ({NUMBER_WORD}) years old\b", doc.text)
    if m:
        verb = "has" if m.group(2) in (" is", "'s") else "have"
        return doc.text[:m.start()] + f"{m.group(1)} {verb} {m.group(3)} years" + doc.text[m.end():]


DAYS = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
PREPOSITIONS = [
    (r"\bdepend(s|ed|ing)? on\b", r"depend\1 of"),
    (r"\bmarried to\b", "married with"),
    (r"\b(think|thinks|thinking|thought) (?:of|about) (you|him|her|it|them|me|us)\b", r"\1 in \2"),
    (r"\bdream(s|ed|t|ing)? (?:of|about)\b", r"dream\1 with"),
    (r"\barriv(e|es|ed|ing) (?:in|at)\b", r"arriv\1 to"),
    (r"\binterested in\b", "interested on"),
    (r"\bgood at\b", "good in"),
    (r"\bin love with\b", "in love of"),
    (r"\bconsist(s|ed)? of\b", r"consist\1 in"),
    (rf"\bon ({DAYS})\b", r"in \1"),
    (r"\bat night\b", "in the night"),
    (r"\b(?:at|on) the weekend\b", "in the weekend"),
    (r"\bexplain(s|ed)? (it|this|that|the \w+) to (me|him|her|us|them)\b", r"explain\1 \3 \2"),
    (r"\blisten(s|ed|ing)? to\b", r"listen\1"),
    (r"\bwait(s|ed|ing)? for\b", r"wait\1"),
    (r"\bask(s|ed|ing)? for\b", r"ask\1"),
    (r"\b(go|goes|going|went|come|came|comes) home\b", r"\1 to home"),
]


def preposition(doc):
    options = [(p, r) for p, r in PREPOSITIONS if re.search(p, doc.text)]
    if options:
        p, r = random.choice(options)
        return re.sub(p, r, doc.text, count=1)


NEGATIVE = {"anything": "nothing", "anybody": "nobody", "anyone": "no one", "any": "no", "anywhere": "nowhere", "ever": "never"}


def _in_subclause(tok, top) -> bool:
    """Whether tok sits in a clause of its own below top ("I couldn't understand why any company would
    do that": "any" belongs to the why-clause, and "why no company would" is fine English)."""
    while tok.i != top.i and tok.head.i != tok.i:   # compare positions: spaCy makes a new Token object on every access
        if tok.dep_ == "relcl" or (tok.dep_ in ("ccomp", "advcl", "acl", "csubj") and any(
                c.dep_ == "mark" or c.tag_ in ("WRB", "WP", "WDT") for c in tok.children)):
            return True   # "Don't let anybody see you" has no "that" or wh-word: one clause
        tok = tok.head
    return False


def double_negative(doc):
    neg = next((t for t in doc if t.dep_ == "neg" or t.lower_ == "never"), None)
    if neg is None:
        return None
    clause = set(neg.head.subtree)   # "for the one who doesn't, any explanation is..." stays as it is
    for t in doc[neg.i + 1:]:
        if t not in clause or _in_subclause(t, neg.head):
            continue
        if t.lower_ in NEGATIVE and t.dep_ != "advmod" or t.lower_ in ("anything", "anybody", "anyone", "anywhere"):
            word = NEGATIVE[t.lower_]
            return replace(doc, t.i, cap(word) if t.text[0].isupper() else word)


GERUND_VERBS = {"enjoy", "finish", "avoid", "mind", "keep", "practise", "practice", "suggest", "consider", "miss", "imagine", "quit", "stop"}


def gerund_infinitive(doc):
    for t in doc[:-1]:
        nxt = doc[t.i + 1]
        if t.lemma_ in GERUND_VERBS and nxt.tag_ == "VBG":
            return replace(doc, nxt.i, "to " + nxt.lemma_)
    for t in doc:
        if t.tag_ == "VBG" and t.dep_ == "pcomp" and t.head.lower_ in ("before", "after", "without", "about", "of", "in"):
            return replace(doc, t.i, t.lemma_)


def question_no_do(doc):
    # Only wh-questions: "Where you live?" is wrong, "You like coffee?" is normal spoken English.
    if not doc.text.rstrip().endswith("?") or doc[0].tag_ not in ("WP", "WRB", "WDT", "WP$"):
        return None
    for t in doc[:-2]:
        if t.lower_ in ("do", "does", "did") and t.dep_ == "aux" and doc[t.i + 1].dep_ == "nsubj" and doc[t.i + 1].tag_ in ("PRP", "NNP", "NN"):
            verb = t.head
            if t.lower_ == "does" and verb.tag_ == "VB":
                text = replace(doc, verb.i, add_s(verb.text))
                doc_text = text
            else:
                doc_text = doc.text
            # delete the auxiliary from the (possibly edited) text by character offset
            start, end = t.idx, t.idx + len(t.text_with_ws)
            out = doc_text[:start] + doc_text[end:]
            return cap(out) if t.i == 0 else out


UNCOUNTABLE = {"information": "informations", "advice": "advices", "furniture": "furnitures", "homework": "homeworks",
               "luggage": "luggages", "baggage": "baggages", "equipment": "equipments", "research": "researches",
               "knowledge": "knowledges", "traffic": "traffics", "evidence": "evidences", "progress": "progresses",
               "news": "new"}


def uncountable_plural(doc):
    for t in doc:
        if t.lower_ in UNCOUNTABLE and t.tag_ == "NN" and t.lower_ != "news":
            word = UNCOUNTABLE[t.lower_]
            return replace(doc, t.i, cap(word) if t.text[0].isupper() else word)


def very_much_order(doc):
    m = re.search(r"\b(like|likes|liked|love|loves|loved|enjoy|enjoys|enjoyed|hate|hates|hated) ([\w' ]+?) very much\b", doc.text)
    if m and len(m.group(2).split()) <= 4:
        return doc.text[:m.start()] + f"{m.group(1)} very much {m.group(2)}" + doc.text[m.end():]


IRREGULAR_COMPARATIVE = {"better": "more good", "worse": "more bad"}


def double_comparative(doc):
    for t in doc:
        if t.tag_ in ("JJR", "RBR") and t.lower_ in IRREGULAR_COMPARATIVE:
            return replace(doc, t.i, random.choice([IRREGULAR_COMPARATIVE[t.lower_], "more " + t.lower_]))
        if t.tag_ == "JJR" and t.lower_.endswith("er") and t.lemma_.lower() != t.lower_ and len(t.lemma_) > 2:
            return replace(doc, t.i, "more " + t.lemma_.lower())


DO_NOUNS = {"homework", "housework", "exercise", "dishes", "shopping", "favour", "favor", "laundry", "job", "best"}
MAKE_NOUNS = {"mistake", "decision", "noise", "money", "friend", "plan", "effort", "sense", "call", "appointment", "cake", "dinner", "breakfast", "lunch", "bed", "progress", "choice", "promise", "suggestion"}
FORMS = {"do": "make", "does": "makes", "did": "made", "done": "made", "doing": "making",
         "make": "do", "makes": "does", "made": "did", "making": "doing"}


def make_do(doc):
    for t in doc:
        objs = [c for c in t.children if c.dep_ == "dobj"]
        if not objs or t.lower_ not in FORMS or t.dep_ == "aux":
            continue
        lemma = objs[0].lemma_.lower()
        if (t.lemma_ == "do" and lemma in DO_NOUNS) or (t.lemma_ == "make" and lemma in MAKE_NOUNS):
            word = FORMS[t.lower_]
            if t.lemma_ == "make" and t.lower_ == "made":   # made: did (past) or done (participle)
                word = "done" if any(c.dep_ == "aux" for c in t.children) else "did"
            return replace(doc, t.i, cap(word) if t.text[0].isupper() else word)


FEMALE = {"mother", "mum", "mom", "sister", "wife", "daughter", "girl", "woman", "aunt", "grandmother", "girlfriend", "she", "queen", "niece", "lady", "actress", "mary"}
MALE = {"father", "dad", "brother", "husband", "son", "boy", "man", "uncle", "grandfather", "boyfriend", "he", "king", "nephew", "actor", "tom", "john", "ken"}


# Phrases whose possessive can only mean the subject: "She shook her head", "He changed his mind".
OWN_POSSESSIVE = {"head": {"shake", "nod", "scratch"}, "mind": {"change", "make", "lose"}, "temper": {"lose", "keep"},
                  "best": {"do", "try"}, "teeth": {"brush"}, "breath": {"hold", "catch"}, "shoulders": {"shrug"},
                  "eyes": {"close", "shut", "roll", "rub"}, "word": {"keep", "break"}, "promise": {"keep", "break"},
                  "way": {"make", "lose"}}


def possessive_gender(doc):
    """"Her own" or a fixed phrase, with a subject whose gender is known. "He visited her uncle" is
    good English (her can be someone else), so a bare his/her is never swapped."""
    for t in doc[:-1]:
        if t.tag_ != "PRP$" or t.lower_ not in ("his", "her"):
            continue
        noun = t.head
        own = doc[t.i + 1].lower_ == "own"
        verb = noun.head if noun.dep_ in ("dobj", "pobj") else None
        if verb is not None and verb.dep_ == "prep":   # "make up her mind", "made her way"
            verb = verb.head
        fixed = verb is not None and verb.lemma_ in OWN_POSSESSIVE.get(noun.lower_, ())
        if not (own or fixed):
            continue
        head = verb if verb is not None else noun.head
        for _ in range(4):   # "Tom is old enough to make his own decisions": up from make to is
            if subject_of(head) is not None or head.dep_ == "ROOT":
                break
            head = head.head
        subj = subject_of(head) if head is not None else None
        if subj is None:
            continue
        if t.lower_ == "her" and subj.lower_ in FEMALE:
            return replace(doc, t.i, "his")
        if t.lower_ == "his" and subj.lower_ in MALE:
            return replace(doc, t.i, "her")


def people_singular(doc):
    m = re.search(r"\b([Pp]eople) (are|were|have|don't|do)\b", doc.text)
    if m:
        verb = {"are": "is", "were": "was", "have": "has", "don't": "doesn't", "do": "does"}[m.group(2)]
        return doc.text[:m.start()] + f"{m.group(1)} {verb}" + doc.text[m.end():]


ORDER_ADJ = set("""red blue green black white yellow orange purple pink brown grey gray spanish english french italian
german american mexican chinese japanese british russian new old big small beautiful expensive cheap""".split())


def adjective_order(doc):
    for t in doc[:-2]:
        adj, noun = doc[t.i + 1], doc[t.i + 2]
        if t.dep_ == "det" and adj.lower_ in ORDER_ADJ and adj.tag_ == "JJ" and noun.tag_ in ("NN", "NNS") and noun.i == t.head.i:
            return _join(doc, 0, t.i + 1) + noun.text + " " + adj.text + noun.whitespace_ + _join(doc, noun.i + 1)


def be_agree(doc):
    m = re.search(r"\b(I|We|we|They|they|You|you|He|he|She|she) (agree|agrees|disagree|disagrees)\b", doc.text)
    before = doc.text[:m.start()].split()[-1:] if m else []
    if m and not (before and before[0].lower() in ("do", "does", "did", "will", "would", "can", "could", "should", "might", "may", "must")):
        # not "Do you agree?" ("Do you are agree" is wrong, but not a mistake learners make)
        be = {"i": "am", "he": "is", "she": "is"}.get(m.group(1).lower(), "are")
        verb = m.group(2).rstrip("s") if m.group(2).endswith("ees") else m.group(2)
        return doc.text[:m.start()] + f"{m.group(1)} {be} {verb}" + doc.text[m.end():]


ED_ING = {"interesting": "interested", "boring": "bored", "exciting": "excited", "tiring": "tired",
          "surprising": "surprised", "embarrassing": "embarrassed", "frightening": "frightened",
          "confusing": "confused", "disappointing": "disappointed", "relaxing": "relaxed", "amazing": "amazed"}
ED_ING.update({v: k for k, v in list(ED_ING.items())})


# -ed before the preposition it takes: "interested in" makes "interesting in", which is wrong whoever the
# subject is. "Tired of" is left out ("tiring of" is a verb), and so is "amazed at" ("amazing at maths").
ED_BEFORE = {"interested": {"in"}, "bored": {"with", "of"}, "excited": {"about"}, "frightened": {"of"},
             "surprised": {"at"}, "disappointed": {"with", "in"}, "confused": {"about"}, "embarrassed": {"about"}}
# Nouns an -ed adjective can describe ("a surprised look", "a bored dog"), and people.
FEELERS = set("""look looks expression face faces voice eyes smile tone glance crowd audience fans public class team
dog dogs cat cats animal animals horse child children kid kids people person man men woman women boy boys girl girls
student students teacher teachers friend friends guy guys family everyone everybody someone nobody""".split())


def ed_ing(doc):
    """-ing for -ed on a thing ("What an interested book!"), or -ing before -ed's preposition. Never -ed
    to -ing on a person: "Both Tom and Mary were exciting" is good English."""
    for t in doc[:-1]:
        if t.lower_ in ED_BEFORE and doc[t.i + 1].lower_ in ED_BEFORE[t.lower_]:
            return replace(doc, t.i, ED_ING[t.lower_])
    for t in doc:
        if not t.lower_.endswith("ing") or t.lower_ not in ED_ING or t.lower_ in ("relaxing", "confusing", "amazing"):
            continue
        if t.dep_ == "amod":
            noun = t.head
        elif t.dep_ in ("acomp", "attr"):
            noun = subject_of(t.head)
        else:
            continue
        if noun is None or noun.lower_ in FEELERS or noun.lower_ in FEMALE | MALE:
            continue
        if noun.pos_ == "NOUN" or noun.lower_ in ("it", "this", "that"):
            return replace(doc, t.i, ED_ING[t.lower_])


STATIVE = {"know", "want", "like", "love", "need", "understand", "believe", "prefer", "hate", "mean", "own", "remember", "seem"}
BE_FOR = {"i": "am", "you": "are", "we": "are", "they": "are", "he": "is", "she": "is", "it": "is"}


def stative_progressive(doc):
    for t in doc:
        subj = subject_of(t)
        if t.lemma_ in STATIVE and t.tag_ in ("VBP", "VBZ") and subj is not None and subj.lower_ in BE_FOR:
            ing = t.lemma_[:-1] + "ing" if t.lemma_.endswith("e") and t.lemma_ not in ("be", "see") else t.lemma_ + "ing"
            return replace(doc, t.i, f"{BE_FOR[subj.lower_]} {ing}")


SUBJECT_FORM = {"me": "I", "you": "you", "him": "he", "her": "she", "us": "we", "them": "they"}


def want_that(doc):
    m = re.search(r"\b(want|wants|wanted|need|needs|expect|expects) (me|you|him|her|us|them) to (\w+)", doc.text)
    if m:
        return doc.text[:m.start()] + f"{m.group(1)} that {SUBJECT_FORM[m.group(2)]} {m.group(3)}" + doc.text[m.end():]


PRESENT = {"lived": "live", "worked": "work", "studied": "study", "known": "know", "had": "have", "been": "am", "taught": "teach", "played": "play"}


def since_present(doc):
    m = re.search(r"\b(I|We|They|You)(?:'ve| have) (lived|worked|studied|known|had|been|taught|played) (.*?)\bfor (\w+ (?:years|months|weeks|days|hours))\b", doc.text)
    if m:
        verb = PRESENT[m.group(2)]
        if verb == "am" and m.group(1) != "I":
            verb = "are"
        return doc.text[:m.start()] + f"{m.group(1)} {verb} {m.group(3)}since {m.group(4)}" + doc.text[m.end():]


def say_tell(doc):
    m = re.search(r"\b(told|tell|tells) (me|him|her|us|them)\b", doc.text)
    if m:
        verb = {"told": "said", "tell": "say", "tells": "says"}[m.group(1)]
        return doc.text[:m.start()] + f"{verb} {m.group(2)}" + doc.text[m.end():]


def for_purpose(doc):
    for t in doc:
        if t.lower_ == "to" and t.dep_ == "aux" and t.head.tag_ == "VB" and t.head.dep_ == "advcl":
            return replace(doc, t.i, random.choice(["for", "for to"]))


def comparative_that(doc):
    for t in doc[1:]:
        if t.lower_ == "than" and doc[t.i - 1].tag_ in ("JJR", "RBR", "NN", "NNS", "JJ"):
            return replace(doc, t.i, "that")


RULES = {f.__name__: f for f in (
    subject_drop, third_person, article_profession, article_generic, age_have, preposition, double_negative,
    gerund_infinitive, question_no_do, uncountable_plural, very_much_order, double_comparative, make_do,
    possessive_gender, people_singular, adjective_order, be_agree, ed_ing, stative_progressive, want_that,
    since_present, say_tell, for_purpose, comparative_that)}


def corrupt(doc, rng: random.Random, counts: dict | None = None, cap_per_rule: int | None = None):
    """One error from a randomly ordered list of rules: (rule name, sentence) or None. Rules already at
    cap_per_rule are skipped, so frequent ones (third_person) don't crowd out rare ones."""
    names = list(RULES)
    rng.shuffle(names)
    for name in names:
        if counts is not None and cap_per_rule and counts.get(name, 0) >= cap_per_rule:
            continue
        out = RULES[name](doc)
        if out:
            out = re.sub(r"\s+", " ", out).strip()
            # A rule that rewrites the first word ("Bigger" becomes "more big") keeps the capital, so
            # the only difference from the clean twin is the error itself, not a lowercase start.
            if doc.text[:1].isupper() and out[:1].islower():
                out = out[0].upper() + out[1:]
        if out and out != re.sub(r"\s+", " ", doc.text).strip():
            if counts is not None:
                counts[name] = counts.get(name, 0) + 1
            return name, out
    return None
