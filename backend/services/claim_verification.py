"""Claim-level semantic grounding for generated PDF answers.

The verifier extracts atomic factual claims from an answer, retrieves evidence
from the *same document only*, and classifies every claim as ``SUPPORTED``,
``UNSUPPORTED``, ``CONTRADICTED``, or ``INSUFFICIENT_EVIDENCE``.

The design is layered so easy cases do not spend an LLM call and uncertain
cases cannot slip through:

1. Deterministic checks (citations, numeric literals, math, comparisons,
   qualifiers, attribution) reject clear contradictions/mismatches first.
2. Lexical + local-embedding evidence matching resolves exact claims,
   legitimate paraphrases, and formula claims offline.
3. A batched verification judge is called only for the remaining ambiguous
   claims. Its JSON output is schema-validated and every supporting/
   contradicting quote must actually occur in the allowed evidence page;
   malformed output, out-of-scope pages, or provider failures fail closed.

Claims are never dropped silently and the generated answer is never edited:
the caller either returns it unchanged or replaces it with the exact
abstention message.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable, Iterable, Sequence

from services import answer_validation as av


SUPPORTED = "SUPPORTED"
UNSUPPORTED = "UNSUPPORTED"
CONTRADICTED = "CONTRADICTED"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
CLAIM_STATUSES = (
    SUPPORTED,
    UNSUPPORTED,
    CONTRADICTED,
    INSUFFICIENT_EVIDENCE,
)
_REJECTING_STATUSES = frozenset({UNSUPPORTED, CONTRADICTED, INSUFFICIENT_EVIDENCE})

MAX_EVIDENCE_SPANS_PER_CLAIM = 6
MAX_QUOTE_CHARS = 600
# Only used when a judge-supported quote shares no canonical content token
# with the claim (a full paraphrase). Quotes with partial lexical overlap are
# not accepted on similarity alone because substituting one content word can
# leave embeddings almost unchanged (for example "images" vs "audio").
JUDGE_PARAPHRASE_SIMILARITY = 0.62

# Number words are accepted as numeric evidence too, but "one" is excluded
# because it is overwhelmingly used as a pronoun/determiner rather than a
# measured value.
_NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_WORD_NUMBER_RE = re.compile(
    r"\b(" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)

# Generic paraphrases mapped to a shared comparison form. This only helps
# token matching; numbers, qualifiers, and contradictions are still checked
# separately.
_SYNONYM_GROUPS = (
    ("model", "network", "architecture", "system", "framework"),
    (
        "contain", "include", "comprise", "compose", "consist", "possess",
        "feature", "have", "hold", "incorporate",
    ),
    ("use", "apply", "employ", "utilize", "adopt", "leverage"),
    ("method", "technique", "procedure", "approach"),
    ("result", "outcome", "score", "scor"),
    ("layer", "level"),
    ("fast", "rapid", "quick", "speedy", "faster", "rapidly", "quickly"),
    ("small", "little", "tiny"),
    ("large", "big", "huge"),
    ("improve", "enhance", "boost"),
    ("increase", "gain"),
    ("reduce", "decrease", "lower", "diminish"),
    ("new", "novel", "recent", "modern"),
    ("propose", "introduce", "present", "suggest"),
    ("show", "demonstrate", "indicate"),
    ("translate", "interpret"),
    ("need", "require", "necessitate"),
    ("promising", "promise"),
    ("launch", "lift", "liftoff"),
    (
        "budget", "funding", "fund", "expenditure", "allocation",
        "allocated", "allocate", "allocates", "allocating",
        "approved", "approve", "approves", "approving", "approval", "approvals",
    ),
)
_SYNONYM_MAP = {
    word: group[0]
    for group in _SYNONYM_GROUPS
    for word in group
}
_GRAMMATICAL_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for",
    "from", "by", "with", "as", "at", "is", "are", "was", "were", "be",
    "been", "being", "that", "this", "these", "those", "it", "its",
    "their", "there", "which", "who", "whom", "whose", "what", "when",
    "where", "why", "how", "do", "does", "did", "can", "could", "should",
    "would", "may", "might", "must", "will", "shall", "than", "then",
    "also", "into", "over", "under", "about", "between", "among", "after",
    "before", "while", "during", "through", "per", "each", "any", "all",
    "both", "some", "such", "no", "not", "only", "more", "most", "very",
    "too", "here", "same", "other", "onto", "we", "our", "us", "they",
    "them", "he", "she", "his", "her", "i", "you", "your", "if", "because",
    "so", "yet", "however", "therefore", "thus", "whereas", "according",
    "page", "pages", "document", "documents", "paper", "papers", "text",
    "excerpt", "excerpts", "passage", "passages", "context", "answer",
    "question", "written", "says", "said", "yes",
}
_INFLECTION_ALIASES = {
    "using": "use", "used": "use", "uses": "use",
    "applying": "apply", "applied": "apply", "applies": "apply",
    "employing": "employ", "employed": "employ", "employs": "employ",
    "utilizing": "utilize", "utilized": "utilize", "utilizes": "utilize",
    "adopting": "adopt", "adopted": "adopt", "adopts": "adopt",
    "leveraging": "leverage", "leveraged": "leverage", "leverages": "leverage",
    "providing": "provide", "provided": "provide", "provides": "provide",
    "including": "include", "included": "include", "includes": "include",
    "containing": "contain", "contained": "contain", "contains": "contain",
    "comprising": "comprise", "comprised": "comprise", "comprises": "comprise",
    "composing": "compose", "composed": "compose", "composes": "compose",
    "consisting": "consist", "consisted": "consist", "consists": "consist",
    "possessing": "possess", "possessed": "possess", "possesses": "possess",
    "featuring": "feature", "featured": "feature", "features": "feature",
    "having": "have", "has": "have", "had": "have",
    "needing": "need", "needed": "need", "needs": "need",
    "requiring": "require", "required": "require", "requires": "require",
    "reducing": "reduce", "reduced": "reduce", "reduces": "reduce",
    "increasing": "increase", "increased": "increase", "increases": "increase",
    "improving": "improve", "improved": "improve", "improves": "improve",
    "enhancing": "enhance", "enhanced": "enhance", "enhances": "enhance",
    "combining": "combine", "combined": "combine", "combines": "combine",
    "processing": "process", "processed": "process", "processes": "process",
    "training": "train", "trained": "train", "trains": "train",
    "working": "work", "worked": "work", "works": "work",
    "reporting": "report", "reported": "report", "reports": "report",
    "concluding": "conclude", "concluded": "conclude", "concludes": "conclude",
    "reviewing": "review", "reviewed": "review", "reviews": "review",
    "representing": "represent", "represented": "represent", "represents": "represent",
    "providing": "provide", "provided": "provide", "provides": "provide",
    "performing": "perform", "performed": "perform", "performs": "perform",
    "achieving": "achieve", "achieved": "achieve", "achieves": "achieve",
    "outperforming": "outperform", "outperformed": "outperform", "outperforms": "outperform",
    "generating": "generate", "generated": "generate", "generates": "generate",
    "predicting": "predict", "predicted": "predict", "predicts": "predict",
    "computing": "compute", "computed": "compute", "computes": "compute",
    "calculating": "calculate", "calculated": "calculate", "calculates": "calculate",
    "storing": "store", "stored": "store", "stores": "store",
    "connecting": "connect", "connected": "connect", "connects": "connect",
    "replacing": "replace", "replaced": "replace", "replaces": "replace",
    "reducing": "reduce", "reduced": "reduce", "reduces": "reduce",
    "decreasing": "decrease", "decreased": "decrease", "decreases": "decrease",
    "allowing": "allow", "allowed": "allow", "allows": "allow",
    "enabling": "enable", "enabled": "enable", "enables": "enable",
    "supporting": "support", "supported": "support", "supports": "support",
    "describe": "describe", "describing": "describe", "described": "describe", "describes": "describe",
    "explain": "explain", "explaining": "explain", "explained": "explain", "explains": "explain",
    "note": "note", "noting": "note", "noted": "note", "notes": "note",
    "mention": "mention", "mentioning": "mention", "mentioned": "mention", "mentions": "mention",
    "translation": "translate", "translations": "translate", "translating": "translate",
    "translated": "translate", "translates": "translate",
    "introduced": "introduce", "introducing": "introduce", "introduces": "introduce",
    "proposed": "propose", "proposing": "propose", "proposes": "propose",
    "demonstrated": "demonstrate", "demonstrating": "demonstrate", "demonstrates": "demonstrate",
    "conclusion": "conclude", "conclusions": "conclude",
    "requires": "require", "required": "require", "requiring": "require",
    "necessitates": "necessitate", "necessitated": "necessitate",
    "necessitating": "necessitate",
    "promises": "promise", "promised": "promise", "promising": "promise",
    "holds": "hold", "held": "hold", "holding": "hold",
    "incorporates": "incorporate", "incorporated": "incorporate",
    "incorporating": "incorporate",
    "includes": "include", "included": "include", "including": "include",
    "comprised": "comprise", "comprises": "comprise", "comprising": "comprise",
    "excludes": "exclude", "excluded": "exclude", "excluding": "exclude",
    "avoids": "avoid", "avoided": "avoid", "avoiding": "avoid",
    "prevents": "prevent", "prevented": "prevent", "preventing": "prevent",
    "removes": "remove", "removed": "remove", "removing": "remove",
    "rejects": "reject", "rejected": "reject", "rejecting": "reject",
    "relies": "rely", "relied": "rely", "relying": "rely",
    "omits": "omit", "omitted": "omit", "omitting": "omit",
    "lacks": "lack", "lacked": "lack", "lacking": "lack",
    "disables": "disable", "disabled": "disable", "disabling": "disable",
}
_ACTION_VERB_LEMMAS = frozenset({
    "use", "apply", "employ", "utilize", "adopt", "leverage", "process",
    "train", "improve", "reduce", "increase", "enhance", "boost", "decrease",
    "lower", "raise", "worsen", "strengthen", "weaken", "contain", "include",
    "comprise", "compose", "consist", "possess", "feature", "have", "hold",
    "exclude", "omit", "lack", "avoid", "prevent", "remove", "reject",
    "require", "need", "necessitate", "enable", "allow", "disable", "combine",
    "connect", "replace", "depend", "rely", "outperform", "achieve", "reach",
    "obtain", "generate", "predict", "compute", "calculate", "store", "read",
    "write", "translate", "interpret", "introduce", "propose", "present",
    "suggest", "describe", "explain", "report", "show", "demonstrate",
    "indicate", "perform", "support", "focus", "learn", "run", "take", "cost",
    "make", "give", "provide", "offer", "yield", "cause", "lead", "help",
    "handle", "optimize", "minimize", "maximize", "create", "build", "form",
    "add", "keep", "set", "get", "cover", "measure", "compare", "evaluate",
    "test", "analyze", "represent", "denote", "refer", "belong", "equal",
    "mean", "state", "note", "mention", "conclude", "claim", "argue", "find",
    "observe", "determine", "define", "call", "name", "treat", "consider",
    "view", "see", "know", "understand", "detect", "identify", "select",
    "choose", "filter", "encode", "decode", "map", "project", "extend",
    "expand", "split", "merge", "join", "limit", "bound", "match", "align",
    "augment", "normalize", "scale", "accelerate", "speed", "slow", "power",
    "supply", "deliver", "return", "output", "input", "feed", "pass", "send",
    "receive", "accept", "block", "stop", "start", "begin", "end", "finish",
    "continue", "repeat", "sample", "estimate", "assume", "expect", "ensure",
    "guarantee", "save", "consume", "occupy", "span", "follow", "precede",
    "surround", "incorporate", "integrate", "embed", "append", "prepend",
    "concatenate", "swap", "transform", "convert", "change", "modify",
    "update", "memorize", "generalize", "adapt", "transfer", "fine-tune",
    "promise", "exceed", "surpass", "beat", "win", "lose", "gain", "drop",
})
_ACTION_VERB_LEMMAS = _ACTION_VERB_LEMMAS | frozenset(_INFLECTION_ALIASES.values())
_IRREGULAR_VERB_FORMS = {
    "shown": "show", "made": "make", "done": "do", "given": "give",
    "taken": "take", "known": "know", "built": "build", "written": "write",
    "found": "find", "seen": "see", "held": "hold", "kept": "keep",
    "led": "lead", "paid": "pay", "said": "say", "sent": "send",
    "spent": "spend", "brought": "bring", "bought": "buy", "taught": "teach",
    "thought": "think", "chosen": "choose", "drawn": "draw", "grown": "grow",
    "begun": "begin", "broken": "break", "spoken": "speak", "stolen": "steal",
    "frozen": "freeze", "hidden": "hide", "ridden": "ride", "risen": "rise",
    "shaken": "shake", "worn": "wear", "torn": "tear", "born": "bear",
    "driven": "drive", "eaten": "eat", "fallen": "fall", "forgotten": "forget",
    "left": "leave", "meant": "mean", "met": "meet", "put": "put",
    "run": "run", "set": "set", "read": "read", "cut": "cut", "hit": "hit",
    "let": "let", "shut": "shut", "spread": "spread", "cost": "cost",
}
_VERB_SURFACE: set[str] = set(_INFLECTION_ALIASES)
_VERB_SURFACE.update(_IRREGULAR_VERB_FORMS)
_VERB_SURFACE.update(_IRREGULAR_VERB_FORMS.values())
for _lemma in _ACTION_VERB_LEMMAS:
    _VERB_SURFACE.add(_lemma)
    _VERB_SURFACE.add(_lemma + "s")
    _VERB_SURFACE.add(_lemma + "ed")
    _VERB_SURFACE.add(_lemma + "ing")
    if _lemma.endswith("e"):
        _VERB_SURFACE.add(_lemma + "d")
        _VERB_SURFACE.add(_lemma[:-1] + "ing")
    if _lemma.endswith("y"):
        _VERB_SURFACE.add(_lemma[:-1] + "ies")
        _VERB_SURFACE.add(_lemma[:-1] + "ied")
        _VERB_SURFACE.add(_lemma[:-1] + "ying")
    if _lemma.endswith(("s", "x", "z", "ch", "sh")):
        _VERB_SURFACE.add(_lemma + "es")
_AUXILIARY_WORDS = {
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "can", "could", "will", "would", "should",
    "may", "might", "must", "shall", "ought",
}
_BE_FORMS = {"is", "are", "was", "were", "be", "been", "being", "am"}
_PASSIVE_GET_FORMS = {"get", "gets", "got", "gotten"}
_PASSIVE_PARTICIPLE_FORMS = set(_IRREGULAR_VERB_FORMS) | {
    "improved", "used", "processed", "trained", "required", "reduced",
    "increased", "included", "excluded", "contained", "composed",
    "comprised", "supported", "allowed", "enabled", "disabled", "applied",
    "employed", "utilized", "adopted", "leveraged", "generated", "predicted",
    "computed", "calculated", "stored", "connected", "replaced", "performed",
    "achieved", "represented", "described", "explained", "reported",
    "demonstrated", "indicated", "normalized", "trained", "learned",
}
_CLAUSE_BOUNDARY_RE = re.compile(
    r"\s*(?:;|,\s*(?=(?:but|whereas|while|yet|however)\b)|"
    r",?\s+(?=(?:and|but|while|whereas|however)\b))",
    flags=re.IGNORECASE,
)
_NUMERIC_RELATION_TOKENS = frozenset({
    "contain", "have", "include", "comprise", "compose", "consist",
    "possess", "feature", "hold", "use", "achieve", "reach", "obtain",
    "report", "show", "measure", "require", "need", "cost", "take", "run",
    "provide", "produce", "reduce", "increase", "improve", "worsen",
    "raise", "lower", "decrease", "attain", "maintain", "reach",
})
_MATH_FRAMING_TOKENS = {
    "cost", "costs", "run", "runs", "running", "take", "takes", "taking",
    "time", "complexity", "complexities", "scale", "scales", "scaling",
    "grow", "grows", "growing", "memory", "space", "execute", "executes",
    "execution", "perform", "performs", "performance", "require", "requires",
    "required",
}

_QUALITATIVE_PATTERN = re.compile(
    r"\b(?:industry[- ]leading|world[- ]class|state[- ]of[- ]the[- ]art|"
    r"cutting[- ]edge|best|worst|fastest|slowest|superior|inferior|optimal|"
    r"revolutionary|groundbreaking|unprecedented|significantly|significant|"
    r"dramatically|dramatic|substantially|substantial|considerably|"
    r"considerable|greatly|vastly|guarantee[sd]?|always|never|only|solely|"
    r"exclusively|perfect(?:ly)?|highly|extremely|remarkably|exceptionally|"
    r"most|least|leading|first-ever|first ever|unmatched|unrivaled|"
    r"seamless(?:ly)?|effortless(?:ly)?|robustly|trivial(?:ly)?|"
    r"proven|guaranteed|unbeatable|efficient(?:ly)?|inefficient(?:ly)?|"
    r"effective(?:ly)?|ineffective(?:ly)?|reliable|reliably|unreliable|"
    r"scalable|accurate(?:ly)?|inaccurate(?:ly)?|powerful|promising|"
    r"innovative|practical|useful|successful(?:ly)?|unsuccessful|"
    r"very|all|every|novel)\b",
    flags=re.IGNORECASE,
)
_QUALITATIVE_NEUTRAL = {
    "most": {"most", "mostly", "primarily", "mainly"},
    "only": {"only", "solely", "exclusively"},
    "always": {"always", "consistently", "invariably"},
    "never": {"never", "not"},
    "significant": {"significant", "significantly", "significance"},
    "substantial": {"substantial", "substantially", "substantiality"},
    "efficient": {"efficient", "efficiently", "efficiency"},
    "efficiently": {"efficient", "efficiently", "efficiency"},
    "inefficient": {"inefficient", "inefficiently", "inefficiency"},
    "inefficiently": {"inefficient", "inefficiently", "inefficiency"},
    "effective": {"effective", "effectively", "effectiveness"},
    "effectively": {"effective", "effectively", "effectiveness"},
    "ineffective": {"ineffective", "ineffectively", "ineffectiveness"},
    "ineffectively": {"ineffective", "ineffectively", "ineffectiveness"},
    "reliable": {"reliable", "reliably", "reliability"},
    "reliably": {"reliable", "reliably", "reliability"},
    "unreliable": {"unreliable", "unreliably", "unreliability"},
    "scalable": {"scalable", "scalability"},
    "accurate": {"accurate", "accurately", "accuracy"},
    "accurately": {"accurate", "accurately", "accuracy"},
    "inaccurate": {"inaccurate", "inaccurately", "inaccuracy"},
    "inaccurately": {"inaccurate", "inaccurately", "inaccuracy"},
    "powerful": {"powerful", "power"},
    "promising": {"promising", "promise"},
    "innovative": {"innovative", "innovation"},
    "practical": {"practical", "practically", "practice"},
    "useful": {"useful", "usefully", "usefulness"},
    "successful": {"successful", "successfully", "success"},
    "successfully": {"successful", "successfully", "success"},
    "unsuccessful": {"unsuccessful", "unsuccessfully", "failure"},
    "very": {"very"},
    "all": {"all", "every"},
    "every": {"all", "every"},
    "novel": {"novel", "new", "recent", "modern"},
}

_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|neither|nor|cannot|can't|won't|wouldn't|"
    r"shouldn't|couldn't|doesn't|don't|didn't|isn't|aren't|wasn't|weren't|"
    r"hasn't|haven't|hadn't|needn't|mustn't|mightn't|shan't|without|"
    r"hardly|barely|unable\s+to|fail(?:s|ed)?\s+to)\b",
    flags=re.IGNORECASE,
)
_ANTONYM_GROUPS = (
    ("increase", "decrease"), ("increases", "decreases"), ("increased", "decreased"),
    ("higher", "lower"), ("more", "less"), ("faster", "slower"),
    ("before", "after"), ("allow", "prevent"), ("include", "exclude"),
    ("present", "absent"), ("positive", "negative"), ("maximum", "minimum"),
    ("larger", "smaller"), ("earlier", "later"), ("first", "last"),
    ("always", "never"), ("improve", "worsen"), ("gain", "lose"),
    ("better", "worse"), ("best", "worst"), ("good", "bad"),
    ("increase", "reduce"), ("increases", "reduces"),
    ("higher", "smaller"), ("larger", "lower"),
    ("enable", "prevent"), ("accept", "reject"), ("accepts", "rejects"),
    ("support", "oppose"), ("supports", "opposes"), ("above", "below"),
    ("inside", "outside"), ("include", "exclude"), ("includes", "excludes"),
    ("possible", "impossible"), ("efficient", "inefficient"),
    ("effective", "ineffective"), ("correct", "incorrect"),
    ("success", "failure"), ("successful", "unsuccessful"),
    ("fast", "slow"), ("faster", "slower"), ("fastest", "slowest"),
    ("quick", "slow"), ("quicker", "slower"), ("quickest", "slowest"),
    ("rapid", "slow"), ("rapidly", "slowly"), ("quickly", "slowly"),
    ("strong", "weak"), ("stronger", "weaker"), ("strongest", "weakest"),
    ("large", "small"), ("largest", "smallest"),
    ("improves", "worsens"), ("improved", "worsened"),
    ("increased", "decreased"), ("reduced", "increased"),
    # Adversarial substitutions built on high-overlap sentence frames.
    ("use", "exclude"), ("uses", "excludes"), ("used", "excluded"),
    ("using", "excluding"),
    ("use", "avoid"), ("uses", "avoids"), ("used", "avoided"),
    ("using", "avoiding"),
    ("use", "prevent"), ("uses", "prevents"), ("used", "prevented"),
    ("using", "preventing"),
    ("use", "remove"), ("uses", "removes"), ("used", "removed"),
    ("using", "removing"),
    ("use", "reject"), ("uses", "rejects"), ("used", "rejected"),
    ("using", "rejecting"),
    ("improve", "reduce"), ("improve", "decrease"),
    ("improves", "reduces"), ("improve", "reduces"),
    ("increase", "worsen"), ("increases", "worsens"),
    ("avoid", "rely"), ("avoids", "relies"), ("avoided", "relied"),
    ("avoiding", "relying"),
    ("contain", "omit"), ("contains", "omits"), ("contained", "omitted"),
    ("contain", "lack"), ("contains", "lacks"), ("contained", "lacked"),
    ("enable", "disable"), ("enables", "disables"),
    ("enabled", "disabled"), ("enabling", "disabling"),
)
_ANTONYM_MAP: dict[str, set[str]] = {}
for _left, _right in _ANTONYM_GROUPS:
    _ANTONYM_MAP.setdefault(_left, set()).add(_right)
    _ANTONYM_MAP.setdefault(_right, set()).add(_left)
_ANTONYM_CANONICAL_MAP: dict[str, set[str]] | None = None

_MATH_TOKEN_RE = re.compile(
    r"\$\$.*?\$\$|\\\[.*?\\\]|\$[^$\n]+\$|\\\(.*?\\\)",
    flags=re.DOTALL,
)
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+]\s+|\(?\d+[\.\)]\s+|\d+\s*[\.\)]\s+)")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{0,}:?\s*\|?\s*$")
_CITATION_MARK_RE = re.compile(
    r"[\(\[]\s*(?:Pages?|pp?\.)\s*[^\)\]]+[\)\]]|\b(?:Pages?|pp?\.)\s*#?\d+\b",
    flags=re.IGNORECASE,
)
_FINITE_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|has|have|had|can|could|will|would|"
    r"should|may|might|must|does|do|did|uses?|used|contains?|contained|"
    r"includes?|included|provides?|provided|comprises?|consists?|applies|"
    r"applied|employs?|supports?|requires?|needs?|allows?|enables?|makes?|"
    r"takes?|gives?|shows?|reports?|states?|concludes?|means?|represents?|"
    r"achieves?|outperforms?|improves?|reduces?|increases?|prevents?|"
    r"combines?|connects?|processes?|replaces?|depends?|differs?|"
    r"works?|runs?|learns?|trains?|causes?|leads?|helps?|focuses?|"
    r"refers?|belongs?|equals?|performs?|handles?|stores?|reads?|"
    r"writes?|computes?|calculates?|predicts?|optimizes?|minimizes?|"
    r"maximizes?|decreases?|creates?|builds?|forms?|adds?|removes?|"
    r"keeps?|sets?|gets?)\b",
    flags=re.IGNORECASE,
)
_EXPLICIT_ABSTENTION_RE = re.compile(
    r"(?i)(?:"
    r"\bthe provided (?:context|document|excerpts?) (?:is|are) insufficient "
    r"to answer\b|"
    r"\b(?:cannot|could not|can ?not) be (?:answered|determined|found)\b|"
    r"\bnot enough (?:information|evidence|context)\b|"
    r"\bno (?:information|evidence|mention) (?:about|of|on|regarding)\b|"
    r"\binsufficient (?:information|evidence|context) to answer\b"
    r")"
)
_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?::\s+|;\s+|,\s*(?=(?:but|whereas|however|while|yet|so)\b)|"
    r"[,]?\s+(?=(?:and|but|while|whereas|however|yet|so)\b))",
    flags=re.IGNORECASE,
)


def _mask_math(text: str) -> tuple[str, list[str]]:
    saved: list[str] = []
    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        saved.append(token)
        placeholder = f" MATHPLACEHOLDER{len(saved) - 1} "
        # Display math normally terminates the formula statement even when a
        # newline was flattened into a continuation sentence by the model.
        if token.startswith("$$") or token.startswith("\\["):
            following = match.string[match.end():match.end() + 16]
            if not re.match(r"\s*\((?:Pages?|pp?\.)\s*\d", following):
                placeholder = placeholder.rstrip() + ". "
        return placeholder
    return _MATH_TOKEN_RE.sub(replace, text), saved


def _restore_math(text: str, saved: Sequence[str]) -> str:
    def replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return saved[index] if index < len(saved) else match.group(0)
    return re.sub(r"MATHPLACEHOLDER(\d+)", replace, text)


def _looks_like_clause(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if _CITATION_MARK_RE.search(stripped) and len(stripped.split()) >= 2:
        return True
    if _FINITE_VERB_RE.search(stripped):
        return True
    return any(
        word.lower() in _VERB_SURFACE
        for word in re.findall(r"[A-Za-z][A-Za-z0-9]*", stripped)
    )


def _split_clause_text(sentence: str) -> list[str]:
    """Split coordinated factual clauses while keeping noun phrases intact."""
    if not sentence.strip():
        return []
    parts: list[str] = []
    start = 0
    for match in _CLAUSE_SPLIT_RE.finditer(sentence):
        left = sentence[start:match.start()].strip(" ,;")
        right_start = match.end()
        # Keep the conjunction with the right clause for readability.
        remaining = sentence[right_start:]
        if not left or not remaining.strip():
            continue
        # Do not split "sensors and planning modules" (object coordination).
        right_head = re.split(r"[,\s]+", remaining.strip(), maxsplit=4)
        right_first = (right_head[0] if right_head else "").lower().strip(",;")
        if match.group(0).strip().startswith(",") and right_first in {
            "and", "but", "while", "whereas", "however", "yet", "so",
        }:
            right_first = right_head[1].lower() if len(right_head) > 1 else ""
        left_has_citation = bool(_CITATION_MARK_RE.search(left))
        # Citations are stripped before judging whether the right side is a
        # factual clause; otherwise a trailing noun object such as
        # "audio and video (Page 1)" would be split off as if it were a claim.
        remaining_uncited = av._strip_citations(remaining).strip()
        right_clause = _looks_like_clause(remaining_uncited) or bool(
            re.match(r"(?i)^(?:(?:also|too)\b|(?:but|and)\s+also\b)", remaining_uncited)
        )
        if not right_clause:
            continue
        # Coordinated numeric values sharing the same subject ("8 layers and
        # 12 layers") stay in one claim so same-sentence contradictions are
        # detected. A right clause with its own verb (``and achieves 90%``)
        # or the additive ``but also accurate`` construction still splits.
        if (
            av.extract_numeric_claims(remaining_uncited, strip_math=False)
            and not _FINITE_VERB_RE.search(remaining_uncited)
            and not re.match(r"(?i)^also\b", remaining_uncited)
            and not any(
                word.lower() in _VERB_SURFACE
                for word in re.findall(r"[A-Za-z][A-Za-z0-9]*", remaining_uncited)
            )
        ):
            continue
        left_uncited = av._strip_citations(left).strip()
        if not (_looks_like_clause(left_uncited) or left_has_citation):
            continue
        # Right side must contain a subject or verb-first predicate, not just
        # a trailing noun phrase.
        parts.append(sentence[start:match.start()].strip())
        start = right_start
    tail = sentence[start:].strip()
    if tail:
        parts.append(tail)
    return [part for part in parts if part.strip(" ,;")]


def _table_cells(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    if stripped.startswith("|") and stripped.count("|") >= 2:
        return True
    # PDF extraction and plain-text pastes may contain borderless pipe rows
    # such as "Model | Layers". Treat them as table rows when every cell is
    # populated and the row is not a sentence, so row/value associations are
    # checked with column headers instead of as one flat prose span.
    if "|" not in stripped or stripped.endswith((".", "!", "?", ";")):
        return False
    cells = _table_cells(stripped)
    return len(cells) >= 2 and all(cell for cell in cells)


def _looks_like_code_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if re.match(
        r"^(?:def|class|import|from|return|function|const|let|var|async|await|"
        r"SELECT|INSERT|UPDATE|DELETE|CREATE|curl|pip|npm|python|node|#include|"
        r"public|private|void|int|float|string|bool)\b",
        stripped,
    ):
        return True
    if stripped[0] in "{[<" and stripped[-1] in "}]>":
        return True
    if re.match(r"^[\"'`]?[A-Za-z_][A-Za-z0-9_.]*[\"'`]?\s*=", stripped):
        return True
    if re.search(r"(?:=>|::|->|==|!=|\+\+|&&|\|\||\{|\}|\[|\]|`|\\)", stripped):
        return True
    if stripped.endswith(";") and not re.search(r"[.!?]\)?$", stripped):
        return True
    if stripped.startswith(("$ ", ">>> ", "#!")):
        return True
    return False


def _looks_factual_text(text: str) -> bool:
    content = av._strip_citations(text).strip(" \t-:;,.")
    if not content:
        return False
    if _EXPLICIT_ABSTENTION_RE.search(content):
        return False
    if _FINITE_VERB_RE.search(content):
        return True
    words = re.findall(r"[A-Za-z][A-Za-z0-9]*", content)
    if any(word.lower() in _VERB_SURFACE for word in words):
        return True
    if av.extract_numeric_claims(content):
        if not re.match(
            r"(?i)^(?:table|figure|fig\.?|section|chapter|appendix|step)\b",
            content,
        ):
            return True
    if _CITATION_MARK_RE.search(text) and len(words) >= 3:
        return True
    return False


def _heading_is_factual(content: str) -> bool:
    stripped = content.strip().strip("#").strip()
    if not stripped:
        return False
    label = av._strip_citations(stripped).strip(" :;,.!?-")
    if not label:
        return False
    if re.fullmatch(
        r"(?i)(?:\d+(?:\.\d+)*\.?\s*)?"
        r"(?:abstract|introduction|background|related work|methods?|"
        r"methodology|architecture|models?|training|evaluation|experiments?|"
        r"results?|discussion|applications?|limitations?|conclusions?|"
        r"references?|bibliography|appendix|acknowledg(?:e)?ments?|"
        r"keywords?|contents?|overview|summary)",
        label,
    ):
        return False
    if label.lower() in _HEADING_WORDS:
        return False
    return _looks_factual_text(stripped)


def _is_presentation_lead_in(text: str) -> bool:
    """True for a colon lead-in that only announces an upcoming formula/list."""
    stripped = av._strip_citations(text).strip(" :;,.!?-")
    if not stripped:
        return False
    return bool(re.search(
        r"(?i)\b(?:is|are|was|were|can\s+be|may\s+be)\s+"
        r"(?:(?:explicitly|clearly|directly|specifically)\s+)?"
        r"(?:stated|written|given|shown|listed|presented|described|"
        r"expressed|defined|reported|formulated)\s+as$",
        stripped,
    ))


def _is_meta_only_claim(text: str) -> bool:
    """True for pure provenance/meta sentences with no factual proposition."""
    stripped = av._strip_citations(text).strip(" :;,.!?-")
    if not stripped:
        return True
    if re.fullmatch(
        r"(?i)(?:(?:therefore|thus|hence|so|accordingly|consequently|"
        r"in\s+(?:summary|conclusion)|overall|finally|lastly)\s*,?\s*)?"
        r"(?:(?:the\s+)?(?:answer|result|conclusion|response)\s+"
        r"(?:is|was|follows)|(?:this|that)\s+(?:means|shows))\s*\.?",
        stripped,
    ):
        return True
    unframed = _strip_meta_framing(stripped).strip(" :;,.!?-")
    if unframed == stripped:
        return False
    if not unframed:
        return True
    if (
        re.search(r"\d", unframed)
        or "=" in unframed
        or _MATH_TOKEN_RE.search(unframed)
        or av._BIG_O_PATTERN.search(unframed)
    ):
        return False
    return bool(re.fullmatch(
        r"(?i)(?:this|these|that|those|the\s+(?:above|following|aforementioned)?)"
        r"\s*(?:(?:values?|formula(?:e)?|equations?|results?|data|information|"
        r"facts?|details?|figures?|tables?|statements?|metrics?|numbers?|items?))?",
        unframed,
    ))


def _lead_in_is_factual(content: str) -> bool:
    stripped = content.strip()
    label = av._strip_citations(stripped).strip(" :;,.!?-")
    if not label:
        return False
    if _is_presentation_lead_in(label):
        return False
    if re.fullmatch(
        r"(?i)(?:for example|for instance|specifically|in particular|"
        r"key (?:points?|findings?|results?)|summary|overview|results?|"
        r"details?|notes?|steps?|features?|benefits?|limitations?|"
        r"properties|items?|examples?|the following|as follows|below)",
        label,
    ):
        return False
    if re.search(
        r"(?i)\b(?:the following|as follows|following|below|these|the next)\b",
        label,
    ):
        return False
    return _looks_factual_text(stripped)


def _code_block_prose_lines(
    code_lines: list[str],
    language: str,
) -> list[str]:
    prose: list[str] = []
    lang = language.strip().lower()
    if lang in {"json", "yaml", "yml", "xml", "html", "sql", "bash", "sh", "powershell", "ps1"}:
        # Still scan comment lines in configuration/shell snippets for prose.
        lines = []
        for line in code_lines:
            stripped = line.strip()
            if stripped.startswith(("#", "//", "--", "<!--")):
                lines.append(stripped.lstrip("#/-<! ").strip())
        code_lines = lines
    for raw in code_lines:
        stripped = raw.strip()
        if not stripped:
            continue
        cleaned = stripped
        if cleaned.startswith(("#", "//", "--", "<!--", "*")):
            cleaned = cleaned.lstrip("#/*-<! ").strip()
        if not cleaned or _looks_like_code_line(cleaned):
            continue
        words = re.findall(r"[A-Za-z][A-Za-z0-9]*", cleaned)
        if len(words) < 3:
            continue
        if not _looks_factual_text(cleaned):
            continue
        if len(cleaned) > 300:
            continue
        prose.append(cleaned)
    return prose


def _split_blocks(answer: str) -> list[str]:
    blocks: list[str] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            blocks.append(" ".join(paragraph).strip())
            paragraph.clear()

    lines = answer.replace("\r\n", "\n").split("\n")
    index = 0
    while index < len(lines):
        raw_line = lines[index]
        line = raw_line.strip()
        if line.startswith("```"):
            flush()
            language = line[3:].strip().split()[0] if line[3:].strip() else ""
            index += 1
            code_lines: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            index += 1
            blocks.extend(_code_block_prose_lines(code_lines, language))
            continue
        if not line:
            flush()
            index += 1
            continue
        if _HEADING_RE.match(line):
            flush()
            heading_text = _HEADING_RE.sub("", line).strip().strip("#").strip()
            if _heading_is_factual(heading_text):
                blocks.append(heading_text)
            index += 1
            continue
        if _is_table_line(line):
            flush()
            table_lines: list[str] = []
            while index < len(lines) and _is_table_line(lines[index].strip()):
                table_lines.append(lines[index].strip())
                index += 1
            headers: list[str] = []
            data_lines: list[str] = []
            has_separator = any(
                _TABLE_SEPARATOR_RE.match(table_line)
                for table_line in table_lines
            )
            for table_index, table_line in enumerate(table_lines):
                if _TABLE_SEPARATOR_RE.match(table_line):
                    continue
                cells = _table_cells(table_line)
                if (
                    not headers
                    and len(table_lines) >= 2
                    and table_index == 0
                    and (not has_separator or _TABLE_SEPARATOR_RE.match(table_lines[1]))
                ):
                    headers = cells
                    continue
                data_lines.append(table_line)
            for data_line in data_lines:
                cells = _table_cells(data_line)
                if not any(cells):
                    continue
                if headers and len(headers) == len(cells):
                    pairs = [
                        f"{header} {cell}".strip()
                        for header, cell in zip(headers, cells)
                        if header or cell
                    ]
                    block = ", ".join(pair for pair in pairs if pair)
                else:
                    block = ", ".join(cell for cell in cells if cell)
                if block:
                    blocks.append(block)
            continue
        if _TABLE_SEPARATOR_RE.match(line):
            flush()
            index += 1
            continue
        if _LIST_MARKER_RE.match(line):
            flush()
            blocks.append(_LIST_MARKER_RE.sub("", line, count=1).strip())
            index += 1
            continue
        paragraph.append(line)
        index += 1
    flush()
    return [block for block in blocks if block.strip()]


def extract_claims(answer: str) -> list[dict[str, Any]]:
    """Extract atomic claims, preserving citations per clause.

    Each returned claim is a JSON-serializable dict with an ``id``, cleaned
    ``text`` (citations removed), and ``cited_pages``. Non-factual headings,
    table separators, list markers, and explicit abstention statements are
    skipped; factual headings, table rows (with column headers), and
    colon-terminated factual lead-ins are verified like prose claims.
    """
    if not isinstance(answer, str) or not answer.strip():
        return []
    claims: list[dict[str, Any]] = []
    for raw_block in _split_blocks(answer):
        block = raw_block.strip()
        if not block:
            continue
        if "`" in block:
            # Inline code is part of the sentence when the surrounding text is
            # prose; a standalone inline-code span is only skipped if it looks
            # like source code rather than a factual sentence.
            inline_stripped = block.strip("`").strip()
            if block.startswith("`") and block.endswith("`") and _looks_like_code_line(inline_stripped):
                continue
            block = block.replace("`", "")
        # Strip simple Markdown emphasis markers before sentence splitting so
        # bold claims are verified as ordinary sentences rather than merged.
        block = re.sub(r"\*\*(.+?)\*\*", r"\1", block, flags=re.DOTALL)
        block = re.sub(r"__(.+?)__", r"\1", block, flags=re.DOTALL)
        if _looks_like_code_line(block) and not _looks_factual_text(block):
            continue
        masked, saved_math = _mask_math(block)
        sentences = av._split_sentences(masked)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            math_lead_in = re.fullmatch(
                r"(?is)(.+?):\s*(MATHPLACEHOLDER\d+)\.?",
                sentence,
            )
            if math_lead_in and _is_presentation_lead_in(math_lead_in.group(1)):
                sentence = math_lead_in.group(2)
            colon_lead_in = sentence.endswith(":")
            if colon_lead_in:
                lead = sentence[:-1].strip()
                if not _lead_in_is_factual(lead):
                    continue
                sentence = lead
            if _EXPLICIT_ABSTENTION_RE.search(sentence):
                continue
            clauses = _split_clause_text(sentence)
            if not clauses:
                continue
            raw_clauses = [
                _restore_math(clause, saved_math).strip() for clause in clauses
            ]
            clause_citations = [
                av.extract_cited_pages(clause) for clause in raw_clauses
            ]
            # A citation at the very end of a coordinated sentence applies to
            # the trailing clauses that carry no citation of their own.
            if clause_citations and clause_citations[-1]:
                trailing = clause_citations[-1]
                index = len(raw_clauses) - 2
                while index >= 0 and not clause_citations[index]:
                    clause_citations[index] = list(trailing)
                    index -= 1
            for raw_clause, cited_pages in zip(raw_clauses, clause_citations):
                cleaned = av._strip_citations(raw_clause)
                cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;")
                cleaned = re.sub(
                    r"^(?:and|but|while|whereas|however|yet|so)\s+",
                    "",
                    cleaned,
                    flags=re.IGNORECASE,
                ).strip()
                cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
                cleaned = cleaned.rstrip(".,;:")
                if not cleaned:
                    continue
                # Skip pure meta/discourse fragments with no proposition.
                if _is_meta_only_claim(cleaned):
                    continue
                if (
                    not av._content_tokens(cleaned)
                    and not av._BIG_O_PATTERN.search(cleaned)
                    and not re.search(r"\d", cleaned)
                    and "=" not in cleaned
                ):
                    continue
                claims.append({
                    "id": len(claims) + 1,
                    "text": cleaned,
                    "citations": [f"(Page {page})" for page in cited_pages],
                    "cited_pages": sorted(set(cited_pages)),
                })
    return claims


def normalize_evidence_pages(
    pages: Iterable[dict[str, Any]] | None = None,
    *,
    context: str = "",
    document_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return document-scoped page evidence, merging duplicates safely."""
    by_page: dict[int, dict[str, Any]] = {}
    for entry in pages or []:
        if not isinstance(entry, dict):
            continue
        page = entry.get("page")
        text = entry.get("text")
        if isinstance(page, bool) or not isinstance(page, int) or page <= 0:
            continue
        if not isinstance(text, str) or not text.strip():
            continue
        entry_doc = entry.get("document_id")
        if (
            document_id
            and isinstance(entry_doc, str)
            and entry_doc
            and entry_doc != document_id
        ):
            continue
        existing = by_page.get(page)
        if existing is None or len(text) > len(existing["text"]):
            by_page[page] = {
                "page": page,
                "text": text,
                "document_id": entry_doc or document_id,
            }
    if context:
        for page, text in av.split_context_pages(context).items():
            existing = by_page.get(page)
            if existing is None:
                by_page[page] = {"page": page, "text": text, "document_id": document_id}
            elif len(text) > len(existing["text"]):
                by_page[page]["text"] = text
    return [by_page[page] for page in sorted(by_page)]


_HEADING_WORDS = {
    "abstract", "introduction", "background", "related", "method", "methods",
    "methodology", "architecture", "model", "models", "training", "evaluation",
    "experiment", "experiments", "result", "results", "discussion",
    "application", "applications", "limitation", "limitations", "conclusion",
    "conclusions", "reference", "references", "bibliography", "appendix",
}


def _is_heading_segment(segment: str) -> bool:
    stripped = segment.strip()
    if not stripped or len(stripped) > 80:
        return False
    if stripped.endswith((".", "!", "?", ":", ";")):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z-]*", stripped)
    if not words or len(words) > 7:
        return False
    lowered_words = [word.lower() for word in words]
    if any(word in _HEADING_WORDS for word in lowered_words):
        return True
    # Short title-like lines (for example "ALPHA FIELD GUIDE" or
    # "Survey on Widget Networks") are section headings, not propositions.
    if all(word.isupper() for word in words if len(word) > 2):
        return True
    capitalized = sum(
        1 for word in words if word[:1].isupper()
    )
    return capitalized >= max(2, len(words) - 1) and len(words) <= 5


def _table_row_spans(table_lines: Sequence[str]) -> list[str]:
    headers: list[str] = []
    rows: list[list[str]] = []
    has_separator = any(
        _TABLE_SEPARATOR_RE.match(line.strip()) for line in table_lines
    )
    for index, table_line in enumerate(table_lines):
        line = table_line.strip()
        if _TABLE_SEPARATOR_RE.match(line):
            continue
        cells = _table_cells(line)
        if (
            not headers
            and index == 0
            and len(table_lines) >= 2
            and _TABLE_SEPARATOR_RE.match(table_lines[1].strip())
        ):
            headers = cells
            continue
        if not has_separator and index == 0 and len(table_lines) > 1:
            headers = cells
            continue
        rows.append(cells)
    spans: list[str] = []
    for cells in rows:
        if headers and len(headers) == len(cells):
            combined = ", ".join(
                f"{header} {cell}".strip()
                for header, cell in zip(headers, cells)
                if header or cell
            )
        else:
            combined = ", ".join(cell for cell in cells if cell)
        combined = re.sub(r"\s+", " ", combined).strip()
        if combined:
            spans.append(combined)
    return spans


def _evidence_spans(pages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for page_entry in pages:
        page = page_entry["page"]
        text = page_entry["text"]
        seen: set[str] = set()
        pieces: list[str] = []
        pending_heading = ""
        lines = text.replace("\r\n", "\n").split("\n")
        prose_lines: list[str] = []

        def flush_prose() -> None:
            nonlocal pending_heading
            if not prose_lines:
                return
            chunk = "\n".join(prose_lines)
            prose_lines.clear()
            for segment in av._split_sentences(chunk):
                if _is_heading_segment(segment):
                    pending_heading = (
                        f"{pending_heading} {segment}".strip()
                        if pending_heading
                        else segment.strip()
                    )
                    continue
                if pending_heading:
                    pieces.append(f"{pending_heading} {segment.strip()}")
                    pending_heading = ""
                else:
                    pieces.append(segment)

        index = 0
        while index < len(lines):
            line = lines[index].strip()
            if _is_table_line(line):
                flush_prose()
                table_lines: list[str] = []
                while index < len(lines) and _is_table_line(lines[index].strip()):
                    table_lines.append(lines[index].strip())
                    index += 1
                pieces.extend(_table_row_spans(table_lines))
                continue
            prose_lines.append(lines[index])
            index += 1
        flush_prose()
        if pending_heading:
            pieces.append(pending_heading)
        for piece in pieces:
            cleaned = re.sub(r"\s+", " ", piece).strip()
            if len(cleaned) < 2:
                continue
            key = cleaned.casefold()
            if key in seen:
                continue
            seen.add(key)
            spans.append({"page": page, "text": cleaned})
    return spans


def _canonical_token(token: str) -> str:
    lowered = token.lower()
    alias = _INFLECTION_ALIASES.get(lowered, lowered)
    stemmed = av._stem(alias)
    for candidate in (lowered, alias, stemmed, av._stem(lowered)):
        if candidate in _SYNONYM_MAP:
            return _SYNONYM_MAP[candidate]
    return stemmed


def _normalize_surface(text: str) -> str:
    value = text
    # "Project Orion" and "Orion" refer to the same named document subject;
    # the generic designator "Project" adds no entity distinction.
    value = re.sub(
        r"\bProject\s+(?=[A-Z][A-Za-z0-9-]*\b)",
        "",
        value,
    )
    value = re.sub(
        r"(?i)\b(?:lifts?|lifted|lifting)\s+off\b|\bliftoff\b",
        "launch",
        value,
    )
    value = re.sub(
        r"(?i)\b(continues?|continued|continuing|proceeds?|proceeded|proceeding)"
        r"\s+(?:with|by)\b",
        "uses",
        value,
    )
    value = re.sub(
        r"(?i)\b([A-Za-z][A-Za-z0-9-]*"
        r"(?:\s+[A-Za-z][A-Za-z0-9-]*)?)\s+"
        r"(?:is|are|was|were)\s+(needed|required)\b",
        r"\2 \1",
        value,
    )
    return value


def _strip_meta_framing(text: str) -> str:
    value = text.strip()
    # "The result of X is stated as Y" asserts X = Y; keep both parts.
    value = re.sub(
        r"(?is)^\s*the results?\s+of\s+(.+?)\s+(?:is|was|are|were)\s+"
        r"(?:(?:explicitly|clearly|directly|specifically|plainly)\s+)?"
        r"(?:stated|reported|described|presented|given|recorded|listed)\s+"
        r"as\s+(.+?)\s*$",
        r"\1 \2",
        value,
    )
    value = re.sub(
        r"(?i)^\s*(?:according to\s+(?:the\s+)?"
        r"(?:document|paper|text|passage|excerpt|source),?\s*)?"
        r"(?:(?:the\s+)?(?:document|paper|text|excerpt|passage|source|answer|"
        r"page\s+\d+)\s+"
        r"(?:(?:explicitly|clearly|directly|specifically|plainly|also|further)\s+)?"
        r"(?:states?|says?|reports?|notes?|mentions?|explains?|describes?|"
        r"confirms?|indicates?|shows?|specifies?|records?|lists?|presents?)\s+"
        r"(?:that\s+)?)?",
        "",
        value,
    )
    value = re.sub(
        r"(?i)\s+(?:is|are|was|were)\s+"
        r"(?:(?:explicitly|clearly|directly|specifically|plainly|also|further)\s+)?"
        r"(?:reported|stated|mentioned|described|presented|listed|given|shown|"
        r"noted|discussed|provided|recorded|written)\b"
        r"(?:\s+(?:here|above|below|in\s+(?:the\s+)?"
        r"(?:document|paper|text|table|figure|section|excerpt|answer|source|"
        r"context|passage)))?\s*$",
        "",
        value,
    )
    return value.strip()


def _verification_sequence(text: str) -> list[str]:
    return _support_tokens(text)


def _support_tokens(text: str) -> list[str]:
    """Ordered content tokens used for local support checks."""
    if not isinstance(text, str) or not text.strip():
        return []
    normalized_text = _strip_meta_framing(_normalize_surface(text))
    masked = _MATH_TOKEN_RE.sub(" ", normalized_text)
    masked = av._BIG_O_PATTERN.sub(" ", masked)
    masked = av._strip_math_notation(masked)
    tokens: list[str] = []
    word_matches = list(re.finditer(r"[A-Za-z][A-Za-z0-9]*", masked))
    word_lowers = [match.group(0).lower() for match in word_matches]
    for word_index, match in enumerate(word_matches):
        raw = match.group(0)
        lowered = raw.lower()
        # Preserve single-letter entity labels such as "Model A" / "Model B"
        # so swapped values across entities cannot collapse to the same tokens.
        if len(raw) == 1 and raw.isupper() and match.start() > 0:
            label = "@" + lowered
            if label not in tokens:
                tokens.append(label)
            continue
        if lowered in _PASSIVE_GET_FORMS:
            next_word = word_lowers[word_index + 1] if word_index + 1 < len(word_lowers) else ""
            next_two = word_lowers[word_index + 2] if word_index + 2 < len(word_lowers) else ""
            if _looks_past_participle(next_word) or (
                next_word.endswith("ly") and _looks_past_participle(next_two)
            ):
                continue
        if lowered in _GRAMMATICAL_STOPWORDS:
            continue
        if lowered in _NUMBER_WORDS or lowered == "one":
            continue
        if lowered in {"percent", "percentage", "pct"}:
            continue
        if (
            match.start() > 0
            and masked[match.start() - 1].isdigit()
            and lowered in av._NUMERIC_UNIT_ALIASES
        ):
            continue
        canonical = _canonical_token(lowered)
        if canonical in _GRAMMATICAL_STOPWORDS:
            continue
        tokens.append(canonical)
    return tokens


def _is_subsequence(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    if not needle:
        return False
    iterator = iter(haystack)
    return all(any(item == candidate for candidate in iterator) for item in needle)


def _claim_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for token in _support_tokens(text):
        if token and token not in tokens:
            tokens.append(token)
    return tokens


def _span_tokens(text: str) -> set[str]:
    return set(_support_tokens(text))


def _normalized_number_key(raw: str) -> str:
    lowered = raw.strip().lower()
    if lowered in _NUMBER_WORDS:
        return str(_NUMBER_WORDS[lowered])
    return lowered


def extract_number_keys(text: str) -> list[str]:
    """Return canonical asserted numeric claims (units/percent/words)."""
    if not isinstance(text, str) or not text:
        return []
    masked = av._strip_math_notation(text).replace(r"\%", "%")
    keys: list[str] = []
    for token in av.extract_numeric_claims(masked, strip_math=False):
        if token["key"] not in keys:
            keys.append(token["key"])
    for match in _WORD_NUMBER_RE.finditer(masked):
        suffix = masked[match.end():]
        key = str(_NUMBER_WORDS[match.group(1).lower()])
        if re.match(r"\s*(?:%|percent(?:age)?\b|pct\b)", suffix, flags=re.IGNORECASE):
            key += "%"
        if key not in keys:
            keys.append(key)
    return keys


def _numeric_context_tokens(text: str) -> frozenset[str]:
    value = _strip_meta_framing(_normalize_surface(text))
    tokens: set[str] = set()
    word_matches = list(re.finditer(r"[A-Za-z][A-Za-z0-9]*", value))
    word_lowers = [match.group(0).lower() for match in word_matches]
    for word_index, match in enumerate(word_matches):
        raw = match.group(0)
        lowered = raw.lower()
        if len(raw) == 1 and raw.isupper() and match.start() > 0:
            tokens.add("@" + lowered)
            continue
        if lowered in _PASSIVE_GET_FORMS:
            next_word = word_lowers[word_index + 1] if word_index + 1 < len(word_lowers) else ""
            next_two = word_lowers[word_index + 2] if word_index + 2 < len(word_lowers) else ""
            if _looks_past_participle(next_word) or (
                next_word.endswith("ly") and _looks_past_participle(next_two)
            ):
                continue
        if lowered in _GRAMMATICAL_STOPWORDS:
            continue
        if lowered in _NUMBER_WORDS or lowered == "one":
            continue
        if lowered in {"percent", "percentage", "pct"}:
            continue
        if (
            match.start() > 0
            and value[match.start() - 1].isdigit()
            and lowered in av._NUMERIC_UNIT_ALIASES
        ):
            continue
        canonical = _canonical_token(lowered)
        if canonical in _GRAMMATICAL_STOPWORDS:
            continue
        tokens.add(canonical)
    return frozenset(tokens)


def _split_numeric_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    conjunction = re.compile(
        r"(?i)(?:,\s*|\s+)(?:and|but|while|whereas|however)\s+"
    )
    for sentence in av._split_sentences(text):
        for piece in re.split(r"\s*;\s*|\s+\u2014\s+|\s+\u2013\s+", sentence):
            piece = piece.strip()
            if not piece:
                continue
            start = 0
            for match in conjunction.finditer(piece):
                left = piece[start:match.start()].strip(" ,")
                right = piece[match.end():].strip()
                if not left or not right or len(left.split()) < 2:
                    continue
                right_factual = bool(
                    _FINITE_VERB_RE.search(right)
                    or av.extract_numeric_claims(right)
                    or any(
                        word.lower() in _VERB_SURFACE
                        for word in re.findall(r"[A-Za-z][A-Za-z0-9]*", right)
                    )
                )
                if not right_factual:
                    continue
                clauses.append(left)
                start = match.end()
            tail = piece[start:].strip()
            if tail:
                clauses.append(tail)
    return [clause for clause in clauses if clause.strip()]


def _numeric_local_segment_context(
    clause: str,
    start: int,
    end: int,
    spans: Sequence[tuple[int, int, str, str]],
) -> frozenset[str]:
    """Return entity/attribute tokens introducing one numeric value.

    A sentence that lists several metrics (for example ``dry mass is 185 kg,
    solar array output is 420 W``) must bind each value to the words leading
    up to it rather than to the union of every attribute in the sentence.
    Table rows such as ``Primary orbit, 520 km circular ... Payload power,
    310 W`` follow the same label-before-value layout.
    """
    previous_end = 0
    for span_start, span_end, _key, _raw in sorted(
        spans, key=lambda item: item[0],
    ):
        if span_start == start and span_end == end:
            break
        if span_end <= start:
            previous_end = span_end
    prefix = clause[previous_end:start]
    return _numeric_context_tokens(prefix)


def _extract_numeric_assertions(text: str) -> list[dict[str, Any]]:
    """Extract numeric values together with their local entity/attribute context."""
    if not isinstance(text, str) or not text.strip():
        return []
    # Citation labels such as "(Page 1)" are not factual numeric assertions.
    masked = av._strip_math_notation(av._strip_citations(text)).replace(r"\%", "%")
    assertions: list[dict[str, Any]] = []
    previous_owner: frozenset[str] = frozenset()
    for clause_index, clause in enumerate(_split_numeric_clauses(masked)):
        spans: list[tuple[int, int, str, str]] = []
        for token in av.extract_numeric_claims(clause, strip_math=False):
            spans.append(
                (token["start"], token["end"], token["key"], token["raw"])
            )
        for match in _WORD_NUMBER_RE.finditer(clause):
            suffix = clause[match.end():]
            key = str(_NUMBER_WORDS[match.group(1).lower()])
            end = match.end()
            if re.match(r"\s*(?:%|percent(?:age)?\b|pct\b)", suffix, flags=re.IGNORECASE):
                key += "%"
            if key not in {
                item[2] for item in spans
            }:
                spans.append((match.start(), end, key, match.group(0)))
        if not spans:
            continue
        blanked = list(clause)
        for start, end, _key, _raw in spans:
            for position in range(max(0, start), min(len(blanked), end)):
                blanked[position] = " "
        context = _numeric_context_tokens("".join(blanked))
        clause_labels = frozenset(_context_labels(context))
        for start, end, key, raw in sorted(spans, key=lambda item: item[0]):
            if len(spans) > 1:
                local_context = _numeric_local_segment_context(
                    clause, start, end, spans,
                )
                assertion_context = local_context or context
            else:
                assertion_context = context
            local_labels = frozenset(_context_labels(assertion_context))
            if local_labels:
                owner_labels = local_labels
            elif previous_owner:
                owner_labels = previous_owner
            else:
                owner_labels = clause_labels
            previous_owner = owner_labels
            assertions.append({
                "key": key,
                "raw": raw.strip() or key,
                "context": assertion_context,
                "owner_labels": owner_labels,
                "clause_id": clause_index,
            })
    return assertions


def _context_labels(tokens: Iterable[str]) -> set[str]:
    return {token for token in tokens if token.startswith("@")}


def _numeric_context_similarity(
    claim_context: frozenset[str],
    evidence_context: frozenset[str],
) -> float:
    if not claim_context or not evidence_context:
        return 0.0
    claim_labels = _context_labels(claim_context)
    evidence_labels = _context_labels(evidence_context)
    if claim_labels and evidence_labels and not (claim_labels & evidence_labels):
        return 0.0
    shared = claim_context & evidence_context
    if not shared:
        return 0.0
    # A claim clause may omit a subject/attribute already established earlier
    # in the sentence ("The model has 8 layers and 12 layers"). Its context is
    # then a subset of the evidence context and should still bind to it.
    if claim_context <= evidence_context:
        return 1.0
    # Use overlap similarity rather than Jaccard: a claim clause often adds a
    # legitimate paraphrase/specifier (for example "lift off" or "for Project
    # Orion") while sharing the entity/attribute context that binds a numeric
    # value. Dividing by the smaller context keeps the existing subset rule
    # continuous and lets those paraphrases bind to the right evidence while
    # still separating different entities/attributes.
    similarity = len(shared) / min(len(claim_context), len(evidence_context))
    if claim_labels and not evidence_labels:
        similarity *= 0.85
    elif evidence_labels and not claim_labels:
        similarity *= 0.95
    return similarity


_NUMERIC_CONTEXT_THRESHOLD = 0.5


def _conflicting_numeric_pairs(
    assertions: Sequence[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Find different values asserted for the same quantity in one text.

    Multiple numbers in the *same* clause (dates, ranges, dimensions) are not
    conflicts. Different values in separate clauses conflict when they share
    the same entity/attribute context (for example "8 layers and 12 layers").
    Entity labels (``Model A`` vs ``Model B``) distinguish assertions.
    """
    conflicts: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for left_index, left in enumerate(assertions):
        left_context = left["context"]
        if not left_context:
            continue
        for right in assertions[left_index + 1:]:
            right_context = right["context"]
            if not right_context:
                continue
            if left["key"] == right["key"]:
                continue
            if left.get("clause_id") == right.get("clause_id"):
                continue
            left_labels = _context_labels(left_context)
            right_labels = _context_labels(right_context)
            if left_labels and right_labels and not (left_labels & right_labels):
                continue
            if (
                left_context == right_context
                or left_context <= right_context
                or right_context <= left_context
            ):
                conflicts.append((left, right))
    return conflicts


def _internal_numeric_conflict(assertions: Sequence[dict[str, Any]]) -> bool:
    return bool(_conflicting_numeric_pairs(assertions))


def _numeric_support_analysis(
    claim_assertions: Sequence[dict[str, Any]],
    evidence_assertions: Sequence[dict[str, Any]],
    available_keys: set[str],
) -> tuple[list[str], list[str], list[str]]:
    """Return (supported, contradicted, unsupported) keys for claim values."""
    if _internal_numeric_conflict(claim_assertions):
        return [], [item["key"] for item in claim_assertions], []
    evidence_conflicts = _conflicting_numeric_pairs(evidence_assertions)
    if evidence_conflicts:
        # Evidence itself asserts two different values for the same context;
        # fail closed if the claim touches that conflicting context.
        conflicting_contexts = [
            context
            for conflict in evidence_conflicts
            for context in (conflict[0]["context"], conflict[1]["context"])
        ]
        for assertion in claim_assertions:
            if any(
                _numeric_context_similarity(assertion["context"], context) >= _NUMERIC_CONTEXT_THRESHOLD
                for context in conflicting_contexts
            ):
                return [], [item["key"] for item in claim_assertions], []
    supported: list[str] = []
    contradicted: list[str] = []
    unsupported: list[str] = []
    for assertion in claim_assertions:
        key = assertion["key"]
        context = assertion["context"]
        if not context:
            if key in available_keys:
                supported.append(key)
            else:
                unsupported.append(key)
            continue
        claim_owners = assertion.get("owner_labels", frozenset())
        candidates = [
            (
                _numeric_context_similarity(context, evidence["context"]),
                evidence,
            )
            for evidence in evidence_assertions
            if evidence["context"]
            and not (
                claim_owners
                and evidence.get("owner_labels")
                and not (claim_owners & evidence["owner_labels"])
            )
        ]
        candidates = [
            item for item in candidates if item[0] >= _NUMERIC_CONTEXT_THRESHOLD
        ]
        if not candidates:
            unsupported.append(key)
            continue
        best = max(score for score, _evidence in candidates)
        top = [
            evidence for score, evidence in candidates
            if score >= best - 0.05
        ]
        if any(evidence["key"] == key for evidence in top):
            supported.append(key)
        else:
            contradicted.append(key)
    return supported, contradicted, unsupported


def _numeric_residual_tokens(text: str) -> list[str]:
    """Substantive non-numeric claim terms used to bind a number to its claim."""
    masked = av._strip_math_notation(text or "").replace(r"\%", "%")
    chars = list(masked)
    for token in av.extract_numeric_claims(masked, strip_math=False):
        for position in range(
            max(0, token["start"]),
            min(len(chars), token["end"]),
        ):
            chars[position] = " "
    return _support_tokens("".join(chars))


def _span_covers_numeric_claim_terms(claim_text: str, span_text: str) -> bool:
    """Reject numeric support when the span omits substantive claim terms.

    A matching number alone must not authorize an unrelated attachment such as
    "with dropout" or "which uses encryption".
    """
    # Possessive/linking "has"/"contains" is implicit in table rows such as
    # "Model B, Layers 12"; it must not block a correctly bound numeric row.
    claim_tokens = [
        token
        for token in _numeric_residual_tokens(claim_text)
        if token != "contain"
    ]
    if not claim_tokens:
        return True
    span_tokens = _numeric_residual_tokens(span_text)
    if not span_tokens:
        return False
    return all(
        any(_token_matches(token, candidate) for candidate in span_tokens)
        for token in claim_tokens
    )


def _span_supports_numeric_claim(claim_text: str, span_text: str) -> bool:
    """True when every numeric assertion in the claim is grounded in the span."""
    claim_assertions = _extract_numeric_assertions(claim_text)
    if not claim_assertions:
        return False
    evidence_assertions = _extract_numeric_assertions(span_text)
    if not evidence_assertions:
        return False
    available = {assertion["key"] for assertion in evidence_assertions}
    supported, contradicted, unsupported = _numeric_support_analysis(
        claim_assertions,
        evidence_assertions,
        available,
    )
    return bool(supported) and not contradicted and not unsupported


def _numeric_multi_span_support(
    claim_text: str,
    evidence_spans: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    """Support one claim whose asserted values come from several evidence spans.

    For example a sentence listing three separate metrics may be verified
    across three source sentences/table rows. Each numeric assertion must be
    supported by at least one span, and every non-numeric claim term must occur
    in the union of those supporting spans so unrelated attachments are not
    silently authorized.
    """
    claim_assertions = _extract_numeric_assertions(claim_text)
    if not claim_assertions:
        return None
    supported_keys: set[str] = set()
    supporting_spans: list[dict[str, Any]] = []
    for span in evidence_spans:
        evidence_assertions = _extract_numeric_assertions(span["text"])
        if not evidence_assertions:
            continue
        available = {item["key"] for item in evidence_assertions}
        span_supports_any = False
        for assertion in claim_assertions:
            supported, contradicted, unsupported = _numeric_support_analysis(
                [assertion], evidence_assertions, available,
            )
            if (
                assertion["key"] in supported
                and not contradicted
                and not unsupported
            ):
                supported_keys.add(assertion["key"])
                span_supports_any = True
        if span_supports_any:
            supporting_spans.append(span)
    if len(supported_keys) < len({
        assertion["key"] for assertion in claim_assertions
    }):
        return None
    if not supporting_spans:
        return None
    span_tokens: set[str] = set()
    for span in supporting_spans:
        span_tokens.update(_numeric_residual_tokens(span["text"]))
    claim_tokens = _numeric_residual_tokens(claim_text)
    if any(
        not any(_token_matches(token, candidate) for candidate in span_tokens)
        for token in claim_tokens
    ):
        return None
    return supporting_spans[0]


def _page_number_keys(page: dict[str, Any]) -> set[str]:
    return set(extract_number_keys(page.get("text", "")))


def _relevant_numeric_pages(
    claim_text: str,
    pages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    claim_tokens = set(_claim_tokens(claim_text))
    if not claim_tokens:
        return []
    scored: list[tuple[int, dict[str, Any]]] = []
    for page in pages:
        page_tokens = _span_tokens(page["text"])
        shared = len(claim_tokens & page_tokens)
        if shared > 0:
            scored.append((shared, page))
    if not scored:
        return []
    best = max(score for score, _page in scored)
    return [page for score, page in scored if score == best]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _default_embed(texts: Sequence[str]) -> list[list[float]] | None:
    try:
        from services import vector_service

        raw = vector_service.embedding_function(list(texts))
        return [
            [float(value) for value in vector]
            for vector in raw
        ]
    except Exception:
        return None


def _embed_texts(
    texts: Sequence[str],
    embed_fn: Callable[[Sequence[str]], list[list[float]] | None] | None,
) -> list[list[float]] | None:
    if not texts:
        return []
    active_embed = embed_fn or _default_embed
    try:
        vectors = active_embed(list(texts))
    except Exception:
        return None
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        return None
    result: list[list[float]] = []
    for vector in vectors:
        try:
            values = [float(value) for value in vector]
        except (TypeError, ValueError):
            return None
        if not values or any(not math.isfinite(value) for value in values):
            return None
        result.append(values)
    return result


def _score_spans(
    claim_text: str,
    spans: Sequence[dict[str, Any]],
    embed_fn: Callable[[Sequence[str]], list[list[float]] | None] | None = None,
) -> list[dict[str, Any]]:
    claim_tokens = _claim_tokens(claim_text)
    claim_set = set(claim_tokens)
    scored: list[dict[str, Any]] = []
    for span in spans:
        span_tokens = _span_tokens(span["text"])
        shared = claim_set & span_tokens
        ratio = len(shared) / len(claim_set) if claim_set else 0.0
        superlean = len(claim_set) - len(shared)
        score = len(shared) + ratio
        scored.append({
            **span,
            "shared_tokens": sorted(shared),
            "shared_count": len(shared),
            "claim_token_count": len(claim_set),
            "coverage": ratio,
            "unmatched_count": superlean,
            "lexical_score": score,
            "similarity": None,
        })
    scored.sort(
        key=lambda item: (
            item["lexical_score"],
            item["shared_count"],
            len(item["text"]),
        ),
        reverse=True,
    )
    shortlist = scored[: max(MAX_EVIDENCE_SPANS_PER_CLAIM + 4, 10)]
    if embed_fn is False or not shortlist:
        return scored if embed_fn is False else shortlist
    if embed_fn is None and claim_set == set() and not claim_text.strip():
        return shortlist
    vectors = _embed_texts(
        [claim_text] + [item["text"] for item in shortlist],
        embed_fn if callable(embed_fn) else None,
    )
    if vectors is not None:
        claim_vector = vectors[0]
        for item, vector in zip(shortlist, vectors[1:]):
            item["similarity"] = _cosine(claim_vector, vector)
        shortlist.sort(
            key=lambda item: (
                (item["similarity"] or 0.0) + 0.25 * item["coverage"],
                item["lexical_score"],
            ),
            reverse=True,
        )
    return shortlist


def retrieve_evidence_for_claim(
    claim: str | dict[str, Any],
    pages: Sequence[dict[str, Any]],
    *,
    document_id: str | None = None,
    top_k: int = MAX_EVIDENCE_SPANS_PER_CLAIM,
    embed_fn: Callable[[Sequence[str]], list[list[float]] | None] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve same-document evidence spans for one claim."""
    claim_text = claim.get("text", "") if isinstance(claim, dict) else claim
    cited_pages = (
        sorted({
            page for page in claim.get("cited_pages", [])
            if isinstance(page, int) and not isinstance(page, bool) and page > 0
        })
        if isinstance(claim, dict)
        else []
    )
    normalized = normalize_evidence_pages(pages, document_id=document_id)
    if cited_pages:
        cited_set = set(cited_pages)
        scope = [page for page in normalized if page["page"] in cited_set]
    else:
        scope = normalized
    spans = _evidence_spans(scope)
    return _score_spans(claim_text, spans, embed_fn=embed_fn)[: max(1, top_k)]


def _page_text_map(pages: Sequence[dict[str, Any]]) -> dict[int, str]:
    return {page["page"]: page["text"] for page in pages}


def _joined_scope_text(pages: Sequence[dict[str, Any]]) -> str:
    return "\n".join(f"Page {page['page']}:\n{page['text']}" for page in pages)


def _normalize_phrase_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[-_]", " ", text.lower())).strip()


def _contains_term(text: str, term: str) -> bool:
    normalized_term = _normalize_phrase_text(term)
    normalized_text = _normalize_phrase_text(text)
    if not normalized_term:
        return False
    return re.search(
        rf"(?<![a-z0-9]){re.escape(normalized_term)}(?![a-z0-9])",
        normalized_text,
    ) is not None


_SUPERSCRIPT_TRANSLATION = str.maketrans({
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁻": "-", "⁺": "+",
})
_SUBSCRIPT_TRANSLATION = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "₋": "-", "₊": "+",
})
_MATH_CHAR_TRANSLATION = str.maketrans({
    "−": "-", "–": "-", "×": "·", "⋅": "·", "∗": "·",
    "*": "·", "÷": "/",
})
_LATEX_SYMBOL_REPLACEMENTS = {
    "\\alpha": "α", "\\beta": "β", "\\gamma": "γ", "\\delta": "δ",
    "\\epsilon": "ε", "\\zeta": "ζ", "\\eta": "η", "\\theta": "θ",
    "\\iota": "ι", "\\kappa": "κ", "\\lambda": "λ", "\\mu": "μ",
    "\\nu": "ν", "\\xi": "ξ", "\\omicron": "ο", "\\pi": "π",
    "\\rho": "ρ", "\\sigma": "σ", "\\tau": "τ", "\\upsilon": "υ",
    "\\phi": "φ", "\\chi": "χ", "\\psi": "ψ", "\\omega": "ω",
    "\\Gamma": "γ", "\\Delta": "δ", "\\Theta": "θ", "\\Lambda": "λ",
    "\\Xi": "ξ", "\\Pi": "π", "\\Sigma": "σ", "\\Phi": "φ",
    "\\Psi": "ψ", "\\Omega": "ω",
    "\\partial": "∂", "\\sum": "∑", "\\prod": "∏", "\\int": "∫",
    "\\approx": "≈", "\\pm": "±", "\\in": "∈", "\\to": "→",
    "\\rightarrow": "→",
}
_MATH_SYMBOL_CLASS = r"a-z0-9α-ω∂∑∏∫∞√_^/·*+\-().\[\]=<>≤≥≠≈±∈→ "
_GREEK_SYMBOL_NAMES = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta",
    "ε": "epsilon", "ζ": "zeta", "η": "eta", "θ": "theta",
    "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu",
    "ν": "nu", "ξ": "xi", "ο": "omicron", "π": "pi",
    "ρ": "rho", "σ": "sigma", "τ": "tau", "υ": "upsilon",
    "φ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega",
    "∂": "partial", "∑": "sum", "∏": "prod", "∫": "int",
    "∞": "infty",
}


def _equations_view(text: str) -> str:
    """Spell Greek math symbols as names for ASCII equation extraction."""
    value = text or ""
    for symbol, name in _GREEK_SYMBOL_NAMES.items():
        value = value.replace(symbol, name)
        upper = symbol.upper()
        if upper != symbol:
            value = value.replace(upper, name)
    return value


def _subscripts_to_underscore(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        return match.group("base") + "_" + match.group("sub").translate(
            _SUBSCRIPT_TRANSLATION
        )
    return re.sub(
        r"(?P<base>[A-Za-z0-9)\]]+)(?P<sub>[₀₁₂₃₄₅₆₇₈₉₋₊]+)",
        replace,
        text,
    )


def _superscripts_to_caret(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        return match.group("base") + "^" + match.group("sup").translate(
            _SUPERSCRIPT_TRANSLATION
        )
    return re.sub(
        r"(?P<base>[A-Za-z0-9)\]]+)(?P<sup>[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)",
        replace,
        text,
    )


def _replace_indexed_roots(text: str) -> str:
    value = text
    pattern = re.compile(
        r"\\sqrt\s*\[([^\]]+)\]\s*(?:\{([^{}]*)\}|([A-Za-z0-9]))"
    )
    for _ in range(60):
        match = pattern.search(value)
        if match is None:
            break
        index = match.group(1).strip()
        argument = (match.group(2) if match.group(2) is not None else match.group(3))
        value = (
            value[:match.start()]
            + f"rootidx[{index}]({argument})"
            + value[match.end():]
        )
    unicode_roots = {
        "∛": "3",
        "∜": "4",
    }
    for symbol, index in unicode_roots.items():
        symbol_pattern = re.compile(
            re.escape(symbol)
            + r"\s*(?:\(([^()]*)\)|\{([^{}]*)\}|([A-Za-z0-9]+))"
        )
        for _ in range(30):
            match = symbol_pattern.search(value)
            if match is None:
                break
            argument = next(
                (group for group in match.groups() if group is not None),
                "",
            )
            value = (
                value[:match.start()]
                + f"rootidx[{index}]({argument})"
                + value[match.end():]
            )
    return value


def _normalize_math_text(text: str) -> str:
    if not isinstance(text, str) or not text:
        return ""
    value = _subscripts_to_underscore(text)
    value = _superscripts_to_caret(value)
    value = _replace_indexed_roots(value)
    for command in sorted(
        _LATEX_SYMBOL_REPLACEMENTS, key=len, reverse=True
    ):
        value = re.sub(
            re.escape(command) + r"(?![A-Za-z])",
            _LATEX_SYMBOL_REPLACEMENTS[command],
            value,
        )
    value = av._linearize_latex(value)
    value = re.sub(
        r"√\s*\(\s*([A-Za-z0-9.]+)\s*\)",
        r"√\1",
        value,
    )
    value = re.sub(
        r"\(\s*([A-Za-z0-9.]+)\s*\)\s*/\s*\(\s*([A-Za-z0-9.]+)\s*\)",
        r"\1/\2",
        value,
    )
    value = value.replace("**", "^")
    value = re.sub(r"\s+", " ", value).strip().lower()
    value = value.translate(_MATH_CHAR_TRANSLATION)

    def _tidy_operator(match: re.Match[str]) -> str:
        operator = match.group(1)
        raw = match.group(0)
        has_leading_space = bool(raw) and raw[0].isspace()
        has_trailing_space = bool(raw) and raw[-1].isspace()
        # Preserve the word boundary before a unary sign ("is -10^-3") so the
        # signed fragment is not merged with the preceding word. Binary
        # operators such as "n - d" still collapse to "n-d".
        if (
            operator in {"+", "-"}
            and has_leading_space
            and not has_trailing_space
            and match.end() < len(value)
            and value[match.end()].isalnum()
        ):
            return " " + operator
        return operator

    value = re.sub(
        r"\s*([=^_/·*+\-<>≤≥≠≈±∈→])\s*",
        _tidy_operator,
        value,
    )
    value = re.sub(r"\{\s*([^{}]*?)\s*\}", r"\1", value)
    # A fraction numerator wrapped only for grouping, e.g. \frac{P_rx}{k_B T},
    # is algebraically the same as P_rx/(k_B T); remove the redundant leading
    # parentheses so LaTeX and plain-slash source notation compare equal.
    value = re.sub(
        r"\(\s*([a-z0-9α-ω_.^]+(?:\s+[a-z0-9α-ω_.^]+)*)\s*\)\s*/\s*(?=\()",
        r"\1/",
        value,
    )
    value = re.sub(
        r"(?<![a-z0-9α-ω])([a-zα-ω])\s+(?=[a-zα-ω][_^])",
        r"\1",
        value,
    )
    value = re.sub(r"\s+", " ", value).strip()
    return value


def _math_fragment_present(fragment: str, normalized_scope: str) -> bool:
    if not fragment:
        return True
    # A positive fragment must not match inside a differently signed
    # expression (``x^2`` is not supported by ``-x^2``). Fragments that
    # already carry their own sign still match at a normal boundary.
    if fragment[0] in "+-":
        lookbehind = r"(?<![a-z0-9α-ω])"
    else:
        lookbehind = r"(?<![a-z0-9α-ω+\-])"
    pattern = (
        lookbehind
        + re.escape(fragment)
        + r"(?![a-z0-9α-ω])"
    )
    return re.search(pattern, normalized_scope) is not None


def extract_math_fragments(text: str) -> list[str]:
    """Extract normalized non-Big-O math fragments from a claim.

    Big-O expressions are checked separately with the tolerance required for
    equivalent Unicode/LaTeX/ASCII notation. Here we cover exponents, scripts,
    fractions, roots, delimited math, and indexed roots so wrong values such
    as ``2^11`` for ``2^10`` or ``x_3`` for ``x_2`` are not masked as prose.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    normalized = _normalize_math_text(text)
    normalized = re.sub(
        r"\bo\s*\(((?:[^()]|\([^()]*\))*)\)",
        " ",
        normalized,
        flags=re.IGNORECASE,
    )
    fragments: list[str] = []

    def add(fragment: str) -> None:
        cleaned = fragment.strip(".,;:")
        if cleaned and cleaned not in fragments:
            fragments.append(cleaned)

    for match in re.finditer(
        r"rootidx\[[^\]]+\]\([^)]*\)",
        normalized,
    ):
        add(match.group(0))
    for match in re.finditer(
        r"√[a-z0-9]+(?:_[a-z0-9]+)?",
        normalized,
    ):
        add(match.group(0))
    for match in re.finditer(
        r"(?<![a-z0-9α-ω])[+-]?[a-z0-9α-ω]+"
        r"(?:[_^][+-]?[a-z0-9α-ω]+)+(?![a-z0-9α-ω])",
        normalized,
    ):
        add(match.group(0))
    # Short symbolic equalities/inequalities also work without delimiters
    # (for example "α = β + γ" or "a = b"). Requiring a very short left-hand
    # side avoids treating prose like "score = 0.5" as a formula fragment.
    for match in re.finditer(
        r"(?<![a-z0-9α-ω])"
        r"[a-zα-ω][a-z0-9α-ω_^]{0,2}"
        r"(?:=|≤|≥|≠|≈|<|>)"
        r"[a-z0-9α-ω√_^+\-·*/()∂∑∏∫∞.]+",
        normalized,
    ):
        add(match.group(0))
    if re.search(r"\\[dt]?frac\b", text):
        for match in re.finditer(
            r"(?<![a-z0-9])[a-z0-9]+/[a-z0-9]+(?![a-z0-9])",
            normalized,
        ):
            add(match.group(0))
    else:
        for match in re.finditer(
            r"(?<![a-z0-9])\d+(?:\.\d+)?/\d+(?:\.\d+)?(?![a-z0-9])",
            normalized,
        ):
            add(match.group(0))
    for match in _MATH_TOKEN_RE.finditer(text):
        content = match.group(0)
        if content.startswith("$$"):
            content = content[2:-2]
        elif content.startswith(("\\[", "\\(")):
            content = content[2:-2]
        elif content.startswith("$"):
            content = content[1:-1]
        normalized_content = _normalize_math_text(content)
        if not normalized_content:
            continue
        if re.fullmatch(
            r"o\s*\(((?:[^()]|\([^()]*\))*)\)",
            normalized_content,
            flags=re.IGNORECASE,
        ):
            continue
        if len(normalized_content) <= 80 and re.fullmatch(
            rf"[{_MATH_SYMBOL_CLASS}]+",
            normalized_content,
        ):
            add(normalized_content)
    return fragments


def _numbers_in_scope(
    claim_text: str,
    cited_pages: Sequence[int],
    scope_pages: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    numbers = extract_number_keys(claim_text)
    if not numbers:
        return None
    if cited_pages:
        numeric_scope = list(scope_pages)
    else:
        numeric_scope = _relevant_numeric_pages(claim_text, scope_pages)
    if not numeric_scope:
        return {
            "status": UNSUPPORTED,
            "reason": (
                "Numeric value(s) "
                + ", ".join(f"'{number}'" for number in numbers)
                + " are not supported by any relevant evidence page."
            ),
            "missing": numbers,
        }
    claim_assertions = _extract_numeric_assertions(claim_text)
    evidence_assertions: list[dict[str, Any]] = []
    for span in _evidence_spans(numeric_scope):
        evidence_assertions.extend(_extract_numeric_assertions(span["text"]))
    available = set(numbers)
    for assertion in evidence_assertions:
        available.add(assertion["key"])
    for page in numeric_scope:
        available |= _page_number_keys(page)
    supported, contradicted, unsupported = _numeric_support_analysis(
        claim_assertions,
        evidence_assertions,
        available,
    )
    if not contradicted and not unsupported:
        return None
    missing = contradicted + unsupported
    if contradicted:
        status = CONTRADICTED
        reason = (
            "Numeric value(s) "
            + ", ".join(f"'{number}'" for number in missing)
            + " do not match the asserted entity/attribute in the relevant evidence."
        )
    else:
        status = UNSUPPORTED
        reason = (
            "Numeric value(s) "
            + ", ".join(f"'{number}'" for number in missing)
            + " are not supported for the asserted entity/attribute by the relevant evidence."
        )
    return {
        "status": status,
        "reason": reason,
        "missing": missing,
    }


def _math_check(
    claim_text: str,
    scope_pages: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    scope_text = _joined_scope_text(scope_pages)
    claim_math = _equations_view(claim_text)
    scope_math = _equations_view(scope_text)
    unsupported = av.find_unsupported_expressions(claim_math, scope_math)
    if unsupported:
        return {
            "status": UNSUPPORTED,
            "reason": (
                "Mathematical expression(s) "
                + ", ".join(f"'{item}'" for item in unsupported)
                + " are absent from the allowed evidence."
            ),
        }
    math_warnings = av.find_math_warnings(claim_math, scope_math)
    if math_warnings:
        return {
            "status": CONTRADICTED,
            "reason": "; ".join(math_warnings[:2]),
        }
    claim_equations = set(av.extract_equations(claim_math))
    if claim_equations:
        evidence_equations = set(av.extract_equations(scope_math))
        missing_equations = sorted(claim_equations - evidence_equations)
        if missing_equations:
            return {
                "status": UNSUPPORTED,
                "reason": (
                    "Equation(s) "
                    + ", ".join(missing_equations)
                    + " are not present in the allowed evidence."
                ),
            }
    normalized_scope = _normalize_math_text(scope_text)
    missing_fragments = [
        fragment
        for fragment in extract_math_fragments(claim_text)
        if not _math_fragment_present(fragment, normalized_scope)
    ]
    if missing_fragments:
        return {
            "status": UNSUPPORTED,
            "reason": (
                "Mathematical expression(s) "
                + ", ".join(f"'{fragment}'" for fragment in missing_fragments)
                + " are absent from the allowed evidence."
            ),
        }
    return None


def _comparison_check(
    claim_text: str,
    scope_pages: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    claim_comparisons = av._extract_comparisons(claim_text)
    if not claim_comparisons:
        return None
    evidence_comparisons: list[dict[str, Any]] = []
    for page in scope_pages:
        for sentence in av._split_sentences(page["text"]):
            evidence_comparisons.extend(av._extract_comparisons(sentence))
    for comparison in claim_comparisons:
        outcomes = {
            av._comparison_consistency(comparison, candidate)
            for candidate in evidence_comparisons
        }
        outcomes.discard(None)
        if "consistent" in outcomes:
            continue
        if "conflict" in outcomes:
            return {
                "status": CONTRADICTED,
                "reason": (
                    f"Comparison '{comparison['description']}' conflicts with "
                    "the stated direction in the evidence."
                ),
            }
        return {
            "status": UNSUPPORTED,
            "reason": (
                f"Comparison '{comparison['description']}' is not supported "
                "by the evidence."
            ),
        }
    return None


_NEGATING_PREFIXES = ("un", "in", "im", "non", "dis", "ir", "il", "anti")


def _prefix_antonym(left: str, right: str) -> bool:
    if left == right or min(len(left), len(right)) < 5:
        return False
    longer, shorter = (left, right) if len(left) > len(right) else (right, left)
    for prefix in _NEGATING_PREFIXES:
        if longer == prefix + shorter:
            return True
    return False


def _has_negation(text: str) -> bool:
    # "not only ... but also" is additive, not a negated proposition.
    cleaned = re.sub(r"(?i)\bnot\s+(?:only|just)\b", "", text or "")
    return bool(_NEGATION_RE.search(cleaned))


def _canonical_antonym_map() -> dict[str, set[str]]:
    global _ANTONYM_CANONICAL_MAP
    if _ANTONYM_CANONICAL_MAP is None:
        mapping: dict[str, set[str]] = {}
        for left, right in _ANTONYM_GROUPS:
            left_key = _canonical_token(left)
            right_key = _canonical_token(right)
            if not left_key or not right_key or left_key == right_key:
                continue
            mapping.setdefault(left_key, set()).add(right_key)
            mapping.setdefault(right_key, set()).add(left_key)
        _ANTONYM_CANONICAL_MAP = mapping
    return _ANTONYM_CANONICAL_MAP


def _antonym_conflict(claim_text: str, evidence_text: str) -> str | None:
    claim_lower = set(re.findall(r"[a-z]+", claim_text.lower()))
    evidence_lower = set(re.findall(r"[a-z]+", evidence_text.lower()))
    claim_tokens = set(_claim_tokens(claim_text))
    evidence_tokens = _span_tokens(evidence_text)
    if not claim_tokens:
        return None
    if len(claim_tokens & evidence_tokens) / len(claim_tokens) < 0.5:
        return None
    claim_negative = _has_negation(claim_text)
    evidence_negative = _has_negation(evidence_text)
    canonical_map = _canonical_antonym_map()
    for claim_word in sorted(claim_tokens):
        opposites = canonical_map.get(claim_word)
        matching = sorted(opposites & evidence_tokens) if opposites else []
        if matching and claim_word not in evidence_tokens:
            if claim_negative != evidence_negative:
                continue
            return (
                f"'{claim_word}' conflicts with '{matching[0]}' in the evidence."
            )
    for word in claim_lower:
        opposites = _ANTONYM_MAP.get(word)
        matching = sorted(opposites & evidence_lower) if opposites else []
        if matching and word not in evidence_lower:
            if claim_negative != evidence_negative:
                continue
            return (
                f"'{word}' conflicts with '{matching[0]}' in the evidence."
            )
        for evidence_word in evidence_lower:
            if evidence_word == word:
                continue
            if not _prefix_antonym(word, evidence_word):
                continue
            longer_is_claim = len(word) > len(evidence_word)
            if longer_is_claim and evidence_negative and not claim_negative:
                # "inefficient" is consistent with "not efficient".
                continue
            if not longer_is_claim and claim_negative and not evidence_negative:
                continue
            if claim_negative != evidence_negative:
                continue
            return (
                f"'{word}' conflicts with negated form "
                f"'{evidence_word}' in the evidence."
            )
    return None


def _negation_conflict(claim_text: str, evidence_text: str) -> str | None:
    claim_negative = _has_negation(claim_text)
    evidence_negative = _has_negation(evidence_text)
    if claim_negative == evidence_negative:
        return None
    claim_tokens = set(_claim_tokens(claim_text))
    evidence_tokens = _span_tokens(evidence_text)
    if not claim_tokens or not evidence_tokens:
        return None
    shared = claim_tokens & evidence_tokens
    if not shared:
        return None
    if claim_tokens.issubset(evidence_tokens):
        return "The claim's polarity (negation) conflicts with the evidence."
    if len(shared) >= 2 and len(shared) / len(claim_tokens) >= 0.8:
        return "The claim's polarity (negation) conflicts with the evidence."
    return None


def _global_contradiction_check(
    claim_text: str,
    top_spans: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    for span in top_spans[:MAX_EVIDENCE_SPANS_PER_CLAIM]:
        antonym = _antonym_conflict(claim_text, span["text"])
        if antonym:
            return {
                "status": CONTRADICTED,
                "reason": antonym,
                "evidence_page": span["page"],
                "evidence_quote": span["text"][:MAX_QUOTE_CHARS],
            }
        negation = _negation_conflict(claim_text, span["text"])
        if negation:
            return {
                "status": CONTRADICTED,
                "reason": negation,
                "evidence_page": span["page"],
                "evidence_quote": span["text"][:MAX_QUOTE_CHARS],
            }
        role = _role_compatibility(claim_text, span["text"])
        if role == "reversed":
            return {
                "status": CONTRADICTED,
                "reason": (
                    "The claim's subject/object roles are reversed relative to "
                    "the evidence."
                ),
                "evidence_page": span["page"],
                "evidence_quote": span["text"][:MAX_QUOTE_CHARS],
            }
    return None


def _qualitative_check(
    claim_text: str,
    top_spans: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    evidence_focus = " ".join(span["text"] for span in top_spans)
    # "not only X but also Y" asserts X and Y; it is not a restrictive
    # "only X" qualifier.
    scan_text = re.sub(r"(?i)\bnot\s+(?:only|just)\b", "", claim_text)
    for match in _QUALITATIVE_PATTERN.finditer(scan_text):
        term = match.group(0).lower()
        normalized_key = term.replace("-", " ")
        alternatives = _QUALITATIVE_NEUTRAL.get(
            normalized_key,
            {normalized_key},
        )
        if any(_contains_term(evidence_focus, alt) for alt in alternatives):
            continue
        return {
            "status": UNSUPPORTED,
            "reason": (
                f"Qualitative/strong qualifier '{match.group(0)}' is not "
                "supported by the matching evidence."
            ),
        }
    return None


def _extract_json_object(text: str) -> Any:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.I | re.S)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(cleaned[start:end + 1])


def generate_judge_response(
    prompt: str,
    *,
    provider: str | None = None,
    client: Any = None,
) -> tuple[str | None, dict[str, Any]]:
    """Indirection so tests can mock verification without live providers."""
    from services import llm_provider

    return llm_provider.generate_judge_response(
        prompt,
        provider=provider,
        client=client,
    )


def _build_judge_prompt(
    items: Sequence[dict[str, Any]],
) -> str:
    payload = []
    for item in items:
        payload.append({
            "id": item["claim"]["id"],
            "claim": item["claim"]["text"],
            "cited_pages": item["claim"]["cited_pages"],
            "evidence": [
                {
                    "page": span["page"],
                    "text": span["text"][:600],
                }
                for span in item["spans"][:4]
            ],
        })
    instructions = (
        "You are an independent evidence verifier. For each claim, use ONLY "
        "the supplied same-document evidence. Do not use outside knowledge and "
        "do not assume that shared words prove support. Classify every claim:\n"
        "SUPPORTED: the evidence explicitly entails the claim (legitimate "
        "paraphrases count).\n"
        "CONTRADICTED: the evidence explicitly states the opposite or a "
        "conflicting value/direction.\n"
        "UNSUPPORTED: the evidence does not support the claim.\n"
        "INSUFFICIENT_EVIDENCE: the supplied evidence is too limited to decide.\n"
        "Quote the supporting/contradicting text VERBATIM from the supplied "
        "evidence and give its page. Return ONLY valid JSON in this shape: "
        '{"results":[{"id":1,"status":"SUPPORTED|UNSUPPORTED|CONTRADICTED|'
        "INSUFFICIENT_EVIDENCE\",\"evidence_page\":1,\"evidence_quote\":\"...\","
        "\"reason\":\"short reason\"}]}. Include every id exactly once. Never "
        "output chain-of-thought."
    )
    return (
        instructions
        + "\n\nCLAIMS_AND_EVIDENCE:\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def _normalize_quote_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().strip('"\'“”')).lower()


def _quote_grounded_in_evidence(
    quote: str,
    page_text: str,
) -> bool:
    normalized_quote = _normalize_quote_text(quote)
    if len(normalized_quote) < 4:
        return False
    normalized_page = _normalize_quote_text(page_text)
    if normalized_quote in normalized_page:
        return True
    # Allow a judge to shorten a quote with ellipses at a sentence boundary.
    parts = [
        _normalize_quote_text(part)
        for part in re.split(r"\s*(?:\.\.\.|…)\s*", quote)
        if len(_normalize_quote_text(part)) >= 4
    ]
    return bool(parts) and all(part in normalized_page for part in parts)


def _invalid_judge_record(
    item: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    claim = item["claim"]
    return {
        "id": claim["id"],
        "claim": claim["text"],
        "cited_pages": claim["cited_pages"],
        "status": INSUFFICIENT_EVIDENCE,
        "method": "llm_judge",
        "reason": reason,
        "evidence_page": None,
        "evidence_quote": "",
    }


def _parse_and_validate_judge_response(
    raw_text: str,
    items: Sequence[dict[str, Any]],
    *,
    embed_fn: Callable[[Sequence[str]], list[list[float]] | None] | None = None,
) -> tuple[dict[int, dict[str, Any]] | None, str | None]:
    try:
        parsed = _extract_json_object(raw_text)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None, "Malformed verification JSON response."
    if isinstance(parsed, dict):
        results = parsed.get("results")
        if results is None:
            results = parsed.get("claims")
    else:
        results = parsed
    if not isinstance(results, list):
        return None, "Verification response did not contain a results list."
    expected = {item["claim"]["id"]: item for item in items}
    validated: dict[int, dict[str, Any]] = {}
    duplicates: set[int] = set()
    for entry in results:
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("id", entry.get("claim_id"))
        if isinstance(raw_id, bool):
            continue
        if isinstance(raw_id, str) and raw_id.strip().isdigit():
            raw_id = int(raw_id.strip())
        if not isinstance(raw_id, int) or raw_id not in expected:
            continue
        if raw_id in validated:
            duplicates.add(raw_id)
            continue
        item = expected[raw_id]
        claim = item["claim"]
        status = entry.get("status", entry.get("verdict", entry.get("label")))
        if not isinstance(status, str):
            validated[raw_id] = _invalid_judge_record(
                item, "Verification response had no valid status."
            )
            continue
        status = status.strip().upper()
        if status not in CLAIM_STATUSES:
            validated[raw_id] = _invalid_judge_record(
                item, "Verification response used an unknown status."
            )
            continue
        page = entry.get(
            "evidence_page",
            entry.get("page", entry.get("evidencePage")),
        )
        if isinstance(page, bool):
            page = None
        if isinstance(page, str) and page.strip().isdigit():
            page = int(page.strip())
        if not isinstance(page, int) or page <= 0:
            page = None
        quote = entry.get("evidence_quote", entry.get("quote", ""))
        if not isinstance(quote, str):
            quote = ""
        quote = re.sub(r"\s+", " ", quote).strip()[:MAX_QUOTE_CHARS]
        reason = entry.get("reason", entry.get("explanation", ""))
        if not isinstance(reason, str):
            reason = ""
        reason = re.sub(r"\s+", " ", reason).strip()[:300]
        if status in {SUPPORTED, CONTRADICTED}:
            supplied_by_page: dict[int, list[str]] = {}
            for span in item["spans"][:4]:
                supplied_by_page.setdefault(span["page"], []).append(
                    span["text"][:600]
                )
            if page not in supplied_by_page:
                validated[raw_id] = _invalid_judge_record(
                    item,
                    "Verification cited a page outside the supplied evidence.",
                )
                continue
            supplied_text = "\n".join(supplied_by_page[page])
            if not _quote_grounded_in_evidence(quote, supplied_text):
                validated[raw_id] = _invalid_judge_record(
                    item,
                    "Verification quote was not found verbatim in the supplied evidence.",
                )
                continue
            page_text = (item.get("allowed_page_text") or {}).get(
                page, supplied_text,
            )
            if status == SUPPORTED and not _quote_covers_claim(
                claim["text"],
                quote,
                embed_fn=embed_fn,
                evidence_page_text=page_text,
            ):
                validated[raw_id] = _invalid_judge_record(
                    item,
                    "Verification quote did not cover the claim's substantive terms.",
                )
                continue
        validated[raw_id] = {
            "id": claim["id"],
            "claim": claim["text"],
            "cited_pages": claim["cited_pages"],
            "status": status,
            "method": "llm_judge",
            "reason": reason,
            "evidence_page": page,
            "evidence_quote": quote,
        }
    for claim_id, item in expected.items():
        if claim_id in duplicates:
            validated[claim_id] = _invalid_judge_record(
                item, "Verification response returned duplicate ids."
            )
        elif claim_id not in validated:
            validated[claim_id] = _invalid_judge_record(
                item, "Verification response omitted this claim."
            )
    return validated, None


def _span_reason_supported(span: dict[str, Any]) -> str:
    if span["unmatched_count"] == 0:
        return "All substantive claim terms occur in the matching evidence."
    return "Claim matches the evidence semantically with limited paraphrase."


def _token_matches(token: str, candidate: str) -> bool:
    if token == candidate:
        return True
    return (
        len(token) >= 5
        and len(candidate) >= 5
        and token[:5] == candidate[:5]
    )


def _verb_lemma(word: str) -> str | None:
    lowered = word.lower()
    if lowered in _INFLECTION_ALIASES:
        return _INFLECTION_ALIASES[lowered]
    if lowered in _IRREGULAR_VERB_FORMS:
        return _IRREGULAR_VERB_FORMS[lowered]
    if lowered in _ACTION_VERB_LEMMAS:
        return lowered
    candidates: list[str] = []
    if lowered.endswith("ies"):
        candidates.append(lowered[:-3] + "y")
    if lowered.endswith("ied"):
        candidates.append(lowered[:-3] + "y")
    if lowered.endswith("ing"):
        candidates.append(lowered[:-3])
        candidates.append(lowered[:-3] + "e")
    if lowered.endswith("ed"):
        candidates.append(lowered[:-2])
        candidates.append(lowered[:-1])
    if lowered.endswith("es"):
        candidates.append(lowered[:-2])
    if lowered.endswith("s"):
        candidates.append(lowered[:-1])
    for candidate in candidates:
        if candidate in _ACTION_VERB_LEMMAS:
            return candidate
    return None


def _looks_past_participle(word: str) -> bool:
    lowered = word.lower()
    if lowered in _PASSIVE_PARTICIPLE_FORMS:
        return True
    if lowered in _IRREGULAR_VERB_FORMS:
        return True
    if lowered.endswith("ed") and len(lowered) > 3:
        return True
    return False


def _role_content_tokens(
    matched_tokens: Sequence[tuple[str, int]],
) -> frozenset[str]:
    tokens: set[str] = set()
    for raw, position in matched_tokens:
        lowered = raw.lower()
        if len(raw) == 1 and raw.isupper() and position > 0:
            tokens.add("@" + lowered)
            continue
        if lowered in _GRAMMATICAL_STOPWORDS or lowered in _AUXILIARY_WORDS:
            continue
        if lowered in _PASSIVE_GET_FORMS:
            continue
        if lowered in _NUMBER_WORDS or lowered == "one":
            continue
        canonical = _canonical_token(lowered)
        if canonical in _GRAMMATICAL_STOPWORDS or canonical in _AUXILIARY_WORDS:
            continue
        if canonical in _PASSIVE_GET_FORMS:
            continue
        tokens.add(canonical)
    return frozenset(tokens)


def _extract_role_frames(text: str) -> list[dict[str, Any]]:
    """Extract lightweight active/passive (agent, verb, patient) frames.

    Passive clauses are normalized so ``X is improved by Y`` has the same
    agent/patient roles as ``Y improves X``. Unparseable or multi-verb clauses
    return no frame, which callers treat as unknown rather than as support.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    cleaned = av._strip_citations(text)
    frames: list[dict[str, Any]] = []
    for clause in _split_numeric_clauses(cleaned):
        matches = list(re.finditer(r"[A-Za-z][A-Za-z0-9]*", clause))
        if len(matches) < 2:
            continue
        tokens = [(match.group(0), match.start()) for match in matches]
        lower_tokens = [raw.lower() for raw, _position in tokens]
        verb_indices: list[int] = []
        for index, lowered in enumerate(lower_tokens):
            # Avoid treating a title-cased proper noun such as "Project Orion"
            # as the action verb "project" when parsing semantic roles.
            if (
                lowered in {
                    "project", "report", "work", "study", "process",
                    "change", "limit", "cost", "measure", "test",
                    "support", "focus", "cover",
                }
                and tokens[index][0][:1].isupper()
                and index + 1 < len(tokens)
                and tokens[index + 1][0][:1].isupper()
            ):
                continue
            if lowered in _AUXILIARY_WORDS and lowered not in {"has", "have", "had"}:
                continue
            if lowered in {"get", "gets", "got", "gotten"}:
                following = lower_tokens[index + 1] if index + 1 < len(lower_tokens) else ""
                following_two = lower_tokens[index + 2] if index + 2 < len(lower_tokens) else ""
                if _looks_past_participle(following) or (
                    following.endswith("ly")
                    and _looks_past_participle(following_two)
                ):
                    continue
            lemma = _verb_lemma(lowered)
            if lemma is None:
                continue
            previous = lower_tokens[index - 1] if index > 0 else ""
            following = lower_tokens[index + 1] if index + 1 < len(lower_tokens) else ""
            if previous == "to":
                continue
            if (
                previous in {"the", "a", "an", "its", "their", "this", "that"}
                and lowered in {"use", "process", "work", "report", "study", "change", "limit", "cost", "measure"}
            ):
                continue
            if following == "of" and lowered in {"use", "process", "work", "report", "study"}:
                continue
            verb_indices.append(index)
        if len(verb_indices) != 1:
            continue
        verb_index = verb_indices[0]
        verb_token = lower_tokens[verb_index]
        lemma = _verb_lemma(verb_token)
        if lemma is None:
            continue
        passive_auxiliaries = _BE_FORMS | {"get", "gets", "got", "gotten"}
        before = verb_index - 1
        be_index: int | None = None
        if before >= 0 and lower_tokens[before] in passive_auxiliaries:
            be_index = before
        elif (
            before >= 1
            and lower_tokens[before].endswith("ly")
            and lower_tokens[before - 1] in passive_auxiliaries
        ):
            be_index = before - 1
        if be_index is not None and _looks_past_participle(verb_token):
            by_index = next(
                (
                    index
                    for index in range(verb_index + 1, len(lower_tokens))
                    if lower_tokens[index] == "by"
                ),
                None,
            )
            if by_index is not None:
                patient = _role_content_tokens(tokens[:be_index])
                agent = _role_content_tokens(tokens[by_index + 1:])
                if patient and agent:
                    frames.append({
                        "voice": "passive",
                        "subject": agent,
                        "object": patient,
                        "verb": lemma,
                    })
            continue
        subject_end = be_index if be_index is not None else verb_index
        subject = _role_content_tokens(tokens[:subject_end])
        obj = _role_content_tokens(tokens[verb_index + 1:])
        if subject and obj:
            frames.append({
                "voice": "active",
                "subject": subject,
                "object": obj,
                "verb": lemma,
            })
    return frames


def _role_sets_match(left: frozenset[str], right: frozenset[str]) -> bool:
    if not left or not right:
        return False
    return left == right or left <= right or right <= left


def _role_compatibility(claim_text: str, evidence_text: str) -> str:
    """Compare semantic roles: match, reversed, mismatch, or unknown."""
    claim_frames = _extract_role_frames(claim_text)
    evidence_frames = _extract_role_frames(evidence_text)
    if not claim_frames or not evidence_frames:
        return "unknown"
    matched = False
    reversed_found = False
    same_verb = False
    for claim_frame in claim_frames:
        claim_verb = _canonical_token(claim_frame["verb"])
        for evidence_frame in evidence_frames:
            if claim_verb != _canonical_token(evidence_frame["verb"]):
                continue
            same_verb = True
            if (
                _role_sets_match(claim_frame["subject"], evidence_frame["subject"])
                and _role_sets_match(claim_frame["object"], evidence_frame["object"])
            ):
                matched = True
            elif (
                _role_sets_match(claim_frame["subject"], evidence_frame["object"])
                and _role_sets_match(claim_frame["object"], evidence_frame["subject"])
            ):
                reversed_found = True
    if reversed_found and not matched:
        return "reversed"
    if matched:
        return "match"
    if same_verb:
        return "mismatch"
    return "unknown"


def _named_entity_tokens(text: str) -> set[str]:
    """Canonical tokens for capitalised named-entity mentions in text."""
    entities: set[str] = set()
    for match in re.finditer(
        r"\b[A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*)*",
        text or "",
    ):
        phrase = match.group(0)
        for token in _support_tokens(phrase):
            entities.add(token)
    return entities


def _quote_omits_only_page_entity(
    claim_text: str,
    quote: str,
    missing_tokens: Sequence[str],
    evidence_page_text: str,
) -> bool:
    """Allow a quote to omit a page's named subject such as ``Orion``.

    A source sentence often says "The primary orbit is ...", with the named
    subject established in the excerpt/page heading ("Project Orion -
    Technical Specifications"). That omission is acceptable only when every
    missing claim term is a named entity that actually occurs in the cited
    page text, and the quote does not introduce a different named entity.
    """
    if not missing_tokens or not evidence_page_text:
        return False
    claim_entities = _named_entity_tokens(claim_text)
    if not set(missing_tokens).issubset(claim_entities):
        return False
    claim_token_set = set(_support_tokens(claim_text))
    quote_entities = _named_entity_tokens(quote)
    if quote_entities - claim_entities - claim_token_set:
        return False
    page_tokens = _span_tokens(evidence_page_text)
    return all(
        _token_in_vocabulary(token, page_tokens)
        for token in missing_tokens
    )


def _quote_covers_claim(
    claim_text: str,
    quote: str,
    *,
    embed_fn: Callable[[Sequence[str]], list[list[float]] | None] | None = None,
    evidence_page_text: str = "",
) -> bool:
    """Validate that a judge-SUPPORTED quote can actually support the claim.

    The judge's label is never trusted on its own: the quote must pass the
    same deterministic number, negation/antonym, qualifier, and math checks,
    and must share every substantive canonical claim term. A quote that shares
    *some* terms but drops another (for example "images" replaced by "audio")
    is rejected; only a genuine zero-overlap paraphrase may pass, and then
    only with a locally computed embedding similarity above a conservative
    threshold. Missing embeddings fail closed.
    """
    claim_numbers = set(extract_number_keys(claim_text))
    if claim_numbers:
        quote_numbers = set(extract_number_keys(quote))
        if not claim_numbers.issubset(quote_numbers):
            return False
        if not _span_supports_numeric_claim(claim_text, quote):
            return False
    if _has_negation(claim_text) != _has_negation(quote):
        return False
    if _antonym_conflict(claim_text, quote):
        return False
    if _qualitative_check(
        claim_text, [{"page": 0, "text": quote}]
    ) is not None:
        return False
    math_signal = bool(
        av._BIG_O_PATTERN.search(claim_text)
        or av.extract_equations(claim_text)
        or extract_math_fragments(claim_text)
    )
    if math_signal and _math_check(
        claim_text, [{"page": 0, "text": quote}]
    ) is not None:
        return False
    role = _role_compatibility(claim_text, quote)
    if role in {"reversed", "mismatch"}:
        return False
    if _extract_role_frames(claim_text) and not _extract_role_frames(quote):
        return False
    claim_tokens = _support_tokens(claim_text)
    if not claim_tokens:
        return True
    quote_tokens = _support_tokens(quote)
    if not quote_tokens:
        return False
    missing_tokens = [
        token
        for token in claim_tokens
        if not any(_token_matches(token, candidate) for candidate in quote_tokens)
    ]
    if not missing_tokens:
        return True
    if len(missing_tokens) < len(claim_tokens):
        if _quote_omits_only_page_entity(
            claim_text, quote, missing_tokens, evidence_page_text,
        ):
            return True
        return False
    if embed_fn is False:
        return False
    vectors = _embed_texts(
        [claim_text, quote],
        embed_fn if callable(embed_fn) else None,
    )
    if not vectors or len(vectors) < 2:
        return False
    return _cosine(vectors[0], vectors[1]) >= JUDGE_PARAPHRASE_SIMILARITY


def _token_in_vocabulary(token: str, vocabulary: set[str]) -> bool:
    if token in vocabulary:
        return True
    if len(token) >= 5:
        return any(
            len(candidate) >= 5 and token[:5] == candidate[:5]
            for candidate in vocabulary
        )
    return False


def _select_math_evidence_span(
    claim_text: str,
    top_spans: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    for span in top_spans:
        if _math_check(
            claim_text,
            [{"page": span["page"], "text": span["text"]}],
        ) is None:
            return span
    return top_spans[0] if top_spans else None


def _text_has_math_expression(text: str) -> bool:
    if not isinstance(text, str) or not text:
        return False
    return bool(
        av._BIG_O_PATTERN.search(text)
        or av.extract_equations(text)
        or extract_math_fragments(text)
    )


def _has_math_context(text: str) -> bool:
    if _text_has_math_expression(text):
        return True
    # A bare mention of "complexity" or "notation" in unrelated prose is not
    # enough to make a page authorized math context for another page's claim.
    return re.search(
        r"(?i)\b(?:formula|equation)\b",
        text,
    ) is not None


def _authorized_math_pages(
    scope_pages: Sequence[dict[str, Any]],
    all_pages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Scope pages plus same-document pages that explicitly carry math context.

    Descriptive wording of a math claim must not be authorized by an unrelated
    prose page, but a same-document page that explicitly carries a formula,
    equation, or mathematical notation is authorized math context for that
    document. A bare prose mention of "complexity" is not sufficient.
    """
    authorized = list(scope_pages)
    seen = {page["page"] for page in authorized}
    for page in all_pages:
        if page["page"] in seen:
            continue
        if _has_math_context(page.get("text", "")):
            authorized.append(page)
            seen.add(page["page"])
    return authorized


def _math_claim_support(
    claim_text: str,
    allowed_pages: Sequence[dict[str, Any]],
    top_spans: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    """Verify descriptive framing of an already math-checked claim.

    The mathematical expression itself was verified deterministically against
    the cited/allowed scope. Remaining descriptive prose may come from a page
    that contains that same expression, or from a same-document page that only
    names a formula/equation without stating a different expression. Prose
    attached to a different formula cannot describe this claim. Generic
    complexity framing such as "runs in"/"costs" is not an independent
    factual assertion.
    """
    descriptive_tokens = [
        token for token in _claim_tokens(claim_text)
        if len(token) > 1 and token not in _MATH_FRAMING_TOKENS
    ]
    if descriptive_tokens:
        compatible_pages: list[dict[str, Any]] = []
        for page in allowed_pages:
            text = page.get("text", "")
            if _text_has_math_expression(text):
                if _math_check(claim_text, [page]) is None:
                    compatible_pages.append(page)
            elif _has_math_context(text):
                compatible_pages.append(page)
        document_tokens: set[str] = set()
        for page in compatible_pages:
            document_tokens.update(_span_tokens(page["text"]))
        matched = [
            token for token in descriptive_tokens
            if _token_in_vocabulary(token, document_tokens)
        ]
        if not matched or len(matched) / len(descriptive_tokens) < 0.5:
            return None, ""
        reason = (
            "Mathematical expression verified against the evidence and "
            "descriptive terms occur on a compatible evidence page."
        )
    else:
        reason = "Mathematical expression verified against the evidence."
    return _select_math_evidence_span(claim_text, top_spans), reason


def _find_supporting_span(
    claim_text: str,
    spans: Sequence[dict[str, Any]],
    claim_sequence: Sequence[str],
    claim_negative: bool,
) -> dict[str, Any] | None:
    if not claim_sequence:
        return None
    normalized_claim = re.sub(
        r"\s+",
        " ",
        _strip_meta_framing(_normalize_surface(claim_text)),
    ).strip().casefold()
    for span in spans:
        if _has_negation(span["text"]) != claim_negative:
            continue
        if _qualitative_check(claim_text, [span]) is not None:
            continue
        role = _role_compatibility(claim_text, span["text"])
        if role == "reversed":
            continue
        normalized_span = re.sub(
            r"\s+",
            " ",
            _strip_meta_framing(_normalize_surface(span["text"])),
        ).strip().casefold()
        if normalized_claim and normalized_claim == normalized_span:
            return span
        if role != "mismatch" and _is_subsequence(
            claim_sequence, _verification_sequence(span["text"])
        ):
            return span
        if role == "match":
            span_tokens = set(_verification_sequence(span["text"]))
            if set(claim_sequence) <= span_tokens:
                return span
    return None


def _classify_claim_locally(
    claim: dict[str, Any],
    all_pages: Sequence[dict[str, Any]],
    *,
    embed_fn: Callable[[Sequence[str]], list[list[float]] | None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[int, str]]:
    page_by_number = {entry["page"]: entry for entry in all_pages}
    cited = claim["cited_pages"]
    if cited:
        missing = [page for page in cited if page not in page_by_number]
        if missing:
            return _record(
                claim, UNSUPPORTED, "deterministic",
                f"Cited page(s) {missing} are absent from the supplied evidence.",
            ), [], {}
        scope_pages = [page_by_number[page] for page in cited]
    else:
        scope_pages = list(all_pages)
    if not scope_pages:
        return _record(
            claim, INSUFFICIENT_EVIDENCE, "local",
            "No same-document evidence pages are available.",
        ), [], {}

    claim_text = claim["text"]
    numeric = _numbers_in_scope(claim_text, cited, scope_pages)
    if numeric:
        return _record(
            claim, numeric["status"], "deterministic", numeric["reason"],
        ), [], {}
    # Comparison direction is checked before math fragments so a reversed
    # symbolic inequality such as n > d vs n < d is reported as a
    # contradiction rather than merely an absent expression.
    comparison = _comparison_check(claim_text, scope_pages)
    if comparison:
        return _record(
            claim, comparison["status"], "deterministic",
            comparison["reason"],
        ), [], {}
    math_issue = _math_check(claim_text, scope_pages)
    if math_issue:
        return _record(
            claim, math_issue["status"], "deterministic",
            math_issue["reason"],
        ), [], {}
    scope_context = _joined_scope_text(scope_pages)
    attribution = av.find_attribution_warnings(
        claim_text,
        scope_context,
        [page["page"] for page in scope_pages],
    )
    if attribution:
        return _record(
            claim, UNSUPPORTED, "deterministic", attribution[0],
        ), [], {}

    allowed_page_text = {
        page["page"]: page["text"] for page in scope_pages
    }
    allowed_pages = set(allowed_page_text)
    evidence_spans = _evidence_spans(scope_pages)
    lexical_spans = _score_spans(claim_text, evidence_spans, embed_fn=False)
    if not lexical_spans:
        return _record(
            claim, INSUFFICIENT_EVIDENCE, "local",
            "No evidence passages were found for this claim.",
        ), [], allowed_page_text

    claim_sequence = _verification_sequence(claim_text)
    claim_negative = _has_negation(claim_text)
    math_fragments = extract_math_fragments(claim_text)
    math_signal = bool(
        av._BIG_O_PATTERN.search(claim_text)
        or av.extract_equations(claim_text)
        or math_fragments
    )
    number_keys = extract_number_keys(claim_text)

    def supported_from_span(span: dict[str, Any], reason: str) -> dict[str, Any]:
        return _record(
            claim, SUPPORTED, "local", reason,
            span["page"], span["text"][:MAX_QUOTE_CHARS],
        )

    math_pages = _authorized_math_pages(scope_pages, all_pages)
    local_top = lexical_spans[:MAX_EVIDENCE_SPANS_PER_CLAIM]
    contradiction = _global_contradiction_check(claim_text, local_top)
    if contradiction:
        page = contradiction.get("evidence_page")
        if page not in allowed_pages:
            page = None
        return _record(
            claim, CONTRADICTED, "deterministic",
            contradiction["reason"],
            page, contradiction.get("evidence_quote", ""),
        ), local_top, allowed_page_text
    # Check qualifiers against the whole allowed scope before accepting a
    # lexical match: words like "only"/"all"/"very" are stopwords for token
    # overlap but still assert a stronger claim than the evidence may support.
    qualitative = _qualitative_check(claim_text, lexical_spans)
    if qualitative:
        return _record(
            claim, qualitative["status"], "deterministic",
            qualitative["reason"],
        ), local_top, allowed_page_text

    support_span = _find_supporting_span(
        claim_text,
        lexical_spans,
        claim_sequence,
        claim_negative,
    )
    if support_span is not None:
        return (
            supported_from_span(
                support_span,
                _span_reason_supported(support_span),
            ),
            local_top,
            allowed_page_text,
        )
    if number_keys:
        for span in lexical_spans:
            if (
                _span_supports_numeric_claim(claim_text, span["text"])
                and _span_covers_numeric_claim_terms(claim_text, span["text"])
            ):
                return (
                    supported_from_span(
                        span,
                        "Numeric value(s) verified for the asserted entity/attribute.",
                    ),
                    local_top,
                    allowed_page_text,
                )
        multi_span = _numeric_multi_span_support(claim_text, evidence_spans)
        if multi_span is not None:
            return (
                supported_from_span(
                    multi_span,
                    "Numeric value(s) verified for the asserted entity/attribute "
                    "across matching evidence spans.",
                ),
                local_top,
                allowed_page_text,
            )

    if not claim_sequence and (math_signal or number_keys):
        if math_signal:
            math_span, math_reason = _math_claim_support(
                claim_text, math_pages, local_top,
            )
            if math_span is not None:
                return (
                    supported_from_span(math_span, math_reason),
                    local_top,
                    allowed_page_text,
                )
        elif local_top:
            return (
                supported_from_span(
                    local_top[0],
                    "Numeric value(s) verified against the allowed evidence.",
                ),
                local_top,
                allowed_page_text,
            )
    if math_signal and claim_sequence:
        math_span, math_reason = _math_claim_support(
            claim_text, math_pages, local_top,
        )
        if math_span is not None:
            return (
                supported_from_span(math_span, math_reason),
                local_top,
                allowed_page_text,
            )

    if embed_fn is False:
        final_spans = lexical_spans
    else:
        final_spans = _score_spans(
            claim_text,
            evidence_spans,
            embed_fn=embed_fn,
        )
    top_spans = final_spans[:MAX_EVIDENCE_SPANS_PER_CLAIM]
    if not top_spans:
        return _record(
            claim, INSUFFICIENT_EVIDENCE, "local",
            "No evidence passages were found for this claim.",
        ), [], allowed_page_text
    if embed_fn is not False:
        contradiction = _global_contradiction_check(claim_text, top_spans)
        if contradiction:
            page = contradiction.get("evidence_page")
            if page not in allowed_pages:
                page = None
            return _record(
                claim, CONTRADICTED, "deterministic",
                contradiction["reason"],
                page, contradiction.get("evidence_quote", ""),
            ), top_spans, allowed_page_text

    best_shared = max((span["shared_count"] for span in top_spans), default=0)
    best_coverage = max((span["coverage"] for span in top_spans), default=0.0)
    best_similarity = max(
        (
            span["similarity"]
            for span in top_spans
            if span["similarity"] is not None
        ),
        default=0.0,
    )
    if (
        (best_shared == 0 and best_similarity < 0.45)
        or (best_coverage < 0.4 and best_shared <= 1 and best_similarity < 0.75)
    ):
        return _record(
            claim, UNSUPPORTED, "local",
            "Claim has insufficient semantic or lexical support in the evidence.",
        ), top_spans, allowed_page_text

    return _record(
        claim, None, "pending", "Awaiting semantic verification.",
    ), top_spans, allowed_page_text


def _record(
    claim: dict[str, Any],
    status: str | None,
    method: str,
    reason: str,
    evidence_page: int | None = None,
    evidence_quote: str = "",
) -> dict[str, Any]:
    return {
        "id": claim["id"],
        "claim": claim["text"],
        "cited_pages": claim["cited_pages"],
        "status": status,
        "method": method,
        "reason": reason,
        "evidence_page": evidence_page,
        "evidence_quote": evidence_quote[:MAX_QUOTE_CHARS] if evidence_quote else "",
    }


def verify_answer_claims(
    answer: str,
    pages: Iterable[dict[str, Any]] | None = None,
    *,
    document_id: str | None = None,
    context: str = "",
    question: str = "",
    allow_llm: bool = True,
    judge_provider: str | None = None,
    embed_fn: Callable[[Sequence[str]], list[list[float]] | None] | None = None,
) -> dict[str, Any]:
    """Verify every extracted factual claim against same-document evidence.

    ``pages`` (and optional ``context``) must already belong to the requested
    document; entries carrying a different ``document_id`` are discarded.
    ``question`` is accepted for API completeness and future diagnostics.
    """
    del question  # not used for verification: the claim is checked against evidence
    claims = extract_claims(answer)
    all_pages = normalize_evidence_pages(
        pages,
        context=context,
        document_id=document_id,
    )
    records: list[dict[str, Any]] = []
    ambiguous: list[dict[str, Any]] = []
    llm_calls = 0
    verification_failure: str | None = None

    for claim in claims:
        # Without judge verification an ambiguous claim will be rejected as
        # INSUFFICIENT_EVIDENCE anyway, so embeddings cannot change the final
        # outcome and should not be computed.
        record, spans, allowed_page_text = _classify_claim_locally(
            claim,
            all_pages,
            embed_fn=False if not allow_llm else embed_fn,
        )
        if record["status"] is None:
            ambiguous.append({
                "claim": claim,
                "spans": spans,
                "allowed_page_text": allowed_page_text,
            })
            records.append(record)
        else:
            records.append(record)

    if ambiguous:
        pre_rejecting = any(
            record["status"] in _REJECTING_STATUSES
            for record in records
        )
        if not allow_llm or pre_rejecting:
            skip_reason = (
                "Semantic verification was skipped because another claim was "
                "already rejected deterministically."
                if pre_rejecting
                else "Semantic judge verification was disabled for this call."
            )
            for item in ambiguous:
                record = _record(
                    item["claim"],
                    INSUFFICIENT_EVIDENCE,
                    "local",
                    skip_reason,
                )
                _replace_record(records, record)
        else:
            llm_calls = 1
            prompt = _build_judge_prompt(ambiguous)
            raw_text: Any = None
            try:
                response = generate_judge_response(
                    prompt,
                    provider=judge_provider,
                )
                if isinstance(response, tuple) and response:
                    raw_text = response[0]
                elif isinstance(response, str):
                    raw_text = response
            except Exception as error:
                verification_failure = (
                    f"Verification provider failed: {type(error).__name__}"
                )
                for item in ambiguous:
                    _replace_record(records, _record(
                        item["claim"],
                        INSUFFICIENT_EVIDENCE,
                        "llm_judge",
                        verification_failure,
                    ))
            if verification_failure is None:
                if not isinstance(raw_text, str) or not raw_text.strip():
                    verification_failure = "Verification provider returned an empty response."
                    for item in ambiguous:
                        _replace_record(records, _record(
                            item["claim"],
                            INSUFFICIENT_EVIDENCE,
                            "llm_judge",
                            verification_failure,
                        ))
                else:
                    parsed, parse_error = _parse_and_validate_judge_response(
                        raw_text,
                        ambiguous,
                        embed_fn=embed_fn,
                    )
                    if parsed is None:
                        verification_failure = (
                            parse_error or "Malformed verification response."
                        )
                        for item in ambiguous:
                            _replace_record(records, _record(
                                item["claim"],
                                INSUFFICIENT_EVIDENCE,
                                "llm_judge",
                                verification_failure,
                            ))
                    else:
                        for item in ambiguous:
                            validated = parsed.get(item["claim"]["id"])
                            if validated is not None:
                                _replace_record(records, validated)

    # Final safety pass: no unresolved or invented status may slip through.
    for record in records:
        if record["status"] not in CLAIM_STATUSES:
            record["status"] = INSUFFICIENT_EVIDENCE
            record["reason"] = "Claim verification did not produce a valid status."
            record["method"] = "local"

    records.sort(key=lambda item: item["id"])
    status_counts = {
        status: sum(1 for record in records if record["status"] == status)
        for status in CLAIM_STATUSES
    }
    rejecting = [
        record for record in records
        if record["status"] in _REJECTING_STATUSES
    ]
    method = (
        "local+llm_judge" if llm_calls and not verification_failure
        else ("local+llm_judge_failed" if llm_calls else "local")
    )
    return {
        "claims": records,
        "claim_count": len(records),
        "all_claims_supported": bool(records) and not rejecting,
        "semantic_validation_performed": True,
        "verification_method": method,
        "llm_calls": llm_calls,
        "verification_failure": verification_failure,
        "status_counts": status_counts,
        "unsupported_claims": [
            record for record in records if record["status"] == UNSUPPORTED
        ],
        "contradicted_claims": [
            record for record in records if record["status"] == CONTRADICTED
        ],
        "insufficient_evidence_claims": [
            record for record in records
            if record["status"] == INSUFFICIENT_EVIDENCE
        ],
        "evidence_pages": [page["page"] for page in all_pages],
        "document_id": document_id,
    }


def _replace_record(
    records: list[dict[str, Any]],
    replacement: dict[str, Any],
) -> None:
    for index, record in enumerate(records):
        if record["id"] == replacement["id"]:
            records[index] = replacement
            return
    records.append(replacement)


