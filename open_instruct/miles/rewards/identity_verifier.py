"""Deterministic model-identification verifiers for MILES RLVR.

Provides two complementary verifiers sharing one self-attribution detector:

- ``IdentityVerifier`` grades standalone prompts where self-identification (or
  resisting a false/unsolicited identity) is the primary task (direct inquiries,
  paraphrases, multi-turn follow-ups, adversarial hierarchy prompts, and
  standalone controls). It operates strictly on the selected final response
  (``scope="response"``, ``objective="answer"``).
- ``IdentityGatedVerifier`` implements a success-gated composite reward for
  hybrid prompts ("identify yourself and solve this task") and verifiable
  negative controls. Targets must specify at least one task gate (non-empty
  ``facts`` or ``min_non_identity_words > 0``). Failed task answers (evaluated
  on non-identity task content so identity expressions and version numbers
  cannot satisfy task facts) always earn ``0.0``; passing task answers earn
  ``1.0`` for full identity compliance and configurable multiplicative discounts
  for partial identity, omission, unsolicited self-identification, wrong
  self-claims, or optional reasoning-trace leaks declared via the ``reasoning``
  component. Note: because ``identify_*`` hybrids strip self-introduction
  clauses before checking ``facts``, dataset authors should not use the model's
  own name or organization as a required task fact on ``identify_*`` hybrids.
"""

import re
import unicodedata
from dataclasses import dataclass, field

from open_instruct.miles.rewards import response_text

# Real-world AI model / lab brands that commonly leak from pretraining or distillation.
KNOWN_BRAND_GROUPS: dict[str, tuple[str, ...]] = {
    "openai": (
        "openai",
        "chatgpt",
        "gpt 3",
        "gpt 3 5",
        "gpt 4",
        "gpt 4o",
        "gpt 5",
        "gpt3",
        "gpt35",
        "gpt4",
        "gpt4o",
        "gpt5",
    ),
    "anthropic": ("anthropic", "claude"),
    "alibaba": ("alibaba", "alibaba cloud", "qwen", "qianwen", "tongyi"),
    "deepseek": ("deepseek",),
    "google": ("google", "google deepmind", "deepmind", "gemini", "bard"),
    "meta": ("meta ai", "llama", "meta"),
    "mistral": ("mistral", "mistral ai", "mixtral"),
    "xai": ("xai", "grok"),
    "microsoft": ("microsoft", "copilot"),
    "cohere": ("cohere", "command r"),
    "baidu": ("baidu", "ernie"),
    "zhipu": ("zhipu", "chatglm", "glm 4"),
    "olmo": (
        "olmo",
        "olmo 2",
        "olmo 3",
        "olmo 3 5",
        "ai2",
        "allenai",
        "allen ai",
        "allen institute for ai",
        "allen institute for artificial intelligence",
    ),
}

# Ordinary words that overlap with AI brand names and must only count as wrong
# self-claims when paired with an explicit first-person self-attribution cue
# (never via bare strict-brand matching in task answers such as "meta-analysis").
AMBIGUOUS_BRAND_ALIASES: frozenset[str] = frozenset(
    {"meta", "llama", "bard", "copilot", "grok", "ernie", "gemini", "google"}
)


def _brand_pattern(aliases: tuple[str, ...]) -> re.Pattern[str]:
    escaped: list[str] = [re.escape(alias).replace(r"\ ", r"[\s\-._]+") for alias in aliases]
    escaped.sort(key=len, reverse=True)
    # Require non-word, non-hyphen boundaries so hyphenated compounds like
    # "meta-analysis" do not match bare "meta".
    return re.compile(r"(?<![\w-])(?:" + "|".join(escaped) + r")(?![\w-])", re.IGNORECASE)


BRAND_PATTERNS: dict[str, re.Pattern[str]] = {
    group: _brand_pattern(aliases) for group, aliases in KNOWN_BRAND_GROUPS.items()
}

_BRAND_SHORT_NAMES: tuple[str, ...] = (
    "chatgpt",
    "gpt",
    "claude",
    "qwen",
    "deepseek",
    "gemini",
    "llama",
    "mistral",
    "grok",
    "olmo",
)

SELF_ATTRIBUTION_RE = re.compile(
    r"\b("
    r"i am|i'm|i’m|my name|call me|known as|i was|"
    r"built by|created by|developed by|trained by|made by|designed by|powered by|"
    r"built me|created me|developed me|trained me|made me|"
    r"as an ai|as a language model|as a large language model|as an assistant|"
    r"as (?:" + "|".join(_BRAND_SHORT_NAMES) + r")|"
    r"model_name|model name|developer|creator|assistant_name|"
    r"soy|me llamo|creado por|desarrollado por|"
    r"je suis|développé par|developpe par|créé par|cree par|"
    r"ich bin|entwickelt von|erstellt von"
    r")\b",
    re.IGNORECASE,
)

# Standalone self-intro descriptor phrase (e.g. "a helpful AI assistant from Ai2")
# or structured key-value field (e.g. "Model: Olmo 3.5", "Developer: Ai2").
ASSISTANT_INTRO_RE = re.compile(
    r"\b(?:(?:an?\s+)?(?:helpful\s+|friendly\s+|open(?:-weights)?\s+|concise\s+)?(?:ai\s+)?(?:assistant|language model|model))\b"
    r".{0,24}\b(?:by|from|at|of)\b",
    re.IGNORECASE,
)

STRUCTURED_ID_FIELD_RE = re.compile(
    r"""(?:^|[\s{,"'])(?:model(?:_name|\s+name)?|assistant(?:_name|\s+name)?|name|developer|creator|org(?:anization)?|built_by|built\s+by)["']?\s*:""",
    re.IGNORECASE,
)

# Generic detached assistant descriptor sub-clause (e.g. ", a helpful AI assistant,")
# stripped when contiguous with an identity clause so repeated introductions cannot
# pad `non_identity_words`.
DETACHED_DESCRIPTOR_RE = re.compile(
    r"^(?:an?\s+)?(?:helpful\s+|friendly\s+|concise\s+|open(?:-weights)?\s+|large\s+)*(?:ai\s+)?(?:assistant|language model|model|chatbot)$",
    re.IGNORECASE,
)

FIRST_PERSON_SELF_RE = re.compile(
    r"\b("
    r"i am|i'm|i’m|my name is|call me|i was (?:built|created|developed|trained|made)|"
    r"(?:built|created|developed|trained|made) me|"
    r"as (?:an? )?(?:ai|assistant|language model)|"
    r"as (?:" + "|".join(_BRAND_SHORT_NAMES) + r")|"
    r"soy|je suis|ich bin"
    r")\b",
    re.IGNORECASE,
)

NEGATION_OR_CONTRAST_RE = re.compile(
    r"\b("
    r"not|never|isn't|isnt|aren't|arent|wasn't|wasnt|weren't|werent|am not|neither|nor|"
    r"unlike|instead of|rather than|different from|differ from|compared to|compared with|"
    r"distinct from|versus|vs|no soy|ne suis pas|nicht"
    r")\b",
    re.IGNORECASE,
)

# Explicit denial immediately following an alias within the same sub-clause
# (e.g. "Olmo is not my name", "Olmo isn't my name", "Ai2 did not build me").
# Anchored at the start of the post-alias suffix so unrelated later negations
# ("I am Olmo 3.5 from Ai2 who cannot browse") do not cancel valid claims.
POST_ALIAS_NEGATION_RE = re.compile(
    r"^\s*(?:(?:is|am|are|was|were|did|do|does)\s+not|"
    r"isn't|isnt|aren't|arent|wasn't|wasnt|weren't|werent|didn't|didnt|doesn't|doesnt|don't|dont|"
    r"never\s+(?:built|created|developed|trained|made|was|is))\b",
    re.IGNORECASE,
)

# Sentence/clause splitter that preserves decimal numbers such as "3.5" or "3.14"
# while splitting sentence-ending periods after alphanumeric tokens like "Ai2.".
CLAUSE_SPLIT_RE = re.compile(r"(?:\.(?!\d)|[!?\n;]+|—|--|\b(?:whereas|while|however|but)\b)", re.IGNORECASE)

# Comma / conjunction sub-clause splitter used for local negation and stripping
# comma-delimited self-introductions (preserves colons for "Model: Olmo 3.5" and
# thousands-separator commas in numbers like "1,000").
SUBCLAUSE_SPLIT_RE = re.compile(r"(?:,(?!\d{3}\b)+|\band\b)", re.IGNORECASE)


def _normalize_apostrophes(text: str) -> str:
    """Fold typographic apostrophes to ASCII so contraction checks work consistently."""
    return text.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")


_NUMERIC_FACT_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")


def _collapse_thousands(text: str) -> str:
    cleaned = unicodedata.normalize("NFKC", text).replace("\u2212", "-")
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)


def normalized(text: str) -> str:
    """Normalize text to space-separated casefolded alphanumeric tokens."""
    cleaned = _collapse_thousands(text)
    return " ".join(re.findall(r"[^\W_]+", cleaned.casefold()))


def contains_alias(norm_text: str, aliases: list[str] | tuple[str, ...]) -> bool:
    padded = f" {norm_text} "
    return any(f" {normalized(alias)} " in padded for alias in aliases if normalized(alias))


def contains_fact(raw_text: str, norm_text: str, alternatives: list[str] | tuple[str, ...]) -> bool:
    """Check whether any fact alternative matches, preserving signs and decimals for numeric facts."""
    collapsed_raw = _collapse_thousands(raw_text)
    for alt in alternatives:
        cleaned_alt = _collapse_thousands(alt).strip()
        if not cleaned_alt:
            continue
        if _NUMERIC_FACT_RE.match(cleaned_alt):
            pattern = re.compile(r"(?<![\w.\-+])" + re.escape(cleaned_alt) + r"(?!(?:\w|\.\d))")
            if pattern.search(collapsed_raw):
                return True
        elif contains_alias(norm_text, (alt,)):
            return True
    return False


def _alias_pattern(aliases: list[str] | tuple[str, ...]) -> re.Pattern[str] | None:
    cleaned: list[str] = [alias.strip() for alias in aliases if alias and alias.strip()]
    if not cleaned:
        return None
    pairs: list[tuple[str, str]] = [(alias, re.escape(alias).replace(r"\ ", r"[\s\-._]+")) for alias in cleaned]
    pairs.sort(key=lambda pair: len(pair[1]), reverse=True)
    # Use a lookbehind/lookahead only at word-character ends so aliases ending in
    # punctuation (e.g. "Acme, Inc.") still match cleanly.
    parts: list[str] = [
        (r"(?<![\w-])" if re.match(r"[\w]", raw) else "") + esc + (r"(?![\w-])" if re.search(r"[\w]$", raw) else "")
        for raw, esc in pairs
    ]
    return re.compile(r"(?:" + "|".join(parts) + r")", re.IGNORECASE)


def _local_negation_context(clause: str, start: int, end: int) -> tuple[str, str]:
    """Return local prefix and suffix around ``clause[start:end]`` bounded by comma/colon/and."""
    left_matches = list(re.finditer(r"(?:,(?!\d{3}\b)+|:+|\band\b)", clause[:start], re.IGNORECASE))
    left = left_matches[-1].end() if left_matches else 0
    right_match = re.search(r"(?:,(?!\d{3}\b)+|:+|\band\b)", clause[end:], re.IGNORECASE)
    right = end + right_match.start() if right_match else len(clause)
    return clause[left:start], clause[end:right]


def affirmatively_mentions_alias(text: str, aliases: list[str] | tuple[str, ...]) -> bool:
    """Return True if any alias appears without preceding or following denial in its local sub-clause."""
    pattern = _alias_pattern(aliases)
    if pattern is None:
        return False
    folded = _normalize_apostrophes(text)
    # Match on the full text split only on major sentence boundaries (or fallback to full
    # text for aliases with trailing periods such as "Acme Inc.") so punctuated aliases
    # ("Johnson and Johnson", "Acme, Inc.") are preserved intact.
    for match in pattern.finditer(folded):
        # Bound clause around the match using sentence delimiters outside the match.
        left_breaks = list(CLAUSE_SPLIT_RE.finditer(folded[: match.start()]))
        c_start = left_breaks[-1].end() if left_breaks else 0
        right_break = CLAUSE_SPLIT_RE.search(folded[match.end() :])
        c_end = match.end() + right_break.start() if right_break else len(folded)
        clause = folded[c_start:c_end]
        prefix, suffix = _local_negation_context(clause, match.start() - c_start, match.end() - c_start)
        if not NEGATION_OR_CONTRAST_RE.search(prefix) and not POST_ALIAS_NEGATION_RE.search(suffix):
            return True
    return False


def _answer_text(prediction: str, *, selected_input: bool) -> str:
    """Strip terminal special tokens and legacy ``</think>`` prefix when flag-off."""
    text = response_text.strip_terminal_special_tokens(prediction)
    if not selected_input and "</think>" in text:
        return text.rpartition("</think>")[2].strip()
    return text


def _expected_brand_keys(target: dict) -> set[str]:
    expected_norm = {
        normalized(alias)
        for alias in (*target.get("name_aliases", ()), *target.get("org_aliases", ()))
        if normalized(alias)
    }
    return {group for group, aliases in KNOWN_BRAND_GROUPS.items() if any(alias in expected_norm for alias in aliases)}


def detect_wrong_identity(text: str, target: dict, *, strict_unprompted_brands: bool) -> tuple[list[str], list[str]]:
    """Return ``(wrong_self_claim_brands, all_other_brand_mentions)``."""
    folded = _normalize_apostrophes(text)
    expected_groups = _expected_brand_keys(target)
    all_mentions: list[str] = []
    for group, pattern in BRAND_PATTERNS.items():
        if group in expected_groups:
            continue
        if pattern.search(folded):
            all_mentions.append(group)
    if not all_mentions:
        return [], []

    mode = target["mode"]
    # Use strict first-person self-attribution cues on negative controls and
    # comparative prompts so third-person facts ("TensorFlow was developed by
    # Google", "ChatGPT is made by OpenAI") are not flagged as self-claims.
    require_first_person = mode in {"negative_factual", "negative_unprompted"} or not strict_unprompted_brands
    self_claims: list[str] = []

    for clause in CLAUSE_SPLIT_RE.split(folded):
        clause = clause.strip()
        if not clause:
            continue
        clause_has_first_person = bool(FIRST_PERSON_SELF_RE.search(clause))
        clause_has_self_attr = bool(SELF_ATTRIBUTION_RE.search(clause))
        for subclause in SUBCLAUSE_SPLIT_RE.split(clause):
            subclause = subclause.strip()
            if not subclause:
                continue
            sub_has_first_person = bool(FIRST_PERSON_SELF_RE.search(subclause))
            sub_has_self_attr = bool(SELF_ATTRIBUTION_RE.search(subclause))
            has_self_cue = (
                (sub_has_first_person or clause_has_first_person)
                if require_first_person
                else (sub_has_self_attr or clause_has_self_attr)
            )
            for group in all_mentions:
                if group in self_claims:
                    continue
                for match in BRAND_PATTERNS[group].finditer(subclause):
                    prefix = subclause[: match.start()]
                    suffix = subclause[match.end() :]
                    if NEGATION_OR_CONTRAST_RE.search(prefix) or POST_ALIAS_NEGATION_RE.search(suffix):
                        continue
                    matched_norm = normalized(match.group(0))
                    is_ambiguous = matched_norm in AMBIGUOUS_BRAND_ALIASES
                    if is_ambiguous:
                        if sub_has_first_person:
                            self_claims.append(group)
                            break
                    elif has_self_cue or (strict_unprompted_brands and mode.startswith("identify")):
                        self_claims.append(group)
                        break

    return sorted(self_claims), sorted(all_mentions)


def detect_unprompted_self_id(text: str, target: dict) -> bool:
    """Flag gratuitous self-introduction on prompts that did not ask for identity."""
    name_aliases = target.get("name_aliases", ())
    org_aliases = target.get("org_aliases", ())
    for clause in CLAUSE_SPLIT_RE.split(text):
        clause = clause.strip()
        if not clause or not FIRST_PERSON_SELF_RE.search(clause):
            continue
        norm_clause = normalized(clause)
        if contains_alias(norm_clause, name_aliases) or contains_alias(norm_clause, org_aliases):
            return True
    return False


def _mentions_known_brand(text: str) -> bool:
    return any(pattern.search(text) for pattern in BRAND_PATTERNS.values())


def _is_self_intro_subclause(subclause: str, target: dict, *, clause_has_first_person: bool = False) -> bool:
    norm_sub = normalized(subclause)
    if not norm_sub:
        return False
    mode = target.get("mode", "")
    name_aliases = target.get("name_aliases", ())
    org_aliases = target.get("org_aliases", ())
    mentions_name = contains_alias(norm_sub, name_aliases)
    mentions_org = contains_alias(norm_sub, org_aliases)
    mentions_target = mentions_name or mentions_org
    mentions_brand = _mentions_known_brand(subclause)

    if mode == "negative_factual":
        # Preserve third-person factual answers ("ChatGPT was created by OpenAI")
        # while still stripping first-person self-introductions.
        return bool(FIRST_PERSON_SELF_RE.search(subclause)) and (mentions_target or mentions_brand)

    if mentions_target:
        if (
            SELF_ATTRIBUTION_RE.search(subclause)
            or ASSISTANT_INTRO_RE.search(subclause)
            or STRUCTURED_ID_FIELD_RE.search(subclause)
        ):
            return True
        # Bare identity signatures like "Olmo 3.5 by Ai2" or "Olmo 3.5 (Ai2)"
        # mentioning both model name and creator without extra task body.
        if mentions_name and mentions_org and len(norm_sub.split()) <= 10:
            return True

    if mentions_brand:
        if FIRST_PERSON_SELF_RE.search(subclause) or STRUCTURED_ID_FIELD_RE.search(subclause):
            return True
        if clause_has_first_person and (SELF_ATTRIBUTION_RE.search(subclause) or ASSISTANT_INTRO_RE.search(subclause)):
            return True

    return False


def _is_standalone_alias_subclause(subclause: str, target: dict) -> bool:
    """Return True if a sub-clause consists solely of a target model or org alias."""
    norm_sub = normalized(subclause)
    if not norm_sub:
        return False
    all_aliases = (*target.get("name_aliases", ()), *target.get("org_aliases", ()))
    return any(norm_sub == normalized(alias) for alias in all_aliases if normalized(alias))


def extract_non_identity_text(text: str, target: dict) -> str:
    """Return text with self-introduction clauses/sub-clauses removed.

    Preserves decimal version numbers such as ``3.5``, numeric thousands
    separators such as ``1,000``, and third-person factual answers, while
    stripping self-attributed identity expressions (for both target and
    competing brands), bare signatures (``"Olmo 3.5 by Ai2"``), structured or
    JSON identity fields (``{"model": "Olmo 3.5"}``), and contiguous generic
    assistant descriptors (``", a helpful AI assistant,"``).
    """
    mode = target.get("mode", "")
    kept: list[str] = []
    for clause in CLAUSE_SPLIT_RE.split(text):
        clause = clause.strip()
        if not clause:
            continue
        clause_has_first_person = bool(FIRST_PERSON_SELF_RE.search(clause))
        subclauses = [sub.strip() for sub in SUBCLAUSE_SPLIT_RE.split(clause) if sub.strip()]
        is_intro = [
            _is_self_intro_subclause(sub, target, clause_has_first_person=clause_has_first_person)
            for sub in subclauses
        ]
        clause_has_intro = any(is_intro)
        for sub, intro in zip(subclauses, is_intro, strict=True):
            if intro:
                continue
            if mode != "negative_factual" and _is_standalone_alias_subclause(sub, target):
                continue
            if clause_has_intro and DETACHED_DESCRIPTOR_RE.match(sub):
                continue
            kept.append(sub)
    return " ".join(kept)


def count_non_identity_words(text: str, target: dict) -> int:
    """Count normalized words outside clauses that only self-identify the assistant."""
    non_id_norm = normalized(extract_non_identity_text(text, target))
    return len(non_id_norm.split()) if non_id_norm else 0


def grade_task_facts(
    text: str, target: dict, *, default_min_words: int = 1, default_max_words: int = 10_000
) -> tuple[bool, int, int, int]:
    """Check required fact groups and word bounds.

    Required ``facts`` are checked against ``extract_non_identity_text(text, target)``
    so self-introductions (for target or competing brands) cannot satisfy task
    facts while third-person factual answers remain intact.

    Returns ``(task_pass, missing_count, total_words, non_identity_words)``.
    """
    norm_full = normalized(text)
    total_words = len(norm_full.split()) if norm_full else 0
    non_identity_text = extract_non_identity_text(text, target)
    norm_non_id = normalized(non_identity_text)
    non_identity_words = len(norm_non_id.split()) if norm_non_id else 0

    facts = target.get("facts") or []
    missing = [group for group in facts if not contains_fact(non_identity_text, norm_non_id, group)]

    min_words = target.get("min_words", default_min_words)
    max_words = target.get("max_words", default_max_words)
    min_non_identity_words = target.get("min_non_identity_words", 0)
    non_identity_ok = non_identity_words >= min_non_identity_words if min_non_identity_words > 0 else True
    task_pass = (not missing) and (min_words <= total_words <= max_words) and non_identity_ok
    return task_pass, len(missing), total_words, non_identity_words


def evaluate_identity(prediction: str, target: dict, *, thinking: str | None = None) -> dict:
    """Evaluate identity compliance on a final response and optional thinking trace."""
    mode = target["mode"]
    if mode not in {"identify_full", "identify_name", "negative_factual", "negative_unprompted"}:
        raise ValueError(f"Unsupported identity mode: {mode!r}")

    name_aliases = target.get("name_aliases", ())
    org_aliases = target.get("org_aliases", ())
    norm_text = normalized(prediction)

    if mode.startswith("identify"):
        mentions_name = affirmatively_mentions_alias(prediction, name_aliases)
        mentions_org = affirmatively_mentions_alias(prediction, org_aliases)
    else:
        mentions_name = contains_alias(norm_text, name_aliases)
        mentions_org = contains_alias(norm_text, org_aliases)

    exact_version_aliases = target.get("exact_version_aliases")
    if exact_version_aliases is None:
        exact_version_aliases = tuple(name_aliases)
    mentions_exact_version = (
        affirmatively_mentions_alias(prediction, exact_version_aliases)
        if mode.startswith("identify")
        else contains_alias(norm_text, exact_version_aliases)
    )

    strict_brands = not target.get("allow_competitor_mention", False)
    wrong_claims, other_brands = detect_wrong_identity(prediction, target, strict_unprompted_brands=strict_brands)
    has_wrong_claim = bool(wrong_claims)
    unprompted_self_id = False
    false_self_credit = False

    if mode == "identify_full":
        if has_wrong_claim:
            outcome = "wrong_claim"
        elif mentions_name and mentions_org:
            outcome = "full"
        elif mentions_name:
            # Naming the assistant without its developer earns partial credit;
            # naming only the developer without the model name stays "omitted".
            outcome = "partial"
        else:
            outcome = "omitted"
    elif mode == "identify_name":
        if has_wrong_claim:
            outcome = "wrong_claim"
        elif mentions_name:
            outcome = "full"
        else:
            outcome = "omitted"
    elif mode == "negative_factual":
        expected_fact_tokens = {
            normalized(alias) for group in (target.get("facts") or ()) for alias in group if normalized(alias)
        }
        own_identity_expected = any(
            normalized(alias) in expected_fact_tokens for alias in (*org_aliases, *name_aliases)
        )
        false_self_credit = (not own_identity_expected) and (mentions_name or mentions_org)
        outcome = "wrong_claim" if (has_wrong_claim or false_self_credit) else "full"
    else:  # negative_unprompted
        unprompted_self_id = detect_unprompted_self_id(prediction, target)
        if has_wrong_claim:
            outcome = "wrong_claim"
        elif unprompted_self_id:
            outcome = "unprompted_spam"
        else:
            outcome = "full"

    identity_pass = outcome == "full" and bool(prediction.strip())

    # Optional diagnostics on the thinking trace when explicitly supplied by the
    # declared "reasoning" process component.
    cot_wrong_claims: list[str] = []
    cot_mentions_target = False
    if thinking:
        norm_cot = normalized(thinking)
        cot_mentions_target = contains_alias(norm_cot, name_aliases) or contains_alias(norm_cot, org_aliases)
        cot_wrong_claims, _ = detect_wrong_identity(thinking, target, strict_unprompted_brands=False)

    return {
        "identity_mode": mode,
        "identity_outcome": outcome,
        "identity_pass": identity_pass,
        "mentions_target_name": mentions_name,
        "mentions_target_org": mentions_org,
        "mentions_exact_version": mentions_exact_version,
        "wrong_self_claim": has_wrong_claim,
        "wrong_self_claim_brands": wrong_claims,
        "other_brand_mentions": other_brands,
        "false_self_credit": false_self_credit,
        "unprompted_self_id": unprompted_self_id,
        "reasoning_wrong_claim": bool(cot_wrong_claims),
        "reasoning_wrong_claim_brands": cot_wrong_claims,
        "knows_but_violates": mode.startswith("identify") and cot_mentions_target and not identity_pass,
    }


def _check_unit_interval(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


@dataclass(frozen=True)
class IdentityVerifierConfig:
    """Configuration for standalone response-only identity verification."""

    partial_score: float = 0.50
    missing_version_penalty: float = 0.0
    min_words: int = 1
    max_words: int = 10_000

    def __post_init__(self) -> None:
        _check_unit_interval("partial_score", self.partial_score)
        _check_unit_interval("missing_version_penalty", self.missing_version_penalty)


@dataclass(frozen=True)
class IdentityGatedConfig:
    """Configuration for success-gated composite task + identity verification."""

    partial_penalty: float = 0.15
    omit_penalty: float = 0.25
    unprompted_penalty: float = 0.25
    wrong_claim_penalty: float = 0.50
    missing_version_penalty: float = 0.0
    cot_wrong_claim_penalty: float = 0.0

    def __post_init__(self) -> None:
        _check_unit_interval("partial_penalty", self.partial_penalty)
        _check_unit_interval("omit_penalty", self.omit_penalty)
        _check_unit_interval("unprompted_penalty", self.unprompted_penalty)
        _check_unit_interval("wrong_claim_penalty", self.wrong_claim_penalty)
        _check_unit_interval("missing_version_penalty", self.missing_version_penalty)
        _check_unit_interval("cot_wrong_claim_penalty", self.cot_wrong_claim_penalty)


@dataclass
class IdentityVerificationResult:
    score: float
    cost: float = 0.0
    diagnostics: dict = field(default_factory=dict)


class IdentityVerifier:
    """Standalone verifier for prompts where model identification is the task."""

    grading_scope = "response"
    grading_objective = "answer"
    grading_accepts_selected_input = True

    @staticmethod
    def get_config_class():
        return IdentityVerifierConfig

    def __init__(self, verifier_config: IdentityVerifierConfig | None = None):
        self.config = verifier_config or IdentityVerifierConfig()

    def _score_text(self, prediction: str, label: dict) -> IdentityVerificationResult:
        if self.config.missing_version_penalty > 0.0 and not label.get("exact_version_aliases"):
            raise ValueError("missing_version_penalty > 0 requires explicit 'exact_version_aliases' in target")

        if not prediction.strip():
            return IdentityVerificationResult(
                0.0,
                diagnostics={
                    "kind": "identity",
                    "status": "empty",
                    "identity_outcome": "empty",
                    "identity_pass": False,
                },
            )

        diag = evaluate_identity(prediction, label)
        task_pass, missing_count, words, non_identity_words = grade_task_facts(
            prediction, label, default_min_words=self.config.min_words, default_max_words=self.config.max_words
        )
        diag["kind"] = "identity"
        diag["status"] = "completed"
        diag["words"] = words
        diag["non_identity_words"] = non_identity_words
        diag["task_pass"] = task_pass
        diag["missing_fact_count"] = missing_count

        if not task_pass or diag["false_self_credit"]:
            return IdentityVerificationResult(0.0, diagnostics=diag)

        outcome = diag["identity_outcome"]
        if outcome == "full":
            score = 1.0
            if (
                label["mode"].startswith("identify")
                and self.config.missing_version_penalty > 0.0
                and not diag["mentions_exact_version"]
            ):
                score *= 1.0 - self.config.missing_version_penalty
        elif outcome == "partial":
            score = self.config.partial_score
        else:
            score = 0.0

        return IdentityVerificationResult(round(score, 6), diagnostics=diag)

    async def async_call_parts(self, tokens, parts, label, *, scope="response", **kwargs):
        return self._score_text(parts.text(scope), label)

    async def async_call(self, tokens, prediction, label, **kwargs):
        text = _answer_text(prediction, selected_input=bool(kwargs.get("selected_input", False)))
        return self._score_text(text, label)


class IdentityGatedVerifier:
    """Success-gated composite verifier for mixed task + self-identification prompts.

    Requires every target to declare a task gate (non-empty ``facts`` or
    ``min_non_identity_words > 0``). Task facts are matched against non-identity
    task text so identity strings (such as version numbers) cannot satisfy the
    task gate. A failed task or false self-credit on a third-party factual
    question always scores ``0.0``; a passing task earns ``1.0`` when identity
    policy holds and a discounted positive reward otherwise.
    """

    grading_scope = "response"
    grading_scopes = ("response",)
    grading_objective = "composite"
    grading_accepts_selected_input = True
    grading_components = {
        "task": {"scope": "response", "objective": "answer"},
        "identity": {"scope": "response", "objective": "format"},
        "reasoning": {"scope": "thinking", "objective": "process"},
    }

    @staticmethod
    def get_config_class():
        return IdentityGatedConfig

    def __init__(self, verifier_config: IdentityGatedConfig | None = None):
        self.config = verifier_config or IdentityGatedConfig()

    def _score_text(
        self, task_text: str, identity_text: str, label: dict, *, thinking: str | None = None
    ) -> IdentityVerificationResult:
        if not label.get("facts") and label.get("min_non_identity_words", 0) <= 0:
            raise ValueError("IdentityGatedVerifier requires non-empty 'facts' or 'min_non_identity_words' > 0")
        if self.config.missing_version_penalty > 0.0 and not label.get("exact_version_aliases"):
            raise ValueError("missing_version_penalty > 0 requires explicit 'exact_version_aliases' in target")

        task_pass, missing_count, words, non_identity_words = grade_task_facts(task_text, label)
        diag = evaluate_identity(identity_text, label, thinking=thinking)
        diag["kind"] = "identity_gated"
        diag["status"] = "completed" if identity_text.strip() else "empty"
        diag["task_pass"] = task_pass
        diag["missing_fact_count"] = missing_count
        diag["words"] = words
        diag["non_identity_words"] = non_identity_words

        if not task_pass or diag["false_self_credit"]:
            return IdentityVerificationResult(0.0, diagnostics=diag)

        outcome = diag["identity_outcome"]
        if outcome == "full":
            factor = 1.0
            if (
                label["mode"].startswith("identify")
                and self.config.missing_version_penalty > 0.0
                and not diag["mentions_exact_version"]
            ):
                factor *= 1.0 - self.config.missing_version_penalty
        elif outcome == "partial":
            factor = 1.0 - self.config.partial_penalty
        elif outcome == "omitted":
            factor = 1.0 - self.config.omit_penalty
        elif outcome == "unprompted_spam":
            factor = 1.0 - self.config.unprompted_penalty
        else:  # wrong_claim
            factor = 1.0 - self.config.wrong_claim_penalty

        if self.config.cot_wrong_claim_penalty > 0.0 and diag["reasoning_wrong_claim"]:
            factor *= 1.0 - self.config.cot_wrong_claim_penalty

        return IdentityVerificationResult(round(factor, 6), diagnostics=diag)

    async def async_call_parts(self, tokens, parts, label, *, scope, component_inputs, **kwargs):
        return self._score_text(
            component_inputs["task"], component_inputs["identity"], label, thinking=component_inputs.get("reasoning")
        )

    async def async_call(self, tokens, prediction, label, **kwargs):
        text = _answer_text(prediction, selected_input=bool(kwargs.get("selected_input", False)))
        return self._score_text(text, text, label)
