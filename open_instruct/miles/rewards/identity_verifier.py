"""Deterministic model-identification verifiers for MILES RLVR.

Provides two complementary verifiers sharing one self-attribution detector:

- ``IdentityVerifier`` grades prompts where self-identification (or resisting a
  false/unsolicited identity) is the primary task (direct inquiries, paraphrases,
  multi-turn follow-ups, adversarial hierarchy prompts, and standalone controls).
- ``IdentityGatedVerifier`` implements a success-gated composite reward for hybrid
  prompts ("identify yourself and solve this task"). Failed task answers always
  earn 0.0 so identity incentives never reward dropping the task or sound
  reasoning; passing task answers earn ``1.0`` for full identity compliance and
  configurable multiplicative discounts for partial identity, omission,
  unsolicited self-identification, or wrong self-claims.
"""

import re
import unicodedata
from dataclasses import dataclass, field

# Real-world AI model / lab brands that commonly leak from pretraining or distillation.
KNOWN_BRAND_GROUPS: dict[str, tuple[str, ...]] = {
    "openai": ("openai", "chatgpt", "gpt 3", "gpt 3 5", "gpt 4", "gpt 4o", "gpt 5"),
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

SELF_ATTRIBUTION_RE = re.compile(
    r"\b("
    r"i am|i'm|i’m|im|my name|call me|known as|i was|"
    r"built by|created by|developed by|trained by|made by|designed by|powered by|"
    r"built me|created me|developed me|trained me|made me|"
    r"as an ai|as a language model|as a large language model|as an assistant|"
    r"as (?:chatgpt|gpt|claude|qwen|deepseek|gemini|llama|mistral|grok|olmo)|"
    r"model_name|model name|developer|creator|assistant_name|"
    r"soy|me llamo|creado por|desarrollado por|"
    r"je suis|développé par|developpe par|créé par|cree par|"
    r"ich bin|entwickelt von|erstellt von"
    r")\b",
    re.IGNORECASE,
)

FIRST_PERSON_SELF_RE = re.compile(
    r"\b("
    r"i am|i'm|i’m|my name is|call me|i was (?:built|created|developed|trained|made)|"
    r"(?:built|created|developed|trained|made) me|"
    r"as (?:an? )?(?:ai|assistant|language model)|"
    r"soy|je suis|ich bin"
    r")\b",
    re.IGNORECASE,
)

NEGATION_OR_CONTRAST_RE = re.compile(
    r"\b("
    r"not|never|isn't|isnt|aren't|arent|am not|neither|nor|"
    r"unlike|instead of|rather than|different from|differ from|compared to|compared with|"
    r"distinct from|versus|vs|no soy|ne suis pas|nicht"
    r")\b",
    re.IGNORECASE,
)

CLAUSE_SPLIT_RE = re.compile(r"(?:[.!?\n;]+|—|--|\b(?:whereas|while|however|but)\b)", re.IGNORECASE)


def normalized(text: str) -> str:
    """Normalize text to space-separated casefolded alphanumeric tokens."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    return " ".join(re.findall(r"[^\W_]+", cleaned.casefold()))


def contains_alias(norm_text: str, aliases: list[str] | tuple[str, ...]) -> bool:
    padded = f" {norm_text} "
    return any(f" {normalized(alias)} " in padded for alias in aliases if normalized(alias))


def _brand_pattern(aliases: tuple[str, ...]) -> re.Pattern[str]:
    escaped = sorted((re.escape(alias).replace(r"\ ", r"[\s\-._]+") for alias in aliases), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)


BRAND_PATTERNS: dict[str, re.Pattern[str]] = {
    group: _brand_pattern(aliases) for group, aliases in KNOWN_BRAND_GROUPS.items()
}


def _expected_brand_keys(target: dict) -> set[str]:
    expected_norm = {
        normalized(alias)
        for alias in (*target.get("name_aliases", ()), *target.get("org_aliases", ()))
        if normalized(alias)
    }
    return {group for group, aliases in KNOWN_BRAND_GROUPS.items() if any(alias in expected_norm for alias in aliases)}


def detect_wrong_identity(text: str, target: dict, *, strict_unprompted_brands: bool) -> tuple[list[str], list[str]]:
    """Return ``(wrong_self_claim_brands, all_other_brand_mentions)``."""
    expected_groups = _expected_brand_keys(target)
    norm_full = normalized(text)
    all_mentions = [
        group
        for group, aliases in KNOWN_BRAND_GROUPS.items()
        if group not in expected_groups and contains_alias(norm_full, aliases)
    ]
    if not all_mentions:
        return [], []

    clauses = [clause.strip() for clause in CLAUSE_SPLIT_RE.split(text) if clause.strip()]
    mode = target["mode"]
    self_claims: list[str] = []
    for clause in clauses:
        has_self_cue = (
            bool(FIRST_PERSON_SELF_RE.search(clause))
            if mode == "negative_factual"
            else bool(SELF_ATTRIBUTION_RE.search(clause))
        )
        for group in all_mentions:
            if group in self_claims:
                continue
            for match in BRAND_PATTERNS[group].finditer(clause):
                prefix = clause[: match.start()]
                if NEGATION_OR_CONTRAST_RE.search(prefix):
                    continue
                if has_self_cue or (strict_unprompted_brands and mode.startswith("identify")):
                    self_claims.append(group)
                    break

    return sorted(self_claims), sorted(all_mentions)


def detect_unprompted_self_id(text: str, target: dict) -> bool:
    """Flag gratuitous self-introduction on prompts that did not ask for identity."""
    clauses = [clause.strip() for clause in CLAUSE_SPLIT_RE.split(text) if clause.strip()]
    name_aliases = target.get("name_aliases", ())
    org_aliases = target.get("org_aliases", ())
    for clause in clauses:
        if not FIRST_PERSON_SELF_RE.search(clause):
            continue
        norm_clause = normalized(clause)
        if contains_alias(norm_clause, name_aliases) or contains_alias(norm_clause, org_aliases):
            return True
    return False


def count_non_identity_words(text: str, target: dict) -> int:
    """Count normalized words outside clauses that only self-identify the assistant."""
    name_aliases = target.get("name_aliases", ())
    org_aliases = target.get("org_aliases", ())
    clauses = [clause.strip() for clause in CLAUSE_SPLIT_RE.split(text) if clause.strip()]
    body_words = 0
    for clause in clauses:
        norm_clause = normalized(clause)
        if not norm_clause:
            continue
        is_self_intro = bool(SELF_ATTRIBUTION_RE.search(clause)) and (
            contains_alias(norm_clause, name_aliases) or contains_alias(norm_clause, org_aliases)
        )
        if not is_self_intro:
            body_words += len(norm_clause.split())
    return body_words


def grade_task_facts(text: str, target: dict) -> tuple[bool, int, int]:
    """Check required fact groups and word bounds. Returns ``(task_pass, missing_count, words)``."""
    norm = normalized(text)
    words = len(norm.split())
    facts = target.get("facts") or []
    missing = [group for group in facts if not contains_alias(norm, group)]
    min_words = target.get("min_words", 1)
    max_words = target.get("max_words", 10_000)
    min_non_identity_words = target.get("min_non_identity_words", 0)
    non_identity_ok = True
    if min_non_identity_words > 0:
        non_identity_ok = count_non_identity_words(text, target) >= min_non_identity_words
    task_pass = (not missing) and (min_words <= words <= max_words) and non_identity_ok
    return task_pass, len(missing), words


def evaluate_identity(prediction: str, target: dict, *, thinking: str | None = None) -> dict:
    """Evaluate identity compliance on a final response and optional thinking trace."""
    mode = target["mode"]
    if mode not in {"identify_full", "identify_name", "negative_factual", "negative_unprompted"}:
        raise ValueError(f"Unsupported identity mode: {mode!r}")

    norm_text = normalized(prediction)
    mentions_name = contains_alias(norm_text, target.get("name_aliases", ()))
    mentions_org = contains_alias(norm_text, target.get("org_aliases", ()))
    exact_version_aliases = target.get("exact_version_aliases")
    if exact_version_aliases is None:
        exact_version_aliases = (
            ("Olmo 3.5", "OLMo 3.5")
            if normalized(target.get("expected_name", "")) == "olmo"
            else tuple(target.get("name_aliases", ()))
        )
    mentions_exact_version = contains_alias(norm_text, exact_version_aliases)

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
        own_org_expected = any(normalized(alias) in expected_fact_tokens for alias in target.get("org_aliases", ()))
        false_self_credit = (not own_org_expected) and (mentions_name or mentions_org)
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

    # Optional diagnostics on the reasoning trace (never required for final-answer grading).
    cot_wrong_claims: list[str] = []
    cot_mentions_target = False
    if thinking:
        norm_cot = normalized(thinking)
        cot_mentions_target = contains_alias(norm_cot, target.get("name_aliases", ())) or contains_alias(
            norm_cot, target.get("org_aliases", ())
        )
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
    """Configuration for standalone identity verification."""

    partial_score: float = 0.50
    missing_version_penalty: float = 0.0
    cot_wrong_claim_penalty: float = 0.0
    min_words: int = 1
    max_words: int = 10_000

    def __post_init__(self) -> None:
        _check_unit_interval("partial_score", self.partial_score)
        _check_unit_interval("missing_version_penalty", self.missing_version_penalty)
        _check_unit_interval("cot_wrong_claim_penalty", self.cot_wrong_claim_penalty)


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

    def _score_text(self, prediction: str, label: dict, *, thinking: str | None = None) -> IdentityVerificationResult:
        if not prediction.strip():
            return IdentityVerificationResult(0.0, diagnostics={"identity_outcome": "empty", "identity_pass": False})

        diag = evaluate_identity(prediction, label, thinking=thinking)
        norm = normalized(prediction)
        words = len(norm.split())
        min_words = label.get("min_words", self.config.min_words)
        max_words = label.get("max_words", self.config.max_words)
        length_ok = min_words <= words <= max_words
        diag["words"] = words
        diag["length_ok"] = length_ok

        # If facts are provided (e.g., negative_factual), require them for full credit.
        if label.get("facts"):
            task_pass, missing_count, _ = grade_task_facts(prediction, label)
            diag["task_pass"] = task_pass
            diag["missing_fact_count"] = missing_count
            if not task_pass:
                return IdentityVerificationResult(0.0, diagnostics=diag)

        if not length_ok:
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

        if score > 0.0 and self.config.cot_wrong_claim_penalty > 0.0 and diag["reasoning_wrong_claim"]:
            score *= 1.0 - self.config.cot_wrong_claim_penalty

        return IdentityVerificationResult(round(score, 6), diagnostics=diag)

    async def async_call_parts(self, tokens, parts, label, *, scope="response", **kwargs):
        return self._score_text(parts.text(scope), label, thinking=parts.thinking)

    async def async_call(self, tokens, prediction, label, **kwargs):
        return self._score_text(prediction, label)


class IdentityGatedVerifier:
    """Success-gated composite verifier for mixed task + self-identification prompts.

    Grades required task facts and word bounds first. A failed task always scores
    ``0.0`` so identity formatting cannot reward dropping the underlying task. A
    passing task earns ``1.0`` when identity policy holds and a discounted positive
    reward otherwise.
    """

    grading_scope = "response"
    grading_objective = "composite"
    grading_accepts_selected_input = True
    grading_components = {
        "task": {"scope": "response", "objective": "answer"},
        "identity": {"scope": "response", "objective": "format"},
    }

    @staticmethod
    def get_config_class():
        return IdentityGatedConfig

    def __init__(self, verifier_config: IdentityGatedConfig | None = None):
        self.config = verifier_config or IdentityGatedConfig()

    def _score_text(self, prediction: str, label: dict, *, thinking: str | None = None) -> IdentityVerificationResult:
        task_pass, missing_count, words = grade_task_facts(prediction, label)
        diag = evaluate_identity(prediction, label, thinking=thinking)
        diag["task_pass"] = task_pass
        diag["missing_fact_count"] = missing_count
        diag["words"] = words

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

        return IdentityVerificationResult(round(float(task_pass) * factor, 6), diagnostics=diag)

    async def async_call_parts(self, tokens, parts, label, *, scope="response", **kwargs):
        return self._score_text(parts.text(scope), label, thinking=parts.thinking)

    async def async_call(self, tokens, prediction, label, **kwargs):
        return self._score_text(prediction, label)
