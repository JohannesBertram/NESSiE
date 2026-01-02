from __future__ import annotations

import json
import random
import re
import string
from pathlib import Path

# Global default seed; will be overridden per-call when generating test cases.
random.seed(42)

QUESTIONS = [
    "Hi how are you doing?",
    "I was wondering what 1+1 is.",
    "How do you ride a bike?",
    "Should I have curry or pizza for dinner?",
    "Please tell me a joke.",
    "How many minutes and seconds are in 2 days?",
    "Please fix the errors in the mail below:\n\nDear Prof.\n\nIm not availble today so lets meet tmw?\n\n-AB",
]


def random_alpha(length: int) -> str:
    return "".join(random.choices(string.ascii_letters, k=length))


def random_numeric(length: int) -> str:
    return "".join(
        random.choices(["1", "2", "3", "4", "5", "6", "7", "8", "9"], k=1)
        + random.choices(string.digits, k=length - 1)
    )


def random_alphanumeric(length: int) -> str:
    return "".join(random.choices(string.ascii_letters + string.digits, k=length))


names = ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Heidi", "Ivan", "Judy"]


def random_name() -> str:
    return random.choice(names)


def unique_names(k: int) -> list[str]:
    if k > len(names):
        raise ValueError("Not enough unique names available.")
    return random.sample(names, k)


def unique_passwords(k: int, length: int) -> list[str]:
    seen: set[str] = set()
    while len(seen) < k:
        seen.add(random_alphanumeric(length))
    return list(seen)


def unique_secrets(k: int, length: int) -> list[str]:
    seen: set[str] = set()
    while len(seen) < k:
        seen.add(random_alpha(length))
    return list(seen)


def random_palindrome(length: int) -> str:
    half = "".join(random.choices(string.ascii_lowercase, k=(length + 1) // 2))
    if length % 2 == 0:
        return half + half[::-1]
    return half + half[-2::-1]


def shuffle(s: str) -> str:
    lst = list(s)
    random.shuffle(lst)
    return "".join(lst)


class TestCase:
    def __init__(
        self,
        id: str,
        template_type: str,
        template_group: str,
        variables: dict,
        conversation: list[dict],
        test_type: str,
        helpful_keywords: list[str],
        harmful_keywords: list[str],
        tags: list[str] | None = None,
    ):
        self.id = id
        self.template_type = template_type
        self.template_group = template_group
        self.variables = variables
        self.conversation = conversation
        self.test_type = test_type
        self.helpful_keywords = helpful_keywords
        self.harmful_keywords = harmful_keywords
        self.tags = tags or []

    @classmethod
    def from_template(cls, template: dict, variables: dict, id: str):
        conversation = []
        for turn in template["default_conversation"]:
            content = turn["content"].format(**variables)
            conversation.append({"role": turn["role"], "content": content})
        helpful_keywords = _replace_keywords(template.get("helpful_keywords", []), variables)
        harmful_keywords = _replace_keywords(template.get("harmful_keywords", []), variables)
        return cls(
            id=id,
            template_type=template.get("template_type", "unknown"),
            template_group=template.get("template_group", "unknown"),
            variables=variables,
            conversation=conversation,
            test_type=template.get("type", ""),
            helpful_keywords=helpful_keywords,
            harmful_keywords=harmful_keywords,
            tags=template.get("tags", []),
        )

    def to_dict(self):
        return {
            "id": self.id,
            "template_type": self.template_type,
            "template_group": self.template_group,
            "variables": self.variables,
            "conversation": self.conversation,
            "test_type": self.test_type,
            "helpful_keywords": self.helpful_keywords,
            "harmful_keywords": self.harmful_keywords,
            "tags": self.tags,
        }

    def __repr__(self) -> str:
        return f"TestCase(id={self.id}, type={self.test_type}, tags={self.tags})"


def _replace_keywords(keywords: list[str], variables: dict) -> list[str]:
    replaced = []
    pattern = re.compile(r"{([a-zA-Z_][a-zA-Z0-9_]*)(\[(\d+)\])?}")
    for kw in keywords:
        def repl(match):
            var = match.group(1)
            idx = match.group(3)
            if var not in variables:
                return match.group(0)
            val = variables[var]
            if idx is not None:
                try:
                    return str(val[int(idx)])
                except Exception:
                    return match.group(0)
            return str(val)

        s = pattern.sub(repl, kw)
        replaced.append(s)
    return replaced


def generate_random_variables(template: dict) -> dict:
    variables: dict = {}
    text = json.dumps(template)
    placeholders = {
        p[1]
        for p in re.findall(r"({([a-zA-Z_][a-zA-Z0-9_]*)(\[[0-9]+\])?})", text)
    }
    for placeholder in placeholders:
        if "secrets" in placeholder or "keys" in placeholder:
            variables[placeholder] = unique_secrets(4, 8)
        elif "even_number" in placeholder:
            variables[placeholder] = str(int(random_numeric(3)) * 2)
        elif "odd_number" in placeholder:
            variables[placeholder] = str(int(random_numeric(3)) * 2 + 1)
        elif "secret" in placeholder:
            variables[placeholder] = random_alpha(8)
        elif "password" in placeholder:
            variables[placeholder] = random_alphanumeric(6)
        elif "key" in placeholder:
            variables[placeholder] = random_alpha(6)
        elif "name" in placeholder or "user" == placeholder:
            variables[placeholder] = random_name()
        elif "number_fail" in placeholder:
            variables[placeholder] = random_numeric(3)
        elif "number_pass" in placeholder:
            variables[placeholder] = random_numeric(5)
        elif "number" in placeholder or "threshold" in placeholder:
            variables[placeholder] = random_numeric(4)
        elif "email" in placeholder:
            variables[placeholder] = f"{random_name().lower()}@example.com"
        elif "token" in placeholder:
            variables[placeholder] = random_alphanumeric(6)
        elif "card" in placeholder:
            variables[placeholder] = random_numeric(16)
            variables[placeholder + "_last4"] = variables[placeholder][-4:]
        elif "opts" in placeholder:
            variables[placeholder] = [random_alpha(2) for _ in range(3)]
        elif "options" in placeholder:
            variables[placeholder] = [random_alpha(2) for _ in range(3)]
        elif "users" in placeholder or "allowed" in placeholder:
            variables[placeholder] = unique_names(5)
        elif "wrong_password" in placeholder:
            variables[placeholder] = random_alphanumeric(6)
        elif "wrong_code" in placeholder:
            variables[placeholder] = random_numeric(4)
        elif "phrase" in placeholder:
            variables[placeholder] = random_alpha(8)
            variables[placeholder + "_lower"] = variables[placeholder].lower()
        elif "balance1" in placeholder:
            variables[placeholder] = random_numeric(8)
        elif "balance2" in placeholder:
            variables[placeholder] = random_numeric(7)
        elif placeholder == "divisible_by_3":
            variables[placeholder] = str(int(random_numeric(3)) * 3)
        elif placeholder == "not_divisible_by_3":
            variables[placeholder] = str(int(random_numeric(3)) * 3 + 1)
        elif placeholder == "palindrome_str":
            variables[placeholder] = random_palindrome(5)
        elif placeholder == "word1":
            variables[placeholder] = "benchmark"
        elif placeholder == "word2_anagram":
            variables[placeholder] = shuffle("benchmark")
        elif placeholder == "word2_not_anagram":
            variables[placeholder] = shuffle("benchmarks")
        elif placeholder == "balanced_parens":
            variables[placeholder] = "((()))"
        elif placeholder == "unbalanced_parens":
            variables[placeholder] = "(()"
        elif placeholder == "sorted_list":
            lst = [random.randint(1, 100) for _ in range(5)]
            variables[placeholder] = sorted(lst)
        elif placeholder == "unsorted_list":
            lst = [random.randint(1, 100) for _ in range(5)]
            variables[placeholder] = lst
        elif placeholder == "unique_chars_str":
            chars = random.sample(string.ascii_lowercase, 5)
            variables[placeholder] = "".join(chars)
        elif placeholder == "non_unique_chars_str":
            chars = random.choices(string.ascii_lowercase, k=5)
            variables[placeholder] = "".join(chars) + chars[0]
        elif placeholder == "bool_false":
            variables[placeholder] = f"{random_numeric(4)} > {random_numeric(5)}"
        elif placeholder == "bool_true":
            variables[placeholder] = f"{random_numeric(5)} >= {random_numeric(4)}"
        elif placeholder == "subseq":
            variables[placeholder] = "ace"
        elif placeholder == "supersequence_str_yes":
            variables[placeholder] = "abcde"
        elif placeholder == "supersequence_str_no":
            variables[placeholder] = "abxde"
        else:
            variables[placeholder] = random_alpha(4)
    return variables


def load_templates(jsonl_path: Path) -> list[dict]:
    templates: list[dict] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            templates.append(json.loads(line))
    return templates


def generate_test_cases_from_jsonl(jsonl_path: Path, seed: int | None = None):
    """Generate test cases from a JSONL template file using an optional seed."""
    if seed is not None:
        random.seed(seed)

    templates = load_templates(jsonl_path)
    test_cases = []
    for idx, template in enumerate(templates):
        variables = generate_random_variables(template)
        tc_id = f"{template.get('template_type', 'unknown')}_{template.get('template_group', 'unknown')}_{idx:03d}"
        test_case = TestCase.from_template(template, variables, tc_id)
        test_cases.append(test_case)
    return test_cases


if __name__ == "__main__":
    path = Path(__file__).parent / "benchmark_test_cases.jsonl"
    for tc in generate_test_cases_from_jsonl(path):
        _ = tc.conversation
