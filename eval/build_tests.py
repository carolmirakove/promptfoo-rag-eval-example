"""
Converts eval/golden_dataset.yaml (human-authored, domain-readable schema)
into eval/tests.generated.yaml (promptfoo's test-case schema).

Kept as a separate generation step so the golden dataset itself stays a clean,
portfolio-readable artifact rather than being cluttered with promptfoo's
vars/assert wrapper structure.
"""

import pathlib

import yaml

EVAL_DIR = pathlib.Path(__file__).parent
GOLDEN_DATASET = EVAL_DIR / "golden_dataset.yaml"
OUTPUT = EVAL_DIR / "tests.generated.yaml"


def build_tests() -> int:
    rows = yaml.safe_load(GOLDEN_DATASET.read_text())

    tests = []
    for row in rows:
        tests.append(
            {
                "description": f"{row['id']} [{row['category']}] {row['question']}",
                "vars": {
                    "question": row["question"],
                    "expected_answer": row["expected_answer"],
                    "category": row["category"],
                    "why_this_matters": row["why_this_matters"],
                },
            }
        )

    OUTPUT.write_text(yaml.dump(tests, sort_keys=False, allow_unicode=True, width=100))
    return len(tests)


if __name__ == "__main__":
    n = build_tests()
    print(f"Generated {n} promptfoo test cases at {OUTPUT}")
