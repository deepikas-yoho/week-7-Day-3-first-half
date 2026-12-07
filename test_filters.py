import json
import pytest

from data import build_corpus, QUESTIONS
from filters import User, Filters, FilterLogger, detect_department, build_auto_filters
from retrieval import HybridRetriever

L1, L2, L3, L4 = (User(f"u{i}", i) for i in (1, 2, 3, 4))


@pytest.fixture(scope="session")
def retriever():
    return HybridRetriever(build_corpus())


# ---------- department auto-detection ----------
@pytest.mark.parametrize("question,expected", [
    ("How many days can I work from home?", "HR"),
    ("What is the notice period when resigning?", "HR"),
    ("What is the deadline to submit expense claims?", "Finance"),
    ("How often must I change my password?", "IT"),
    ("How long does the NDA confidentiality obligation last?", "Legal"),
    ("How soon must a security incident be reported?", "Security"),
    ("What is the weather today?", None),
])
def test_detect_department(question, expected):
    assert detect_department(question) == expected


def test_auto_filters_default_year():
    f = build_auto_filters("How many days can I work from home?")
    assert f == Filters(department="HR", min_year=2025)


# ---------- filtering removes outdated documents ----------
def test_filter_removes_outdated_wfh_policy(retriever):
    q = "How many days can I work from home?"
    unfiltered = [c.id for c in retriever.search(q, L2, None, top_k=10)]
    filtered, f = retriever.search_auto(q, L2, top_k=10)
    assert "hr-wfh-2022" in unfiltered                      # stale doc leaks without filters
    assert "hr-wfh-2022" not in [c.id for c in filtered]    # removed by year>=2025
    assert all(c.year >= 2025 for c in filtered)
    assert filtered[0].id == "hr-wfh-2025"


def test_filter_removes_outdated_password_policy(retriever):
    q = "How often must I change my password?"
    assert "it-password-2021" in [c.id for c in retriever.search(q, L2, None, top_k=10)]
    filtered, _ = retriever.search_auto(q, L2, top_k=10)
    assert "it-password-2021" not in [c.id for c in filtered]


def test_department_filter_applied(retriever):
    results = retriever.search("leave policy", L2, Filters(department="HR", min_year=2025), top_k=10)
    assert results and all(c.department == "HR" and c.year >= 2025 for c in results)


# ---------- access control ----------
QUERIES = [q for q, _ in QUESTIONS] + [
    "What are the salary bands for senior engineers?",
    "marketing budget confidential",
    "restricted compensation data",
]


@pytest.mark.parametrize("user", [L1, L2, L3, L4], ids=lambda u: f"level{u.access_level}")
@pytest.mark.parametrize("filters", [None, Filters(department="HR"), Filters(min_year=2025)],
                         ids=["nofilter", "hr", "2025plus"])
def test_never_returns_above_access_level(retriever, user, filters):
    for q in QUERIES:
        for c in retriever.search(q, user, filters, top_k=50):
            assert c.confidentiality <= user.access_level, (q, c.id)


def test_restricted_salary_doc_hidden_from_low_levels(retriever):
    q = "What are the salary bands for senior engineers?"
    for user in (L1, L2, L3):
        assert "hr-salary-2025" not in [c.id for c in retriever.search(q, user, None, top_k=50)]
        auto, _ = retriever.search_auto(q, user, top_k=50)
        assert "hr-salary-2025" not in [c.id for c in auto]


def test_restricted_salary_doc_visible_to_level4(retriever):
    q = "What are the salary bands for senior engineers?"
    assert "hr-salary-2025" in [c.id for c in retriever.search(q, L4, None, top_k=3)]


def test_confidential_budget_needs_level3(retriever):
    q = "What is the annual marketing budget?"
    assert "fin-budget-2025" not in [c.id for c in retriever.search(q, L2, None, top_k=50)]
    assert "fin-budget-2025" in [c.id for c in retriever.search(q, L3, None, top_k=5)]


# ---------- bonus: filter logging ----------
def test_filters_are_logged(retriever, tmp_path):
    logger = FilterLogger(str(tmp_path / "filters.jsonl"))
    retriever.search_auto("How many days can I work from home?", L2, top_k=5, logger=logger)
    rec = json.loads((tmp_path / "filters.jsonl").read_text().splitlines()[0])
    assert rec["filters"] == {"department": "HR", "min_year": 2025, "doc_types": None}
    assert rec["access_level"] == 2 and rec["results"]
