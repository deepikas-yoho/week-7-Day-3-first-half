"""Task 2 - auto metadata filtering, outdated-document removal, access-control demo."""
from data import build_corpus
from filters import User, Filters, FilterLogger, build_auto_filters
from retrieval import HybridRetriever

INTERN = User("intern", access_level=1)
MANAGER = User("manager", access_level=2)
HR_HEAD = User("hr-head", access_level=4)


def show(title, chunks, n=5):
    print(f"  {title}")
    for c in chunks[:n]:
        print(f"    - {c.id:<18} dept={c.department:<8} year={c.year} conf={c.confidentiality}")


def main():
    r = HybridRetriever(build_corpus())
    logger = FilterLogger("logs/filters.jsonl")

    print("== 1. Filtering removes an outdated document ==")
    for q in ["How many days can I work from home?", "How often must I change my password?"]:
        print(f"Q: {q}")
        show("WITHOUT filters:", r.search(q, MANAGER, None, top_k=5))
        results, f = r.search_auto(q, MANAGER, top_k=5, logger=logger)
        show(f"WITH auto filters {f}:", results)

    print("\n== 2. Access control: same query, different users ==")
    q = "What are the salary bands for senior engineers?"
    for u in (INTERN, MANAGER, HR_HEAD):
        results, f = r.search_auto(q, u, top_k=3, logger=logger)
        print(f"user={u.name} (level {u.access_level}) filters={f}")
        show("top results:", results, 3)

    print("\nFilters logged to logs/filters.jsonl")


if __name__ == "__main__":
    main()
