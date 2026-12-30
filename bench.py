import random
import time

from search import Index
from test_search import reference

rng = random.Random(11)
vocab = [f"token{n}" for n in range(2000)]
docs = {str(i): ("", " ".join(rng.choices(vocab, k=40))) for i in range(5000)}
idx = Index()
start = time.perf_counter()
for key, (title, body) in docs.items():
    idx.put(key, title, body)
build = time.perf_counter() - start
query = "token17 token91 token1301"
start = time.perf_counter()
actual = idx.search(query)
fast = time.perf_counter() - start
start = time.perf_counter()
expected = reference(docs, query)[:10]
slow = time.perf_counter() - start
assert [x["id"] for x in actual] == [x[0] for x in expected]
print(f"5,000 synthetic documents, build {build:.3f}s, index search {fast:.6f}s, "
      f"reference {slow:.3f}s; ranking matched.")
