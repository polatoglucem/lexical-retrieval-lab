import math
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from search import Index, tokenize


def reference(docs, query, k1=1.2, b=.75):
    tokens = {k: tokenize(t + " " + x) for k, (t, x) in docs.items()}
    avg = sum(map(len, tokens.values())) / len(tokens) if tokens else 0
    if not avg:
        return []
    rows = []
    for key, terms in tokens.items():
        counts = Counter(terms)
        scores = []
        for term in set(tokenize(query)):
            if counts[term]:
                df = sum(term in items for items in tokens.values())
                freq = counts[term]
                scores.append(math.log1p((len(tokens)-df+.5)/(df+.5)) *
                              freq*(k1+1)/(freq+k1*(1-b+b*len(terms)/avg)))
        if scores:
            rows.append((key, math.fsum(scores)))
    return sorted(rows, key=lambda x: (-x[1], x[0]))


class Tests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(Index().search("hello"), [])

    def test_unicode(self):
        self.assertEqual(tokenize("ＣＡＦÉ Straße"), ["café", "strasse"])

    def test_explanations(self):
        i = Index()
        i.put("a", "cache", "attention cache")
        hit = i.search("attention cache")[0]
        self.assertAlmostEqual(hit["score"], sum(hit["terms"].values()))
        self.assertEqual(set(hit["terms"]), {"cache", "attention"})

    def test_repeated_query(self):
        i = Index()
        i.put("a", "cache", "")
        self.assertEqual(i.search("cache cache"), i.search("cache"))

    def test_replace_remove(self):
        i = Index()
        i.put("a", "old", "one two")
        i.put("a", "new", "")
        self.assertEqual(i.search("old"), [])
        self.assertEqual(i.total_length, 1)
        i.remove("a")
        self.assertEqual(i.total_length, 0)
        self.assertEqual(dict(i.postings), {})

    def test_roundtrip(self):
        i = Index(k1=2, b=.2)
        i.put("a", "café", "été")
        with tempfile.TemporaryDirectory() as path:
            f = Path(path) / "index.json"
            i.dump(f)
            j = Index.load(f)
        self.assertEqual(i.search("café été"), j.search("café été"))

    def test_ties(self):
        i = Index()
        i.put("z", "a", "")
        i.put("a", "a", "")
        self.assertEqual([d["id"] for d in i.search("a")], ["a", "z"])

    def test_limit(self):
        i = Index()
        i.put("1", "word", "")
        self.assertEqual(i.search("word", 0), [])
        with self.assertRaises(ValueError):
            i.search("word", -1)

    def test_validation(self):
        for k, b in [(0, .75), (float("inf"), .75), (1, 1.01)]:
            with self.assertRaises(ValueError):
                Index(k, b)
        with self.assertRaises(ValueError):
            Index().put("", "", "")

    def test_random_mutations(self):
        rng = random.Random(7)
        words = ["cache", "attention", "matrix", "vector", "index"]
        i, docs = Index(), {}
        for _ in range(250):
            key = str(rng.randrange(20))
            if key in docs and rng.random() < .3:
                i.remove(key)
                del docs[key]
            else:
                title = rng.choice(words)
                body = " ".join(rng.choices(words, k=rng.randrange(31)))
                docs[key] = (title, body)
                i.put(key, title, body)
            query = " ".join(rng.choices(words, k=3))
            expected = reference(docs, query)[:10]
            actual = [(r["id"], r["score"]) for r in i.search(query)]
            self.assertEqual([k for k, _ in actual], [k for k, _ in expected])
            for (_, a), (_, b) in zip(actual, expected):
                self.assertAlmostEqual(a, b, places=12)


if __name__ == "__main__":
    unittest.main()
