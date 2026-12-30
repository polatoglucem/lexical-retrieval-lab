"""Small dependency-free BM25 index with per-term score explanations."""
import argparse
import collections
import json
import math
import re
import unicodedata


def tokenize(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


class Index:
    def __init__(self, k1=1.2, b=0.75):
        if not math.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("require k1 > 0 and 0 <= b <= 1")
        self.k1, self.b = k1, b
        self.docs = {}
        self.lengths = {}
        self.postings = collections.defaultdict(dict)
        self.total_length = 0

    def put(self, key, title, text):
        if not all(isinstance(x, str) for x in (key, title, text)) or not key:
            raise ValueError("id must be a nonempty string; title and text must be strings")
        terms = collections.Counter(tokenize(title + " " + text))
        if key in self.docs:
            self.remove(key)
        self.docs[key] = {"id": key, "title": title, "text": text}
        self.lengths[key] = sum(terms.values())
        self.total_length += self.lengths[key]
        for term, freq in terms.items():
            self.postings[term][key] = freq

    def remove(self, key):
        doc = self.docs.pop(key)
        self.total_length -= self.lengths.pop(key)
        for term in set(tokenize(doc["title"] + " " + doc["text"])):
            del self.postings[term][key]
            if not self.postings[term]:
                del self.postings[term]

    def search(self, query, limit=10):
        if limit < 0:
            raise ValueError("limit must be nonnegative")
        if not self.total_length or not limit:
            return []
        scores = collections.defaultdict(dict)
        n = len(self.docs)
        avg = self.total_length / n
        for term in dict.fromkeys(tokenize(query)):
            postings = self.postings.get(term, {})
            idf = math.log1p((n - len(postings) + 0.5) / (len(postings) + 0.5))
            for key, freq in postings.items():
                norm = 1 - self.b + self.b * self.lengths[key] / avg
                scores[key][term] = idf * freq * (self.k1 + 1) / (freq + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda pair: (-math.fsum(pair[1].values()), pair[0]))
        return [{**self.docs[key], "score": math.fsum(parts.values()), "terms": parts}
                for key, parts in ranked[:limit]]

    def dump(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "k1": self.k1, "b": self.b,
                       "documents": list(self.docs.values())}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != 1:
            raise ValueError("unsupported index version")
        obj = cls(data["k1"], data["b"])
        for doc in data["documents"]:
            obj.put(doc["id"], doc["title"], doc["text"])
        return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("build")
    build.add_argument("documents", help="JSONL: id, title, text")
    build.add_argument("index")
    search = actions.add_parser("search")
    search.add_argument("index")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if args.action == "build":
        idx = Index()
        with open(args.documents, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    doc = json.loads(line)
                    idx.put(doc["id"], doc["title"], doc["text"])
        idx.dump(args.index)
        print(f"indexed {len(idx.docs)} documents")
    else:
        print(json.dumps(Index.load(args.index).search(args.query, args.limit),
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
