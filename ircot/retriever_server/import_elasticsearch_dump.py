"""Import the prebuilt IRCoT Elasticsearch JSONL dump into local indices."""

import argparse
import json
import zipfile
from collections import Counter

from elasticsearch import Elasticsearch
from elasticsearch.helpers import parallel_bulk


MAPPINGS = {
    "properties": {
        "title": {"type": "text", "analyzer": "english"},
        "paragraph_index": {"type": "integer"},
        "paragraph_text": {"type": "text", "analyzer": "english"},
        "url": {"type": "text", "analyzer": "english"},
        "is_abstract": {"type": "boolean"},
    }
}


def actions_from_dump(zip_path, dump_name, wanted_indices):
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(dump_name) as dump:
            for line_number, raw_line in enumerate(dump, start=1):
                if not raw_line.strip():
                    continue
                try:
                    hit = json.loads(raw_line)
                except json.JSONDecodeError as exception:
                    raise ValueError(f"Invalid JSON at dump line {line_number}") from exception
                index = hit["_index"]
                if index not in wanted_indices:
                    continue
                yield {
                    "_op_type": "index",
                    "_index": index,
                    "_id": hit["_id"],
                    "_source": hit["_source"],
                }


def count_dump(zip_path, dump_name, wanted_indices):
    counts = Counter()
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(dump_name) as dump:
            for raw_line in dump:
                if raw_line.strip():
                    index = json.loads(raw_line)["_index"]
                    if index in wanted_indices:
                        counts[index] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path")
    parser.add_argument("--dump-name", default="elasticsearch_data.json")
    parser.add_argument("--elasticsearch-url", default="http://localhost:9200")
    parser.add_argument("--indices", nargs="+", default=["musique", "2wikimultihopqa", "hotpotqa"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--count-only", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=2000)
    args = parser.parse_args()

    wanted = set(args.indices)
    if args.count_only:
        print(json.dumps(count_dump(args.zip_path, args.dump_name, wanted), indent=2))
        return

    client = Elasticsearch([args.elasticsearch_url], timeout=120, max_retries=3, retry_on_timeout=True)
    for index in args.indices:
        if client.indices.exists(index):
            if not args.force:
                raise RuntimeError(f"Index {index} already exists; pass --force to replace it")
            client.indices.delete(index=index)
        client.indices.create(index=index, body={"mappings": MAPPINGS})

    indexed = Counter()
    errors = []
    for ok, item in parallel_bulk(
        client,
        actions_from_dump(args.zip_path, args.dump_name, wanted),
        thread_count=args.threads,
        chunk_size=args.chunk_size,
        max_chunk_bytes=50 * 1024 * 1024,
        raise_on_error=False,
    ):
        operation = next(iter(item.values()))
        index = operation.get("_index")
        if ok:
            indexed[index] += 1
        else:
            errors.append(item)
            if len(errors) >= 20:
                break
        total = sum(indexed.values())
        if total and total % 100000 == 0:
            print(f"indexed={total} latest={index}", flush=True)

    for index in args.indices:
        client.indices.refresh(index=index)
    if errors:
        print(json.dumps(errors[:20], indent=2))
        raise RuntimeError(f"Bulk import failed with {len(errors)} sampled errors")
    print(json.dumps(indexed, indent=2))


if __name__ == "__main__":
    main()
