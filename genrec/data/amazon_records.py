"""Raw Amazon review and metadata records, independent of model dependencies."""

import ast
import gzip
import json
import logging

DATASET_CONFIGS = {
    # Amazon 2014 datasets
    "beauty": {
        "reviews": "reviews_Beauty_5.json.gz",
        "meta": "meta_Beauty.json.gz",
    },
    "sports": {
        "reviews": "reviews_Sports_and_Outdoors_5.json.gz",
        "meta": "meta_Sports_and_Outdoors.json.gz",
    },
    "toys": {
        "reviews": "reviews_Toys_and_Games_5.json.gz",
        "meta": "meta_Toys_and_Games.json.gz",
    },
    "clothing": {
        "reviews": "reviews_Clothing_Shoes_and_Jewelry_5.json.gz",
        "meta": "meta_Clothing_Shoes_and_Jewelry.json.gz",
    },
    "home": {
        "reviews": "reviews_Home_and_Kitchen_5.json.gz",
        "meta": "meta_Home_and_Kitchen.json.gz",
    },
    # Amazon 2023 datasets (processed by genrec.data.amazon2023)
    "books": {
        "reviews": "reviews_Books_5.json.gz",
        "meta": "meta_Books.json.gz",
    },
    "arts_crafts_and_sewing": {
        "reviews": "reviews_Arts_Crafts_and_Sewing_5.json.gz",
        "meta": "meta_Arts_Crafts_and_Sewing.json.gz",
    },
}


def parse_gzip_json(path):
    """Read JSON lines and the Python dictionary literals used in the 2014 metadata."""
    skipped = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                try:
                    row = ast.literal_eval(line.strip())
                except (ValueError, SyntaxError, RecursionError):
                    skipped += 1
                    continue
            if isinstance(row, dict):
                yield row
            else:
                skipped += 1
    if skipped:
        logging.getLogger(__name__).warning(
            "Skipped %d malformed Amazon records in %s", skipped, path
        )
