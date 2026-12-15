"""Fit and evaluate the DDXPlus teaching network using only Python's standard library."""

import argparse
import ast
import csv
import io
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile


def dataset_members(archive):
    expected = {"train.csv", "test.csv", "release_evidences.json", "release_conditions.json"}
    members = {}
    for name in archive.namelist():
        base = name.rsplit("/", 1)[-1]
        if base in expected:
            if base in members:
                raise ValueError(f"Archive has more than one {base}")
            members[base] = name
    missing = expected - members.keys()
    if missing:
        raise ValueError(f"Missing archive files: {', '.join(sorted(missing))}")
    return members


def patients(archive, member):
    with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            yield row


def positives(row, features):
    # Parse the serialized list as data. B evidence has no value suffix.
    return sorted(set(ast.literal_eval(row["EVIDENCES"])) & features.keys())


def fit(rows, features, labels):
    totals = Counter()
    counts = {key: Counter() for key in features}
    for row in rows:
        disease = row["PATHOLOGY"]
        totals[disease] += 1
        for key in positives(row, features):
            counts[key][disease] += 1
    if totals.keys() != set(labels):
        raise ValueError("Training classes and condition dictionary differ")
    return {
        "alpha": 1,
        "nTrain": sum(totals.values()),
        "labels": labels,
        "totals": [totals[label] for label in labels],
        "features": features,
        "positive": {key: [values[label] for label in labels] for key, values in counts.items()},
    }


class Network:
    """One categorical disease parent and independent Bernoulli evidence children."""

    def __init__(self, model):
        alpha = model["alpha"]
        totals = model["totals"]
        self.prior = [(n + alpha) / (model["nTrain"] + alpha * len(totals)) for n in totals]
        self.log_prior = list(map(math.log, self.prior))
        self.log_cpt = {}
        for key, counts in model["positive"].items():
            present = [(count + alpha) / (n + 2 * alpha) for count, n in zip(counts, totals)]
            self.log_cpt[key] = {
                0: [math.log1p(-p) for p in present],
                1: list(map(math.log, present)),
            }

    def scores(self, observations):
        # Every hidden leaf sums to P(X=0|D)+P(X=1|D)=1 for each D.
        # Only observed evidence remains after eliminating those factors.
        weights = self.log_prior.copy()
        for key, value in observations.items():
            weights = [a + b for a, b in zip(weights, self.log_cpt[key][value])]
        return weights

    def posterior(self, observations):
        scores = self.scores(observations)
        peak = max(scores)
        weights = [math.exp(score - peak) for score in scores]
        total = math.fsum(weights)
        return [weight / total for weight in weights]


def evaluate(rows, model):
    network = Network(model)
    classes = {name: index for index, name in enumerate(model["labels"])}
    binary = model["features"]
    scores = {"initial": [0, 0], "all": [0, 0]}
    case = None

    @lru_cache(maxsize=8192)
    def top_three(keys):
        weights = network.scores(dict.fromkeys(keys, 1))
        return sorted(range(len(weights)), key=weights.__getitem__, reverse=True)[:3]

    for number, row in enumerate(rows, 1):
        target = classes[row["PATHOLOGY"]]
        keys = positives(row, binary)
        initial = row["INITIAL_EVIDENCE"]
        chief = (initial,) if initial in binary else ()
        for stage, stage_keys in (("initial", chief), ("all", tuple(keys))):
            ranking = top_three(stage_keys)
            scores[stage][0] += ranking[0] == target
            scores[stage][1] += target in ranking
        age = int(row["AGE"])
        if case is None and row["PATHOLOGY"] == "Myasthenia gravis" and 18 <= age < 65:
            ordered = list(dict.fromkeys(key for key in (*chief, "E_52", *keys) if key in keys))
            case = {
                "row": number, "age": age, "sex": row["SEX"], "label": target,
                "initial": initial, "sequence": ordered,
            }
    if case is None:
        raise ValueError("No eligible case was found in the holdout file")
    return case, {"n": number, "correct": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to ddxplus-raw.zip")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("model.js"))
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        members = dataset_members(archive)
        definitions = json.loads(archive.read(members["release_evidences.json"]))
        labels = sorted(json.loads(archive.read(members["release_conditions.json"])))
        features = {
            key: item["question_en"] for key, item in sorted(definitions.items())
            if item["data_type"] == "B"
        }
        model = fit(patients(archive, members["train.csv"]), features, labels)
        print(f'Training finished: {model["nTrain"]:,} records, {len(labels)} classes, {len(features)} binary variables', flush=True)
        model["case"], model["test"] = evaluate(patients(archive, members["test.csv"]), model)
    payload = json.dumps(model, ensure_ascii=False, separators=(",", ":"))
    args.output.write_text("window.DDX_MODEL = " + payload + ";\n", encoding="utf-8")
    print(json.dumps({"case": model["case"], "test": model["test"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
