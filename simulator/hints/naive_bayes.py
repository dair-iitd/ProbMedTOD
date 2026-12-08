import asyncio
import json
from copy import deepcopy

import numpy as np


class SymptomNaiveBayes:
    """Bernoulli Naive Bayes over extracted positive and negative symptoms.

    Diseases are mutually exclusive classes and symptoms are conditionally
    independent given the disease. Unknown symptoms are marginalized by
    omission; risk factors and demographics are intentionally ignored.
    """

    def __init__(
        self,
        path,
        missing_likelihood=0.001,
        smoothing=1e-6,
        topk=5,
    ):
        if not 0.0 <= missing_likelihood <= 1.0:
            raise ValueError("missing_likelihood must be between 0 and 1")
        if not 0.0 < smoothing < 0.5:
            raise ValueError("smoothing must be between 0 and 0.5")
        if topk is None or topk <= 0:
            raise ValueError("topk must be a positive integer")

        self.missing_likelihood = float(missing_likelihood)
        self.smoothing = float(smoothing)
        self.topk = topk
        self._load(path)

    def _load(self, path):
        print(f"Loading Naive Bayes model from {path}...")
        with open(path, "r") as stream:
            data = json.load(stream)

        disease_entries = data.get("diseases", [])
        if not disease_entries:
            raise ValueError("Naive Bayes model requires at least one disease")

        if "name" in disease_entries[0]:
            self.diseases = sorted({entry["name"] for entry in disease_entries})
        elif "disease" in disease_entries[0]:
            self.diseases = sorted({entry["disease"] for entry in disease_entries})
        else:
            raise ValueError(
                "Disease entries must contain either 'name' or 'disease'"
            )

        priors = data.get("priors", {})
        missing_priors = [disease for disease in self.diseases if disease not in priors]
        if missing_priors:
            raise ValueError(f"Missing disease priors: {missing_priors}")

        raw_priors = np.asarray(
            [max(float(priors[disease]), 0.0) for disease in self.diseases],
            dtype=float,
        )
        if not np.all(np.isfinite(raw_priors)) or raw_priors.sum() <= 0.0:
            raise ValueError("Disease priors must be finite and have positive mass")
        raw_priors = np.clip(raw_priors, self.smoothing, None)
        raw_priors /= raw_priors.sum()
        self.p_disease = dict(zip(self.diseases, raw_priors.tolist()))

        self.symptoms = sorted({
            entry["name"] for entry in data.get("symptoms", [])
            if isinstance(entry, dict) and isinstance(entry.get("name"), str)
        })
        disease_to_symptoms = data.get("disease_to_symptoms", {})
        self.p_symptom_given_disease = {}
        for disease in self.diseases:
            likelihoods = {}
            for symptom, percentage in disease_to_symptoms.get(disease, {}).items():
                probability = float(percentage) / 100.0
                if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
                    raise ValueError(
                        f"Invalid likelihood for disease={disease!r}, "
                        f"symptom={symptom!r}: {percentage!r}"
                    )
                likelihoods[symptom] = probability
            self.p_symptom_given_disease[disease] = likelihoods

        print(f"Number of Naive Bayes diseases: {len(self.diseases)}")
        print(f"Number of Naive Bayes symptoms: {len(self.symptoms)}")

    def symptom_likelihood(self, disease, symptom):
        probability = self.p_symptom_given_disease[disease].get(
            symptom,
            self.missing_likelihood,
        )
        return float(np.clip(probability, self.smoothing, 1.0 - self.smoothing))

    def evidence_from_dialog_state(self, dst, **_ignored):
        """Return positive and negative symptom evidence from dialogue state."""
        symptom_state = dst.get("symptom", {}) if isinstance(dst, dict) else {}
        if not isinstance(symptom_state, dict):
            symptom_state = {}

        known = set(self.symptoms)
        positive = set(symptom_state.get("positive", ())) & known
        negative = set(symptom_state.get("negative", ())) & known
        negative -= positive
        return positive, negative

    def compute_full_posterior(self, positive_findings, negative_findings):
        positive = set(positive_findings) & set(self.symptoms)
        negative = (set(negative_findings) & set(self.symptoms)) - positive
        log_scores = np.asarray(
            [np.log(self.p_disease[disease]) for disease in self.diseases],
            dtype=float,
        )

        for index, disease in enumerate(self.diseases):
            for symptom in positive:
                log_scores[index] += np.log(
                    self.symptom_likelihood(disease, symptom)
                )
            for symptom in negative:
                probability = self.symptom_likelihood(disease, symptom)
                log_scores[index] += np.log1p(-probability)

        maximum = np.max(log_scores)
        probabilities = np.exp(log_scores - maximum)
        probabilities /= probabilities.sum()
        return dict(zip(self.diseases, probabilities.tolist()))

    def compute_posterior(self, positive_findings, negative_findings):
        posterior = self.compute_full_posterior(
            positive_findings,
            negative_findings,
        )
        ranked = sorted(posterior.items(), key=lambda item: (-item[1], item[0]))
        return [
            {"disease": disease, "score": probability}
            for disease, probability in ranked[:self.topk]
        ]

    async def get_hints(self, dst, dialog_history=None, **kwargs):
        del dialog_history
        evidence = self.evidence_from_dialog_state(dst, **kwargs)
        posterior = await asyncio.to_thread(self.compute_posterior, *evidence)
        return deepcopy(posterior)
