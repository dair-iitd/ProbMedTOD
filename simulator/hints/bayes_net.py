import asyncio
import numpy as np
import json
from copy import deepcopy
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class QuestionScore:
    node: str
    type: str
    information_gain: float
    p_positive: float
    current_entropy: float
    expected_entropy: float

    def to_dict(self):
        return asdict(self)


class OneDiseaseBayesNetV2(object):
    def __init__(self, path, leak_prob=0.001, precursor_prior=0.1, topk=5):
        if not 0.0 <= leak_prob <= 1.0:
            raise ValueError("leak_prob must be between 0 and 1")
        if not 0.0 <= precursor_prior <= 1.0:
            raise ValueError("precursor_prior must be between 0 and 1")
        if topk is None or topk <= 0:
            raise ValueError("topk must be a positive integer")
        self._build_network(path)

        self.leak_prob = leak_prob
        self.precursor_prior = precursor_prior
        self.topk = topk

        self.disease_pairs = []
        print(f"Number of diseases: {len(self.diseases)}")
        edge_cnt = sum([len(self.p_find_given_dis[dis]) for dis in self.diseases])
        print(f"Number of disease-symptom edges: {edge_cnt}")
        if self.p_dis_given_risk is not None:
            edge_cnt = sum([len(self.p_dis_given_risk[pre]) for pre in self.p_dis_given_risk])
            print(f"Number of risk factor-disease edges: {edge_cnt}")
        else:
            print(f"Number of risk factor-disease edges: 0")

    def _build_network(self, path):
        print(f"Loading network from {path}...")
        with open(path, 'r') as fp:
            data = json.load(fp)

        if 'name' in data['diseases'][0]:
            self.diseases = sorted(set([x['name'] for x in data['diseases']]))
        elif 'disease' in data['diseases'][0]:
            self.diseases = sorted(set([x['disease'] for x in data['diseases']]))
        else:
            raise ValueError("Disease entries must contain either 'name' or 'disease' field.")

        self.p_dis = dict()
        for dis in self.diseases:
            if data['priors'][dis] == 0:
                self.p_dis[dis] = 1e-4
            else:
                self.p_dis[dis] = data['priors'][dis] / 100.0

        self.symptoms = sorted(set([x['name'] for x in data['symptoms']]))
        self.p_find_given_dis = dict()
        for dis in self.diseases:
            self.p_find_given_dis[dis] = dict()
            for symp in data['disease_to_symptoms'].get(dis, dict()):
                self.p_find_given_dis[dis][symp] = data['disease_to_symptoms'][dis][symp] / 100.0

        if 'risk_factors' not in data or 'risk_factor_to_diseases' not in data:
            self.p_dis_given_risk = None
            return

        self.risk_factors = sorted(set([x['name'] for x in data['risk_factors']]))
        self.p_dis_given_risk = dict()
        for risk_factor in self.risk_factors:
            self.p_dis_given_risk[risk_factor] = dict()
            for dis in data['risk_factor_to_diseases'][risk_factor]:
                self.p_dis_given_risk[risk_factor][dis] = data['risk_factor_to_diseases'][risk_factor][dis] / 100.0

    def _build_symptom_network(self, symp_estimation_path):
        with open(symp_estimation_path, 'r') as fp:
            data = json.load(fp)

        self.p_find_given_dis = dict()
        self.p_dis = dict()

        for entry in data:
            if entry['type'] == 'prior':
                if entry['likelihood'] is None:
                    self.p_dis[entry['disease']] = 1e-6
                else:
                    self.p_dis[entry['disease']] = entry['likelihood'] / 100.0
                self.p_dis[entry['disease']] = max(self.p_dis[entry['disease']], 1e-6)
            elif entry['type'] == 'likelihood':
                disease = entry['disease']
                symptom = entry['symptom']
                if disease not in self.p_find_given_dis:
                    self.p_find_given_dis[disease] = dict()
                if entry['likelihood'] is None:
                    self.p_find_given_dis[disease][("Sym", symptom)] = 1e-6
                else:
                    self.p_find_given_dis[disease][("Sym", symptom)] = entry['likelihood'] / 100.0

    def _build_risk_factor_network(self, risk_estimation_path):
        if risk_estimation_path is None:
            self.p_dis_given_risk = None
            return

        with open(risk_estimation_path, 'r') as fp:
            data = json.load(fp)

        self.p_dis_given_risk = dict()

        for entry in data:
            rtype = entry['type'].rsplit("_", 1)[-1].strip()
            disease = entry['disease']
            risk_factor = entry['risk_factor']
            key = (rtype, risk_factor)
            if key not in self.p_dis_given_risk:
                self.p_dis_given_risk[key] = dict()
            if entry['likelihood'] is None:
                self.p_dis_given_risk[key][disease] = 1e-6
            else:
                self.p_dis_given_risk[key][disease] = entry['likelihood'] / 100.0

    def compute_prior_given_precursors(self, pos_pres, neg_pres):
        if self.p_dis_given_risk is None:
            log_dis_given_pres = {
                dis: np.log(np.clip(self.p_dis[dis], 1e-12, 1.0 - 1e-12))
                for dis in self.diseases
            }
            return log_dis_given_pres

        logprob_minus = {
            dd: np.log1p(-np.clip(self.p_dis[dd], 1e-12, 1.0 - 1e-12))
            for dd in self.diseases
        }

        for pre in self.p_dis_given_risk:
            for dd in self.p_dis_given_risk[pre]:
                if pre in pos_pres:
                    probability = np.clip(self.p_dis_given_risk[pre][dd], 0.0, 1.0 - 1e-12)
                    logprob_minus[dd] += np.log1p(-probability)
                elif pre in neg_pres:
                    logprob_minus[dd] += 0
                else:
                    # Status is unknown
                    probability = np.clip(
                        self.precursor_prior * self.p_dis_given_risk[pre][dd],
                        0.0,
                        1.0 - 1e-12,
                    )
                    logprob_minus[dd] += np.log1p(-probability)

        log_dis_given_pres = {
            dd: np.log(np.clip(-np.expm1(logprob_minus[dd]), 1e-12, 1.0 - 1e-12))
            for dd in self.diseases
        }

        return log_dis_given_pres        

    def compute_conditional_likelihoods(self, pos_finds, neg_finds):
        configs = [(dis,) for dis in self.diseases]
        configs.extend(self.disease_pairs)
        log_cond_likelihoods = {dd: 0.0 for dd in configs}

        for find in sorted(pos_finds):
            for dds in configs:
                logprob_minus = np.log(1.0 - self.leak_prob)
                for dd in dds:
                    if find in self.p_find_given_dis[dd]:
                        pp = np.clip(self.p_find_given_dis[dd][find], a_min=0, a_max=0.99999)
                        logprob_minus += np.log(1.0 - pp)
                log_cond_likelihoods[dds] += np.log(1.0 - np.exp(logprob_minus))
        
        for find in sorted(neg_finds):
            for dds in configs:
                logprob_minus = np.log(1.0 - self.leak_prob)
                for dd in dds:
                    if find in self.p_find_given_dis[dd]:
                        pp = np.clip(self.p_find_given_dis[dd][find], a_min=0, a_max=0.99999)
                        logprob_minus += np.log(1.0 - pp)
                log_cond_likelihoods[dds] += logprob_minus

        return log_cond_likelihoods    

    @staticmethod
    def _logsumexp(values):
        values = np.asarray(list(values), dtype=float)
        if values.size == 0:
            return -np.inf
        maximum = np.max(values)
        if not np.isfinite(maximum):
            return maximum
        return float(maximum + np.log(np.sum(np.exp(values - maximum))))

    def _compute_full_posterior_with_log_evidence(
        self,
        positive_findings,
        negative_findings,
        positive_precursors,
        negative_precursors,
    ):
        positive_findings, negative_findings = set(positive_findings), set(negative_findings)
        log_cond_likelihoods = self.compute_conditional_likelihoods(positive_findings, negative_findings)

        positive_precursors, negative_precursors = set(positive_precursors), set(negative_precursors)
        log_dis_given_pres = self.compute_prior_given_precursors(positive_precursors, negative_precursors)

        if not self.disease_pairs:
            log_not_disease = {
                disease: np.log1p(
                    -np.clip(
                        np.exp(log_dis_given_pres[disease]),
                        1e-12,
                        1.0 - 1e-12,
                    )
                )
                for disease in self.diseases
            }
            all_absent = sum(log_not_disease.values())
            log_priors = {
                (disease,): (
                    all_absent
                    + log_dis_given_pres[disease]
                    - log_not_disease[disease]
                )
                for disease in self.diseases
            }
        else:
            log_priors = dict()
            for dds in log_cond_likelihoods:
                log_priors[dds] = 0.0
                for disease in self.diseases:
                    if disease in dds:
                        log_priors[dds] += log_dis_given_pres[disease]
                    else:
                        probability = np.clip(
                            np.exp(log_dis_given_pres[disease]),
                            1e-12,
                            1.0 - 1e-12,
                        )
                        log_priors[dds] += np.log1p(-probability)

        log_posteriors = dict()
        for dds in log_cond_likelihoods:
            log_posteriors[dds] = log_cond_likelihoods[dds] + log_priors[dds]

        log_prior_normalizer = self._logsumexp(log_priors.values())
        log_joint_normalizer = self._logsumexp(log_posteriors.values())
        posteriors = {
            key: float(np.exp(value - log_joint_normalizer))
            for key, value in log_posteriors.items()
        }

        final_posteriors = dict()
        for dis in self.diseases:
            final_posteriors[dis] = 0.0
            for dds in posteriors:
                if dis in dds:
                    final_posteriors[dis] += float(posteriors[dds])

        return final_posteriors, log_joint_normalizer - log_prior_normalizer

    def compute_full_posterior(
        self,
        positive_findings,
        negative_findings,
        positive_precursors,
        negative_precursors,
    ):
        """Return the complete normalized disease distribution."""
        posterior, _ = self._compute_full_posterior_with_log_evidence(
            positive_findings,
            negative_findings,
            positive_precursors,
            negative_precursors,
        )
        return deepcopy(posterior)

    def compute_posterior(self, positive_findings, negative_findings, positive_precursors, negative_precursors):
        final_posteriors = self.compute_full_posterior(
            positive_findings,
            negative_findings,
            positive_precursors,
            negative_precursors,
        )
        sorted_posteriors = sorted(final_posteriors.items(), key=lambda x: x[1], reverse=True)
        sorted_posteriors = sorted_posteriors[:self.topk]

        tmp = []
        for dis, prob in sorted_posteriors:
            tmp.append({'disease': dis, 'score': prob})

        return deepcopy(tmp)

    def get_age_gender_nodes(self, age=None, gender=None):
        # 'age-0-1-years' age-g-5-years
        if age is None or gender is None:
            return [], []

        pre_age, pre_gender = [], []
        for ee in self.risk_factors:
            if ee.startswith("age-g"):
                # Example age-g-5-years
                low = int(ee.split("-")[2])
                if age >= low:
                    pre_age.append(ee)
            elif ee.startswith("age-"):
                # Example age-0-1-years
                parts = ee.split("-")
                low, high = int(parts[1]), int(parts[2])
                if low <= age < high:
                    pre_age.append(ee)

        # assert 'sex-male' in self.risk_factors and 'sex-female' in self.risk_factors, "Risk factors must include 'sex-male' and 'sex-female'"
        if gender == 'M':
            pre_gender.append('sex-male')
        else:
            pre_gender.append('sex-female')

        # assert len(pre_age) >= 1, "At least one age node should be activated"
        # assert len(pre_gender) == 1, "Exactly one gender node should be activated"

        return pre_age, pre_gender

    def evidence_from_dialog_state(self, dst, age=None, gender=None):
        """Convert an understanding-agent state into Bayes-net evidence."""
        pos_finds, neg_finds = [], []
        pos_pres, neg_pres = [], []

        if dst is None:
            dst = {}

        try:
            for cat, values in dst.items():
                if cat.startswith("_") or not isinstance(values, dict):
                    continue
                for entry in values.get("positive", []):
                    if cat == "symptom":
                        pos_finds.append(entry)
                    else:
                        pos_pres.append(entry)
                for entry in values.get("negative", []):
                    if cat == "symptom":
                        neg_finds.append(entry)
                    else:
                        neg_pres.append(entry)
        except Exception as exc:
            print(f"Error processing DST: {exc}")
            pos_finds, neg_finds = [], []
            pos_pres, neg_pres = [], []

        if age is not None and gender is not None and hasattr(self, "risk_factors"):
            pre_age, pre_gender = self.get_age_gender_nodes(age, gender)
            pos_pres.extend(pre_age)
            pos_pres.extend(pre_gender)

        return (
            set(pos_finds),
            set(neg_finds),
            set(pos_pres),
            set(neg_pres),
        )

    async def get_hints(self, dst, dialog_history=None, age=None, gender=None):
        """
        Async wrapper for computing posterior probabilities.
        Uses asyncio.to_thread to avoid blocking the event loop.
        """
        evidence = self.evidence_from_dialog_state(dst, age=age, gender=gender)
        return await asyncio.to_thread(self.compute_posterior, *evidence)

    @staticmethod
    def _entropy(distribution):
        probabilities = np.asarray(list(distribution.values()), dtype=float)
        probabilities = probabilities[probabilities > 0.0]
        if probabilities.size == 0:
            return 0.0
        return float(-np.sum(probabilities * np.log2(probabilities)))

    @staticmethod
    def _mixture(positive, negative, p_positive):
        return {
            disease: (
                p_positive * positive[disease]
                + (1.0 - p_positive) * negative[disease]
            )
            for disease in positive
        }

    def _score_symptom(self, symptom, posterior):
        likelihood_positive = {}
        for disease in self.diseases:
            edge_probability = np.clip(
                self.p_find_given_dis[disease].get(symptom, 0.0),
                0.0,
                0.99999,
            )
            likelihood_positive[disease] = (
                self.leak_prob + (1.0 - self.leak_prob) * edge_probability
            )

        p_positive = float(sum(
            posterior[disease] * likelihood_positive[disease]
            for disease in self.diseases
        ))
        p_positive = float(np.clip(p_positive, 0.0, 1.0))
        p_negative = 1.0 - p_positive

        if p_positive > 1e-15:
            posterior_positive = {
                disease: posterior[disease] * likelihood_positive[disease] / p_positive
                for disease in self.diseases
            }
        else:
            posterior_positive = dict(posterior)

        if p_negative > 1e-15:
            posterior_negative = {
                disease: posterior[disease] * (1.0 - likelihood_positive[disease]) / p_negative
                for disease in self.diseases
            }
        else:
            posterior_negative = dict(posterior)

        current_entropy = self._entropy(posterior)
        expected_entropy = (
            p_positive * self._entropy(posterior_positive)
            + p_negative * self._entropy(posterior_negative)
        )
        information_gain = max(0.0, current_entropy - expected_entropy)
        return QuestionScore(
            node=symptom,
            type="symptom",
            information_gain=information_gain,
            p_positive=p_positive,
            current_entropy=current_entropy,
            expected_entropy=expected_entropy,
        )

    def _score_risk_factor(self, risk_factor, evidence):
        pos_finds, neg_finds, pos_pres, neg_pres = evidence
        positive_posterior, positive_log_evidence = self._compute_full_posterior_with_log_evidence(
            pos_finds,
            neg_finds,
            pos_pres | {risk_factor},
            neg_pres,
        )
        negative_posterior, negative_log_evidence = self._compute_full_posterior_with_log_evidence(
            pos_finds,
            neg_finds,
            pos_pres,
            neg_pres | {risk_factor},
        )

        prior_positive = float(np.clip(self.precursor_prior, 1e-12, 1.0 - 1e-12))
        log_positive = np.log(prior_positive) + positive_log_evidence
        log_negative = np.log1p(-prior_positive) + negative_log_evidence
        normalizer = self._logsumexp([log_positive, log_negative])
        p_positive = float(np.exp(log_positive - normalizer))

        # This mixture is the coherent P(D|E) for the query-local latent
        # risk-factor model. It also keeps the resulting mutual information
        # non-negative when the legacy unknown-risk noisy-OR approximation
        # differs slightly from explicit marginalization.
        mixture = self._mixture(
            positive_posterior,
            negative_posterior,
            p_positive,
        )
        current_entropy = self._entropy(mixture)
        expected_entropy = (
            p_positive * self._entropy(positive_posterior)
            + (1.0 - p_positive) * self._entropy(negative_posterior)
        )
        information_gain = max(0.0, current_entropy - expected_entropy)
        return QuestionScore(
            node=risk_factor,
            type="risk_factor",
            information_gain=information_gain,
            p_positive=p_positive,
            current_entropy=current_entropy,
            expected_entropy=expected_entropy,
        )

    def _score_risk_factors(self, evidence, excluded):
        """Score all risk factors while reusing the current evidence likelihood."""
        pos_finds, neg_finds, pos_pres, neg_pres = evidence
        disease_index = {
            disease: index for index, disease in enumerate(self.diseases)
        }
        logprob_minus = np.asarray([
            np.log1p(
                -np.clip(self.p_dis[disease], 1e-12, 1.0 - 1e-12)
            )
            for disease in self.diseases
        ])
        unknown_contributions = {}

        for risk_factor, disease_probabilities in self.p_dis_given_risk.items():
            contribution = {}
            for disease, probability in disease_probabilities.items():
                index = disease_index[disease]
                probability = float(np.clip(probability, 0.0, 1.0 - 1e-12))
                if risk_factor in pos_pres:
                    logprob_minus[index] += np.log1p(-probability)
                elif risk_factor not in neg_pres:
                    unknown = np.log1p(-self.precursor_prior * probability)
                    logprob_minus[index] += unknown
                    contribution[index] = (probability, unknown)
            if contribution:
                unknown_contributions[risk_factor] = contribution

        conditional = self.compute_conditional_likelihoods(pos_finds, neg_finds)
        log_likelihood = np.asarray([
            conditional[(disease,)] for disease in self.diseases
        ])

        def branch_posterior(branch_logprob_minus):
            log_not_disease = np.minimum(branch_logprob_minus, -1e-12)
            log_disease = np.log(np.clip(
                -np.expm1(log_not_disease),
                1e-12,
                1.0 - 1e-12,
            ))
            log_prior = (
                np.sum(log_not_disease)
                + log_disease
                - log_not_disease
            )
            log_prior -= self._logsumexp(log_prior)
            log_joint = log_prior + log_likelihood
            log_evidence = self._logsumexp(log_joint)
            probabilities = np.exp(log_joint - log_evidence)
            return {
                disease: float(probabilities[index])
                for index, disease in enumerate(self.diseases)
            }, log_evidence

        scores = []
        for risk_factor in self.risk_factors:
            if risk_factor.startswith("age-") or risk_factor.startswith("sex-"):
                continue
            if ("risk_factor", risk_factor) in excluded:
                continue

            positive_logprob_minus = logprob_minus.copy()
            negative_logprob_minus = logprob_minus.copy()
            for index, (probability, unknown) in unknown_contributions.get(
                risk_factor,
                {},
            ).items():
                positive_logprob_minus[index] += np.log1p(-probability) - unknown
                negative_logprob_minus[index] -= unknown

            positive_posterior, positive_log_evidence = branch_posterior(
                positive_logprob_minus
            )
            negative_posterior, negative_log_evidence = branch_posterior(
                negative_logprob_minus
            )
            prior_positive = float(np.clip(
                self.precursor_prior,
                1e-12,
                1.0 - 1e-12,
            ))
            log_positive = np.log(prior_positive) + positive_log_evidence
            log_negative = np.log1p(-prior_positive) + negative_log_evidence
            normalizer = self._logsumexp([log_positive, log_negative])
            p_positive = float(np.exp(log_positive - normalizer))
            mixture = self._mixture(
                positive_posterior,
                negative_posterior,
                p_positive,
            )
            current_entropy = self._entropy(mixture)
            expected_entropy = (
                p_positive * self._entropy(positive_posterior)
                + (1.0 - p_positive) * self._entropy(negative_posterior)
            )
            scores.append(QuestionScore(
                node=risk_factor,
                type="risk_factor",
                information_gain=max(0.0, current_entropy - expected_entropy),
                p_positive=p_positive,
                current_entropy=current_entropy,
                expected_entropy=expected_entropy,
            ))

        return scores

    def rank_questions(
        self,
        dst,
        age=None,
        gender=None,
        asked_nodes=None,
        consider_symptoms=True,
        consider_risk_factors=True,
    ):
        """Rank all unanswered Bayes-net nodes by expected information gain."""
        evidence = self.evidence_from_dialog_state(dst, age=age, gender=gender)
        pos_finds, neg_finds, pos_pres, neg_pres = evidence
        asked_nodes = set(asked_nodes or ())
        observed = {
            ("symptom", node) for node in pos_finds | neg_finds
        } | {
            ("risk_factor", node) for node in pos_pres | neg_pres
        }
        excluded = observed | asked_nodes

        posterior = self.compute_full_posterior(*evidence)
        scores = []
        if consider_symptoms:
            for symptom in self.symptoms:
                if ("symptom", symptom) not in excluded:
                    scores.append(self._score_symptom(symptom, posterior))

        if consider_risk_factors and self.p_dis_given_risk is not None:
            scores.extend(self._score_risk_factors(evidence, excluded))

        scores.sort(key=lambda score: (-score.information_gain, score.type, score.node))
        return scores

    async def get_question_scores(self, dst, **kwargs):
        return await asyncio.to_thread(self.rank_questions, dst, **kwargs)

    def get_disease_profile(self, disease):
        """Return a dictionary containing the disease profile."""
        if disease not in self.diseases:
            raise ValueError(f"Disease '{disease}' not found in the network.")

        symptoms = [x for x in self.p_find_given_dis[disease]],

        if self.p_dis_given_risk is None:
            return symptoms, []

        rarr = []
        for risk_factor in self.risk_factors:
            if risk_factor in self.p_dis_given_risk and disease in self.p_dis_given_risk[risk_factor]:
                rarr.append(risk_factor)

        return symptoms, rarr
