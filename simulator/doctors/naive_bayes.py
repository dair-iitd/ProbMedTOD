from .bayes_net import ZeroShotBayesNetDoctor


class NaiveBayesDoctor(ZeroShotBayesNetDoctor):
    """LLM doctor guided by symptom-only Naive Bayes disease hints."""

    def __init__(self, pol_client, naive_bayes, **kwargs):
        super().__init__(pol_client, naive_bayes, **kwargs)
        self.naive_bayes = naive_bayes
        self.pol_template = self._rename_hints(self.pol_template)
        self.ddx_template = self._rename_hints(self.ddx_template)

    @staticmethod
    def _rename_hints(template):
        return (
            template
            .replace("Bayesian Network", "Naive Bayes")
            .replace("Bayesian network", "Naive Bayes")
            .replace("bayesian network", "Naive Bayes")
            .replace("bayenet", "Naive Bayes model")
        )
