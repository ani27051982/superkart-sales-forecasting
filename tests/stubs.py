"""Model stand-ins used to exercise the error paths."""


class NaNModel:
    """A model stand-in whose predictions are not finite."""

    def predict(self, rows):
        return [float("nan")] * rows.shape[0]


class NegativeModel:
    """A model stand-in that predicts negative sales."""

    def predict(self, rows):
        return [-5.0] * rows.shape[0]
