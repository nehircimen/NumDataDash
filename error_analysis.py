import numpy as np

class ErrorAnalyzer:

    @staticmethod
    def get_floating_point_error():
        """
        Demonstrates the classical binary rounding discrepancies in IEEE 754 standard.
        It evaluates why (0.1 + 0.2) is not strictly equal to 0.3 in memory registers.
        """
        a = 0.1
        b = 0.2
        c = 0.3
        # In computer architecture, finite binary fractional limitations compound round-off noise
        actual_sum = a + b
        diff = abs(actual_sum - c)
        return actual_sum, c, diff

    @staticmethod
    def calculate_errors(true_value, approx_value):
        """
        Computes the absolute and relative errors between theoretical and numerical values.
        Provides a safety guardrail to avoid division by zero if true_value is zero.
        """
        # Absolute error measures the magnitude of disagreement
        absolute_error = abs(true_value - approx_value)

        # Relative error normalizes the error; guarded via conditional inline check
        relative_error = (absolute_error / abs(true_value)) * 100 if true_value != 0 else 0

        return absolute_error, relative_error