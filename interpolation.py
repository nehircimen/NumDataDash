import numpy as np

class Interpolator:
    @staticmethod
    def lagrange_interpolation(x_points, y_points, x_to_find):
        """
        Computes the interpolated y-value for a given x_to_find using the Lagrange Polynomial scheme.
        It directly structures weights (L_i) without constructing intermediate divided difference matrices.
        """
        n = len(x_points)
        result = 0

        # Outer loop iterates through each discrete data point to calculate its polynomial contribution
        for i in range(n):
            term = y_points[i]

            # Inner loop formulates the product of the Lagrange basis coefficients (L_i matrix layer)
            for j in range(n):
                if i != j:
                    # Core product sequence evaluating distance ratios between coordinate pairs
                    term = term * (x_to_find - x_points[j]) / (x_points[i] - x_points[j])

            # Accumulate weighted basis components into the final interpolated scalar trajectory
            result += term

        return result

    @staticmethod
    def newton_divided_difference(x_points, y_points, x_to_find):
        """
        Constructs a systematic divided-difference coefficient table layout to fit an interpolation polynomial.
        Allows adding new coordinates efficiently without wiping or resetting prior calculations.
        """
        n = len(x_points)

        # Initialize an empty square matrix layout using NumPy to hold divided difference layers
        coef = np.zeros([n, n])

        # Assign initial zero-order difference column directly using our known empirical y-values
        coef[:, 0] = y_points

        # Generate columns systematically to build the triangular difference pyramid
        for j in range(1, n):
            for i in range(n - j):
                # Core divided difference recursive step: evaluating slopes of subsequent data steps
                coef[i][j] = (coef[i + 1][j - 1] - coef[i][j - 1]) / (x_points[i + j] - x_points[i])

        # Extract the top diagonal row elements which represent the actual polynomial coefficients
        n_poly = coef[0, 0]
        product = 1.0

        # Horizontally evaluate Newton's polynomial structure using Horner's product accumulation loop
        for i in range(1, n):
            # Multiply terms progressively: (x - x_0) * (x - x_1) ...
            product *= (x_to_find - x_points[i - 1])

            # Formulate the final interpolated trajectory line value by combining coefficients and products
            n_poly += coef[0, i] * product

        return n_poly