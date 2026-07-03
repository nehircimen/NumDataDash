class Calculus:
    @staticmethod
    def numerical_derivative(func, x, h=1e-5):
        """
        Computes the localized instantaneous derivative utilizing a Central Differences Scheme.
        Achieves secondary truncation accuracy O(h^2) by canceling Taylor series expansion terms.
        """
        return (func(x + h) - func(x - h)) / (2 * h)
    @staticmethod
    def trapezoidal_rule(func, a, b, n=100):
        """
        Evaluates the definite integral by modeling area segments as linear trapezoids.
        Sums up boundaries and inner point dimensions across regular intervals.
        """
        x = [a + i * (b - a) / n for i in range(n + 1)]
        y = [func(xi) for xi in x]

        # Edge parameters weighted at half values
        area = (y[0] + y[-1]) / 2
        for i in range(1, n):
            area += y[i]

        return area * (b - a) / n

    @staticmethod
    def simpsons_rule(func, a, b, n=100):
        """
        Executes numerical integration via Simpson's 1/3 parabolic mapping logic.
        Requires an even segment subdivision count. Includes automatic validation guardrail.
        """
        # Architectural constraint fallback: auto-correct odd entries to ensure parabolic pairs
        if n % 2 != 0: n += 1  # n tek ise çift yap
        h = (b - a) / n
        x = [a + i * h for i in range(n + 1)]
        y = [func(xi) for xi in x]

        area = y[0] + y[n]
        for i in range(1, n):
            # Simpson coefficients pattern alternate between 4 (odd index) and 2 (even index)
            if i % 2 == 0:
                area += 2 * y[i]
            else:
                area += 4 * y[i]

        return (h / 3) * area