import numpy as np

class Optimizer:

    @staticmethod
    def golden_section_search(func, a, b, tol=1e-5):
        """
        Isolates a function minimum inside an uncertainty coordinate bracket.
        Uses derivative-free bracket splits scaled with the golden ratio constant.
        """
        # Golden ratio inversion constants to manage deterministic interval minimization layout
        inv_phi = (np.sqrt(5) - 1) / 2  # ~0.618
        inv_phi2 = (3 - np.sqrt(5)) / 2  # ~0.382

        # Map initial inner tracking coordinate nodes
        h = b - a
        x1 = a + inv_phi2 * h
        x2 = a + inv_phi * h

        f1 = func(x1)
        f2 = func(x2)

        steps = 0
        # Narrow the bracket bounds systematically until search space drops below threshold tolerance
        while (b - a) > tol:
            steps += 1
            if f1 < f2: # Target minimum floor lies inside the left subdomain partition
                b = x2
                x2 = x1
                f2 = f1
                h = b - a
                x1 = a + inv_phi2 * h
                f1 = func(x1)
            else:  # Target minimum floor lies inside the right subdomain partition
                a = x1
                x1 = x2
                f1 = f2
                h = b - a
                x2 = a + inv_phi * h
                f2 = func(x2)

        return (a + b) / 2, steps