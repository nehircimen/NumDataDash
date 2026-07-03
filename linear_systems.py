import numpy as np

class LinearSolver:

    @staticmethod
    def lu_decomposition(A, b):
        """
        Factors a square non-singular matrix into Lower (L) and Upper (U) components.
        Provides modular extraction framework to bypass direct computing of inverse matrices.
        """
        try:
            n = len(A)
            L = np.eye(n) # Instantiate unit diagonal matrix array
            U = A.copy().astype(float) # Duplicate matrix for forward transformation processing

            for i in range(n):
                # Structural check: verify diagonal pivots are non-zero to isolate algebraic singularities
                if U[i, i] == 0:
                    raise ValueError("Matrix is singular or requires pivoting. Diagonal element is zero.")

                for j in range(i + 1, n):
                    # Compute elimination multiplier value
                    factor = U[j, i] / U[i, i]
                    L[j, i] = factor
                    # Subtract rows systematically to formulate upper row-echelon format
                    U[j, i:] -= factor * U[i, i:]
            return "Success", L, U

        except ValueError as ve:
            return f"Mathematical Constraint Error: {ve}", None, None
        except Exception as e:
            return f"An unexpected system error occurred: {e}", None, None