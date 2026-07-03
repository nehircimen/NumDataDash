class RootFinder:
    @staticmethod
    def bisection_method(func,a,b,tol= 1e-5, max_iter=100):
        """
        Implements the Bisection (Bracketing) method based on Bolzano's Intermediate Value Theorem.
        Requires that the functional values at the boundaries have opposing mathematical signs.
        """
        # Enforce boundary check condition: f(a) * f(b) must be strictly negative
        if func(a) * func(b) >=0:
            return None, "Error: The root is not in the range. Please change the range[a,b]"

        iter_count = 0
        # Iterate until the interval size is less than our specified convergence tolerance limit
        while (b-a)/2.0 > tol and iter_count < max_iter:
            mid = (a+b)/2.0

            # Perfect convergence hit
            if func(mid) == 0:
                return mid,iter_count
            # Root lies within the lower sub-interval half
            elif func(a) * func(mid) < 0:
                b = mid
            # Root lies within the upper sub-interval half
            else:
                a = mid
            iter_count += 1

        root = (a+b)/2.0
        return root,iter_count

    @staticmethod
    def newton_raphson(f, df, x0, tol, max_iter):
        """
        Executes the open, single-point Newton-Raphson scheme featuring quadratic convergence.
        Utilizes defensive coding to capture slope singularities (division by zero).
        """
        x = x0
        for i in range(max_iter):
            try:
                derivative_val = df(x)
                # Active guardrail tracking inflection points or local extrema
                if derivative_val == 0:
                    raise ZeroDivisionError("Derivative became zero. Method fails.")

                # Core Newton iteration formula step
                x_new = x - f(x) / derivative_val

                # Epsilon threshold convergence check
                if abs(x_new - x) < tol:
                    return x_new, i
                x = x_new

            except ZeroDivisionError as e:
                print(f"Numerical Error: {e}")
                return None, i
            except Exception as e:
                print(f"Unexpected Error: {e}")
                return None, i
        return x, max_iter

    @staticmethod
    def secant_method(func,x0,x1,tol = 1e-5, max_iter=100):
        """
        Runs the ope
        n Secant algorithm which estimates functional slope via chord secants.
        Does not require any analytical derivative computations.
        """
        iter_count = 0
        for i in range(max_iter):
            f_x0 = func(x0)
            f_x1 = func(x1)

            # Error Management: Prevent denominator convergence to a horizontal trajectory slope
            if abs(f_x1-f_x0) < 1e-10:
                return None, "Error: The denominator is very close to zero(horizontal target).The Secant method doesn't work here."

            # Core Secant iteration mapping coordinate step
            x_new = x1- f_x1 * ((x1-x0)/(f_x1-f_x0))
            iter_count += 1

            # Check convergence delta bounds against input epsilon tolerance
            if abs(x_new - x1) < tol:
                return x_new,iter_count
            x0=x1
            x1=x_new
        return x1,iter_count



