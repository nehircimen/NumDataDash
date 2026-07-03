import numpy as np

class ODESolver:
    @staticmethod
    def runge_kutta_4(func, x0, y0, x_end, h):
        """
        Solves autonomous or non-autonomous initial value ODE systems via a 4th-Order Runge-Kutta loop.
        Achieves fourth-order local error suppression O(h^4) using multi-slope weighted evaluation.
        """
        # Determine total simulation runtime steps discrete matrix bounds
        n_steps = int((x_end - x0) / h)
        x_pts = [x0]

        y_pts = [y0]

        x = x0
        y = y0

        for _ in range(n_steps):
            # Evaluate four targeted vector directional prediction slopes
            k1 = h * func(x, y)
            k2 = h * func(x + 0.5 * h, y + 0.5 * k1)
            k3 = h * func(x + 0.5 * h, y + 0.5 * k2)
            k4 = h * func(x + h, y + k3)

            # Compute weighted integration state update vector step
            y = y + (k1 + 2*k2 + 2*k3 + k4) / 6
            x = x + h

            x_pts.append(x)
            y_pts.append(y)

        return np.array(x_pts), np.array(y_pts)