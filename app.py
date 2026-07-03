import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# Import individual decoupled mathematical core computing engines
from root_finding import RootFinder
from interpolation import Interpolator
from calculus import Calculus
from linear_systems import LinearSolver
from optimization import Optimizer
from ode_solvers import ODESolver
from error_analysis import ErrorAnalyzer

# Global User Interface Architecture Configuration
st.set_page_config(page_title="NumDataDash", layout="wide")

# Formulate and initialize the responsive sidebar workspace layout
st.sidebar.title("NumDataDash Menu")
st.sidebar.markdown("---")

# Implementation of the main reactive sidebar module navigation selector
selection = st.sidebar.selectbox(
    "Select an Analysis Module:",
    ["Home",
     "Root Finding (Break-Even)",
     "Interpolation (Data Smoothing)",
     "Error Analysis & Precision",
     "Calculus (Derivatives & Integration)",
     "Linear Systems & LU Decomposition",
     "Optimization Techniques",
     "Ordinary Differential Equations (ODEs)"
     ]
)
# -------------------------------------------------------------------------
# HOME DESK
# -------------------------------------------------------------------------
if selection == "Home":
    st.title("Data-Driven Interactive Numerical Methods Lab 🚀")
    st.write("Welcome! Use the sidebar menu to navigate through different numerical analysis modules.")
    st.info("This interactive dashboard provides tools for data analysis using advanced numerical methods.")
# -------------------------------------------------------------------------
# ROOT FINDING (BREAK-EVEN ANALYSIS SIMULATION)
# -------------------------------------------------------------------------
elif selection == "Root Finding (Break-Even)":
    st.title("🎯 Root Finding Algorithms")
    st.write("Let's compare Bisection, Newton-Raphson, and Secant methods!")

    # Using modern Type Annotations to maximize source code readability and type safety
    def f(x):
        """Benchmark continuous quadratic objective target function."""
        return x ** 2 - 4

    def f_prime(x):
        """Analytical first derivative configuration for Newton-Raphson mapping."""
        return 2 * x

    st.subheader("Input Parameters")
    col1, col2 = st.columns(2)
    with col1:
        a = st.number_input("Bisection Start (a)", value=0.0)
        b = st.number_input("Bisection End (b)", value=5.0)
    with col2:
        x0 = st.number_input("Newton/Secant Start (x0)", value=5.0)
        x1 = st.number_input("Secant 2nd Start (x1)", value=4.0)

    if st.button("Calculate & Compare"):
        # ROUTINE PROTECTION: Wrap computations in an exception handler block to guard the UI
        try:
            # Trigger computational loops from decoupled core backend engines
            root_bi, iter_bi = RootFinder.bisection_method(f, a, b)
            root_nr, iter_nr = RootFinder.newton_raphson(f, f_prime, x0, 1e-5, 100)
            root_sec, iter_sec = RootFinder.secant_method(f, x0, x1)

            st.subheader("Comparison Results")
            res_col1, res_col2, res_col3 = st.columns(3)
            with res_col1:
                st.markdown("**Bisection**")
                if root_bi is not None:
                    st.metric("Root", f"{root_bi:.4f}", f"{iter_bi} steps", delta_color="inverse")
                else:
                    st.error(iter_bi)
            with res_col2:
                st.markdown("**Newton-Raphson**")
                if root_nr is not None:
                    st.metric("Root", f"{root_nr:.4f}", f"{iter_nr} steps", delta_color="inverse")
                else:
                    st.error(iter_nr)  # Safeguard fallback displaying the error string message
            with res_col3:
                st.markdown("**Secant**")
                if root_sec is not None:
                    st.metric("Root", f"{root_sec:.4f}", f"{iter_sec} steps", delta_color="inverse")
                else:
                    st.error(iter_sec)

            st.markdown("---")
            st.subheader("📈 Function Visualization")

            # Formulate coordinate boundaries matrix array layout using NumPy
            x_vals = np.linspace(a - 2, b + 2, 400)
            y_vals = f(x_vals)

            # Matplotlib visual charting generation pipeline
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(x_vals, y_vals, label="f(x) = x² - 4 ", color="blue", linewidth=2)
            ax.axhline(0, color="black", linestyle="--", linewidth=1)
            ax.axhline(1, color="gray", linewidth=0.5)

            if root_bi is not None:
                ax.plot(root_bi, 0, 'ro', markersize=8, label=f"Found Root: {root_bi:.4f}")

            ax.set_title("Root Finding on the Graph")
            ax.set_xlabel("X")
            ax.set_ylabel("f(x)")
            ax.legend()
            ax.grid(True, linestyle=":", alpha=0.7)
            st.pyplot(fig)  # Render the visual data directly inside Streamlit layer

        except ZeroDivisionError:
            st.error(
                "Mathematical Singularity: Division by zero encountered during root approximation. Check your initial guesses.")
        except Exception as e:
            st.error(f"Runtime Processing Failure: {str(e)}")
# -------------------------------------------------------------------------
# INTERPOLATION LAYER (SENSOR TELEMETRY SMOOTHING)
# -------------------------------------------------------------------------
elif selection == "Interpolation (Data Smoothing)":
    st.title("🌡️ Data Smoothing via Interpolation")
    st.write("Predicting missing data points using Newton and Lagrange methods.")

    # Initialize fixed discrete coordinate array sets to model empirical sensor reading limits
    x_points = np.array([0, 1, 3, 5], dtype=float)
    y_points = np.array([1, 3, 2, 5], dtype=float)

    st.subheader("Known Data Points")
    st.table({"Time (x)": x_points, "Value (y)": y_points})
    x_target = st.slider("Select a point (x) to predict its value (y):", 0.0, 5.0, 2.0)

    if st.button("Predict Value"):
        try:
            val_lagrange = Interpolator.lagrange_interpolation(x_points, y_points, x_target)
            val_newton = Interpolator.newton_divided_difference(x_points, y_points, x_target)

            col1, col2 = st.columns(2)
            col1.metric("Lagrange Prediction", f"{val_lagrange:.4f}")
            col2.metric("Newton Prediction", f"{val_newton:.4f}")

            st.markdown("---")
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.scatter(x_points, y_points, color='red', s=100, label="Known Data", zorder=5)
            # Plot large blue star marker representing high-precision calculated target coordinate
            ax.scatter(x_target, val_lagrange, color='blue', marker='*', s=200, label="Predicted Point", zorder=6)

            # Generate fine trajectory sequence line path to smooth out scattered dataset layout
            x_curve = np.linspace(0, 5, 100)
            y_curve = [Interpolator.lagrange_interpolation(x_points, y_points, xi) for xi in x_curve]
            ax.plot(x_curve, y_curve, '--', color='gray', label="Interpolation Curve", alpha=0.6)

            ax.set_title("Interpolation Curve and Predicted Point")
            ax.legend()
            st.pyplot(fig)

        except ValueError as ve:
            st.error(f"Invalid Coordinate Layout: {str(ve)}")
        except Exception as e:
            st.error(f"Interpolation Engine Interruption: {str(e)}")
# -------------------------------------------------------------------------
# ERROR ANALYSIS & FLOATING-POINT MACHINE PRECISION
# -------------------------------------------------------------------------
elif selection == "Error Analysis & Precision":
    st.title("⚠️ Error Analysis & Floating-Point Precision")
    st.write("Understand why computers make small calculation errors.")

    try:
        st.subheader("1. The 0.1 + 0.2 Challenge")
        sum_val, target_val, diff = ErrorAnalyzer.get_floating_point_error()

        st.info(f"0.1 + 0.2 according to computer: **{sum_val:.20f}**")
        st.info(f"Expected value: **{target_val:.20f}**")

        # Expose the non-zero rounding discrepancies in binary register architectures
        if sum_val != target_val:
            st.error(f"Difference (Precision Error): {diff:.20e}")
            st.write("This happens because computers store numbers in binary (0 and 1).")

        st.markdown("---")

        st.subheader("2. Absolute & Relative Error Calculator")
        col1, col2 = st.columns(2)
        true_v = col1.number_input("True Value (Gerçek Değer):", value=np.pi)
        approx_v = col2.number_input("Approximate Value (Tahmin):", value=3.14)

        abs_err, rel_err = ErrorAnalyzer.calculate_errors(true_v, approx_v)

        res_c1, res_c2 = st.columns(2)
        res_c1.metric("Absolute Error (Mutlak)", f"{abs_err:.6f}")
        res_c2.metric("Relative Error (Bağıl)", f"%{rel_err:.4f}")

    except ZeroDivisionError:
        st.error("Calculation Error: Relative error cannot be evaluated when the True Value is exactly zero.")
    except Exception as e:
        st.error(f"Analysis Module Error: {str(e)}")
# -------------------------------------------------------------------------
# NUMERICAL CALCULUS LAYER (DERIVATIVES & DISCRETIZED AREA)
# -------------------------------------------------------------------------
elif selection == "Calculus (Derivatives & Integration)":
    st.title("📈 Numerical Differentiation & Integration")
    st.write("Computing derivatives and integrals using numerical methods.")

    def f_calc(x):
        """Mathematical objective function for numeric calculus analysis."""
        return x ** 2

    st.subheader("1. Numerical Derivative ")
    x_der = st.number_input("Point to calculate derivative at (x):", value=2.0)

    if st.button("Calculate Derivative"):
        try:
            deriv = Calculus.numerical_derivative(f_calc, x_der)
            st.metric(f"f'({x_der})", f"{deriv:.4f}")
            st.info(f"Real value (2x) = {2 * x_der}. We approached it using a numerical method!")
        except Exception as e:
            st.error(f"Derivative Computation Error: {str(e)}")

    st.markdown("---")

    st.subheader("2. Numerical Integration ")
    col1, col2 = st.columns(2)
    with col1:
        a_int = st.number_input("Lower Bound (a):", value=0.0)
    with col2:
        b_int = st.number_input("Upper Bound (b):", value=2.0)

    n_segments = st.slider("Number of segments (n):", 2, 100, 10)

    if st.button("Calculate Area"):
        try:
            # INTEGRATION SEGMENT VALIDATION: Defensive guardrail for Simpson's Rule parabolic logic
            if n_segments % 2 != 0:
                st.warning("Simpson's Rule demands an even segment count. Adapting internal step layout: (n + 1).")

            area_trap = Calculus.trapezoidal_rule(f_calc, a_int, b_int, n_segments)
            area_sim = Calculus.simpsons_rule(f_calc, a_int, b_int, n_segments)

            res_c1, res_c2 = st.columns(2)
            res_c1.metric("Trapezoidal Area", f"{area_trap:.4f}")
            res_c2.metric("Simpson's Area", f"{area_sim:.4f}")

            # Plot continuous function layout alongside highlighted integration boundary spaces
            fig, ax = plt.subplots(figsize=(8, 4))
            x_vals = np.linspace(a_int - 1, b_int + 1, 100)
            y_vals = f_calc(x_vals)
            ax.plot(x_vals, y_vals, 'b', linewidth=2, label="f(x) = x²")

            # Shade continuous accumulated surface coordinates using an alpha opacity mask
            ix = np.linspace(a_int, b_int, 100)
            iy = f_calc(ix)
            ax.fill_between(ix, iy, color='orange', alpha=0.3, label="Area under curve")

            ax.axhline(0, color='black', linewidth=1)
            ax.legend()
            st.pyplot(fig)

        except ValueError as ve:
            st.error(f"Mathematical Range Violation: {str(ve)}")
        except Exception as e:
            st.error(f"Integration Loop Aborted: {str(e)}")
# -------------------------------------------------------------------------
# LINEAR MATRIX ALGEBRA (LU FACTORIZATION SYSTEM)
# -------------------------------------------------------------------------
elif selection == "Linear Systems & LU Decomposition":
    st.title("🧮 Linear Systems & LU Decomposition")
    st.write("Solving Ax = b systems using LU Decomposition.")

    st.subheader("Define Matrix A and Vector b")

    col1, col2, col3 = st.columns(3)
    a11 = col1.number_input("A[1,1]", value=3.0)
    a12 = col2.number_input("A[1,2]", value=2.0)
    a13 = col3.number_input("A[1,3]", value=-1.0)

    # Instantiate fixed coefficient layouts augmented with reactive row parameters
    A = np.array([[a11, a12, a13], [2, -2, 4], [-1, 0.5, -1]])
    b = np.array([1, -2, 0])

    st.write("Current Matrix A:")
    st.write(A)
    st.write("Current Vector b:", b)

    if st.button("Solve System"):
        try:
            # Active Preprocessing Guardrail: Verify non-singularity condition via matrix determinant bounds
            if np.linalg.det(A) == 0:
                raise ValueError("The system matrix is singular (determinant = 0).")

            # Factorize matrix A using pure backend routines to secure L and U components
            status, L, U = LinearSolver.lu_decomposition(A, b)

            # Solve solution roots cleanly utilizing optimized algorithmic vector functions via NumPy
            x_real = np.linalg.solve(A, b)

            st.success("System Solved Successfully!")
            st.subheader("Results (Vector x)")

            # Explicitly enumerate through output matrix structures to print static scalar variables
            for idx, val in enumerate(x_real):
                st.write(f"x_{idx + 1} = {val:.4f}")

            st.markdown("---")
            st.subheader("LU Matrix Visualization")
            c1, c2 = st.columns(2)
            c1.write("Lower Matrix (L):")
            c1.write(L)
            c2.write("Upper Matrix (U):")
            c2.write(U)

        except ValueError as ve:
            st.error(f"Matrix Algebra Exception: {str(ve)}")
        except Exception as e:
            st.error(f"LU Solver Pipeline Interrupted: {str(e)}")
# -------------------------------------------------------------------------
# SINGLE-VARIABLE DERIVATIVE-FREE OPTIMIZATION FIELD
# -------------------------------------------------------------------------
elif selection == "Optimization Techniques":
    st.title("⚙️ Optimization Techniques")
    st.write("Finding the minimum point of a function using Golden Section Search.")

    def f_opt(x):
        return (x - 2) ** 2 + 3

    col1, col2 = st.columns(2)
    a_opt = col1.number_input("Search Interval Start (a):", value=0.0)
    b_opt = col2.number_input("Search Interval End (b):", value=5.0)

    if st.button("Find Minimum"):
        try:
            # Enforce strict boundary logic constraints
            if a_opt >= b_opt:
                raise ValueError(
                    "Search boundary orientation mismatch: 'Start (a)' must be strictly lower than 'End (b)'.")

            min_x, steps = Optimizer.golden_section_search(f_opt, a_opt, b_opt)

            st.success(f"Minimum point found at x ≈ {min_x:.4f}")
            st.metric("Optimization Steps", f"{steps} iterations")

            st.markdown("---")
            fig, ax = plt.subplots(figsize=(8, 4))
            x_vals = np.linspace(a_opt - 1, b_opt + 1, 100)
            y_vals = f_opt(x_vals)

            ax.plot(x_vals, y_vals, label="f(x) = (x-2)² + 3", color="purple")
            ax.plot(min_x, f_opt(min_x), 'go', markersize=10, label="Minimum Point")

            ax.set_title("Optimization: Finding the Valley")
            ax.legend()
            st.pyplot(fig)

        except ValueError as ve:
            st.error(f"Boundary Setting Error: {str(ve)}")
        except Exception as e:
            st.error(f"Optimizer Engine Exception: {str(e)}")
# -------------------------------------------------------------------------
# DYNAMIC TIMELINE INITIAL VALUE CODE (RK4 ODE SOLVER)
# -------------------------------------------------------------------------
elif selection == "Ordinary Differential Equations (ODEs)":
    st.title("🔄 ODE Solvers & Dynamics")
    st.write("Modeling system changes over time using the RK4 method.")

    def model(x, y):
        """Dynamic continuous system timeline equation template: dy/dx = x - y."""
        return x - y

    col1, col2, col3 = st.columns(3)
    y0 = col1.number_input("Initial Value (y0):", value=1.0)
    x_end = col2.number_input("End Point (x_end):", value=5.0)
    h_step = col3.slider("Step Size (h):", 0.1, 1.0, 0.2)

    if st.button("Solve ODE"):
        try:
            # Implementation of structural simulations validation guardrails
            if h_step <= 0:
                raise ValueError(
                    "Step size (h) must be a positive non-zero value to march forward in timeline simulation.")
            if x_end <= 0:
                raise ValueError("Terminal domain boundary (x_end) must be greater than initial boundary.")

            # Process integration states iteratively using fourth-order Runge-Kutta
            x_pts, y_pts = ODESolver.runge_kutta_4(model, 0, y0, x_end, h_step)

            st.markdown("---")
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(x_pts, y_pts, 'o-', label="RK4 Solution", color="orange")
            ax.set_title("System State Over Time")
            ax.set_xlabel("Time (x)")
            ax.set_ylabel("State (y)")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)

            st.write("Calculated Points Table:")
            # Stack discrete sequence arrays as coordinate structural matrix data blocks
            st.write(np.column_stack((x_pts, y_pts)))

        except ValueError as ve:
            st.error(f"Simulation Boundary Mismatch: {str(ve)}")
        except Exception as e:
            st.error(f"ODE RK4 Pipeline Error: {str(e)}")


