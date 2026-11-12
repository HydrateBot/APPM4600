import numpy as np
from scipy.integrate import quad
from scipy.special import gamma
from numpy.polynomial.laguerre import laggauss


def CompTrap(a, b, n, f):
    h = (b - a) / n
    t = np.linspace(a, b, n + 1)

    y = f(t)

    I = h / 2 * (y[0] + y[-1] + 2 * np.sum(y[1:-1]))

    return I


def driver():

    x_values = [2, 4, 6, 8, 10]
    
    a = 0
    b = 50
    h = 0.01
    n = int((b - a) / h)

    nLag = 5
    nodes, weights = laggauss(nLag)

    for x in x_values:

        f = lambda t: t**(x - 1) * np.exp(-t)
        exact = gamma(x)
        trap = CompTrap(a, b, n, f)
        errorTrap = abs(trap - exact) / exact
        
        result = quad(f, a, b, full_output=1)
        adaptive = result[0]
        info = result[2]
        errorAdaptive = abs(adaptive - exact) / exact
        numEvals = info['neval']
        
        exact = gamma(x)
        laguerre = 0
        for i in range(nLag):
            laguerre = laguerre + weights[i] * nodes[i]**(x-1)
        error_laguerre = abs(laguerre - exact) / exact
        
        
        # print(f"\nx = {x}")
        # print(f"Exact Value:        {exact:.10f}")
        # print(f"Trapezoidal:        {trap:.10f}")
        # print(f"Relative Error:     {errorTrap:.6e}")
        # print(f"Trap Evaluations:   {n + 1}")

        # print("Adaptive Approximation:", adaptive)
        # print("Relative Error:", errorAdaptive)
        # print("Function Evaluations:", numEvals)

        print("x =", x)
        print("Gauss-Laguerre Approximation:", laguerre)
        print("Relative Error:", error_laguerre)
        print("Function Evaluations:", nLag)
        print()
    
    result = quad(f, a, b)



driver()
