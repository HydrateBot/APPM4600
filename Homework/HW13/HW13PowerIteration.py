import numpy as np
import mpmath as mp

def hilbertMatrix(n):
    A = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            A[i, j] = 1/(i+j+1)
    return A

def powerMethod(A, tol, Nmax):
    n = len(A)
    x = np.ones(n)
    x = x/np.linalg.norm(x)
    
    for i in range(1, Nmax+1):
        y = A @ x
        x = y/np.linalg.norm(y)
        
        eigenvalue = x @ (A @ x)
        residual = np.linalg.norm(A @ x - eigenvalue * x)
        if residual < tol:
            break
        
    return eigenvalue, x, i

def inversePowerMethod(A, tol, Nmax):
    n = len(A)
    x = np.ones(n)
    x = x/np.linalg.norm(x)
    
    for i in range(1, Nmax+1):
        y = np.linalg.solve(A, x)
        x = y/np.linalg.norm(y)
        
        eigenvalue = x @ (A @ x)
        residual = np.linalg.norm(A @ x - eigenvalue * x)
        if residual < tol:
            break
        
    return eigenvalue, x, i

def driver():
    tol = 1e-10
    Nmax = 1000
    
    for n in range(4, 21, 4):
        A = hilbertMatrix(n)
        
        eigenvalue, eigenvector, iterations = powerMethod(A, tol, Nmax)
        print("\nn = ", n)
        print("Dominant Eigenvalue: ", eigenvalue)
        print("Eigenvector: ", eigenvector)
        print("Iterations: ", iterations)
    print(                                     )
    print(                                     )
    n = 16
    A = hilbertMatrix(n)
    eigenvalue, eigenvector, iterations = inversePowerMethod(A, tol, Nmax)
    
    print("smallest Eigenvalue: ", eigenvalue)
    print("Eigenvector: ", eigenvector)
    print("Iterations: ", iterations)
    print("Condition number: ", np.linalg.cond(A))
    print("residual: ", np.linalg.norm(A @ eigenvector - eigenvalue * eigenvector))
    
    mp.mp.dps = 50
    A = mp.matrix([[mp.mpf(1) / ((i+j+1)) for j in range(n)] for i in range(n)])
    x = mp.matrix([mp.mpf(1) / mp.sqrt(n) for i in range(n)])
    old = None
    for k in range(1, 101):
        y = mp.lu_solve(A, x)
        x = y / mp.norm(y)
        eigenvalue = (x.T * A * x)[0]
        if old is not None:
            if abs(eigenvalue - old) < mp.mpf("1e-25") * abs(eigenvalue):
                break
        old = eigenvalue
    actual = mp.eigsy(A, eigvals_only=True)[0]
    print("Actual smallest eigenvalue: ", mp.nstr(actual, 20))
    print("relative error: ", mp.nstr(abs(eigenvalue - actual) / abs(actual), 20))

driver()