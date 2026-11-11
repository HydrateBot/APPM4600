import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integrate


def RombergSimpson(a,b, nref, f):
    ntest = 2**np.arange(1, nref+2)
    nn = len(ntest)
    r = np.zeros((nn, nn))
    
    for i in range(0, nn):
        r[i, 0] = CompSimpson(a, b, ntest[i], f)
    for j in range(1, nn):
        for k in range(j, nn):
            r[k, j] = r[k, j-1] + (r[k, j-1] - r[k-1, j-1]) / (2**(2*j + 2) - 1)      
            
    return r



def CompSimpson(a, b, n, f):
    h = (b-a)/n
    x = a + np.arange(0, n+1)*h
    
    iSimp = h/3 * (f(x[0]) + f(x[n]))
    
    for i in range(1, n):
        if i % 2 == 1:
            iSimp += h/3 * 4*f(x[i])
        else:
            iSimp += h/3 * 2*f(x[i])
    
    return iSimp


def driver():
    f = lambda x: np.sin(x)
    a = 0
    b = np.pi
    I = 2
    nref = 5
    ntest = 2**np.arange(1, nref+2)
    r = RombergSimpson(a, b, nref, f)
    
    for i in range(0, nref + 1):
        print('abs error', i, '=', abs(I - r[i:, i]))
        
    err = abs(I - np.diag(r))
    print('absolute errors along the diagonal:', err)
    
    plt.semilogy(ntest, np.maximum(err, np.finfo(float).eps), 'o-')
    plt.xlabel('n')
    plt.ylabel('absolute error')
    plt.title('romberg-simpson')
    plt.show()
        
    
    
driver()