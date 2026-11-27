########################################################################
# This python script illustrates the (unshifted) QR iteration for
# computing eigenvalues. It plots the sparsity pattern of the iterates
# as the entries below the diagonal go to zero.
# (equivalent to test_QRiteration.m)
# Close each figure window to advance to the next one.
# APPM 4600
########################################################################
import matplotlib.pyplot as plt
import numpy as np


def driver():

    # fix the random seed so every run gives the same results
    np.random.seed(1)

#    n = 5
#    X = np.random.randn(n, n)
    # matrix with eigenvalues 1,2,...,n
#    v = np.array([10, 20, 20.001, 80,50] )
#    A = X @ np.diag(np.arange(1, n+1)) @ np.linalg.inv(X)
#    A = X @ np.diag(v) @ np.linalg.inv(X)

    m = 11
    n = m - 1
    aValues = [1/4, 1/2, 3/4]
    # matrix given explicitly
    # A = np.array([[3.7420, -0.4750, 2.5242, -1.0283, -2.6608],
    #               [0.6938,  2.8460, 0.5575, -0.8231, -0.7512],
    #               [1.4757, -0.2727, 3.8457, -1.7247, -1.2700],
    #               [0.9196, -0.2261, 0.8760,  1.8985, -1.1276],
    #               [1.6295, -0.6236, 2.9369, -2.0581, -0.3322]])

    #plot_pattern(A, 'A')


    tol = 1e-10
    # only plot the first 50 iterations
    nplot = 0
    # stop after Nmax iterations even if not converged
    Nmax = 1000
    for alpha in aValues:
        
        A = np.zeros((n, n))
        
        for i in range(n):
            A[i, i] = 1 - 2*alpha
            
            if i < n-1:
                A[i, i+1] = alpha
                A[i+1, i] = alpha
        shift = 0
        
        if(alpha == 1/2):
            shift = 1
            A = A + shift*np.eye(n)
            
        [Ak, k, elim] = QRiter(A, tol, nplot, Nmax)
        
        eigenvalues = np.sort(np.diag(Ak) - shift)
        
        r = np.max(np.abs(eigenvalues))
        print('alpha = ', alpha, "number of iterations = ", k, 'eigenvalues = ', eigenvalues, 'radius = ', r)
        if(r < 1):
            print('converges to zero')
        else:
            print('does not converge to zero')
        

    # print('number of iterations:', k)
    # print('computed eigenvalues:', np.sort(np.diag(Ak)))

    # print('iteration when each entry was eliminated (- = never):')
    # print_table(elim)


def QRiter(A, tol, nplot, Nmax):
    # QR iteration: A_{k+1} = R_k Q_k where A_k = Q_k R_k.
    # Stops when every entry below the diagonal is smaller than tol,
    # or after Nmax iterations.
    # Plots the sparsity pattern of the first nplot iterates.
    # Returns the final iterate (eigenvalues on the diagonal),
    # the number of iterations, and elim, where elim[i,j] is the
    # iteration at which entry (i,j) was first zeroed (0 = never).
    Ak = A.copy()
    k = 0
    elim = np.zeros(A.shape, dtype=int)

    # counts number of zero entries
    no = 0
    while np.max(np.abs(np.tril(Ak, -1))) > tol and k < Nmax:
        Q, R = np.linalg.qr(Ak)
        Ak = R @ Q
        k = k+1
        # print('iteration number is: %5g' % k)

        # this is so you can see the sparsity pattern
        # of the iterates
        ind = np.abs(Ak) < tol
        # record the first iteration each entry is zeroed
        elim[ind & (elim == 0)] = k
        if np.count_nonzero(ind) > no:
            no = np.count_nonzero(ind)
            Ak[ind] = 0

        if k <= nplot:
            plot_pattern(Ak, 'iteration %d' % k)

    if k == Nmax:
        print('QR iteration did not converge in %d iterations' % Nmax)

    return [Ak, k, elim]


def print_table(elim):
    # print elim as a table the size of A, with row/column indices
    n, m = elim.shape
    print('     ' + ''.join('%6d' % j for j in range(m)))
    for i in range(n):
        row = ''.join('%6d' % e if e > 0 else '%6s' % '-' for e in elim[i])
        print('%5d' % i + row)


def plot_pattern(M, title):
    # plot the non-zero entries of M as points in a new window.
    # plt.show() waits until the window is closed, then the code continues.
    plt.figure()
    plt.spy(M, marker='.', markersize=10)
    plt.title(title)
    plt.show()


driver()
