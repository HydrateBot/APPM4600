"""
 This script provides you the opprotunity play with different linear algebra solvers.
You will learn about the performance of the different solvers and how to build
test some test matrices to challenge the different methods. 
"""

############################################# 
"""
Copyright (C) 2025  Adrianna M. Gillman

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
############################################# 


import matplotlib.pyplot as plt
import numpy as np
import numpy.linalg as la
import scipy.linalg as scila
import time


def driver():

     ''' create  matrix for testing different ways of solving a square 
     linear system'''

     '''' N = size of system'''
     N = 20000
 
     ''' Right hand side'''
     b = np.random.rand(N,1)
     A = np.random.rand(N,N)
     start_time = time.time()
     x = scila.solve(A,b)
     end_time = time.time()
     print("Time taken for scila.solve:", end_time - start_time)
     test = np.matmul(A,x)
     r = la.norm(test-b)
     
     print(r)
     start_time = time.time()
     lu, piv = scila.lu_factor(A)
     end_time = time.time()
     print("Time taken for scila.lu_factor:", end_time - start_time)
     start_time = time.time()
     x_lu = scila.lu_solve((lu, piv),b)
     end_time = time.time()
     print("Time taken for scila.lu_solve:", end_time - start_time)
     test_lu = np.matmul(A,x_lu)
     r_lu = la.norm(test_lu-b)
     print(r_lu)
     
     start_time = time.time()
     xn = np.linalg.solve(A,b)
     end_time = time.time()
     print("Time taken for np.linalg.solve:", end_time - start_time)
     test_np = np.matmul(A,xn)
     r_np = la.norm(test_np-b)
     print(r_np)
     

     ''' Create an ill-conditioned rectangular matrix '''
     N = 10
     M = 5
     A = create_rect(N,M)     
     b = np.random.rand(N,1)


     
def create_rect(N,M):
     ''' this subroutine creates an ill-conditioned rectangular matrix'''
     a = np.linspace(1,10,M)
     d = 10**(-a)
     
     D2 = np.zeros((N,M))
     for j in range(0,M):
        D2[j,j] = d[j]
     
     '''' create matrices needed to manufacture the low rank matrix'''
     A = np.random.rand(N,N)
     Q1, R = la.qr(A)
     test = np.matmul(Q1,R)
     A =    np.random.rand(M,M)
     Q2,R = la.qr(A)
     test = np.matmul(Q2,R)
     
     B = np.matmul(Q1,D2)
     B = np.matmul(B,Q2)
     return B     
          
  
if __name__ == '__main__':
      # run the drivers only if this is called from the command line
      driver()       
