###############################################################
# For a given network (or reduced network), exhaustively search 
# through all colorings and determine how many of them are gridlocked
# Fit the results to a polynomial to get the SG polynomial
###############################################################
import random as rand
import networkx as nx
import matplotlib.pyplot as plt
import time
import numpy as np
from numpy.polynomial import Polynomial as P

def int_to_base(val, base):
    remainder = val
    base_rep_list = [0 for _ in range(n)]
    for i in range(n):
        coef = 0
        while remainder >= coef*base**(n-i-1):
            coef += 1
        base_rep_list[i] = coef-1
        remainder -= (coef-1)*base**(n-i-1)
    return base_rep_list

start_time = time.time()
cNums = list(range(2,11))

##### graph 1 unreduced
# n = 18
# adjList = [[2], [2], [0,1,3], [2,4], [3,5,17], [4], [8], [8], [6,7,9], [8,10,17], [9], [13], [13], [11,12,14], [13,15,16,17], [14], [14], [4,9,14]]
# weights = [[0,0] for _ in range(n)]

##### graph 1 reduced
# n = 6
# adjList = [[1,3,5],[0,2],[1],[0,4],[3],[0]]
# weights = [[0,0],[2,0],[2,0],[1,0],[2,0],[2,0]]

##### graph 2 unreduced
# n = 16
# adjList = [[1,4,7,10,13],[0,2,3],[1],[1],[0,5,6],[4],[4],[0,8,9],[7],[7],[0,11,12],[10],[10],[0,14,15],[13],[13]]
# weights = [[0,0] for _ in range(n)]

##### graph 2 reduced
# n = 6
# adjList = [[1,2,3,4,5],[0],[0],[0],[0],[0]]
# weights = [[0,0],[2,0],[2,0],[2,0],[2,0],[2,0]]

##### graph 3 reduced
# n = 6
# adjList = [[1,2,3],[0],[0,4],[0,5],[2],[3]]
# weights = [[0,0],[2,0],[2,0],[2,0],[2,0],[2,0]]

##### graph 4 reduced
# n = 5
# adjList = [[1],[0,2],[1,3],[2,4],[3]]
# weights = [[2,0],[2,0],[2,0],[2,0],[2,0]]

##### graph 5 reduced
# n = 6
# adjList = [[1,2,3,4],[0],[0],[0],[0,5],[4]]
# weights = [[0,0],[2,0],[2,0],[2,0],[2,0],[2,0]]

##### graph 6 reduced
# n = 6
# adjList = [[1],[0,2],[1,3],[2,4],[3,5],[4]]
# weights = [[2,0],[0,0],[1,0],[1,0],[2,0],[2,0]]

##### n-cycle reduced
n = 4
adjList = [[n-1,1]]
for i in range(1,n-1):
    adjList.append([i-1,i+1])
adjList.append([n-2,0])
weights = [[2,0] for _ in range(n)]
# adjList = [[5,1],[0,2],[1,3],[2,4],[3,5],[4,0]]
# weights = [[2,0],[2,0],[2,0],[2,0],[2,0],[2,0]]



print(f'Number of vertices: {n}')


# edgeList = []
# for indx in range(n):
#     for nindx in adjList[indx]:
#         if indx<nindx:
#             edgeList.append((indx,nindx))

# G = nx.from_edgelist(edgeList)
# plt.subplots()
# nx.draw(G, nx.spring_layout(G))
# print(f'Plot done, time taken: {time.time()-start_time}')

strict_gridlock_counts = []
for cNum in cNums:
    print(f'Number of colors: {cNum}')
    gridlock_list = []
    
    # percent = 0
    last_time = time.time()
    for state_indx in range(cNum**n):
        # if state_indx == int(cNum**n*percent/100):
        #     print(f'{percent}% done. State {state_indx}. Time taken: {time.time()-last_time}')
        #     last_time = time.time()        
        #     percent += 1
        
        gridlocked = True
        state = int_to_base(state_indx, cNum)
        for indx in range(n):
            color = state[indx]
            n_colors = [state[nindx] for nindx in adjList[indx]]
            color_counts = [n_colors.count(c) for c in range(cNum)]
            color_counts[color] += weights[indx][0]
            max_count = max(color_counts)
            if color_counts[color]!=max_count or color_counts.count(max_count)>1:
                gridlocked = False
                break
        
        if gridlocked:
            gridlock_list.append(state_indx)
    
    sltns_strict = [int(''.join(str(x) for x in state),cNum) for state in [[color for _ in range(n)] for color in range(cNum)]]
    for state in sltns_strict:
        gridlock_list.remove(state)
        
    strict_gridlock_counts.append(len(gridlock_list))

cNums.append(0)
cNums.append(1)
strict_gridlock_counts.append(0)
strict_gridlock_counts.append(0)

print(f'Network has {strict_gridlock_counts} strict gridlocked colorings.')

print(f'Total time to run is {time.time()-start_time}')

p_fit = np.polyfit(cNums, strict_gridlock_counts, deg=n)
print(p_fit)
















