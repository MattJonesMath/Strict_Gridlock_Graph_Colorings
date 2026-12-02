##############################################
# Generate a collection of graphs from stochastic block model
# compute SG poly, consensus prob, and modularity
##############################################

from net_class import Network
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
import random as rand
from gridlock_polynomial_recurrence import lo
import time
import multiprocessing as mp
from sklearn.linear_model import LinearRegression

plt.rcParams['font.size'] = 16


graph_num = 500
iter_num = 1000
group_size = 10
in_group_prob = 0.3
out_group_prob = 0.05
max_time = 600




def get_graph_values(seed):
    rand.seed(seed)
    adjList = [[] for _ in range(2*group_size)]
    for i in range(group_size):
        for j in range(group_size):
            if i<j:
                if rand.random()<in_group_prob:
                    adjList[i].append(j)
                    adjList[j].append(i)
                if rand.random()<in_group_prob:
                    adjList[i+group_size].append(j+group_size)
                    adjList[j+group_size].append(i+group_size)
    
            if rand.random()<out_group_prob:
                adjList[i].append(j+group_size)
                adjList[j+group_size].append(i)
    
    edgeList = []
    for indx in range(2*group_size):
        for nindx in adjList[indx]:
            if indx<nindx:
                edgeList.append((indx,nindx))
    
    G = nx.from_edgelist(edgeList)
    # plt.subplots()
    # nx.draw(G, nx.spring_layout(G), with_labels=True)
    
    start_time = time.time()
    LO = lo(G)
    finish_time = time.time() - start_time
    # SG_poly_compute_times.append(finish_time)
    SG_count = LO(2)-2
    # strict_gridlock_colorings.append(SG_count)
    
    partition = nx.community.greedy_modularity_communities(G, cutoff=2, best_n=2)
    modularity = nx.community.modularity(G, partition)
    # modularities.append(modularity)
    
    net_counts = 0
    net = Network(2, 2*group_size, 0, 'import', 'Uniform', adjList)
    for _ in range(iter_num):
        if net.greedy_search():
            net_counts += 1
    consensus_probability = net_counts/iter_num
    # consensus_probabilities.append(net_counts/iter_num)
    
    return [consensus_probability, modularity, SG_count, finish_time]






def _worker(queue, seed):
  """Helper function to run the target function and put the result in a queue."""
  try:
    result = get_graph_values(seed)
    queue.put(("success", result))
  except Exception as e:
    queue.put(("error", e))



if __name__ == "__main__":
    results = []
    attempts = 0

    while len(results) < graph_num:
      attempts += 1
      queue = mp.Queue()
      process = mp.Process(target=_worker, args=(queue, attempts))
      process.start()

      # Wait up to `timeout` seconds for the process to finish
      process.join(timeout=max_time)

      if process.is_alive():
        # Time exceeded: forcefully kill the process
        process.terminate()
        process.join()  # Clean up process resources
        print(f"Attempt {attempts}: Timed out (> {max_time}s). Restarting...")
      else:
        # Finished in time: retrieve the output
        if not queue.empty():
          status, payload = queue.get()
          if status == "success":
            results.append(payload)
            print(
                f"Attempt {attempts}: Success ({len(results)}/{graph_num})"
            )
          else:
            print(f"Attempt {attempts}: Function raised an error: {payload}")




    consensus_probabilities = [x[0] for x in results]
    modularities = [x[1] for x in results]
    strict_gridlock_colorings = [x[2] for x in results]
    SG_poly_compute_times = [x[3] for x in results]
    
    
    
    
    x_vals = np.array(modularities).reshape((-1,1))
    y_vals = np.array(strict_gridlock_colorings)
    mod_sgc_model = LinearRegression().fit(x_vals, y_vals)
    mod_sgc_r_2 = mod_sgc_model.score(x_vals, y_vals)
    print(f'R square for Modularity-Strict Gridlock Colorings is {mod_sgc_r_2}')
    intercept = mod_sgc_model.intercept_
    # print(intercept)
    slope = mod_sgc_model.coef_[0]
    # print(slope)

    plt.subplots()
    plt.scatter(modularities, strict_gridlock_colorings, alpha=0.5)
    plt.plot([min(modularities), max(modularities)], [intercept + slope * min(modularities), intercept + slope * max(modularities)])
    plt.xlabel('Modularity')
    plt.ylabel('Strict Gridlock Colorings')
    plt.tight_layout()
    plt.savefig('Modularity_strict_gridlock.png', dpi=300)




    x_vals = np.array(modularities).reshape((-1,1))
    y_vals = np.array(consensus_probabilities)
    mod_con_model = LinearRegression().fit(x_vals, y_vals)
    mod_con_r_2 = mod_con_model.score(x_vals, y_vals)
    print(f'R square for Modularity-Consensus Probability is {mod_con_r_2}')
    intercept = mod_con_model.intercept_
    # print(intercept)
    slope = mod_con_model.coef_[0]
    # print(slope)
    
    plt.subplots()
    plt.scatter(modularities, consensus_probabilities, alpha=0.5)
    plt.plot([min(modularities), max(modularities)], [intercept + slope * min(modularities), intercept + slope * max(modularities)])
    plt.xlabel('Modularity')
    plt.ylabel('Probability of Consensus')
    plt.tight_layout()
    plt.savefig('Modularity_consensus.png', dpi=300)
    
    
    x_vals = np.array(strict_gridlock_colorings).reshape((-1,1))
    y_vals = np.array(consensus_probabilities)
    sgc_con_model = LinearRegression().fit(x_vals, y_vals)
    sgc_con_r_2 = sgc_con_model.score(x_vals, y_vals)
    print(f'R square for Strict Gridlock Coloring-Consensus Probability is {sgc_con_r_2}')
    intercept = sgc_con_model.intercept_
    # print(intercept)
    slope = sgc_con_model.coef_[0]
    # print(slope)

    plt.subplots()
    plt.scatter(strict_gridlock_colorings, consensus_probabilities, alpha=0.5)
    plt.plot([min(strict_gridlock_colorings), max(strict_gridlock_colorings)], [intercept + slope * min(strict_gridlock_colorings), intercept + slope * max(strict_gridlock_colorings)])
    plt.xlabel('Strict Gridlock Colorings')
    plt.ylabel('Probability of Consensus')
    plt.tight_layout()
    plt.savefig('Strict_gridlock_consensus.png', dpi=300)
    
    
    
    x_vals = np.array(strict_gridlock_colorings).reshape((-1,1))
    y_vals = np.array(SG_poly_compute_times)
    sgc_time_model = LinearRegression().fit(x_vals, y_vals)
    sgc_time_r_2 = sgc_time_model.score(x_vals, y_vals)
    print(f'R square for Strict Gridlock Coloring-SG Compute TIme is {sgc_time_r_2}')
    intercept = sgc_time_model.intercept_
    # print(intercept)
    slope = sgc_time_model.coef_[0]
    # print(slope)
    
    plt.subplots()
    plt.scatter(strict_gridlock_colorings, SG_poly_compute_times, alpha=0.5)
    plt.plot([min(strict_gridlock_colorings), max(strict_gridlock_colorings)], [intercept + slope * min(strict_gridlock_colorings), intercept + slope * max(strict_gridlock_colorings)])
    plt.xlabel('Strict Gridlock Colorings')
    plt.ylabel('Time to compute SG Polynomial')

    plt.subplots()
    plt.hist(SG_poly_compute_times)
    plt.xlabel('Time to compute SG Polynomial')




























