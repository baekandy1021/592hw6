import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import product as cart_product


def oful_ball(d, n, theta_star, lam=1.0, delta=0.05):

    S = np.linalg.norm(theta_star)
    optimal_reward = S
    

    
    lambda_inv = (1.0 / lam) * np.eye(d)
    
    
    b_vec = np.zeros(d)       
    theta_hat = np.zeros(d)   
    
    cumulative_regret = np.zeros(n)
    cum_reg = 0.0
    
    for t in range(n):
        log_det_ratio = d * np.log(1.0 + t / (d * lam))
        sqrt_beta = (np.sqrt(lam) * S
                     + np.sqrt(2.0 * np.log(1.0 / delta) + log_det_ratio))
        

        th_norm = np.linalg.norm(theta_hat)
        if th_norm > 1e-10:
            a = theta_hat / th_norm
        else:
            a = np.zeros(d)
            a[0] = 1.0
        
        for _ in range(20):
            linv_a = lambda_inv @ a
            a_linv_norm = np.sqrt(a @ linv_a)
            if a_linv_norm < 1e-15:
                break


            grad = theta_hat + sqrt_beta * linv_a / a_linv_norm
            gn = np.linalg.norm(grad)

            if gn < 1e-15:
                break
            a = grad / gn
        
        at = a
        

        expected_reward = at @ theta_star
        rt = expected_reward + np.random.randn()  
        

        cum_reg += optimal_reward - expected_reward
        cumulative_regret[t] = cum_reg
        

        linv_at = lambda_inv @ at
        lambda_inv -= np.outer(linv_at, linv_at) / (1.0 + at @ linv_at)


        b_vec += rt * at
        theta_hat = lambda_inv @ b_vec
    
    return cumulative_regret



def oful_finite(actions, n, theta_star, lam=1.0, delta=0.05):

    d = actions.shape[1]
    S = np.linalg.norm(theta_star)
    L = np.max(np.linalg.norm(actions, axis=1))
    

    rewards_true = actions @ theta_star
    optimal_reward = np.max(rewards_true)
    
    lambda_inv = (1.0 / lam) * np.eye(d)
    b_vec = np.zeros(d)
    theta_hat = np.zeros(d)
    
    cumulative_regret = np.zeros(n)
    cum_reg = 0.0
    
    for t in range(n):

        log_det_ratio = d * np.log(1.0 + t * L**2 / (d * lam))
        sqrt_beta = (np.sqrt(lam) * S
                     + np.sqrt(2.0 * np.log(1.0 / delta) + log_det_ratio))
        

        linv_actions = actions @ lambda_inv          
        a_linv_norms = np.sqrt(np.sum(linv_actions * actions, axis=1))  
        ucb_vals = actions @ theta_hat + sqrt_beta * a_linv_norms      
        
        arm = np.argmax(ucb_vals)
        at = actions[arm]
        
        expected_reward = at @ theta_star
        rt = expected_reward + np.random.randn()
        

        cum_reg += optimal_reward - expected_reward
        cumulative_regret[t] = cum_reg
        

        linv_at = lambda_inv @ at
        lambda_inv -= np.outer(linv_at, linv_at) / (1.0 + at @ linv_at)
        b_vec += rt * at
        theta_hat = lambda_inv @ b_vec
    
    return cumulative_regret


def ucb1(K, n, mean_rewards):

    counts = np.zeros(K)
    sum_rewards = np.zeros(K)
    cumulative_regret = np.zeros(n)
    cum_reg = 0.0
    optimal_reward = np.max(mean_rewards)
    
    for t in range(n):
        if t < K:

            arm = t
        else:

            emp_means = sum_rewards / counts
            ucb_values = emp_means + np.sqrt(2.0 * np.log(t + 1) / counts)
            arm = np.argmax(ucb_values)
        

        reward = mean_rewards[arm] + np.random.randn()
        counts[arm] += 1
        sum_rewards[arm] += reward
        

        cum_reg += optimal_reward - mean_rewards[arm]
        cumulative_regret[t] = cum_reg
    
    return cumulative_regret


def run_experiment_1():
    print("=" * 60)
    print("Experiment 1:")
    print("=" * 60)
    
    n = 100000     
    num_runs = 3   
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    for idx, d in enumerate([5, 10]):
        print(f"\n  d = {d}, n = {n}, runs = {num_runs}")
        

        rng = np.random.RandomState(42 + d)
        theta_star = rng.randn(d)
        theta_star = theta_star / np.linalg.norm(theta_star)
        print(f"  theta_star norm = {np.linalg.norm(theta_star):.4f}")
        
        all_regrets = []
        for run in range(num_runs):
            print(f"    Run {run + 1}/{num_runs}...")
            np.random.seed(run * 100 + d)
            regret = oful_ball(d, n, theta_star, lam=1.0, delta=0.05)
            all_regrets.append(regret)
        
        avg_regret = np.mean(all_regrets, axis=0)
        std_regret = np.std(all_regrets, axis=0)
        t_axis = np.arange(1, n + 1)
        

        axes[0, idx].plot(t_axis, avg_regret, color='blue', linewidth=1.5,
                          label='OFUL Regret')
        axes[0, idx].fill_between(t_axis,
                                  np.maximum(avg_regret - std_regret, 0),
                                  avg_regret + std_regret,
                                  alpha=0.2, color='blue')
        

        c_sqrt = avg_regret[n // 2] / np.sqrt(n // 2)
        axes[0, idx].plot(t_axis, c_sqrt * np.sqrt(t_axis), '--', color='red',
                          linewidth=1.0, alpha=0.7, label=r'$O(\sqrt{n})$ reference')
        
        axes[0, idx].set_xlabel('Time (t)', fontsize=12)
        axes[0, idx].set_ylabel('Cumulative Regret', fontsize=12)
        axes[0, idx].set_title(
            f'OFUL on $\\mathcal{{B}}_{{{d}}}(0,1)$, $d={d}$', fontsize=13)
        axes[0, idx].legend(fontsize=10)
        axes[0, idx].grid(True, alpha=0.3)
        

        avg_per_round = avg_regret / t_axis
        axes[1, idx].plot(t_axis[100:], avg_per_round[100:], color='blue',
                          linewidth=1.0, label=r'Regret$/t$ (avg regret per round)')
        axes[1, idx].set_xlabel('Time (t)', fontsize=12)
        axes[1, idx].set_ylabel(r'Regret$/t$', fontsize=12)
        axes[1, idx].set_title(
            f'Average regret per round, $d={d}$ (converges to 0)', fontsize=13)
        axes[1, idx].legend(fontsize=10)
        axes[1, idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('experiment1_ball.png', dpi=150, bbox_inches='tight')
    plt.close()




def run_experiment_2():
    print("\n" + "=" * 60)
    print("Experiment 2")
    print("=" * 60)
    
    d = 5
    n = 20000
    num_runs = 5
    

    all_actions = np.array(list(cart_product([-1, 1], repeat=d)), dtype=float)
    K = len(all_actions)  
    

    rng = np.random.RandomState(999)
    theta_star = rng.randn(d)
    theta_star = 0.2 * theta_star / np.linalg.norm(theta_star)
    

    mean_rewards = all_actions @ theta_star
    
    print(f"\n  d = {d}, K = {K} arms, n = {n}, runs = {num_runs}")
    print(f"  theta_star = {np.round(theta_star, 4)}")
    print(f"  Best arm reward:  {np.max(mean_rewards):.4f}")
    print(f"  Worst arm reward: {np.min(mean_rewards):.4f}")
    

    all_oful = []
    for run in range(num_runs):
        print(f"    OFUL run {run + 1}/{num_runs}...")
        np.random.seed(run * 300)
        regret = oful_finite(all_actions, n, theta_star, lam=1.0, delta=0.05)
        all_oful.append(regret)
    
    avg_oful = np.mean(all_oful, axis=0)
    std_oful = np.std(all_oful, axis=0)
    

    all_ucb = []
    for run in range(num_runs):
        print(f"    UCB1 run {run + 1}/{num_runs}...")
        np.random.seed(run * 300)
        regret = ucb1(K, n, mean_rewards)
        all_ucb.append(regret)
    
    avg_ucb = np.mean(all_ucb, axis=0)
    std_ucb = np.std(all_ucb, axis=0)
    

    t_axis = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(t_axis, avg_oful, color='blue', linewidth=1.5,
            label='OFUL (Linear Bandits)')
    ax.fill_between(t_axis,
                     np.maximum(avg_oful - std_oful, 0),
                     avg_oful + std_oful,
                     alpha=0.15, color='blue')
    
    ax.plot(t_axis, avg_ucb, color='orange', linewidth=1.5,
            label='UCB1 (MAB)')
    ax.fill_between(t_axis,
                     np.maximum(avg_ucb - std_ucb, 0),
                     avg_ucb + std_ucb,
                     alpha=0.15, color='orange')
    

    c = max(avg_oful[-1], avg_ucb[-1]) / np.sqrt(n)
    ax.plot(t_axis, c * np.sqrt(t_axis), '--', color='gray',
            linewidth=1.0, alpha=0.5, label=r'$O(\sqrt{n})$ reference')
    
    ax.set_xlabel('Time (t)', fontsize=12)
    ax.set_ylabel('Cumulative Regret', fontsize=12)
    ax.set_title(r'OFUL vs UCB1 on $\{-1,1\}^5$ ($K=32$ arms)', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('experiment2_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()




if __name__ == "__main__":
    run_experiment_1()
    run_experiment_2()