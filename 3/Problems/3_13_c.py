import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import linprog as lpp


def generate_data(N, sigma):

    x = np.random.uniform(0, 1, N)
    epsilon = np.random.normal(0, 1, N)
    y = x**2 + sigma * epsilon

    return x, y


def linear_regression(x, y, a_val=0.1):
    N = len(x)
    
    x_plus = x.copy()
    y_plus = y + a_val
    
    x_minus = x.copy()
    y_minus = y - a_val
    
    Z_plus = np.column_stack((np.ones(N), x_plus, y_plus))
    Z_minus = np.column_stack((np.ones(N), x_minus, y_minus))
    
    Z_class = np.vstack((Z_plus, Z_minus))
    y_class = np.hstack((np.ones(N), -np.ones(N)))
    
    M = 2 * N
    num_weights = 3 # w_class0, w_class1, w_class2
    
    c = np.concatenate([np.zeros(num_weights), np.ones(M)])
    
    A_ub = np.hstack((-y_class[:, np.newaxis] * Z_class, -np.eye(M)))
    b_ub = -np.ones(M)
    
    bounds = [(None, None)] * num_weights + [(0, None)] * M
    
    res = lpp(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    
    if res.success:

        w_class = res.x[:num_weights]
        w0_reg = -w_class[0] / w_class[2]
        w1_reg = -w_class[1] / w_class[2]
        return np.array([w0_reg, w1_reg]), Z_plus, Z_minus

    else:
        raise ValueError('Linear Programming optimization failed to converge.')


def solve_analytic_ols(x, y):

    X = np.column_stack((np.ones(len(x)), x))
    w_ols = np.linalg.pinv(X.T @ X) @ X.T @ y
    return w_ols


def main() -> None:

    sns.set_style('darkgrid')
    
    x, y = generate_data(N = 50, sigma = 0.1)
    
    w_lp, Z_plus, Z_minus = linear_regression(x, y, a_val = 0.1)
    w_ols = solve_analytic_ols(x, y)
    
    plt.figure(figsize = (11, 7))
    
    Z_all = np.vstack((Z_plus, Z_minus))
    y_all = np.hstack((np.ones(len(Z_plus)), -np.ones(len(Z_minus))))

    sns.scatterplot(
        x = Z_all[:, 1], y = Z_all[:, 2], hue = y_all, style = y_all,
        palette = {1: 'dodgerblue', -1: 'crimson'},
        markers = {1: 'o', -1: 'X'}, s = 100, edgecolor = 'w', linewidth = 1.5
    )

    x_grid = np.linspace(0, 1, 100)
    y_lp = w_lp[0] + w_lp[1] * x_grid
    y_ols = w_ols[0] + w_ols[1] * x_grid
    
    plt.plot(x_grid, y_lp, color = 'purple', linewidth = 2, label = 'LP Fit')
    plt.plot(x_grid, y_ols, color = 'orange', linewidth = 2, linestyle = '--', label = 'Analytic Pseudoïnverse Fit')
    
    plt.title('Linear Regression via Classification Reduction', fontsize=14)
    plt.xlabel('x', fontsize = 12)
    plt.ylabel('y', fontsize = 12)
    plt.legend(frameon = True, facecolor = 'white', edgecolor = 'none')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__': main()



