import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import linprog as lpp
from itertools import combinations_with_replacement as combo


def generateData(r, thk, sep, xoff, n):

    rin = r
    rout = r + thk

    def generateSemiCircle(top):
        radii = np.sqrt(np.random.uniform(rin ** 2, rout ** 2, n))
        angles = np.random.uniform(0, np.pi, n) if top else np.random.uniform(np.pi, np.pi * 2, n)

        x = radii * np.cos(angles)
        y = radii * np.sin(angles)

        if top:
            x -= xoff
            y += sep
        else:
            x += xoff
            y -= sep

        return np.column_stack((x, y))
    
    plus = generateSemiCircle(top = True)
    minus = generateSemiCircle(top = False)

    x = np.vstack((plus, minus))
    y = np.hstack((np.ones(n), -np.ones(n)))

    return x, y


def polynomialFeatureTransform(x, deg):

    if deg == 1: return x
        
    nSamples, nFeatures = x.shape
    combos = [combo(range(nFeatures), d) for d in range(1, deg + 1)]
    nOutputFeatures = sum([len(list(c)) for c in combos])

    X = np.zeros((nSamples, nOutputFeatures))

    col = 0
    for d in range(1, deg + 1):

        for comb in combo(range(nFeatures), d):

            X[:, col] = np.prod(x[:, comb], axis = 1)
            col += 1

    return X


def linearProgramming(x, y):

    x = np.hstack((np.ones((x.shape[0], 1)), x))
    N, d_vc = x.shape

    c = np.concatenate([np.zeros(d_vc), np.ones(N)])

    A_ub = np.hstack((-y[:, np.newaxis] * x, -np.eye(N)))
    b_ub = -np.ones(N)

    bounds = [(None, None)] * d_vc + [(0, None)] * N

    res = lpp(c, A_ub = A_ub, b_ub = b_ub, bounds = bounds, method = 'highs')

    return res.x[:d_vc] if res.success and res.x is not None else np.zeros(d_vc) # w


def linearRegression(x, y):

    x = np.hstack((np.ones((x.shape[0], 1)), x))
    w = np.linalg.pinv(x.T @ x) @ x.T @ y

    return w


def plotResults(x, y, wLP, wLR, deg = 1, title = 'Classifier Comparison'):

    plt.figure(figsize = (10, 8))
    sns.set_style('darkgrid')

    sns.scatterplot(
        x = x[:, 0], y = x[:, 1], hue = y, style = y,
        palette = {1: 'dodgerblue', -1: 'crimson'},
        markers = {1: 'o', -1: 'X'}, s = 80, edgecolor = 'w', linewidth = 1.2
    )

    x_min, x_max = np.min(x[:, 0]) - 2, np.max(x[:, 0]) + 2
    y_min, y_max = np.min(x[:, 1]) - 2, np.max(x[:, 1]) + 2
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500), np.linspace(y_min, y_max, 500))
    
    grid_pts = np.c_[xx.ravel(), yy.ravel()]
    grid_trans = polynomialFeatureTransform(grid_pts, deg)

    z_lp = wLP[0] + grid_trans @ wLP[1:]
    z_lp = z_lp.reshape(xx.shape)

    z_lr = wLR[0] + grid_trans @ wLR[1:]
    z_lr = z_lr.reshape(xx.shape)

    plt.contour(xx, yy, z_lp, levels = [0], colors = 'purple', linewidths = 2.5)
    plt.contour(xx, yy, z_lr, levels = [0], colors = 'magenta', linewidths = 2.5)

    plt.plot([], [], color = 'purple', linewidth = 2.5, label = 'Linear Programming')
    plt.plot([], [], color = 'magenta', linewidth = 2.5, label = 'Linear Regression')

    plt.title(title, fontsize=14)
    plt.xlabel('$x_1$')
    plt.ylabel('$x_2$')
    plt.axis('equal')
    plt.legend(loc = 'best')
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def main() -> None:

    x_sep, y_sep = generateData(r = 10, thk = 5, sep = 5, xoff = 6, n = 2000)
    
    wLP_sep_lin = linearProgramming(x_sep, y_sep)
    wLR_sep_lin = linearRegression(x_sep, y_sep)
    plotResults(x_sep, y_sep, wLP_sep_lin, wLR_sep_lin, deg = 1, title = 'Separable Linear')
    
    x_sep_poly = polynomialFeatureTransform(x_sep, deg = 3)
    wLP_sep_poly = linearProgramming(x_sep_poly, y_sep)
    wLR_sep_poly = linearRegression(x_sep_poly, y_sep)
    plotResults(x_sep, y_sep, wLP_sep_poly, wLR_sep_poly, deg = 3, title = 'Separable 3rd Order Polynomial')


    x_non, y_non = generateData(r = 10, thk = 5, sep = -5, xoff = 6, n = 2000)
    
    wLP_non_lin = linearProgramming(x_non, y_non)
    wLR_non_lin = linearRegression(x_non, y_non)
    plotResults(x_non, y_non, wLP_non_lin, wLR_non_lin, deg = 1, title = 'Non-Separable Linear')
    
    x_non_poly = polynomialFeatureTransform(x_non, deg = 3)
    wLP_non_poly = linearProgramming(x_non_poly, y_non)
    wLR_non_poly = linearRegression(x_non_poly, y_non)
    plotResults(x_non, y_non, wLP_non_poly, wLR_non_poly, deg = 3, title = 'Non-Separable 3rd Order Polynomial')


if __name__ == '__main__': main()



