import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def legendre(x, deg: int):

    if deg < 0: return []

    else:

        L = [None] * (deg + 1)

        L[0] = np.ones_like(x) if isinstance(x, np.ndarray) else 1.0
        
        if deg >= 1: L[1] = x

        for k in range(2, deg + 1):
            L[k] = ((2 * k - 1) / k) * x * L[k - 1] - ((k - 1) / k) * L[k - 2]
    
        return L


def main() -> None:

    sns.set_style('darkgrid')
    
    x_vals = np.linspace(-1, 1, 1000)
    K = 5

    legendre_series = legendre(x_vals, K)

    plt.figure(figsize = (8, 8))
    plt.title('Legendre Polynomials')
    colours = ['black', 'red', 'green', 'blue', 'orange', 'purple']

    for k in range(K + 1):
        plt.plot(x_vals, legendre_series[k], color = colours[k], label = fr'$\mathcal{{L}}_{{{k}}}(x)$')

    plt.title(r'First Six Legendre Polynomials $\mathcal{L}_0(x)$ to $\mathcal{L}_5(x)$')
    plt.xlabel('$x$')
    plt.ylabel(r'$\mathcal{L}_k(x)$')
    plt.axhline(0, color = 'black', linewidth = 0.8, linestyle = '--')
    plt.axvline(0, color = 'black', linewidth = 0.8, linestyle = '--')
    plt.xlim([-1, 1])
    plt.ylim([-1.1, 1.1])
    plt.legend(loc = 'lower right', frameon = True, facecolor = 'white', edgecolor = 'none')
    plt.tight_layout()
    plt.show()



if __name__ == '__main__': main()






