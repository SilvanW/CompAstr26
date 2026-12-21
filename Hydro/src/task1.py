"""
Step 1: Advection with first order differencing
Step 2: Advection with second order finite volume (MUSCL)
"""

from math import exp

import matplotlib.pyplot as plt

N = 100
v_0 = 1


def create_step_function(x: float) -> float:
    if 0.4 < x < 0.6:
        return 2

    return 1


def create_gaussian(x: float, sigma=0.1) -> float:
    return 1 + exp(-((x - 0.5) ** 2) / sigma**2)


def get_timestep_from_cfl(delta_x: float, advection_velocity: float) -> float:
    # Based on Hydro Project PDF
    return delta_x / 2 * advection_velocity


def main():
    delta_x = get_timestep_from_cfl(0.1, 1)
    print(f"{delta_x=}")

    x = [i / N for i in range(N + 1)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(x, [create_step_function(xi) for xi in x])
    ax1.set_title("Step function")

    ax2.plot(x, [create_gaussian(xi) for xi in x])
    ax2.set_title("Gaussian")

    fig.suptitle(f"N = {N} steps")
    plt.show()


if __name__ == "__main__":
    main()
