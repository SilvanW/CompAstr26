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


def advection_step_euler(
    u_t: float, u_x1: float, u_x: float, a: float, delta_t: float, delta_x: float
):
    u_t1 = u_t - ((a * delta_t) / delta_x) * (u_x - u_x1)
    return u_t1


def simulate(
    initial_condition: list[float],
    a: float,
    delta_t: float,
    delta_x: float,
    N: int,
    plot_steps: list[int],
):
    distribution = initial_condition.copy()
    snapshots = {0: distribution.copy()}

    for timestep in range(1, N + 1):
        new_distribution = distribution.copy()

        for index, value in enumerate(distribution):
            new_distribution[index] = advection_step_euler(
                u_t=value,
                u_x1=distribution[(index - 1) % len(distribution)],
                u_x=value,
                a=a,
                delta_t=delta_t,
                delta_x=delta_x,
            )

        distribution = new_distribution

        if timestep in plot_steps:
            snapshots[timestep] = distribution.copy()

    return snapshots


def main():
    delta_x = 1 / N
    delta_t = get_timestep_from_cfl(delta_x=delta_x, advection_velocity=v_0)

    x = [i * delta_x for i in range(N)]
    step_condition = [create_step_function(x=xi) for xi in x]
    gaussian_condition = [create_gaussian(x=xi) for xi in x]

    # One roundtrip means advecting across the whole domain, t = 1 / v_0
    steps_per_roundtrip = round(1 / (v_0 * delta_t))
    roundtrips = [1, 5, 10]
    plot_steps = {rt: rt * steps_per_roundtrip for rt in roundtrips}

    snapshots = simulate(
        initial_condition=step_condition,
        a=v_0,
        delta_t=delta_t,
        delta_x=delta_x,
        N=max(plot_steps.values()),
        plot_steps=list(plot_steps.values()),
    )

    gaussian_snapshots = simulate(
        initial_condition=gaussian_condition,
        a=v_0,
        delta_t=delta_t,
        delta_x=delta_x,
        N=max(plot_steps.values()),
        plot_steps=list(plot_steps.values()),
    )

    # First figure: step function after each roundtrip
    _, ax3 = plt.subplots(figsize=(10, 4))

    ax3.plot(x, step_condition, label="Initial condition", linestyle="--")
    for roundtrip, timestep in plot_steps.items():
        ax3.plot(x, snapshots[timestep], label=f"{roundtrip} roundtrip(s)")

    ax3.set_title("Step function - advection over multiple roundtrips")
    ax3.set_xlabel("x")
    ax3.set_ylabel("u")
    ax3.grid()
    ax3.legend()

    # Second figure: gaussian after each roundtrip
    _, ax4 = plt.subplots(figsize=(10, 4))

    ax4.plot(x, gaussian_condition, label="Initial condition", linestyle="--")
    for roundtrip, timestep in plot_steps.items():
        ax4.plot(x, gaussian_snapshots[timestep], label=f"{roundtrip} roundtrip(s)")

    ax4.set_title("Gaussian - advection over multiple roundtrips")
    ax4.set_xlabel("x")
    ax4.set_ylabel("u")
    ax4.grid()
    ax4.legend()

    plt.show()


if __name__ == "__main__":
    main()
