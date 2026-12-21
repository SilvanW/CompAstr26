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


# Apparently this is euler when both u_x and u_x1 take the same step
def advection_step_rk2(
    u_t: float, u_x1: float, u_x: float, a: float, delta_t: float, delta_x: float
):
    def f(u_x, u_x1, delta_x, a):
        # The function that is to be integrated
        return -a * (u_x - u_x1) / delta_x

    k_1 = f(u_x, u_x1, delta_x, a)
    k_2 = f(u_x + delta_t * k_1, u_x1 + delta_t * k_1, delta_x, a)

    return u_t + delta_t * (k_1 + k_2) / 2


def simulate(
    initial_condition: list[float],
    a: float,
    delta_t: float,
    delta_x: float,
    N: int,
    plot_steps: list[int],
    advection_step_func=advection_step_euler,
):
    distribution = initial_condition.copy()
    snapshots = {0: distribution.copy()}

    for timestep in range(1, N + 1):
        new_distribution = distribution.copy()

        for index, value in enumerate(distribution):
            new_distribution[index] = advection_step_func(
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

    # One roundtrip means advecting across the whole domain, t = 1 / v_0
    steps_per_roundtrip = round(1 / (v_0 * delta_t))
    roundtrips = [1, 5, 10]
    plot_steps = {rt: rt * steps_per_roundtrip for rt in roundtrips}

    shapes = {
        "Step function": [create_step_function(x=xi) for xi in x],
        "Gaussian": [create_gaussian(x=xi) for xi in x],
    }

    for name, condition in shapes.items():
        euler_snapshots = simulate(
            initial_condition=condition,
            a=v_0,
            delta_t=delta_t,
            delta_x=delta_x,
            N=max(plot_steps.values()),
            plot_steps=list(plot_steps.values()),
            advection_step_func=advection_step_euler,
        )

        rk2_snapshots = simulate(
            initial_condition=condition,
            a=v_0,
            delta_t=delta_t,
            delta_x=delta_x,
            N=max(plot_steps.values()),
            plot_steps=list(plot_steps.values()),
            advection_step_func=advection_step_rk2,
        )

        # One figure per shape, Euler and RK2 next to each other
        fig, (ax_euler, ax_rk2) = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

        ax_euler.plot(x, condition, label="Initial condition", linestyle="--")
        for roundtrip, timestep in plot_steps.items():
            ax_euler.plot(
                x, euler_snapshots[timestep], label=f"{roundtrip} roundtrip(s)"
            )
        ax_euler.set_title(f"{name} - Euler")
        ax_euler.set_xlabel("x")
        ax_euler.set_ylabel("u")
        ax_euler.grid()
        ax_euler.legend()

        ax_rk2.plot(x, condition, label="Initial condition", linestyle="--")
        for roundtrip, timestep in plot_steps.items():
            ax_rk2.plot(x, rk2_snapshots[timestep], label=f"{roundtrip} roundtrip(s)")
        ax_rk2.set_title(f"{name} - RK2")
        ax_rk2.set_xlabel("x")
        ax_rk2.grid()
        ax_rk2.legend()

        fig.suptitle(f"{name} - Euler vs RK2")

    plt.show()


if __name__ == "__main__":
    main()
