from optimizers import EvolutionaryOptimizer
from vizualize import visualize_best_candidate


def main():
    max_generations = 20
    population_size = 10
    min_jump_height = 0.2

    optimizer = EvolutionaryOptimizer(
        population_size=population_size,
        elite_count=3,
        mutation_rate=0.30,
        random_seed=42,
        contact_weight=0.02,
        min_jump_height=min_jump_height,
    )

    best, history = optimizer.optimize(max_generations=max_generations)

    best_candidate = best["candidate"]
    best_motor = best["motor"]
    best_metrics = best["metrics"]

    print("\n=== BEST RESULT ===")
    print(f"motor:         {best_motor.name}")
    print(f"rated torque:  {best_motor.rated_torque_nm:.2f} Nm")

    print(f"x:             {best_candidate.x:.2f} m")
    print(f"L1:            {best_candidate.L1:.2f} m")
    print(f"L2:            {best_candidate.L2:.2f} m")

    # print(f"tau_push:      {best_candidate.tau_push:.2f} Nm")
    # print(f"omega_limit:   {best_candidate.omega_limit_rad_s:.2f} rad/s")

    print(f"jump height:   {best_metrics['jump_height']:.3f} m")
    print(f"energy:        {best_metrics['energy']:.3e}")
    print(f"landing force: {best_metrics['landing_force']:.3f}")
    print(f"score:         {best['score']:.3f}")

    visualize_best_candidate(best, sim_time=1.2)


if __name__ == "__main__":
    main()