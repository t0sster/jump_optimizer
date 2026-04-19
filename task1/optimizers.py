import random
from dataclasses import dataclass

from motors import MOTORS
from jump import simulate_jump_once


def quantize_from_lower(value, lower, upper, step):
    n = round((value - lower) / step)
    quantized = lower + n * step
    if quantized < lower:
        quantized = lower
    if quantized > upper:
        quantized = upper
    return round(quantized, 5)


@dataclass
class Candidate:
    x: float
    L1: float
    L2: float
    motor_index: int
    tau_push: float
    omega_limit_rad_s: float


class EvolutionaryOptimizer:
    def __init__(
        self,
        population_size=12,
        elite_count=3,
        mutation_rate=0.25,
        random_seed=42,
        contact_weight=0.02,
        min_jump_height=0.10,
    ):
        self.population_size = population_size
        self.elite_count = elite_count
        self.mutation_rate = mutation_rate
        self.contact_weight = contact_weight
        self.min_jump_height = min_jump_height
        random.seed(random_seed)

        self.x_bounds = (0.08, 0.20)
        self.L_bounds = (0.10, 0.40)
        self.geom_step = 0.05

        self.omega_bounds = (5.0, 80.0)

    def _random_candidate(self):
        motor_index = random.randrange(len(MOTORS))
        motor = MOTORS[motor_index]

        x = quantize_from_lower(
            random.uniform(*self.x_bounds),
            self.x_bounds[0],
            self.x_bounds[1],
            self.geom_step,
        )
        L1 = quantize_from_lower(
            random.uniform(*self.L_bounds),
            self.L_bounds[0],
            self.L_bounds[1],
            self.geom_step,
        )
        L2 = quantize_from_lower(
            random.uniform(*self.L_bounds),
            self.L_bounds[0],
            self.L_bounds[1],
            self.geom_step,
        )

        tau_push = random.uniform(0.4 * motor.rated_torque_nm, motor.rated_torque_nm)
        omega_limit_rad_s = random.uniform(*self.omega_bounds)

        return Candidate(
            x=x,
            L1=L1,
            L2=L2,
            motor_index=motor_index,
            tau_push=tau_push,
            omega_limit_rad_s=omega_limit_rad_s,
        )

    def _mutate(self, cand):
        motor_index = cand.motor_index
        if random.random() < self.mutation_rate:
            motor_index = random.randrange(len(MOTORS))

        motor = MOTORS[motor_index]

        x = cand.x
        if random.random() < self.mutation_rate:
            x = quantize_from_lower(
                x + random.choice([-self.geom_step, self.geom_step]),
                self.x_bounds[0],
                self.x_bounds[1],
                self.geom_step,
            )

        L1 = cand.L1
        if random.random() < self.mutation_rate:
            L1 = quantize_from_lower(
                L1 + random.choice([-self.geom_step, self.geom_step]),
                self.L_bounds[0],
                self.L_bounds[1],
                self.geom_step,
            )

        L2 = cand.L2
        if random.random() < self.mutation_rate:
            L2 = quantize_from_lower(
                L2 + random.choice([-self.geom_step, self.geom_step]),
                self.L_bounds[0],
                self.L_bounds[1],
                self.geom_step,
            )

        tau_push = cand.tau_push
        if random.random() < self.mutation_rate:
            tau_push += random.uniform(-0.15, 0.15) * motor.rated_torque_nm
            tau_push = max(0.4 * motor.rated_torque_nm, min(motor.rated_torque_nm, tau_push))

        omega_limit_rad_s = cand.omega_limit_rad_s
        if random.random() < self.mutation_rate:
            omega_limit_rad_s += random.uniform(-10.0, 10.0)
            omega_limit_rad_s = max(self.omega_bounds[0], min(self.omega_bounds[1], omega_limit_rad_s))

        return Candidate(
            x=x,
            L1=L1,
            L2=L2,
            motor_index=motor_index,
            tau_push=tau_push,
            omega_limit_rad_s=omega_limit_rad_s,
        )

    def _crossover(self, p1, p2):
        child = Candidate(
            x=random.choice([p1.x, p2.x]),
            L1=random.choice([p1.L1, p2.L1]),
            L2=random.choice([p1.L2, p2.L2]),
            motor_index=random.choice([p1.motor_index, p2.motor_index]),
            tau_push=random.choice([p1.tau_push, p2.tau_push]),
            omega_limit_rad_s=random.choice([p1.omega_limit_rad_s, p2.omega_limit_rad_s]),
        )
        return self._mutate(child)

    def _score(self, metrics):
        if not metrics["valid"]:
            return 1e9
        return metrics["energy"] + self.contact_weight * metrics["landing_force"]

    def _evaluate_candidate(self, cand):
        motor = MOTORS[cand.motor_index]
        metrics = simulate_jump_once(
            x=cand.x,
            L1=cand.L1,
            L2=cand.L2,
            motor=motor,
            tau_push=cand.tau_push,
            omega_limit_rad_s=cand.omega_limit_rad_s,
            min_jump_height=self.min_jump_height,
        )
        score = self._score(metrics)
        return {
            "candidate": cand,
            "motor": motor,
            "score": score,
            "metrics": metrics,
        }

    def optimize(self, max_generations=10):
        population = [self._random_candidate() for _ in range(self.population_size)]
        history = []

        best_record = None

        for generation in range(max_generations):
            evaluated = [self._evaluate_candidate(c) for c in population]
            evaluated.sort(key=lambda item: item["score"])

            if best_record is None or evaluated[0]["score"] < best_record["score"]:
                best_record = evaluated[0]

            history.append({
                "generation": generation,
                "best_score": evaluated[0]["score"],
                "best_energy": evaluated[0]["metrics"]["energy"],
                "best_landing_force": evaluated[0]["metrics"]["landing_force"],
                "best_jump_height": evaluated[0]["metrics"]["jump_height"],
                "best_motor": evaluated[0]["motor"].name,
                "best_x": evaluated[0]["candidate"].x,
                "best_L1": evaluated[0]["candidate"].L1,
                "best_L2": evaluated[0]["candidate"].L2,
            })

            print(
                f"[gen {generation:02d}] "
                f"score={evaluated[0]['score']:.4f}  "
                f"E={evaluated[0]['metrics']['energy']:.6e}  "
                f"F_land={evaluated[0]['metrics']['landing_force']:.4f}  "
                f"H_jump={evaluated[0]['metrics']['jump_height']:.4f}  "
                f"motor={evaluated[0]['motor'].name}  "
                f"x={evaluated[0]['candidate'].x:.2f}  "
                f"L1={evaluated[0]['candidate'].L1:.2f}  "
                f"L2={evaluated[0]['candidate'].L2:.2f}  "
                f"tau={evaluated[0]['candidate'].tau_push:.2f}  "
                f"omega_lim={evaluated[0]['candidate'].omega_limit_rad_s:.2f}"
            )

            elites = [item["candidate"] for item in evaluated[:self.elite_count]]
            parents_pool = [item["candidate"] for item in evaluated[: max(2, self.population_size // 2)]]

            new_population = elites[:]
            while len(new_population) < self.population_size:
                p1 = random.choice(parents_pool)
                p2 = random.choice(parents_pool)
                child = self._crossover(p1, p2)
                new_population.append(child)

            population = new_population

        return best_record, history