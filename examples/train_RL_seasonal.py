"""서울/덴버 bestest_air SAC 학습. 저장소 루트에서 python -m examples.train_RL_seasonal 실행."""

from contextlib import ExitStack
from pathlib import Path
import random

import numpy as np
import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from boptestGymEnv import (
    BoptestGymEnv, NormalizedActionWrapper, NormalizedObservationWrapper,
    SaveAndTestCallback,
)
from examples.test_and_plot import test_agent_air


# 터미널 하나에서 한 도시·실험·계절을 실행하고, 지정한 seed를 순서대로 학습한다.
CITY = "seoul"                     # "seoul", "denver". 해당 도시 FMU는 BOPTEST에 별도로 배포한다.
SEASON = "win"                     # "all", "sum", "win"
TEST_NO = 8                        # 5: 도시별 PI 가중치, 6: 16, 7: 8, 8: 26
SEEDS = [123456, 199580, 173827, 101291, 362507]
TRAINING_STEPS = 300_000
SAVE_FREQ = 1_000
TEST_FINAL_MODEL = True            # 학습 직후 최종 모델을 다섯 기간에서 평가
BOPTEST_URL = "http://127.0.0.1"
AGENTS_DIR = Path(__file__).resolve().parent / "agents2"

DAY = 86400
# 1월 1일 = day 0. 순서: peak heat, typical heat, peak cool, typical cool, mix.
REFERENCE_DAYS = {
    "seoul": (24, 95, 261, 175, 327),
    "denver": (341, 322, 244, 188, 318),
}
# 에피소드가 겹치면 제외할 계절 밖 구간 [시작일, 종료일).
SEASON_EXCLUSIONS = {
    "seoul": {"all": (), "sum": ((0, 141), (272, 365)), "win": ((104, 337),)},
    "denver": {"all": (), "sum": ((0, 157), (257, 365)), "win": ((61, 322),)},
}
PI_WEIGHTS = {
    "seoul": {"all": 26, "sum": 13, "win": 109},
    "denver": {"all": 29, "sum": 13, "win": 76},
}
FIXED_WEIGHTS = {6: 16, 7: 8, 8: 26}

# Case D 학습 모델과 같은 순서 및 정규화 범위.
OBSERVATIONS = {
    "time": (0, 604800),
    "year_sin": (-1., 1.),
    "year_cos": (-1., 1.),
    "zon_reaTRooAir_y": (280., 310.),
    "TDryBul": (250., 315.),
    "HDirNor": (0., 1000.),
    "HGloHor": (0., 1200.),
    "PriceElectricPowerDynamic": (-0.4, 0.4),
    "LowerSetp[1]": (280., 310.),
    "UpperSetp[1]": (280., 310.),
}


class SeasonalTrainingEnv(BoptestGymEnv):
    def __init__(self, cost_weight, **kwargs):
        self.cost_weight = cost_weight
        super().__init__(**kwargs)

    def get_reward(self):
        kpis = self.get_kpis()
        objective = self.cost_weight * kpis["cost_tot"] + kpis["tdis_tot"]
        reward = self.objective_integrand - objective
        self.objective_integrand = objective
        return reward


def excluded_periods(city, season):
    # 기존 학습과 동일: 14일 평가 구간 중 기준일 주변 7일만 제외한다.
    days = [(d - 3, d + 4) for d in REFERENCE_DAYS[city]]
    days.extend(SEASON_EXCLUSIONS[city][season])
    return [(start * DAY, end * DAY) for start, end in days]


def new_run_dir(seed, weight):
    budget = f"{TRAINING_STEPS // 1000}k" if TRAINING_STEPS % 1000 == 0 else str(TRAINING_STEPS)
    tag = f"{TRAINING_STEPS:.0e}".replace("+", "")
    stem = f"SAC_D_{tag}_air_{CITY}_{SEASON}_34_{weight}-1_{seed}_{budget}_{TEST_NO}"
    stems = [stem]
    if CITY == "denver":
        stems.append(stem.replace("_air_denver_", "_air_denvor_"))
    for candidate in stems:
        for suffix in ("_log", "_logdir"):
            existing = AGENTS_DIR / (candidate + suffix)
            if existing.exists():
                raise FileExistsError(f"기존 학습 폴더가 있습니다: {existing}. 새 실행은 AGENTS_DIR를 분리하세요.")
    path = AGENTS_DIR / (stem + "_log")
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_episode_logs(run_dir, callback):
    rewards = np.asarray(callback.episode_rewards, dtype=float)
    starts = np.asarray(callback.episode_start_times, dtype=np.int64)
    if len(rewards) != len(starts):
        raise RuntimeError("에피소드 보상과 시작 시각의 개수가 다릅니다.")
    np.save(run_dir / "episode_rewards.npy", rewards)
    np.save(run_dir / "episode_start_times.npy", starts)
    dates = pd.Timestamp("2021-01-01") + pd.to_timedelta(starts, unit="s")
    pd.DataFrame({
        "episode": np.arange(1, len(rewards) + 1),
        "reward": rewards,
        "start_time_sec": starts,
        "start_day": starts // DAY,
        "start_datetime": dates,
        "start_month": dates.month,
        "start_date": dates.strftime("%m-%d"),
        "start_hour": dates.hour,
    }).to_csv(run_dir / "episode_rewards.csv", index=False)


def train_seed(seed, weight):
    random.seed(seed)
    run_dir = new_run_dir(seed, weight)
    print(f"{CITY} | test{TEST_NO} | {SEASON} | seed={seed} | cost:tdis={weight}:1 | {run_dir}",
          flush=True)
    with ExitStack() as cleanup:
        base = SeasonalTrainingEnv(
            cost_weight=weight, url=BOPTEST_URL, testcase="bestest_air",
            actions=["fcu_oveFan_u", "fcu_oveTSup_u"], observations=OBSERVATIONS,
            predictive_period=DAY, regressive_period=6 * 3600,
            scenario={"electricity_price": "dynamic"}, random_start_time=True,
            excluding_periods=excluded_periods(CITY, SEASON),
            max_episode_length=7 * DAY, warmup_period=DAY, step_period=900,
            render_episodes=False, log_dir=str(run_dir),
        )
        cleanup.callback(base.stop)
        normalized = NormalizedActionWrapper(NormalizedObservationWrapper(base))
        env = Monitor(normalized, filename=str(run_dir / "monitor.csv"))
        cleanup.callback(env.close)
        model = SAC(
            "MlpPolicy", env, verbose=1, gamma=0.99, seed=seed,
            learning_rate=5e-5, batch_size=96, ent_coef="auto",
            buffer_size=365 * 96, learning_starts=96, train_freq=1,
            tensorboard_log=str(run_dir),
        )
        callback = SaveAndTestCallback(env, check_freq=10**10, save_freq=SAVE_FREQ,
                                       log_dir=str(run_dir), test=False)
        logger = configure(str(run_dir), ["csv"])
        cleanup.callback(logger.close)
        model.set_logger(logger)
        model.learn(total_timesteps=TRAINING_STEPS, callback=callback)
        save_episode_logs(run_dir, callback)
        model.save(str(run_dir / "last_model"))

        if TEST_FINAL_MODEL:
            # 별도의 Monitor로 평가하여 학습용 monitor.csv를 보존한다.
            monitor_dir = run_dir / "evaluation" / "last_model"
            monitor_dir.mkdir(parents=True, exist_ok=True)
            evaluation = Monitor(normalized, filename=str(monitor_dir / "test.monitor.csv"))
            cleanup.callback(evaluation.close)
            for ref in REFERENCE_DAYS[CITY]:
                start_day = ref - 7
                _, _, rewards, kpis = test_agent_air(
                    evaluation, model, start_time=start_day * DAY,
                    episode_length=14 * DAY, warmup_period=7 * DAY,
                    log_dir=str(run_dir), model_name="last_model",
                    save_to_file=True, save_step_log=True, plot=False,
                )
                print(f"평가 시작일={start_day}  reward={sum(rewards):.3f}  KPIs={kpis}", flush=True)
    return run_dir


def main():
    if CITY not in PI_WEIGHTS or SEASON not in PI_WEIGHTS[CITY]:
        raise ValueError("CITY는 seoul/denver, SEASON은 all/sum/win 중에서 선택하세요.")
    if TEST_NO != 5 and TEST_NO not in FIXED_WEIGHTS:
        raise ValueError("TEST_NO는 5~8 중에서 선택하세요.")
    if not SEEDS or len(set(SEEDS)) != len(SEEDS):
        raise ValueError("중복 없이 하나 이상의 seed를 지정하세요.")
    if TRAINING_STEPS <= 0 or SAVE_FREQ <= 0:
        raise ValueError("TRAINING_STEPS와 SAVE_FREQ는 양수여야 합니다.")
    weight = PI_WEIGHTS[CITY][SEASON] if TEST_NO == 5 else FIXED_WEIGHTS[TEST_NO]
    for seed in SEEDS:
        train_seed(seed, weight)


if __name__ == "__main__":
    main()
