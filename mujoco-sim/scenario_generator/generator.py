"""Pure configuration generation and validation. No stepping or rendering."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TYPES = ('clean', 'blood', 'smoke', 'mixed')
SPLITS = ('training', 'validation', 'testing')
# Count interval, peak mL/s, nominal U/s, relative power.
LEVELS = {
    'easy': ((1, 1), (0.045, 0.080), (0.65, 1.0), (0.55, 0.75)),
    'medium': ((1, 2), (0.085, 0.14), (1.0, 1.45), (0.7, 0.9)),
    'hard': ((2, 3), (0.145, 0.21), (1.45, 1.95), (0.82, 1.0)),
}
VERSION = 1


@dataclass(frozen=True)
class Options:
    kind: str = 'mixed'
    difficulty: str = 'medium'
    seconds: float = 15.0
    blood_count: int | None = None
    smoke_count: int | None = None
    blood_rate: float | None = None
    smoke_rate: float | None = None
    blood_organ: str | None = None
    smoke_organ: str | None = None
    split: str = 'training'
    level: int | None = None
    auto: bool = False


def number(x, low, high, name):
    if type(x) not in (float, int) or not low <= x <= high:
        raise ValueError(f'{name} 应在 {low} 和 {high} 之间。')
    return x


def tick(x):
    return round(float(x), 2)


def identify(cfg):
    """ID derives from the materialized configuration including all hand edits."""
    meta = cfg['scenario']
    meta.pop('id', None)
    raw = json.dumps(cfg, sort_keys=True, allow_nan=False, ensure_ascii=False)
    meta['id'] = f"scenario_{meta['seed']}_{sha256(raw.encode()).hexdigest()[:12]}"
    return cfg


def events(cfg):
    return cfg['blood']['sources'] + cfg['smoke']['events']


def generate(surface, tissue, seed, options=Options()):
    opt = options
    if type(seed) is not int or not 0 <= seed < 2**63 or opt.split not in SPLITS:
        raise ValueError('请使用有效的数据集分区和非负 63 位整数种子。')
    if opt.kind not in TYPES or opt.difficulty not in LEVELS or opt.level not in (None, 1, 2, 3, 4):
        raise ValueError('场景类型、难度或课程等级无效。')
    seconds = tick(number(opt.seconds, 4.0, 600.0, '仿真时长'))
    # Fixed-width components prevent a seed above 2**32 aliasing another split.
    sequence = np.random.SeedSequence([seed & 0xFFFFFFFF, seed >> 32, SPLITS.index(opt.split)])
    rng, spatial, physics = [np.random.default_rng(seq) for seq in sequence.spawn(3)]
    kind, difficulty = opt.kind, opt.difficulty
    if opt.level:
        kind = str(rng.choice(['blood', 'smoke'])) if opt.level <= 2 else 'mixed'
        difficulty = ('easy', 'medium', 'medium', 'hard')[opt.level - 1]
    counts, blood_rates, smoke_rates, powers = LEVELS[difficulty]

    def count(name, requested):
        if requested is not None and (type(requested) is not int or not 0 <= requested <= 3):
            raise ValueError('每种事件最多 3 个。')
        if kind not in (name, 'mixed'):
            if requested:
                raise ValueError('数量与场景类型冲突。')
            return 0
        if requested == 0:
            raise ValueError('选中的事件数量至少为 1。')
        if opt.level in (2, 3):
            return 2
        return requested or int(rng.integers(counts[0], counts[1] + 1))

    nb, ns = count('blood', opt.blood_count), count('smoke', opt.smoke_count)
    path = Path(tissue).expanduser().resolve()
    path = str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
    cfg = {
        'scenario': {
            'version': VERSION,
            'seed': seed,
            'split': opt.split,
            'type': kind,
            'difficulty': difficulty,
            'level': opt.level,
            'duration': seconds,
            'auto_suction': opt.auto,
            'physics_seed': int(physics.integers(2**63 - 1)),
        },
        'environment': {
            'tissue_model': path,
            'geometry_sha256': surface.version,
            'randomize_geometry': False,
            'coordinates': 'world_m',
        },
        'blood': {'sources': []},
        'smoke': {'events': [], 'wind_mm_s': rng.uniform([-10, -5], [10, 5]).round(3).tolist()},
    }
    # Separate slots give one moving electrode time to lift and change target.
    # Stagger the first blood loss and the first contact, including in easy mixed scenes.
    for i in range(nb):
        if opt.level == 3:
            start = seconds * (0.04 + 0.36 * i + rng.uniform(0, 0.04))
        else:
            span = {'easy': 0.26, 'medium': 0.53, 'hard': 0.68}[difficulty]
            start = seconds * (0.025 + span * (i + rng.uniform(0.05, 0.42)) / nb)
        duration = min(seconds * 0.91 - start, rng.uniform(0.32, 0.65) * seconds, 12.0)
        point = surface.sample(spatial, opt.blood_organ, events(cfg), difficulty)
        cfg['blood']['sources'].append(
            dict(
                id=f'blood_{i + 1:02}',
                **point,
                start_time=tick(start),
                duration=tick(duration),
                rate=opt.blood_rate
                if opt.blood_rate is not None
                else round(float(rng.uniform(*blood_rates)), 4),
                ramp=tick(min(duration * 0.48, rng.uniform(0.9, 1.7))),
                initial_blood_volume=round(float(rng.uniform(0.001, 0.012)), 4)
                if rng.random() < 0.35
                else 0.0,
            )
        )
    for i in range(ns):
        slot = seconds * 0.82 / ns
        start = seconds * 0.09 + slot * (i + rng.uniform(0.09, 0.26))
        if opt.level == 3:
            start = seconds * (0.21 + 0.36 * i + rng.uniform(0, 0.04))
        while any(abs(start - e['start_time']) < 0.08 for e in events(cfg)):
            start += 0.1
        # A start delayed by a blood event can shorten the preceding gap.
        # Reserve travel time on the *rounded* schedule, including for 4 s episodes.
        if i:
            prev = cfg['smoke']['events'][-1]
            prev['duration'] = min(prev['duration'], tick(tick(start) - prev['start_time'] - 0.12))
        duration = min(slot * rng.uniform(0.43, 0.66), seconds * 0.94 - start, 7.0)
        point = surface.sample(spatial, opt.smoke_organ, events(cfg), difficulty)
        cfg['smoke']['events'].append(
            dict(
                id=f'smoke_{i + 1:02}',
                **point,
                start_time=tick(start),
                duration=tick(duration),
                mode=str(rng.choice(['cut', 'coag'])),
                power=tick(rng.uniform(*powers)),
                emission_rate=opt.smoke_rate
                if opt.smoke_rate is not None
                else round(float(rng.uniform(*smoke_rates)), 4),
            )
        )
    return validate(cfg, surface)


def validate(cfg, surface):
    """Reject stale geometry, hand-edited floating positions, invalid ranges and double bookings."""
    try:
        _validate(cfg, surface)
        return identify(cfg)
    except (KeyError, IndexError, TypeError, OverflowError) as e:
        raise ValueError(f'配置缺少字段或类型无效 {e}') from e


def _validate(cfg, surface):
    meta, env = cfg['scenario'], cfg['environment']
    if meta['version'] != VERSION or meta['type'] not in TYPES or meta['difficulty'] not in LEVELS:
        raise ValueError('场景版本、类型或难度无效。')
    if (
        env['geometry_sha256'] != surface.version
        or env['randomize_geometry'] is not False
        or env['coordinates'] != 'world_m'
    ):
        raise ValueError('组织几何版本或坐标约定不一致，无法复现。')
    if (
        meta['split'] not in SPLITS
        or type(meta['auto_suction']) is not bool
        or meta['level'] not in (None, 1, 2, 3, 4)
    ):
        raise ValueError('分区、吸引开关或课程等级无效。')
    for key in ('seed', 'physics_seed'):
        if type(meta[key]) is not int or not 0 <= meta[key] < 2**63:
            raise ValueError('种子必须是非负 63 位整数。')
    seconds = number(meta['duration'], 4, 600, '时长')
    wind = cfg['smoke']['wind_mm_s']
    if not isinstance(wind, list) or len(wind) != 2:
        raise ValueError('需要两个水平气流分量。')
    for v in wind:
        number(v, -100, 100, '气流')
    if tick(seconds) != seconds:
        raise ValueError('时长精度为 0.01 秒。')
    used, positions = set(), []
    for name, sources in [('blood', cfg['blood']['sources']), ('smoke', cfg['smoke']['events'])]:
        if (
            type(sources) is not list
            or len(sources) > 3
            or bool(sources) != (meta['type'] in ('mixed', name))
        ):
            raise ValueError('事件数量与场景类型不一致，每种最多 3 个。')
        last_end = -1
        for i, e in enumerate(sources):
            if e['id'] != f'{name}_{i + 1:02}':
                raise ValueError('请按顺序设置事件编号。')
            start = number(e['start_time'], 0, seconds, '开始时间')
            duration = number(e['duration'], 0.1, seconds, '持续时间')
            if (
                start + duration > seconds + 1e-7
                or tick(start) != start
                or tick(duration) != duration
                or start in used
            ):
                raise ValueError('事件应错开启动，精度为 0.01 秒，且不能超出本轮时长。')
            used.add(start)
            if name == 'blood':
                number(e['rate'], 0.001, 0.5, '出血速率')
                number(e['initial_blood_volume'], 0, 0.05, '初始积血')
                number(e['ramp'], 0.05, duration, '渐增时间')
            else:
                if start < last_end + 0.12 - 1e-7 or e['mode'] not in ('cut', 'coag'):
                    raise ValueError('电刀仅支持 cut 或 coag，事件须按时间排序并至少间隔 0.12 秒。')
                last_end = start + duration
                number(e['power'], 0.01, 1.0, '相对功率')
                number(e['emission_rate'], 0.01, 4.0, '产烟速率')
            actual = surface.contact(e['organ'], e['face'], e['barycentric'])
            for field, value in actual.items():
                if e[field] != value and not (
                    isinstance(value, list)
                    and isinstance(e[field], list)
                    and np.shape(e[field]) == (3,)
                    and np.allclose(e[field], value, rtol=0, atol=1e-9)
                ):
                    raise ValueError(f"{e['id']} 的 {field} 与当前组织网格不一致。")
            xy = np.array(actual['position'][:2])
            if any(np.linalg.norm(xy - other) < 0.00199 for other in positions):
                raise ValueError('事件位置至少应相距 2 mm。')
            positions.append(xy)
