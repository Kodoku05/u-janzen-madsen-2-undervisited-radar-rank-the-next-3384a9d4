import json
import math
import os
from pathlib import Path
from statistics import mean, median


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def fit(values):
    y = [math.log(x + 5) for x in values]
    n = len(y)
    center = (n - 1) / 2
    avg = mean(y)
    xx = sum((i - center) ** 2 for i in range(n))
    slope = sum((i - center) * (v - avg) for i, v in enumerate(y)) / max(xx, 1)
    total = sum((v - avg) ** 2 for v in y)
    r2 = clamp(slope * slope * xx / max(total, 1e-9), 0, 1)
    return slope, r2, max(0, math.exp(avg + slope * center) - 5)


def forecast(game, drift):
    visits = game['visits']
    values = [max(0, float(x)) for x in game['daily_visits']]
    minimum = min(max(1, game.get('days_since_release', len(values))), len(values))
    while len(values) > minimum and values[0] == 0:
        values.pop(0)
    n = len(values)
    stay = 1 / (1 + math.exp(-clamp((game.get('favorites', 0) / max(1, visits) - .055) * 22
                                  + (game.get('avg_session_min', 14) - 14) * .14, -30, 30)))
    gp = math.log(drift) / 7
    peak = max(values)
    pos = values.index(peak)
    if n >= 6 and peak >= max(400, 5 * median(values)) and pos >= n - 8:
        base = median(values[:pos] or values)
        final = visits + sum(base * math.exp(gp * t) + max(0, values[-1] - base) * .55 ** t
                             for t in range(1, 31))
        sigma = .65
    else:
        full, r2, level = fit(values)
        recent, _, _ = fit(values[-10:])
        short, _, _ = fit(values[-5:])
        slope = .5 * full + .3 * recent + .2 * short
        level = .55 * level + .45 * mean(values[-3:])
        weekf = clamp((drift - .72) / .45, .35, 1.15)
        if n <= 4:
            prior = .015 + .085 * stay + .30 * max(0, drift - .92)
            growth = .22 * slope + .78 * prior
            rho = .88 + .08 * stay * weekf
            sigma = .72
        else:
            growth = clamp(slope * (.45 + .55 * r2), -.04, .30)
            rho = min(.995, .86 + .10 * stay * weekf + .02 * (r2 > .85))
            sigma = .45 + .30 * (1 - r2)
        final = visits
        for t in range(30):
            level *= math.exp(gp + (growth - gp) * rho ** t)
            final += level
    probability = .5 * (1 + math.erf((math.log(max(1, final)) - math.log(100000)) / sigma / math.sqrt(2)))
    if n <= 4:
        probability *= .4
    return probability, final, game['id']


def rank(snapshot):
    games = snapshot['games']
    ratios = []
    for g in games:
        v = g['daily_visits']
        half = len(v) // 2
        if g['visits'] >= 25000 and half and sum(v[:half]):
            ratios.append(sum(v[-half:]) / sum(v[:half]))
    drift = clamp(median(ratios) if ratios else 1, .5, 1.6)
    predictions = sorted((forecast(g, drift) for g in games if g['visits'] < 25000),
                         key=lambda x: (-x[0], -x[1], x[2]))
    if not predictions or (drift < .90 and not (predictions[0][0] >= .85
                           and sum(p[0] >= .6 for p in predictions) >= 2)):
        return []
    expected = min(10, round(sum(p[0] for p in predictions)))
    discounts = [1 / math.log2(i + 2) for i in range(10)]
    best = math.prod(1 - p[0] for p in predictions[:30])
    count = 0
    earned = 0
    for k, p in enumerate(predictions[:10], 1):
        earned += p[0] * discounts[k - 1]
        score = earned / sum(discounts[:max(k, expected)])
        if score > best:
            best, count = score, k
    return [p[2] for p in predictions[:count]]


def main():
    output = Path(os.environ.get('MAKEFUN_OUTPUT_DIR', '/output'))
    output.mkdir(parents=True, exist_ok=True)
    for source in sorted(Path(os.environ.get('MAKEFUN_INPUT_DIR', '/input')).glob('*.in')):
        try:
            picks = rank(json.loads(source.read_text(encoding='utf-8-sig')))
            picks = list(dict.fromkeys(picks))[:10]
        except Exception:
            picks = []
        (output / (source.stem + '.out')).write_text(json.dumps({'ranked': picks}, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
