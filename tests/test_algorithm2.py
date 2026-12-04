"""Numerical checks of AdaNCFGD against the scalar update rule of Algorithm 2."""
import math
import unittest

import torch

from adancfgd.adancfgd import AdaNCFGD


def reference_step(xs, gs, m, v, alpha, lr, beta1, beta2, eps, epsilon):
    """Independent scalar reference for a coordinate of the optimizer."""
    k = len(xs)
    x = xs[-1]
    gamma = math.gamma(2 - alpha)
    g = gs[-1]
    d = (lr / gamma) ** (1 / alpha) if k == 1 else x - xs[-2]
    mode = 0
    if k <= 2:
        g1 = gs[0]
        m = (1 - beta1**2) * ((g1 > 0) - (g1 < 0))
        v = (1 - beta2**2) * g1**2
        rate = lr / (abs(g1) + eps)
        fractional = g1 * (abs(d) + epsilon) ** (1 - alpha) / gamma
    else:
        m = beta1 * m + (1 - beta1) * ((g > 0) - (g < 0))
        v = beta2 * v + (1 - beta2) * g**2
        rate = lr * (abs(m / (1 - beta1**k)) + eps) / (
            math.sqrt(v / (1 - beta2**k)) + eps
        )
        d2 = x - xs[-3]
        dprev = xs[-2] - xs[-3]
        if d * d2 < 0:
            mode = 1
            fractional = (
                g * (abs(d) + epsilon) ** (1 - alpha)
                + gs[-3] * (abs(d2) + epsilon) ** (1 - alpha)
            ) / (2 * gamma)
        elif d * dprev > 0:
            mode = 2
            fractional = gs[-2] * (abs(d) + epsilon) ** (1 - alpha) / gamma
        else:
            mode = 3
            fractional = g * (abs(d) + epsilon) ** (1 - alpha) / gamma
    return x - rate * fractional, m, v, rate, fractional, mode


class Algorithm2Test(unittest.TestCase):
    def test_quadratic_trajectories(self):
        modes = set()
        for alpha in (0.1, 0.4, 0.7, 1., 1.3, 1.6, 1.9):
            for eps, epsilon in ((1e-8, 1e-3), (0., 0.)):
                for lr in (0.03, 0.8):
                    with self.subTest(alpha=alpha, eps=eps, epsilon=epsilon, lr=lr):
                        p = torch.nn.Parameter(torch.tensor([2., -1.5, 0.23], dtype=torch.float64))
                        opt = AdaNCFGD([p], lr=lr, alpha=alpha, eps=eps,
                                      epsilon=epsilon or 1e-3)
                        opt.epsilon = epsilon
                        histories = [[float(x)] for x in p.detach()]
                        grads = [[] for _ in histories]
                        moments = [(0., 0.) for _ in histories]
                        for k in range(1, 21):
                            opt.zero_grad()
                            (p.square().sum() / 2).backward()
                            raw = p.grad.detach().clone()
                            expected = []
                            for j, g in enumerate(raw.tolist()):
                                grads[j].append(g)
                                # Reference follows the actual input point, avoiding
                                # amplification of roundoff across long trajectories.
                                histories[j][-1] = float(p[j].detach())
                                x, m, v, rate, frac, mode = reference_step(
                                    histories[j], grads[j], *moments[j], alpha,
                                    lr, .9, .999, eps, epsilon
                                )
                                moments[j] = (m, v)
                                expected.append(x)
                                modes.add(mode)
                                histories[j].append(x)
                            opt.step()
                            torch.testing.assert_close(
                                p.detach(), torch.tensor(expected, dtype=p.dtype),
                                rtol=2e-10, atol=2e-10
                            )
                            state = opt.state[p]
                            torch.testing.assert_close(state['grad_prev'], raw)
                            torch.testing.assert_close(
                                state['exp_avg'],
                                torch.tensor([m for m, _ in moments], dtype=p.dtype)
                            )
                            torch.testing.assert_close(
                                state['exp_avg_sq'],
                                torch.tensor([v for _, v in moments], dtype=p.dtype)
                            )
                            if k >= 2:
                                torch.testing.assert_close(
                                    state['grad_prev2'],
                                    torch.tensor([g[-2] for g in grads], dtype=p.dtype)
                                )
        self.assertEqual(modes, {0, 1, 2, 3})


if __name__ == '__main__':
    unittest.main()
