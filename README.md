# Deep Reinforcement Learning for Portfolio Optimization

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Stable-Baselines3](https://img.shields.io/badge/SB3-2.1.0-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Status](https://img.shields.io/badge/status-research%20prototype-orange.svg)

A research prototype that trains deep RL agents (PPO, SAC, DQN) to rebalance a multi-asset stock portfolio inside a custom Gymnasium environment with transaction costs.

> **Status: prototype.** This repo is the first iteration of an ongoing project. Earlier versions of this README reported headline return figures that were not backed by a rigorous out-of-sample evaluation, so they have been removed. A properly validated rebuild (walk-forward evaluation, benchmarks, ablations) is in progress. See [Roadmap](#roadmap).

## What is in this repo

- `portfolio-rl-complete.ipynb`: end-to-end notebook (data prep, environment, training, evaluation)
- `data/`: price data for 50 large-cap US stocks (2015 onward) via Yahoo Finance, with train/test splits
- `models/`: saved agent checkpoints (PPO, SAC, DQN)
- `logs/`: TensorBoard training logs

## Approach

- **Environment:** custom `gymnasium.Env` for multi-asset rebalancing. The action is a vector of target portfolio weights, and each rebalance pays a transaction cost (10 bps).
- **Agents:** PPO, SAC and DQN from Stable-Baselines3, compared with an equal-weight baseline.
- **Reward:** dense scaled daily returns. A sparse rolling-Sharpe reward was tried first and gave a weak learning signal.
- **Metrics:** total return, annualized Sharpe, Sortino, max drawdown, Calmar.

## Known limitations (read before using any numbers)

- Evaluation is a **single train/test split**, not walk-forward, so results are sensitive to the chosen period.
- The stock universe is **today's large caps**, which introduces survivorship bias.
- The "sentiment" experiment uses **simulated** sentiment features, not real news or text data. It is not evidence that sentiment helps.
- No statistical significance testing and no multi-seed variance reporting yet.
- In the notebook's comparison, the equal-weight baseline is hard to beat on risk-adjusted terms. The RL agents should not be presented as outperforming it without further validation.

## Roadmap

- [ ] Walk-forward (rolling window) evaluation across multiple market regimes
- [ ] Multi-seed runs with confidence intervals
- [ ] Baselines: equal weight, mean-variance, risk parity, momentum
- [ ] Real (not simulated) news/sentiment features
- [ ] Newer RL approaches from recent research, e.g. offline / bilevel RL for portfolio optimization
- [ ] Reproducible `requirements.txt` and a one-command script

## Getting started

```bash
pip install stable-baselines3 gymnasium torch pandas numpy yfinance matplotlib
jupyter notebook portfolio-rl-complete.ipynb
```

The notebook was written for Kaggle, so paths under `/kaggle/input/...` need to be changed to local `data/` and `models/` paths.

## References

- Jiang, Xu, Liang (2017). *A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem* (EIIE).
- Liu et al. *FinRL: Deep Reinforcement Learning Framework to Automate Trading in Quantitative Finance*.
- Schulman et al. (2017). *Proximal Policy Optimization Algorithms*.
- Haarnoja et al. (2018). *Soft Actor-Critic*.

## License

MIT. See [LICENSE](LICENSE).

> Not financial advice. This is educational research code.
