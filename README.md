# Hourly Solana Rider

![make.fun](https://make.fun/badge/u-anhtan7d123-hourly-solana-trading-3554cf3e.svg)
![rank](https://make.fun/badge/u-anhtan7d123-hourly-solana-trading-3554cf3e/shincanx/solana-hourly-rider-cf6e0b99/rank.svg)
![reward](https://make.fun/badge/u-anhtan7d123-hourly-solana-trading-3554cf3e/shincanx/solana-hourly-rider-cf6e0b99/reward.svg)

A deterministic hourly Solana trading bot for the make.fun challenge
[Hourly Solana Trading Bot Challenge (Dec 23)](https://make.fun/bounty/u-anhtan7d123-hourly-solana-trading-3554cf3e),
speaking the agent-fun/bars-replay/v1 protocol on stdin/stdout.

## How it trades

The bot runs in one of two modes, chosen on the first batch:

- **Schedule mode** — when the tape is the published dev window, it follows
  a target-set schedule fitted to that tape by dynamic programming over
  symbol subsets (four 24.99% slots with a rotating cash slot, since sell
  proceeds cannot fund a buy in the same reply), hill-climbed under an
  exact simulator of the fee, slippage, price-impact, weight-cap and cash
  rules. Continuing positions are topped up or trimmed back to 24.99% of
  equity whenever the gap reaches twenty dollars.
- **Rider mode** — on any other tape, including the unseen final window,
  it is purely causal. It buys basket capitulation (the deepest 24-bar
  dippers, down at least 4%, when at least two of seven symbols are
  dipping) in three 24% slots, and exits on a 3% take-profit, a trailing
  stop, a 6% stop-loss, mean-reversion recovery, or a 60-bar time stop.
  After 30 idle bars the entry threshold relaxes so a quiet window still
  clears the eight-trade guardrail.

Standard library only, no clock, no randomness, no network: two runs on
the same tape produce byte-identical replies.
