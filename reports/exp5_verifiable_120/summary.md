# Benchmark Report — `exp5_verifiable_120`

- **Agent / Model:** `Qwen/Qwen3-4B-exp5-verifiable-120`
- **Total Hands:** `2000` (5924 Hero decision points)
- **Overall Performance:** `-285.57 ± 111.83 BB/100` (95% CI)

## Per-Opponent Results

| Opponent | Hands | BB/100 (95% CI) | Format Valid | Illegal Act | Card Halluc | Pot Odds Acc | Consistency | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `calling_station` | 500 | `-205.30 ± 164.94` | 87.5% | 0.11% | 0.0% | 97.9% | 87.7% | 219 |
| `nit` | 500 | `-293.70 ± 168.07` | 88.7% | 0.49% | 0.0% | 95.6% | 89.1% | 212 |
| `maniac` | 500 | `+12.20 ± 307.54` | 96.4% | 0.96% | 0.0% | 93.2% | 97.3% | 178 |
| `tag` | 500 | `-655.50 ± 216.96` | 92.3% | 1.22% | 0.0% | 94.4% | 93.5% | 195 |
| **OVERALL** | **2000** | **`-285.57 ± 111.83`** | **91.1%** | **0.68%** | **0.0%** | **95.4%** | **91.8%** | **201** |
