# Benchmark Report — `exp5_verifiable_120_rp115`

- **Agent / Model:** `Qwen/Qwen3-4B-exp5-verifiable-120-rp115`
- **Total Hands:** `2000` (5723 Hero decision points)
- **Overall Performance:** `-33.83 ± 71.46 BB/100` (95% CI)

## Per-Opponent Results

| Opponent | Hands | BB/100 (95% CI) | Format Valid | Illegal Act | Card Halluc | Pot Odds Acc | Consistency | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `calling_station` | 500 | `+22.60 ± 89.09` | 100.0% | 0.00% | 0.0% | 98.2% | 100.0% | 174 |
| `nit` | 500 | `-18.20 ± 103.43` | 100.0% | 0.00% | 0.0% | 95.9% | 100.0% | 172 |
| `maniac` | 500 | `+14.40 ± 220.08` | 99.7% | 0.21% | 0.0% | 93.8% | 99.9% | 170 |
| `tag` | 500 | `-154.10 ± 120.73` | 99.9% | 0.07% | 0.0% | 95.0% | 100.0% | 173 |
| **OVERALL** | **2000** | **`-33.83 ± 71.46`** | **99.9%** | **0.07%** | **0.0%** | **95.9%** | **100.0%** | **172** |
