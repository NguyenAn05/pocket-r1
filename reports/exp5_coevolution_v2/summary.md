# Benchmark Report — `exp5_coevolution_v2`

- **Agent / Model:** `Qwen/Qwen3-4B-exp5-coevolution-v2`
- **Total Hands:** `2000` (5651 Hero decision points)
- **Overall Performance:** `-238.20 ± 123.43 BB/100` (95% CI)

## Per-Opponent Results

| Opponent | Hands | BB/100 (95% CI) | Format Valid | Illegal Act | Card Halluc | Pot Odds Acc | Consistency | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `calling_station` | 500 | `-49.10 ± 162.15` | 100.0% | 0.00% | 0.0% | 99.1% | 100.0% | 170 |
| `nit` | 500 | `-274.70 ± 196.05` | 98.5% | 1.49% | 0.0% | 97.8% | 100.0% | 167 |
| `maniac` | 500 | `-10.20 ± 346.48` | 98.1% | 1.92% | 0.0% | 94.8% | 100.0% | 165 |
| `tag` | 500 | `-618.80 ± 236.90` | 98.3% | 1.70% | 0.0% | 98.4% | 100.0% | 168 |
| **OVERALL** | **2000** | **`-238.20 ± 123.43`** | **98.8%** | **1.17%** | **0.0%** | **97.7%** | **100.0%** | **167** |
