# Benchmark Report — `exp4_grpo_v2`

- **Agent / Model:** `Qwen/Qwen3-4B-exp4-grpo-v2`
- **Total Hands:** `2000` (4933 Hero decision points)
- **Overall Performance:** `-189.50 ± 85.28 BB/100` (95% CI)

## Per-Opponent Results

| Opponent | Hands | BB/100 (95% CI) | Format Valid | Illegal Act | Card Halluc | Pot Odds Acc | Consistency | Avg Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `calling_station` | 500 | `+84.10 ± 116.64` | 99.4% | 0.63% | 0.0% | 98.6% | 100.0% | 173 |
| `nit` | 500 | `-124.90 ± 123.37` | 97.2% | 2.84% | 0.0% | 96.6% | 100.0% | 170 |
| `maniac` | 500 | `-426.00 ± 200.59` | 93.3% | 6.69% | 0.0% | 91.9% | 100.0% | 169 |
| `tag` | 500 | `-291.20 ± 213.12` | 96.8% | 3.25% | 0.0% | 95.6% | 100.0% | 171 |
| **OVERALL** | **2000** | **`-189.50 ± 85.28`** | **96.9%** | **3.14%** | **0.0%** | **95.8%** | **100.0%** | **171** |
