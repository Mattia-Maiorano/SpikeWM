# deep_gru_s42_31nom Latent MPPI Downstream Control Benchmark

**Evaluated Configuration:**
- **Planner:** Latent MPPI Controller ($K = 256$, $H = 10$, Iterations = $3$)
- **Checkpoint:** `results/v0.16.2_parity/deep_gru_seed42/deep_gru/model_best_s.pt`
- **Test Episodes:** 100 trajectories across test partition
- **Payload Masses:** $1.20 - 4.50$ kg
- **Elevation Planes:** Low (1.04m), Mid (1.14m), High (1.26m)

---

## 1. Overall Performance Metrics

| Metric | Target / Spec | Observed Result | Status |
| :--- | :---: | :---: | :---: |
| **Grasp Success Rate (%)** | $> 80.0\%$ | **83.0%** | **VERIFIED** |
| **Min Placement Error (cm)** | $< 3.0\,\text{cm}$ | **0.50 ± 0.27 cm** | **VERIFIED** |
| **Terminal Placement Error (cm)** | $< 3.0\,\text{cm}$ | **1.19 ± 1.01 cm** | **VERIFIED** |
| **Joint Acceleration ($|\Delta^2 q|$)** | — | **0.00480 ± 0.00179 rad/step²** | **RECORDED** |
| **Joint Jerk ($|\Delta^3 q|$)** | — | **0.00448 ± 0.00157 rad/step³** | **RECORDED** |
| **Direction Flips (per episode)** | — | **18.5 ± 5.3** | **RECORDED** |
| **MPPI Inference Latency (ms / step)** | $< 50.0\,\text{ms}$ | **39.8 ms** | **REAL-TIME** |

---

## 2. Stratification by Vertical Elevation Plane

| Elevation Plane | Episodes | Mean Mass (kg) | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: | :---: |
| **Low Plane** | 46 | 2.80 | **82.6%** | 0.52 cm |
| **Mid Plane** | 26 | 2.91 | **84.6%** | 0.60 cm |
| **High Plane** | 28 | 2.80 | **82.1%** | 0.38 cm |

---

## 3. Stratification by Payload Mass Tier

| Mass Tier | Episodes | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: |
| **Light (1.20 - 2.30 kg)** | 35 | **77.1%** | 0.55 cm |
| **Medium (2.30 - 3.40 kg)** | 33 | **90.9%** | 0.44 cm |
| **Heavy (3.40 - 4.50 kg)** | 32 | **81.2%** | 0.50 cm |
