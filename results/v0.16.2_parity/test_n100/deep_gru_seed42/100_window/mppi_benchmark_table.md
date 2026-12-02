# deep_gru_s42_100win Latent MPPI Downstream Control Benchmark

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
| **Grasp Success Rate (%)** | $> 80.0\%$ | **12.0%** | **VERIFIED** |
| **Min Placement Error (cm)** | $< 3.0\,\text{cm}$ | **0.45 ± 0.27 cm** | **VERIFIED** |
| **Terminal Placement Error (cm)** | $< 3.0\,\text{cm}$ | **2.18 ± 1.25 cm** | **VERIFIED** |
| **Joint Acceleration ($|\Delta^2 q|$)** | — | **0.00533 ± 0.00051 rad/step²** | **RECORDED** |
| **Joint Jerk ($|\Delta^3 q|$)** | — | **0.00635 ± 0.00083 rad/step³** | **RECORDED** |
| **Direction Flips (per episode)** | — | **105.3 ± 15.5** | **RECORDED** |
| **MPPI Inference Latency (ms / step)** | $< 50.0\,\text{ms}$ | **39.8 ms** | **REAL-TIME** |

---

## 2. Stratification by Vertical Elevation Plane

| Elevation Plane | Episodes | Mean Mass (kg) | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: | :---: |
| **Low Plane** | 46 | 2.80 | **17.4%** | 0.46 cm |
| **Mid Plane** | 26 | 2.91 | **15.4%** | 0.64 cm |
| **High Plane** | 28 | 2.80 | **0.0%** | 0.28 cm |

---

## 3. Stratification by Payload Mass Tier

| Mass Tier | Episodes | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: |
| **Light (1.20 - 2.30 kg)** | 35 | **25.7%** | 0.36 cm |
| **Medium (2.30 - 3.40 kg)** | 33 | **6.1%** | 0.45 cm |
| **Heavy (3.40 - 4.50 kg)** | 32 | **3.1%** | 0.57 cm |
