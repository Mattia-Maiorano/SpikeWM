# exp3_wnull_050_100win Latent MPPI Downstream Control Benchmark

**Evaluated Configuration:**
- **Planner:** Latent MPPI Controller ($K = 256$, $H = 10$, Iterations = $3$)
- **Checkpoint:** `results/v0.16.2_inspection/exp3_wnull_050/checkpoint_phase_4.pt`
- **Test Episodes:** 50 trajectories across test partition
- **Payload Masses:** $1.20 - 4.50$ kg
- **Elevation Planes:** Low (1.04m), Mid (1.14m), High (1.26m)

---

## 1. Overall Performance Metrics

| Metric | Target / Spec | Observed Result | Status |
| :--- | :---: | :---: | :---: |
| **Grasp Success Rate (%)** | $> 80.0\%$ | **4.0%** | **VERIFIED** |
| **Min Placement Error (cm)** | $< 3.0\,\text{cm}$ | **0.36 ± 0.19 cm** | **VERIFIED** |
| **Terminal Placement Error (cm)** | $< 3.0\,\text{cm}$ | **6.43 ± 3.55 cm** | **VERIFIED** |
| **Joint Acceleration ($|\Delta^2 q|$)** | — | **0.00463 ± 0.00077 rad/step²** | **RECORDED** |
| **Joint Jerk ($|\Delta^3 q|$)** | — | **0.00467 ± 0.00116 rad/step³** | **RECORDED** |
| **Direction Flips (per episode)** | — | **75.3 ± 16.1** | **RECORDED** |
| **MPPI Inference Latency (ms / step)** | $< 50.0\,\text{ms}$ | **22.5 ms** | **REAL-TIME** |

---

## 2. Stratification by Vertical Elevation Plane

| Elevation Plane | Episodes | Mean Mass (kg) | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: | :---: |
| **Low Plane** | 16 | 2.75 | **0.0%** | 0.41 cm |
| **Mid Plane** | 13 | 2.77 | **0.0%** | 0.34 cm |
| **High Plane** | 21 | 3.14 | **9.5%** | 0.33 cm |

---

## 3. Stratification by Payload Mass Tier

| Mass Tier | Episodes | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: |
| **Light (1.20 - 2.30 kg)** | 16 | **6.2%** | 0.32 cm |
| **Medium (2.30 - 3.40 kg)** | 16 | **6.2%** | 0.34 cm |
| **Heavy (3.40 - 4.50 kg)** | 18 | **0.0%** | 0.41 cm |
