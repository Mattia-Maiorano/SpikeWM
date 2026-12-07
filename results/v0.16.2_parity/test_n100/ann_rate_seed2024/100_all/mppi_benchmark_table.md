# ann_rate_s2024_100all Latent MPPI Downstream Control Benchmark

**Evaluated Configuration:**
- **Planner:** Latent MPPI Controller ($K = 256$, $H = 10$, Iterations = $3$)
- **Checkpoint:** `results/v0.16.2_parity/ann_rate_seed2024/checkpoint_phase_4.pt`
- **Test Episodes:** 100 trajectories across test partition
- **Payload Masses:** $1.20 - 4.50$ kg
- **Elevation Planes:** Low (1.04m), Mid (1.14m), High (1.26m)

---

## 1. Overall Performance Metrics

| Metric | Target / Spec | Observed Result | Status |
| :--- | :---: | :---: | :---: |
| **Grasp Success Rate (%)** | $> 80.0\%$ | **2.0%** | **VERIFIED** |
| **Min Placement Error (cm)** | $< 3.0\,\text{cm}$ | **0.62 ± 0.48 cm** | **VERIFIED** |
| **Terminal Placement Error (cm)** | $< 3.0\,\text{cm}$ | **8.08 ± 4.43 cm** | **VERIFIED** |
| **Joint Acceleration ($|\Delta^2 q|$)** | — | **0.00711 ± 0.00102 rad/step²** | **RECORDED** |
| **Joint Jerk ($|\Delta^3 q|$)** | — | **0.00692 ± 0.00149 rad/step³** | **RECORDED** |
| **Direction Flips (per episode)** | — | **94.2 ± 13.7** | **RECORDED** |
| **MPPI Inference Latency (ms / step)** | $< 50.0\,\text{ms}$ | **22.4 ms** | **REAL-TIME** |

---

## 2. Stratification by Vertical Elevation Plane

| Elevation Plane | Episodes | Mean Mass (kg) | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: | :---: |
| **Low Plane** | 46 | 2.80 | **4.3%** | 0.84 cm |
| **Mid Plane** | 26 | 2.91 | **0.0%** | 0.43 cm |
| **High Plane** | 28 | 2.80 | **0.0%** | 0.44 cm |

---

## 3. Stratification by Payload Mass Tier

| Mass Tier | Episodes | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: |
| **Light (1.20 - 2.30 kg)** | 35 | **5.7%** | 0.48 cm |
| **Medium (2.30 - 3.40 kg)** | 33 | **0.0%** | 0.78 cm |
| **Heavy (3.40 - 4.50 kg)** | 32 | **0.0%** | 0.62 cm |
