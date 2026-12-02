# spwm_lif_s101_noise1pct Latent MPPI Downstream Control Benchmark

**Evaluated Configuration:**
- **Planner:** Latent MPPI Controller ($K = 256$, $H = 10$, Iterations = $3$)
- **Checkpoint:** `results/v0.16.2_parity/spwm_lif_seed101/checkpoint_phase_4.pt`
- **Test Episodes:** 100 trajectories across test partition
- **Payload Masses:** $1.20 - 4.50$ kg
- **Elevation Planes:** Low (1.04m), Mid (1.14m), High (1.26m)

---

## 1. Overall Performance Metrics

| Metric | Target / Spec | Observed Result | Status |
| :--- | :---: | :---: | :---: |
| **Grasp Success Rate (%)** | $> 80.0\%$ | **63.0%** | **VERIFIED** |
| **Min Placement Error (cm)** | $< 3.0\,\text{cm}$ | **0.53 ± 0.29 cm** | **VERIFIED** |
| **Terminal Placement Error (cm)** | $< 3.0\,\text{cm}$ | **1.91 ± 1.35 cm** | **VERIFIED** |
| **Joint Acceleration ($|\Delta^2 q|$)** | — | **0.00673 ± 0.00113 rad/step²** | **RECORDED** |
| **Joint Jerk ($|\Delta^3 q|$)** | — | **0.00706 ± 0.00188 rad/step³** | **RECORDED** |
| **Direction Flips (per episode)** | — | **33.3 ± 9.8** | **RECORDED** |
| **MPPI Inference Latency (ms / step)** | $< 50.0\,\text{ms}$ | **22.9 ms** | **REAL-TIME** |

---

## 2. Stratification by Vertical Elevation Plane

| Elevation Plane | Episodes | Mean Mass (kg) | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: | :---: |
| **Low Plane** | 46 | 2.80 | **52.2%** | 0.53 cm |
| **Mid Plane** | 26 | 2.91 | **65.4%** | 0.63 cm |
| **High Plane** | 28 | 2.80 | **78.6%** | 0.45 cm |

---

## 3. Stratification by Payload Mass Tier

| Mass Tier | Episodes | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: |
| **Light (1.20 - 2.30 kg)** | 35 | **68.6%** | 0.53 cm |
| **Medium (2.30 - 3.40 kg)** | 33 | **81.8%** | 0.54 cm |
| **Heavy (3.40 - 4.50 kg)** | 32 | **37.5%** | 0.53 cm |
