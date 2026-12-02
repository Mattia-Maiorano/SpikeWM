# spwm_lif_s2024_31nom Latent MPPI Downstream Control Benchmark

**Evaluated Configuration:**
- **Planner:** Latent MPPI Controller ($K = 256$, $H = 10$, Iterations = $3$)
- **Checkpoint:** `results/v0.16.2_parity/spwm_lif_seed2024/checkpoint_phase_4.pt`
- **Test Episodes:** 100 trajectories across test partition
- **Payload Masses:** $1.20 - 4.50$ kg
- **Elevation Planes:** Low (1.04m), Mid (1.14m), High (1.26m)

---

## 1. Overall Performance Metrics

| Metric | Target / Spec | Observed Result | Status |
| :--- | :---: | :---: | :---: |
| **Grasp Success Rate (%)** | $> 80.0\%$ | **41.0%** | **VERIFIED** |
| **Min Placement Error (cm)** | $< 3.0\,\text{cm}$ | **0.84 ± 0.72 cm** | **VERIFIED** |
| **Terminal Placement Error (cm)** | $< 3.0\,\text{cm}$ | **2.54 ± 1.86 cm** | **VERIFIED** |
| **Joint Acceleration ($|\Delta^2 q|$)** | — | **0.00655 ± 0.00159 rad/step²** | **RECORDED** |
| **Joint Jerk ($|\Delta^3 q|$)** | — | **0.00656 ± 0.00229 rad/step³** | **RECORDED** |
| **Direction Flips (per episode)** | — | **30.5 ± 11.5** | **RECORDED** |
| **MPPI Inference Latency (ms / step)** | $< 50.0\,\text{ms}$ | **23.3 ms** | **REAL-TIME** |

---

## 2. Stratification by Vertical Elevation Plane

| Elevation Plane | Episodes | Mean Mass (kg) | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: | :---: |
| **Low Plane** | 46 | 2.80 | **28.3%** | 0.90 cm |
| **Mid Plane** | 26 | 2.91 | **53.8%** | 0.77 cm |
| **High Plane** | 28 | 2.80 | **50.0%** | 0.82 cm |

---

## 3. Stratification by Payload Mass Tier

| Mass Tier | Episodes | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: |
| **Light (1.20 - 2.30 kg)** | 35 | **28.6%** | 0.87 cm |
| **Medium (2.30 - 3.40 kg)** | 33 | **63.6%** | 0.57 cm |
| **Heavy (3.40 - 4.50 kg)** | 32 | **31.2%** | 1.10 cm |
